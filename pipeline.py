"""SQC pipeline utilities, derived from the original and scoped by PAPER_PARITY.md."""
import pandas as pd
import numpy as np
from scipy.stats import norm, beta, poisson, chi2, f, spearmanr, chi2_contingency, entropy, skew
import json
from scipy.special import softmax
from .config import MonitoringConfig


# Only these package-authored diagnostics may pass through process_batch.
# Model and conversion exceptions can contain the text or labels they received.
class _StageFailure(RuntimeError):
    """A pipeline stage could not complete."""


class _InvalidOutput(ValueError):
    """Stage output failed a known contract."""


class PipelineRunner:
    """Runs the NLP pipeline (or uses simulated data)"""
    def __init__(self, config: MonitoringConfig, use_simulation=False):
        global torch
        import torch
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"PipelineRunner using device: {self.device}")
        self._load_real_models()


    def _load_real_models(self):
        """Loads all necessary trained models"""
        global pipeline, SetFitModel, AutoModelForCausalLM, AutoTokenizer, GLiNER
        from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
        from setfit import SetFitModel
        from gliner import GLiNER
        print("Loading real NLP models...")
        self.models_loaded = False
        model_paths = self.config.get('model_paths', {})
        self.st_relevance_model = None
        self.gliner_model = None
        self.st_positivity_model = None
        self.nli_pipeline = None
        self.llm_model = None
        self.llm_tokenizer = None
        self.gliner_tokenizer = None

        try:
            self.st_relevance_model = SetFitModel.from_pretrained(model_paths.get('st_relevance'))
            self.gliner_model = GLiNER.from_pretrained(model_paths.get('gliner'))
            self.gliner_model.model = self.gliner_model.model.to(self.device)
            self.gliner_tokenizer = AutoTokenizer.from_pretrained(model_paths.get('tokenizer'))
            self.st_positivity_model = SetFitModel.from_pretrained(model_paths.get('st_positivity'))
            self.nli_pipeline = pipeline("text-classification", model=model_paths.get('nli_model'))
            self.llm_model = AutoModelForCausalLM.from_pretrained(model_paths.get('llm_model', {}))
            self.llm_tokenizer = AutoTokenizer.from_pretrained(model_paths.get('llm_model', {}))
            print("Models loaded successfully")
            self.models_loaded = True # Set True IF AND ONLY IF loading succeeds
        except Exception:
            raise _StageFailure('Required clinical pipeline models could not be loaded.') from None

    def _run_st_relevance(self, texts):
        """Runs SetFit relevance model. Returns preds, confs, embeddings."""
        print(f"    Running ST Relevance on {len(texts)} texts...")
        n = len(texts)
        method_name = "ST Relevance"
        dim = self.config.get('embedding_dims', {}).get('st_relevance', 768)
        default_preds = ['Non-Relevant']*n
        default_confs = [0.0] * n
        default_embeds = np.zeros((n, dim))
        if not texts:
            return default_preds, default_confs, default_embeds
        if self.st_relevance_model is None:
            raise _StageFailure('ST relevance model is not loaded.')

        if not hasattr(self.st_relevance_model, 'model_head') or self.st_relevance_model.model_head is None:
            raise _StageFailure('ST relevance model head is missing.')


        try:
            # 1. Get embeddings from the body
            embeddings = self.st_relevance_model.model_body.encode(
                texts, convert_to_numpy=True, show_progress_bar=True
            )

            if embeddings.shape[0] != n:
                raise ValueError('ST relevance returned the wrong number of embeddings.')

            # 2. Get decision function scores from the head
            # This works even for OneVsOneClassifier
            decision_scores = self.st_relevance_model.model_head.decision_function(embeddings)

            # Output shape can be (n_samples,) for binary or (n_samples, n_classes) for multi-class OvO

            #Handle 1D vs 2D decision_scores
            if decision_scores.ndim == 1:
                # Likely a binary case or single sample result squeezed
                # We can interpret score > 0 as class 1, score < 0 as class 0
                # Apply sigmoid to get pseudo-probability P(class 1)
                # Note: Sigmoid(x) = 1 / (1 + exp(-x))
                print(" Decision scores are 1D. Applying sigmoid for pseudo-probabilities.")
                pseudo_probas_class1 = 1 / (1 + np.exp(-decision_scores))
                # Create a 2D array [P(class 0), P(class 1)]
                pseudo_probas = np.vstack([1 - pseudo_probas_class1, pseudo_probas_class1]).T

            elif decision_scores.ndim == 2:
                # Standard multi-class case (or binary returned as 2D)
                # Apply Softmax along the class axis
                pseudo_probas = softmax(decision_scores, axis=1)
            else:

                # Unexpected shape
                raise ValueError(f'Unexpected ST relevance decision-score dimension: {decision_scores.ndim}.')


            # 4. Determine prediction and confidence
            preds_indices = np.argmax(pseudo_probas, axis = 1)
            # Use the max pseudo-probability as the confidence score
            confs = np.max(pseudo_probas, axis = 1)

            # Map indices back to labels
            if hasattr(self.st_relevance_model, 'labels') and self.st_relevance_model.labels and len(self.st_relevance_model.labels) == pseudo_probas.shape[1]:
                mapping = self.config.get('relevance_label_map', {})
                labels = [mapping.get(label, label) for label in self.st_relevance_model.labels]
                if set(labels) != {'Relevant', 'Non-Relevant'}:
                    raise _InvalidOutput('Configure relevance_label_map for noncanonical model labels.')
                preds = [labels[idx] for idx in preds_indices]
            else:
                raise _InvalidOutput('The relevance model must expose its class labels.')

            # Store P(Relevant) specifically if needed by MetricCalculator
            # Find index for 'Relevant' label
            relevant_idx = -1
            if hasattr(self.st_relevance_model, 'labels') and self.st_relevance_model.labels:
                try:
                    relevant_idx = self.st_relevance_model.labels.index("Relevant")
                except ValueError:
                    pass
            elif pseudo_probas.shape[1] == 2:
                relevant_idx = 1 # Assume index 1 if binary

            if relevant_idx != -1:
                confs_relevant = pseudo_probas[:, relevant_idx]

                # We might want MetricCalculator to use this P(Relevant) instead of max prob confs
                # Let's return max prob as 'confs' for now, and maybe add 'proba_relevant' if needed elsewhere
            else:
                confs_relevant = np.zeros(n) # Cannot determine P(Relevant)

            # For consistency, maybe return P(predicted class) as confs, and P(Relevant) separately
            # Let's stick to P(Predicted class) for confs for now

            return preds, confs.tolist(), embeddings

        except _InvalidOutput as error:
            raise _StageFailure('ST relevance inference failed.') from error
        except Exception:
            raise _StageFailure('ST relevance inference failed.') from None


    def _run_ner(self, texts):
        """Runs GLiNER model. Returns counts, avg confs, CLS embeddings, list of entity dicts."""
        method = "NER"; n=len(texts); dim=self.config.get('embedding_dims',{}).get('ner',768)
        def_c, def_ac, def_e, def_ent = [0]*n, [0.0]*n, np.zeros((n,dim)), [[] for _ in range(n)]
        if not texts:
            return def_c, def_ac, def_e, def_ent
        if self.gliner_model is None or self.gliner_tokenizer is None:
            raise _StageFailure('NER model or tokenizer is not loaded.')
        counts=[]; avg_cs=[]; entities_all=[]; embeds=[]
        labels = ["Diagnosis"]; threshold = 0.5
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError('NER requires nonempty report text.')
            try:
                entities = self.gliner_model.predict_entities(text, labels, threshold=threshold)
                counts.append(len(entities)); avg_cs.append(np.mean([e['score'] for e in entities]).item() if entities else 0.0); entities_all.append(entities)
                inputs = self.gliner_tokenizer(text, return_tensors="pt", truncation=False, max_length = 256).to(self.device)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                token_layer = getattr(getattr(self.gliner_model, 'model', None), 'token_rep_layer', None)
                encode_text = getattr(token_layer, 'encode_text', None)
                # GLiNER 0.2.13 BaseModel calls the standard Encoder directly;
                # its BiEncoder exposes encode_text for the same token features.
                # Retain the first-token/CLS convention used by this adapter.
                if callable(encode_text):
                    embed_tokens = encode_text
                elif callable(token_layer):
                    embed_tokens = token_layer
                else:
                    raise _StageFailure('Unsupported GLiNER embedding API: expected a callable '
                                       'token_rep_layer or token_rep_layer.encode_text.')
                with torch.no_grad():
                    tok_e = embed_tokens(input_ids=inputs['input_ids'],
                                         attention_mask=inputs['attention_mask'])
                    token_count = inputs['input_ids'].shape[1]
                    if (getattr(tok_e, 'ndim', None) != 3 or token_count < 1
                            or tuple(tok_e.shape) != (1, token_count, dim)):
                        raise _InvalidOutput('GLiNER token embeddings must have shape '
                                         '(1, input_token_count, configured_ner_dimension).')
                    cls_v = tok_e[0, 0, :].detach().cpu().numpy()
                    if cls_v.shape != (dim,) or not np.isfinite(cls_v).all():
                        raise _InvalidOutput('GLiNER returned a malformed or nonfinite CLS embedding.')
                embeds.append(cls_v)
            except (_StageFailure, _InvalidOutput) as error:
                raise _StageFailure('NER inference failed.') from error
            except Exception:
                raise _StageFailure('NER inference failed.') from None
        final_e = np.array(embeds)
        if final_e.shape != (n, dim):
            raise _InvalidOutput('NER returned an invalid embedding array shape.')
        return counts, avg_cs, final_e, entities_all


    def _run_st_positivity(self, reports_entities):
        """Runs SetFit positivity model using decision_function or predict_proba. Aggregates per report."""
        method="ST Positivity"; n=len(reports_entities); dim=self.config.get('embedding_dims',{}).get('st_positivity',768)
        def_p, def_c, def_e = "Negative", 0.1, np.zeros(dim)
        if self.st_positivity_model is None or self.st_positivity_model.model_head is None:
            raise _StageFailure('ST positivity model or head is not loaded.')
        report_preds=[]; report_confs=[]; report_embeds=[]
        raw_labels = getattr(self.st_positivity_model, 'labels', None)
        if raw_labels is None:
            raise _InvalidOutput('The positivity model must expose its class labels.')
        mapping = self.config.get('positivity_label_map', {})
        labels = [mapping.get(label, label) for label in raw_labels]
        if len(labels) != 2 or set(labels) != {'Negative', 'Positive'}:
            raise _InvalidOutput('Configure positivity_label_map for noncanonical model labels.')
        pos_idx, neg_idx = labels.index('Positive'), labels.index('Negative')

        for entities in reports_entities:
             final_pred, final_conf, final_emb = def_p, def_c, def_e # Default per report
             if entities:
                 entity_texts = [e['text'] for e in entities if isinstance(e,dict) and 'text' in e and e['text']]
                 if entity_texts:
                      try:
                          entity_embeds = self.st_positivity_model.model_body.encode(entity_texts, convert_to_numpy=True, show_progress_bar=False, device=self.device)
                          if len(entity_embeds) != len(entity_texts):
                              raise ValueError('Positivity returned the wrong number of entity embeddings.')
                          probas=None
                          if hasattr(self.st_positivity_model.model_head, 'predict_proba'): probas = self.st_positivity_model.model_head.predict_proba(entity_embeds)
                          elif hasattr(self.st_positivity_model.model_head, 'decision_function'):
                               scores = self.st_positivity_model.model_head.decision_function(entity_embeds)
                               if scores.ndim == 1: p1=1/(1+np.exp(-scores)); probas=np.vstack([1-p1, p1]).T
                               elif scores.ndim == 2: probas = softmax(scores, axis=1)
                          if probas is not None and probas.ndim==2 and probas.shape==(len(entity_texts), len(labels)):
                               self._validate_confidence('Positivity', probas)
                               pos_probas = probas[:, pos_idx]; max_pos_idx = np.argmax(pos_probas)
                               # Decide based on highest P(Positive) among entities
                               if pos_probas[max_pos_idx] > 0.5: final_pred = labels[pos_idx]
                               else: final_pred = labels[neg_idx]
                               final_conf = pos_probas[max_pos_idx] # Store max P(Positive) found
                               if max_pos_idx < len(entity_embeds): final_emb = entity_embeds[max_pos_idx]
                          else:
                               raise ValueError('ST positivity returned invalid probabilities.')
                      except Exception:
                          raise _StageFailure('ST positivity inference failed.') from None
             report_preds.append(final_pred); report_confs.append(final_conf); report_embeds.append(final_emb)
        return report_preds, report_confs, np.array(report_embeds)



    def _apply_heuristic(self, positivity_preds, reports_entities=None):
        print("  Applying Heuristic...")
        if any(p not in {'Positive', 'Negative'} for p in positivity_preds):
            raise _InvalidOutput('The positivity stage must return explicit Positive/Negative labels.')
        return list(positivity_preds)

    @staticmethod
    def _diagnosis_texts(positivity_preds, reports_entities, report_texts):
        """Build a semantic NLI input while retaining exact extracted spans.

        Negative status is an explicit classifier interpretation, not newly
        generated clinical content. No-extraction describes pipeline absence,
        not absence of disease. The original entity list remains in output.
        """
        if len(positivity_preds) != len(reports_entities) or len(report_texts) != len(reports_entities):
            raise _InvalidOutput('Diagnosis text inputs must have one entry per report.')
        diagnoses, statuses = [], []
        for prediction, entities, report in zip(positivity_preds, reports_entities, report_texts):
            if prediction not in {'Positive', 'Negative'}:
                raise _InvalidOutput('Unknown positivity classification.')
            spans = []
            for index, entity in enumerate(entities):
                if not isinstance(entity, dict) or not isinstance(entity.get('text'), str) or not entity['text'].strip():
                    raise _InvalidOutput('NER diagnosis entities must contain nonempty text.')
                text = entity['text'].strip()
                start = entity.get('start')
                if not isinstance(start, (int, np.integer)):
                    start = report.find(text)
                if start < 0 or text not in report:
                    raise _InvalidOutput('An extracted diagnosis span is absent from its report.')
                spans.append((start, index, text))
            joined = '; '.join(text for _, _, text in sorted(spans))
            if not joined:
                diagnoses.append('No diagnosis span was extracted.')
                statuses.append('no_extraction')
            elif prediction == 'Negative':
                diagnoses.append('Negated finding: ' + joined)
                statuses.append('negative_extraction')
            else:
                diagnoses.append(joined)
                statuses.append('positive_extraction')
        return diagnoses, statuses

    @staticmethod
    def _validate_stage(stage, size, *outputs):
        if any(len(output) != size for output in outputs):
            raise _InvalidOutput(f'{stage} returned a different number of outputs than reports.')

    @staticmethod
    def _validate_confidence(stage, values):
        try:
            values = np.asarray(values, dtype=float)
        except (TypeError, ValueError, OverflowError):
            raise _InvalidOutput(f'{stage} returned invalid confidence probabilities.') from None
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise _InvalidOutput(f'{stage} returned invalid confidence probabilities.')


    def _extract_deepseek_response(self, raw_output):
        """Extracts text after the </think> tag from DeepSeek output"""
        think_end_tag = '</think>'
        think_end_pos = raw_output.find(think_end_tag)
        if think_end_pos != -1:
            response = raw_output[think_end_pos + len(think_end_tag):].strip()
            return response
        else:
            return raw_output.strip()

    def _get_llm_diagnosis(self, text):
        """Helper function to get diagnosis TEXT from configured LLM and compute generation metrics."""

        try:
            #Initialize text generation pipeline
            deepseek_pipeline = pipeline(
                "text-generation",
                model = self.llm_model,
                tokenizer = self.llm_tokenizer,
                max_length = 1024
            )

            #Build chat prompt for diagnosis extraction
            messages = [
                {"role": "system", "content":"You are the world's best oncological expert. Analyze the following context."},
                {"role": "user", "content": f"Question: Identify the final diagnosis in the given text: {text}"},
                {"role": "user", "content": "ANSWER:"}

            ]

            #Tokenize and move to model device
            prompt = self.llm_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            input_ids = self.llm_tokenizer(prompt, return_tensors="pt")
            input_ids = {k: v.to(self.llm_model.device) for k, v in input_ids.items()}

            #Define terminators based on tokenizer
            terminators = [self.llm_tokenizer.eos_token_id]

            #Add eot_id terminator if available
            try:
                eot_token_id = self.llm_tokenizer.convert_tokens_to_ids("<|eot_id|>")

                if eot_token_id != self.llm_tokenizer.unk_token_id:
                    terminators.append(eot_token_id)

            except KeyError:
                pass

            #Generate scores for confidence metrics
            outputs = self.llm_model.generate(
                **input_ids,
                max_new_tokens=256,
                eos_token_id=terminators,
                do_sample=False,
                pad_token_id=self.llm_tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True
            )
            # Decode only the generated tokens. The prompt contains the report.
            prompt_len = input_ids["input_ids"].shape[-1]
            generated_token_ids = outputs.sequences[0, prompt_len:]
            generated_text = self.llm_tokenizer.decode(generated_token_ids, skip_special_tokens=True)

            #Compute token-level confidence metrics
            if len(generated_token_ids) > 0 and len(outputs.scores) > 0:
                import torch
                import torch.nn.functional as F

                token_probabilities = []
                entropies = []
                max_probs = []

                #Loop through each generation step
                for i, step_scores in enumerate(outputs.scores):
                    step_probs = F.softmax(step_scores, dim=-1)
                    generated_token_id = generated_token_ids[i]
                    #Probability of the chosen token
                    token_prob = step_probs[0, generated_token_id].item()
                    token_probabilities.append(token_prob)
                    #Entropy of the distribution at this step
                    step_entropy = -torch.sum(step_probs * torch.log(step_probs + 1e-12)).item()
                    entropies.append(step_entropy)
                    max_probs.append(torch.max(step_probs).item())

                #Aggregate metrics across all generated tokens
                token_probabilities = np.array(token_probabilities)
                log_probs = np.log(token_probabilities + 1e-12)

                self.last_llm_metrics = {
                    'confidence_score': float(np.exp(np.mean(log_probs))),
                    'max_probability': float(np.max(max_probs)),
                    'perplexity': float(np.exp(-np.mean(log_probs))),
                    'avg_entropy': float(np.mean(entropies)),
                    'energy': float(-np.sum(log_probs)),
                    'generated_token_length': int(len(generated_token_ids))
                }
            else:
                raise ValueError('The LLM produced no scored output tokens.')
            #Parse and return the diagnosis text
            extracted_diagnosis = self._extract_deepseek_response(generated_text)
            if not extracted_diagnosis:
                raise ValueError('The LLM returned an empty diagnosis.')
            return extracted_diagnosis

        except Exception:
            self.last_llm_metrics = {}
            raise _StageFailure('LLM diagnosis inference failed.') from None

    #Compare pipeline vs LLM diagnoses using NLI model
    def _run_nli_comparison(self, texts, pipeline_diagnoses_texts, llm_diagnosis_texts):
        """Compare extracted diagnosis text (premise) with generated text (hypothesis).

        Generic model labels require an explicit nli_label_map. Their semantic
        order is never guessed, and inference errors never become Neutral.
        """
        size = len(texts)
        self._validate_stage('NLI inputs', size, pipeline_diagnoses_texts, llm_diagnosis_texts)
        if self.nli_pipeline is None:
            raise _StageFailure('NLI model is not loaded.')
        if any(not isinstance(text, str) or not text.strip()
               for text in [*pipeline_diagnoses_texts, *llm_diagnosis_texts]):
            raise _InvalidOutput('NLI requires nonempty diagnosis text on both sides.')
        pairs = [{'text': premise, 'text_pair': hypothesis}
                 for premise, hypothesis in zip(pipeline_diagnoses_texts, llm_diagnosis_texts)]
        try:
            results = self.nli_pipeline(pairs, batch_size=16, truncation=True)
        except Exception:
            raise _StageFailure('NLI inference failed.') from None
        self._validate_stage('NLI', size, results)
        canonical = {'ENTAILMENT': 'Entailment', 'CONTRADICTION': 'Contradiction', 'NEUTRAL': 'Neutral'}
        configured = self.config.get('nli_label_map', {})
        model_config = getattr(getattr(self.nli_pipeline, 'model', None), 'config', None)
        label_to_id = getattr(model_config, 'label2id', {}) or {}
        id_to_label = {value: key for key, value in label_to_id.items()}
        predictions, confidence = [], []
        for result in results:
            if not isinstance(result, dict):
                raise _InvalidOutput('NLI returned an invalid prediction record.')
            label = result.get('label')
            if label is None:
                label = id_to_label.get(result.get('label_id'))
            semantic = configured.get(label, label)
            mapped = canonical.get(str(semantic).upper())
            if mapped is None:
                raise _InvalidOutput('Unmapped NLI label. Configure nli_label_map explicitly.')
            predictions.append(mapped)
            confidence.append(result.get('score', np.nan))
        self._validate_confidence('NLI', confidence)
        dimension = self.config.get('embedding_dims', {}).get('nli_model', 1024)
        #This adapter supplies no NLI embeddings; the paper profile excludes T2.
        return predictions, confidence, np.zeros((size, dimension))

    #Run full pipeline on batch: relevance, NER, positivity, LLM, NLI, then save results
    def process_batch(self, batch_df):
        """Processes a batch of data using the full pipeline and saves results incrementally."""
        if not hasattr(self, 'models_loaded') or not self.models_loaded:
            raise RuntimeError("Models not loaded properly, cannot process batch.")

        if not batch_df.empty and 'batch_id' not in batch_df:
            raise ValueError("Required column 'batch_id' not found.")
        print(f"Processing a batch of {len(batch_df)} reports...")
        #Use a copy to avoid modifying the original slice passed to the function
        proc_df = batch_df.copy()
        #Validate text column exists
        #Ensure 'text' column exists after potential preprocessing in DataLoader
        if 'text' not in proc_df.columns:
            raise ValueError("Processed text column 'text' not found in batch.")
        texts = proc_df['text'].tolist()
        n = len(texts)
        if n == 0:
            print("Warning: No text found for processing in batch.")
            return proc_df # Return empty if no text
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('Every report requires nonempty text.')

        #Initialize result columns
        result_cols = [
            'pred_rel', 'conf_rel', 'embeddings_rel', 'ner_entity_count', 'avg_ner_conf',
            'embeddings_ner', 'pred_pos', 'conf_pos', 'embeddings_pos',
            'final_diagnosis_pred', 'final_diagnosis_text', 'final_diagnosis_status', 'llm_diagnosis_pred',
            'nli_pred', 'nli_conf', 'embeddings_nli', 'extracted_entities_list'
        # Store entities
        ]
        for col in result_cols:
            if col not in proc_df.columns:
                 if col.startswith('embeddings_'): proc_df[col] = [None] * n
                 elif col == 'extracted_entities_list': proc_df[col] = [[] for _ in range(n)]
                 elif col.endswith('_conf'): proc_df[col] = np.nan
                 elif col.endswith('_count'): proc_df[col] = 0
                 else: proc_df[col] = "Error"

        try:
            #Run Pipeline Stages
            p_rel, c_rel, e_rel = self._run_st_relevance(texts)
            self._validate_stage('Relevance', n, p_rel, c_rel, e_rel)
            self._validate_confidence('Relevance', c_rel)
            n_count, avg_nc, e_ner, entities = self._run_ner(texts)
            self._validate_stage('NER', n, n_count, avg_nc, e_ner, entities)
            self._validate_confidence('NER', avg_nc)
            if any(count != len(spans) for count, spans in zip(n_count, entities)):
                raise _InvalidOutput('NER entity counts do not match the extracted spans.')
            p_pos, c_pos, e_pos = self._run_st_positivity(entities)
            self._validate_stage('Positivity', n, p_pos, c_pos, e_pos)
            self._validate_confidence('Positivity', c_pos)
            final_diag_labels = self._apply_heuristic(p_pos, entities)
            final_diag_texts, final_diag_status = self._diagnosis_texts(p_pos, entities, texts)

            #Get LLM Diagnosis and confidence metrics for each text
            print("Getting LLM diagnoses...")
            llm_diagnosis_texts = []
            llm_conf_scores = []
            llm_perplexities = []
            llm_entropies = []

            for txt in texts:
                self.last_llm_metrics = {}
                diag = self._get_llm_diagnosis(txt)
                if not isinstance(diag, str) or not diag.strip():
                    raise _InvalidOutput('The LLM stage returned an empty diagnosis.')
                llm_diagnosis_texts.append(diag)
                llm_conf_scores.append(self.last_llm_metrics.get('confidence_score', np.nan))
                llm_perplexities.append(self.last_llm_metrics.get('perplexity', np.nan))
                llm_entropies.append(self.last_llm_metrics.get('avg_entropy', np.nan))
            self._validate_confidence('LLM', llm_conf_scores)
            if (not np.isfinite(llm_perplexities).all() or not np.isfinite(llm_entropies).all()
                    or (np.asarray(llm_perplexities) < 1).any() or (np.asarray(llm_entropies) < 0).any()):
                raise _InvalidOutput('LLM generation metrics are missing or invalid.')

            #Run NLI using Pipeline and LLM outputs
            nli_p, nli_c, e_nli = self._run_nli_comparison(texts, final_diag_texts, llm_diagnosis_texts) # Pass LLM diags
            self._validate_stage('NLI', n, nli_p, nli_c, e_nli)
            self._validate_confidence('NLI', nli_c)
            if any(label not in {'Entailment', 'Contradiction', 'Neutral'} for label in nli_p):
                raise _InvalidOutput('NLI stage returned an unknown semantic label.')

            #Populate DataFrame (ensure lengths match batch size n)
            proc_df['pred_rel']=p_rel[:n]; proc_df['conf_rel']=c_rel[:n]; proc_df['embeddings_rel']=list(e_rel[:n])
            proc_df['ner_entity_count']=n_count[:n]; proc_df['avg_ner_conf']=avg_nc[:n]; proc_df['embeddings_ner']=list(e_ner[:n])
            proc_df['extracted_entities_list'] = entities[:n] # Store entities list
            proc_df['pred_pos']=p_pos[:n]; proc_df['conf_pos']=c_pos[:n]; proc_df['embeddings_pos']=list(e_pos[:n])
            proc_df['final_diagnosis_pred']=final_diag_labels
            proc_df['final_diagnosis_text']=final_diag_texts
            proc_df['final_diagnosis_status']=final_diag_status
            #Use the correct variable name
            proc_df['llm_diagnosis_pred']=llm_diagnosis_texts[:n]
            proc_df['llm_confidence_score'] = llm_conf_scores[:n]
            proc_df['llm_perplexity'] = llm_perplexities[:n]
            proc_df['llm_avg_entropy'] = llm_entropies[:n]
            proc_df['nli_pred']=nli_p[:n]; proc_df['nli_conf']=nli_c[:n]; proc_df['embeddings_nli']=list(e_nli[:n])

            proc_df['pipeline_error'] = False

        except (_StageFailure, _InvalidOutput):
            raise
        except ValueError:
            raise ValueError('The pipeline returned invalid batch results.') from None
        except Exception:
            raise RuntimeError('Pipeline batch processing failed.') from None

        #Incremental Save batch results to JSONL
        output_file = self.config.get('incremental_results_file'); save_emb = self.config.get('save_embeddings_in_jsonl', False)
        if output_file:
            try:
                records = []; df_indices = proc_df.index
                records_to_save = []
                for i in range(n):
                    idx=df_indices[i]
                    # Select columns carefully, ensure 'raw_text' exists if loaded
                    cols_to_save = [c for c in proc_df.columns if not c.startswith('embeddings_') and c!='raw_text']
                    rec={col: proc_df.loc[idx, col] for col in cols_to_save}
                    rec['report_id'] = proc_df.loc[idx, 'report_id'] # Ensure ID is saved
                    if 'raw_text' in proc_df.columns: rec['raw_text'] = proc_df.loc[idx, 'raw_text']
                    #Optionally include embeddings
                    if save_emb:
                         for ek in ['rel','ner','pos','nli']:
                              ec=f'embeddings_{ek}'
                              if ec in proc_df.columns:
                                   emb_arr=proc_df.loc[idx, ec]
                                   if isinstance(emb_arr, np.ndarray): rec[ec] = emb_arr.tolist()
                    #Clean non-serializable types BEFORE adding to list
                    #Convert numpy/pandas types to JSON-serializable formats
                    cleaned_rec = {}
                    for k, v in rec.items():
                        if isinstance(v, (pd.Timestamp, np.datetime64)):
                            #Convert Timestamp/datetime64 to ISO 8601 string
                            try:
                                 # pd.Timestamp.isoformat() is standard
                                 cleaned_rec[k] = v.isoformat() if pd.notna(v) else None
                            except AttributeError: # Handle potential numpy datetime64
                                 cleaned_rec[k] = str(v) if pd.notna(v) else None
                        elif isinstance(v, (np.float_, np.float16, np.float32, np.float64)):
                            cleaned_rec[k] = None if pd.isna(v) or np.isinf(v) else float(v)
                        elif isinstance(v, (np.int_, np.int8, np.int16, np.int32, np.int64)):
                            cleaned_rec[k] = int(v)
                        elif isinstance(v, (np.bool_)):
                            cleaned_rec[k] = bool(v)
                        elif isinstance(v, list):
                             # Attempt to dump list to see if it's serializable, fallback to string
                             try: json.dumps(v); cleaned_rec[k] = v
                             except TypeError: cleaned_rec[k] = str(v) # Fallback
                        elif pd.isna(v): # Handle pandas NA types
                             cleaned_rec[k] = None
                        else:
                             # Assume other types are likely serializable (string, basic numbers)
                             cleaned_rec[k] = v
                    records_to_save.append(cleaned_rec) # Append the cleaned record

                # Append each cleaned record as a JSON line
                with open(output_file, 'a+', encoding='utf-8') as f:
                     for record in records_to_save:
                         # Use default=str as a final fallback in dumps for unexpected types
                         f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
            except Exception:
                raise RuntimeError('Failed to persist pipeline batch.') from None
        print("Batch processing complete.")
        return proc_df
