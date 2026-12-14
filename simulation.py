"""SQC simulation utilities, derived from the original and scoped by PAPER_PARITY.md."""
import pandas as pd
import numpy as np
from scipy.stats import norm, beta, poisson, chi2, f, spearmanr, chi2_contingency, entropy, skew
from .config import MonitoringConfig

class DataLoaderSimulator:
    """Handles loading real data or generating simulated data with drift."""
    def __init__(self, config: MonitoringConfig, explicit_vocab=None):
        self.config = config
        if explicit_vocab is not None and isinstance(explicit_vocab, set):
            self.baseline_vocab = explicit_vocab
            print(f"DataLoaderSimulator initialized with EXPLICIT vocab size: {len(self.baseline_vocab)}")
        else:

            # Load baseline vocab *from the config* which might have been updated
            self.baseline_vocab = self.config.get_model_object('baseline_vocab')
        if not self.baseline_vocab or not isinstance(self.baseline_vocab, set):
            print("Warning: Baseline vocabulary not valid in config objects. Using small dummy vocab.")
            self.baseline_vocab = set(['the', 'a', 'is', 'of', 'in', 'report', 'text'])
        else:
            print(f"DataLoaderSimulator initialized with baseline vocab size from config: {len(self.baseline_vocab)}")

    def load_real_data(self, filepath, text_col='text', date_col='spec_year'):
        """Loads real data from CSV."""
        print(f"Loading real data from {filepath}...")
        df = pd.read_csv(filepath, parse_dates=[date_col], sep = '\t')
        # Basic preprocessing placeholder
        df[text_col] = df[text_col].astype(str).str.lower().str.replace('[^\w\s]', '', regex=True)
        df = self._create_batches(df, date_col)
        print(f"Loaded {len(df)} records into {df['batch_id'].nunique()} batches.")
        return df

    def _create_batches(self, df, date_col):
        """Assigns batch IDs based on frequency."""
        df = df.sort_values(by=date_col)
        freq = self.config.get('subgroup_freq', 'W')
        if freq.isdigit(): # Batch by number of reports
            batch_size = int(freq)
            df['batch_id'] = np.arange(len(df)) // batch_size
        else: # Batch by time frequency
            # Ensure the date column is datetime type
            if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
                df[date_col] = pd.to_datetime(df[date_col])
            df['batch_id'] = df[date_col].dt.to_period(freq)
            # Convert period to sequential integer batch ID
            df['batch_id'] = pd.factorize(df['batch_id'])[0]
        return df

    def _get_vocab(self, texts):
        """Extracts vocabulary from texts."""
        vocab = set()
        for text in texts:
             if isinstance(text, str): # Ensure text is a string
                  vocab.update(text.split())
        return vocab

    def prepare_phase1_simulation(self, n_total_reports, n_reports_per_batch):
        """Generates simulated data for Phase I."""
        print(f"Simulating Phase I data ({n_total_reports} reports)...")
        n_batches = int(np.ceil(n_total_reports / n_reports_per_batch))
        all_data = pd.concat([
            self._simulate_batch_data(b_id, n_reports_per_batch)
            for b_id in range(n_batches)
        ], ignore_index=True)
        # Create baseline vocab from this data
        print("Building baseline vocabulary...")
        texts = all_data['text'].tolist()
        self.baseline_vocab = self._get_vocab(texts)
        self.config.set_model_object('baseline_vocab', self.baseline_vocab) # Store vocab in config's model_objects
        print(f"Built baseline vocabulary with {len(self.baseline_vocab)} words.")
        return all_data, self.baseline_vocab

    def prepare_phase2_simulation(self, n_pre_drift, n_drift, n_post_drift, n_reports_per_batch, drift_scenario):
        """Generates simulated data for Phase II with specified drift."""
        print(f"Simulating Phase II data (Scenario {drift_scenario}, {n_pre_drift+n_drift+n_post_drift} batches)...")
        phase2_data_list = []
        # Use a consistent starting batch ID for Phase II simulation batches, independent of Phase I IDs
        start_batch_id = self.config.get('phase1_stable_batches_count', 30) # Start Phase II batch IDs after Phase I
        print(f"Phase II simulation using starting batch ID: {start_batch_id}")

        # Pre-drift
        for i in range(n_pre_drift):
             b_id = start_batch_id + i
             phase2_data_list.append(self._simulate_batch_data(b_id, n_reports_per_batch, drift_scenario=None))

        # During drift
        drift_start_batch_sim_idx = start_batch_id + n_pre_drift
        for i in range(n_drift):
             b_id = drift_start_batch_sim_idx + i
             drift_mag = (i + 1) / n_drift # Linear increase
             print(f"  Batch {b_id}: Drift Magnitude = {drift_mag:.2f}")
             phase2_data_list.append(self._simulate_batch_data(b_id, n_reports_per_batch, drift_scenario=drift_scenario, drift_magnitude=drift_mag))

        # Post-drift (sustained)
        post_drift_start_batch_sim_idx = drift_start_batch_sim_idx + n_drift
        for i in range(n_post_drift):
             b_id = post_drift_start_batch_sim_idx + i
             drift_mag = 1.0
             print(f"  Batch {b_id}: Drift Magnitude = {drift_mag:.2f}")
             phase2_data_list.append(self._simulate_batch_data(b_id, n_reports_per_batch, drift_scenario=drift_scenario, drift_magnitude=drift_mag))

        return pd.concat(phase2_data_list, ignore_index=True)


    def _simulate_batch_data(self, batch_id, n_reports, drift_scenario=None, drift_magnitude=0.0):
        """Generates simulated data for one batch with potential drift."""
        # --- Base Simulation Parameters ---
        base_len_mean, base_len_std = 250, 50
        base_oov_a, base_oov_b = 2, 50
        base_rel_prob = 0.7
        base_rel_conf_a, base_rel_conf_b = 5, 2 # For true relevant
        base_nrel_conf_a, base_nrel_conf_b = 2, 5 # For true non-relevant
        base_emb_mean_shift = 0.5 # Shift for true relevant embeddings
        base_ner_mu = 3.5
        base_ner_conf_a, base_ner_conf_b = 10, 3
        base_pos_entity_prob_factor = 0.8 # Higher if ner_count > 2
        base_pos_conf_a, base_pos_conf_b = 5, 2 # For true positive entity
        base_neg_conf_a, base_neg_conf_b = 2, 5 # For true negative entity
        base_nli_ent_prob_correct = 0.9
        base_nli_con_prob_incorrect = 0.7
        base_nli_ent_conf_a, base_nli_ent_conf_b = 15, 2
        base_nli_con_conf_a, base_nli_con_conf_b = 12, 3
        base_nli_neu_conf_a, base_nli_neu_conf_b = 3, 3

        # --- Apply Drift Modifications ---
        len_mean = base_len_mean
        oov_a = base_oov_a
        rel_prob = base_rel_prob
        pos_conf_a, pos_conf_b = base_pos_conf_a, base_pos_conf_b
        neg_conf_a, neg_conf_b = base_neg_conf_a, base_neg_conf_b
        nli_flip_prob = 0.0
        nli_conf_noise_std = 0.0
        emb_mean_shift_factor = 1.0 # Factor affecting embedding separation

        if drift_scenario == "S1": # Covariate Shift
            len_mean = base_len_mean + drift_magnitude * 2 * base_len_std
            oov_a = base_oov_a + drift_magnitude * 10 # Increase tendency for OOV
        elif drift_scenario == 'S2': # Semantic Shift
            # Simulate by making embeddings less separable
            emb_mean_shift_factor = 1.0 - 0.8 * drift_magnitude
        elif drift_scenario == 'S3': # Prevalence Shift
            rel_prob = base_rel_prob + drift_magnitude * (0.8 - base_rel_prob) # Shift towards 80% relevant
        elif drift_scenario == 'S4': # Classifier Degradation (Positivity)
            pos_conf_a = base_pos_conf_a - 10 * drift_magnitude # Reduce confidence for positives
            pos_conf_b = base_pos_conf_b + 5 * drift_magnitude
            neg_conf_a = base_neg_conf_a + 5 * drift_magnitude
            neg_conf_b = base_neg_conf_b - 10 * drift_magnitude # Reduce confidence for negatives
            pos_conf_a, pos_conf_b = max(1, pos_conf_a), max(1, pos_conf_b)
            neg_conf_a, neg_conf_b = max(1, neg_conf_a), max(1, neg_conf_b)
        elif drift_scenario == 'S5': # NLI Degradation
            nli_flip_prob = 0.1 * drift_magnitude
            nli_conf_noise_std = 0.1 * drift_magnitude
        elif drift_scenario == 'S6': # Combined S1 + S4
            len_mean = base_len_mean + drift_magnitude * 2 * base_len_std
            oov_a = base_oov_a + drift_magnitude * 10
            pos_conf_a = base_pos_conf_a - 10 * drift_magnitude
            pos_conf_b = base_pos_conf_b + 5 * drift_magnitude
            neg_conf_a = base_neg_conf_a + 5 * drift_magnitude
            neg_conf_b = base_neg_conf_b - 10 * drift_magnitude
            pos_conf_a, pos_conf_b = max(1, pos_conf_a), max(1, pos_conf_b)
            neg_conf_a, neg_conf_b = max(1, neg_conf_a), max(1, neg_conf_b)

        #Generate Data Points
        report_ids = [f"R_{batch_id}_{i}" for i in range(n_reports)]
        # Input
        text_length = np.random.normal(loc=len_mean, scale=base_len_std, size=n_reports).clip(1).astype(int) # Use clip(1)
        words_per_report = text_length # Use this consistent variable

        # Generate simple text for vocab check
        # Current_vocab = self.baseline_vocab if isinstance(self.baseline_vocab, set) and self.baseline_vocab else set(['dummy']) # Use instance vocab, fallback
        current_vocab = self.baseline_vocab if isinstance(self.baseline_vocab, set) else set(['dummy']) # Use instance vocab, fallback

        vocab_list = sorted(list(current_vocab | set(['newword'])))
        n_possible_words = len(vocab_list)
        new_word_present = 'newword' in vocab_list # Check if 'newword' is actually in the list
        base_vocab_size = len(current_vocab)

        probabilities = None
        if base_vocab_size > 0:
            prob_newword = 0.01
            prob_remaining_total = 1.0 - prob_newword

            # prob_per_existing_word = (1.0 - 0.01) / base_vocab_size
            # probabilities = [prob_per_existing_word] * base_vocab_size + [0.01]
            probabilities = np.zeros(n_possible_words)
            newword_idx = -1
            if new_word_present:
                try:
                    newword_idx = vocab_list.index('newword')
                    probabilities[newword_idx] = prob_newword
                except ValueError:
                    pass

            # Distribute remaining probability among other words
            num_other_words = n_possible_words - (1 if new_word_present and newword_idx != -1 else 0)
            if num_other_words > 0:
                prob_per_other = prob_remaining_total / num_other_words
                for i in range(n_possible_words):
                    if i != newword_idx:
                        probabilities[i] = prob_per_other
            elif newword_idx != -1: # Only newword exists
                probabilities[newword_idx] = 1.0 # Assign full probability
            else: # List is somehow empty?
                print(f"ERROR Simulating Batch {batch_id}: Vocab list empty?")
                probabilities = None

            # Final check and normalization
            if probabilities is not None:
                if not np.isclose(probabilities.sum(), 1.0):
                    probabilities /= probabilities.sum()
            if len(probabilities) == len(vocab_list):
                 probabilities = np.array(probabilities)
                 probabilities /= probabilities.sum() # Normalize

        texts = []
        if probabilities is not None:
             for wp in words_per_report:
                 if wp > 0:
                      try:
                           chosen_words = np.random.choice(vocab_list, size=wp, replace=True, p=probabilities)
                           texts.append(' '.join(chosen_words))
                      except ValueError as e: # Catch potential errors during choice
                           print(f"Numpy Choice Error in Batch {batch_id}: wp={wp}, len(vocab_list)={len(vocab_list)}, len(probs)={len(probabilities)}")
                           print(f"Probabilities: {probabilities}")
                           texts.append("choice_error") # Add placeholder on error
                           # Potentially break or continue depending on desired strictness
                 else: texts.append('')
        else:
            print(f"Error: Could not determine probabilities for text simulation in batch {batch_id}")
            texts = ["probability_error"] * n_reports

        # Classifier 1
        true_relevance = np.random.rand(n_reports) < rel_prob
        pred_rel = []
        conf_rel = []
        st_rel_dim = self.config.get('embedding_dims', {}).get('st_relevance', 64)
        embeddings_rel = np.random.randn(n_reports, st_rel_dim) * 0.8
        for i, is_rel in enumerate(true_relevance):
            if is_rel:
                conf = np.random.beta(a=base_rel_conf_a, b=base_rel_conf_b)
                pred = 'Relevant' if conf > 0.5 else 'Non-Relevant'
                embeddings_rel[i, :] += base_emb_mean_shift * emb_mean_shift_factor
            else:
                conf = np.random.beta(a=base_nrel_conf_a, b=base_nrel_conf_b)
                pred = 'Non-Relevant' if conf < 0.5 else 'Relevant'
            pred_rel.append(pred)
            conf_rel.append(conf)

        # NER
        ner_entity_count = poisson.rvs(mu=base_ner_mu, size=n_reports)
        avg_ner_conf = np.random.beta(a=base_ner_conf_a, b=base_ner_conf_b, size=n_reports)
        ner_dim = self.config.get('embedding_dims', {}).get('ner', 64)
        embeddings_ner = np.random.randn(n_reports, ner_dim) * 0.7 + (ner_entity_count[:, None] > base_ner_mu) * 0.3

        # Classifier 2
        true_positive_entity_exists = (ner_entity_count > 2) & (np.random.rand(n_reports) < base_pos_entity_prob_factor)
        pred_pos = []
        conf_pos = [] # P(Positive)
        st_pos_dim = self.config.get('embedding_dims', {}).get('st_positivity', 64)
        embeddings_pos = np.random.randn(n_reports, st_pos_dim) * 0.9
        for i in range(n_reports):
            is_true_pos = true_positive_entity_exists[i]
            prob_positive = np.random.beta(a=pos_conf_a if is_true_pos else neg_conf_a,
                                           b=pos_conf_b if is_true_pos else neg_conf_b)
            pred = 'Positive' if prob_positive > 0.5 else 'Negative'
            pred_pos.append(pred)
            conf_pos.append(prob_positive)
            if is_true_pos: embeddings_pos[i, :] += 0.4

        # Heuristic
        final_diagnosis_pred = ['Positive' if p == 'Positive' else 'Negative' for p in pred_pos]

        # NLI Comparator
        ground_truth_diagnosis = ['Positive' if tp else 'Negative' for tp in true_positive_entity_exists]
        correct_pred = [final_diagnosis_pred[i] == ground_truth_diagnosis[i] for i in range(n_reports)]
        nli_pred = []
        nli_conf = []
        nli_dim = self.config.get('embedding_dims', {}).get('nli_model', 64)
        embeddings_nli = np.random.randn(n_reports, nli_dim) * 0.6
        for i, correct in enumerate(correct_pred):
            if correct:
                cat_prob, base_cat, other_cat = base_nli_ent_prob_correct, 'Entailment', 'Neutral'
                conf_a, conf_b, emb_shift = base_nli_ent_conf_a, base_nli_ent_conf_b, 0.3
            else:
                cat_prob, base_cat, other_cat = base_nli_con_prob_incorrect, 'Contradiction', 'Neutral'
                conf_a, conf_b, emb_shift = base_nli_con_conf_a, base_nli_con_conf_b, -0.3

            cat = base_cat if np.random.rand() < cat_prob else other_cat
            if np.random.rand() < nli_flip_prob and cat != 'Neutral': cat = 'Neutral'

            conf = np.random.beta(a=conf_a, b=conf_b) + np.random.normal(0, nli_conf_noise_std)
            conf = np.clip(conf, 0.01, 0.99)

            nli_pred.append(cat)
            nli_conf.append(conf)
            if cat == 'Entailment': embeddings_nli[i,:] += emb_shift
            if cat == 'Contradiction': embeddings_nli[i,:] -= emb_shift

        df = pd.DataFrame({
            'report_id': report_ids, 'batch_id': batch_id, 'text': texts,
            'text_length': words_per_report,
            'pred_rel': pred_rel, 'conf_rel': conf_rel, 'embeddings_rel': list(embeddings_rel),
            'ner_entity_count': ner_entity_count, 'avg_ner_conf': avg_ner_conf, 'embeddings_ner': list(embeddings_ner),
            'pred_pos': pred_pos, 'conf_pos': conf_pos, 'embeddings_pos': list(embeddings_pos),
            'final_diagnosis_pred': final_diagnosis_pred,
            'nli_pred': nli_pred, 'nli_conf': nli_conf, 'embeddings_nli': list(embeddings_nli),
            'ground_truth_diagnosis': ground_truth_diagnosis
        })

        # Recalculate OOV based on generated texts and instance vocab
        total_words, total_oov = 0, 0
        instance_vocab = self.baseline_vocab if isinstance(self.baseline_vocab, set) else set() # Use instance vocab
        for text in texts:
             words = text.split()
             total_words += len(words)
             if instance_vocab: # Check against instance vocab
                  total_oov += sum(1 for w in words if w not in instance_vocab)
        df['oov_rate'] = (total_oov / total_words) if total_words > 0 else 0

        return df
