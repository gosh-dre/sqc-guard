"""Batch statistics for the accepted paper's means, proportions and event counts."""
import pandas as pd
import numpy as np
from scipy.stats import norm, beta, poisson, chi2, f, spearmanr, chi2_contingency, entropy, skew
from scipy.spatial.distance import mahalanobis
from .config import MonitoringConfig

class MetricCalculator:
    """Calculates all necessary SQC metrics for a processed batch."""
    def __init__(self, config: MonitoringConfig, is_phase1_initial_calc=False):
        """Initialize MetricCalculator with config and load baseline objects if not Phase I."""
        self.config = config; self.is_phase1_initial_calc = is_phase1_initial_calc
        self.baseline_vocab = None; self.scalers = {}; self.pcas = {}; self.global_means = {}; self.inv_covs = {}
        #Load embedding dimensions from config
        self.embedding_dims = self.config.get('embedding_dims', {})
        if not self.embedding_dims or not isinstance(self.embedding_dims, dict):
             print("CRIT WARN: embedding_dims invalid!"); self.embedding_dims = self.config._get_default_embedding_dims()
        #Load baseline objects for Phase II monitoring
        if not is_phase1_initial_calc:
            print(f"MetricCalculator init (is_phase1_initial_calc={is_phase1_initial_calc}). Load obj."); self.baseline_vocab = config.get_model_object('baseline_vocab')
            self.scalers=config.get_model_object('scalers') or {}; self.pcas=config.get_model_object('pcas') or {}
            self.global_means=config.get_model_object('global_means') or {}; self.inv_covs=config.get_model_object('inv_covs') or {}
            #Validate loaded objects
            if not isinstance(self.baseline_vocab, set):
                self.baseline_vocab = None
            else: print(f"  Loaded vocab size: {len(self.baseline_vocab)}")
            if not self.scalers: print("  Warn: Scalers miss.")
            if not self.pcas: print("  Warn: PCAs miss.")
            if not self.global_means: print("  Warn: Means miss.")
            if not self.inv_covs: print("  Warn: InvCovs miss.")
        else:
            #Phase I: Initialize empty or use pre-existing vocab
            print("MetricCalculator init Phase I initial calc."); self.baseline_vocab = config.get_model_object('baseline_vocab')
            if not isinstance(self.baseline_vocab, set):
                self.baseline_vocab = None
            else: print(f"  Phase I: Pre-existing vocab size: {len(self.baseline_vocab)}")

    def _get_embedding(self, batch_df, key_suffix):
        """Safely extracts embeddings based on key suffix (e.g., 'rel', 'ner')."""
        col_name = f'embeddings_{key_suffix}'

        #Dimension Lookup using self.embedding_dims
        expected_dim = None
        emb_config_key = None
        #Explicitly map suffix to expected config key
        if key_suffix == 'rel': emb_config_key = 'st_relevance'
        elif key_suffix == 'ner': emb_config_key = 'ner'
        elif key_suffix == 'pos': emb_config_key = 'st_positivity'
        elif key_suffix == 'nli': emb_config_key = 'nli_model'
        #Get expected dimension from config
        if emb_config_key and emb_config_key in self.embedding_dims:
             expected_dim = self.embedding_dims[emb_config_key]

        if expected_dim is None:
            print(f"Warning: Embedding dimension for key suffix '{key_suffix}' (mapped to '{emb_config_key}') not found in self.embedding_dims. Using default 64.")
            print(f"  Available dims in config: {self.embedding_dims}") #Debug print
            expected_dim = 64 #Fallback default

        #Check if column exists
        if col_name not in batch_df.columns: return np.zeros((len(batch_df), expected_dim))

        #Extract and Validate Embeddings array
        embeddings_list = []; valid_indices = []
        for idx, emb in enumerate(batch_df[col_name]):
            if isinstance(emb, np.ndarray) and emb.ndim == 1 and emb.shape[0] == expected_dim:
                embeddings_list.append(emb); valid_indices.append(idx)

        #Return zeros if no valid embeddings found
        if not embeddings_list: return np.zeros((len(batch_df), expected_dim))
        #Stack embeddings and pad missing rows with zeros
        try:
            stacked_embeddings = np.vstack(embeddings_list)
            if len(embeddings_list) < len(batch_df):
                # print(f"Debug: Padding {col_name}. Valid: {len(embeddings_list)}/{len(batch_df)}") # Optional debug
                full_array = np.zeros((len(batch_df), expected_dim)); full_array[valid_indices, :] = stacked_embeddings; return full_array
            else: return stacked_embeddings
        except ValueError as e: print(f"Error stacking {col_name}: {e}"); return np.zeros((len(batch_df), expected_dim))

    def calculate_batch_metrics(self, batch_df):
        """Calculate all configured SQC metrics for a single batch."""
        stats = {'batch_id': batch_df['batch_id'].iloc[0] if not batch_df.empty else -1,
                 'batch_size': len(batch_df)}
        n = len(batch_df)
        if n == 0: return pd.Series(stats)
        monitoring_configs = self.config.get('monitoring_metric_configs')

        #Input Metrics: text length stats
        if 'text_length_mean' in monitoring_configs or 'text_length_range' in monitoring_configs:
            if 'text_length' in batch_df.columns:
                mean_val = batch_df['text_length'].mean(); range_val = batch_df['text_length'].max() - batch_df['text_length'].min()
                if 'text_length_mean' in monitoring_configs: stats['text_length_mean'] = mean_val
                if 'text_length_range' in monitoring_configs: stats['text_length_range'] = range_val

                if 'text_length_std' in monitoring_configs: stats['text_length_std'] = batch_df['text_length'].std()
                #Skewness requires at least 3 data points
                if 'text_length_skew' in monitoring_configs:
                    if batch_df['text_length'].notna().sum() > 2: stats['text_length_skew'] = skew(batch_df['text_length'].dropna())
                    else: stats['text_length_skew'] = np.nan

                #Median absolute deviation
                if 'text_length_mad' in monitoring_configs: stats['text_length_mad'] = np.median(
                    np.abs(batch_df['text_length'] - batch_df['text_length'].median()))

                #Interquartile range
                if 'text_length_iqr' in monitoring_configs: stats['text_length_iqr'] = (
                    batch_df['text_length'].quantile(0.75) - batch_df['text_length'].quantile(0.25))

            else:
                if 'text_length_mean' in monitoring_configs: stats['text_length_mean'] = np.nan
                if 'text_length_range' in monitoring_configs: stats['text_length_range'] = np.nan

        #Input Metrics: out-of-vocabulary rate
        if 'oov_rate' in monitoring_configs:
            total_words, total_oov = 0, 0
            current_baseline_vocab = self.baseline_vocab if isinstance(self.baseline_vocab, set) else None
            if 'text' in batch_df.columns and current_baseline_vocab is not None:
                for text in batch_df['text']:
                    words = set(text.split()); total_words += len(words)
                    total_oov += sum(1 for w in words if w not in current_baseline_vocab)
                stats['oov_rate'] = total_oov / total_words if total_words > 0 else 0
                stats['oov_count'] = total_oov
                stats['oov_token_count'] = total_words
            else:
                stats['oov_rate'] = np.nan
                stats['oov_count'] = np.nan
                stats['oov_token_count'] = np.nan

        #Classifier 1 Metrics: relevance proportion and confidence
        if 'prop_relevant' in monitoring_configs:
            stats['prop_relevant'] = (batch_df['pred_rel'] == 'Relevant').mean() if 'pred_rel' in batch_df.columns else np.nan
        # The named confidence signals use arithmetic means of the indicated
        # class's observations. Empty class subsets are missing, never zero.
        mean_sources = {
            'mean_conf_relevant': ('conf_rel', 'pred_rel', ('Relevant',)),
            'mean_conf_nonrelevant': ('conf_rel', 'pred_rel', ('Non-Relevant', 'Not Relevant')),
            'mean_conf_positive': ('conf_pos', 'pred_pos', ('Positive',)),
            'mean_conf_entailment': ('nli_conf', 'nli_pred', ('Entailment',)),
            'mean_ner_conf': ('avg_ner_conf', None, None),
        }
        for name, (value_col, label_col, labels) in mean_sources.items():
            if name not in monitoring_configs:
                continue
            rows = batch_df
            if label_col is not None:
                rows = rows[rows[label_col].isin(labels)] if label_col in rows else pd.DataFrame()
            stats[name] = rows[value_col].mean() if value_col in rows and not rows.empty else np.nan
        #Std of confidence for relevant predictions
        if 'std_conf_relevant' in monitoring_configs or 'z_conf_rel' in self.config.get('mpsv_components', []):
            rel_rows = batch_df[batch_df['pred_rel'] == 'Relevant'] if 'pred_rel' in batch_df.columns else pd.DataFrame()
            stats['std_conf_relevant'] = rel_rows['conf_rel'].std() if not rel_rows.empty and 'conf_rel' in rel_rows else np.nan
        #Std of confidence for non-relevant predictions
        if 'std_conf_nonrelevant' in monitoring_configs or 'z_conf_nrel' in self.config.get('mpsv_components', []):
            nonrel_rows = batch_df[batch_df['pred_rel'] == 'Non-Relevant'] if 'pred_rel' in batch_df.columns else pd.DataFrame()
            stats['std_conf_nonrelevant'] = nonrel_rows['conf_rel'].std() if not nonrel_rows.empty and 'conf_rel' in nonrel_rows else np.nan
        if 'conf_rel_std' in monitoring_configs:
            stats['conf_rel_std'] = batch_df['conf_rel'].std() if 'conf_rel' in batch_df.columns else np.nan
        #Mean confidence for CUSUM chart
        if 'mean_conf_relevant_cusum' in monitoring_configs:
            rel_rows = batch_df[batch_df['pred_rel'] == 'Relevant'] if 'pred_rel' in batch_df.columns else pd.DataFrame()
            stats['mean_conf_relevant_cusum'] = rel_rows['conf_rel'].mean(skipna=True) if not rel_rows.empty and 'conf_rel' in rel_rows else np.nan
        #Prediction Entropy: measure of prediction diversity
        def safe_entropy(series):
            probs = series.value_counts(normalize=True)
            return entropy(probs) if not probs.empty else np.nan

        if 'entropy_pred_rel' in monitoring_configs and 'pred_rel' in batch_df.columns:
            stats['entropy_pred_rel'] = safe_entropy(batch_df['pred_rel'])

        if 'entropy_pred_pos' in monitoring_configs and 'pred_pos' in batch_df.columns:
            stats['entropy_pred_pos'] = safe_entropy(batch_df['pred_pos'])

        if 'entropy_nli_pred' in monitoring_configs and 'nli_pred' in batch_df.columns:
            stats['entropy_nli_pred'] = safe_entropy(batch_df['nli_pred'])

        #Embedding Metrics: PCA scores and T2 statistics
        for emb_key_suffix in ['emb_rel', 'emb_ner', 'emb_pos', 'emb_nli']:
            emb_key = emb_key_suffix.split('_')[1]; is_pca = any(k.startswith(f"pca_pc") and k.endswith(emb_key_suffix) for k in monitoring_configs); is_t2 = f"T2_{emb_key_suffix}" in monitoring_configs
            for i in range(1, self.config.get('pca_components', 5) + 1): #Ensure NaNs are added if needed
                if f"pca_pc{i}_{emb_key_suffix}" in monitoring_configs:
                    stats[f"pca_pc{i}_{emb_key_suffix}"] = np.nan
            if is_t2: stats[f"T2_{emb_key_suffix}"] = np.nan
            #Extract embeddings and compute metrics
            if is_pca or is_t2:
                embeddings = self._get_embedding(batch_df, emb_key)
                if embeddings.shape[0] != n:
                    print(f"Warning: Embed shape mismatch {emb_key_suffix} B{stats['batch_id']}. Skip.")
                    continue
                #Only apply transforms in Phase II (baseline objects exist)
                if not self.is_phase1_initial_calc:
                    #PCA transformation
                    if is_pca:
                        scaler = self.scalers.get(emb_key_suffix)
                        pca = self.pcas.get(emb_key_suffix)
                        if scaler and pca:
                            try:
                                embs_sc = scaler.transform(embeddings)
                                pca_s = pca.transform(embs_sc)
                                for i in range(min(pca.n_components_, self.config.get('pca_components', 5))):
                                    k = f"pca_pc{i+1}_{emb_key_suffix}"
                                    if k in monitoring_configs:
                                        stats[k] = pca_s[:, i].mean()
                            except Exception as e:
                                print(f"Error PCA {emb_key_suffix} B{stats['batch_id']}: {e}")
                    #T2 (Hotelling's T-squared) calculation
                    if is_t2:
                        mean_g = self.global_means.get(emb_key_suffix)
                        inv_cov_g = self.inv_covs.get(emb_key_suffix)
                        k = f"T2_{emb_key_suffix}"
                        if mean_g is not None and inv_cov_g is not None:
                            try:
                                mean_b = np.mean(embeddings, axis=0)
                                #Validate dimensions match
                                if mean_b.shape==mean_g.shape and inv_cov_g.shape[0]==inv_cov_g.shape[1]==mean_b.shape[0]:
                                    stats[k] = mahalanobis(mean_b, mean_g, inv_cov_g)**2
                                else:
                                    print(f"Dim mismatch T2 {emb_key_suffix} B{stats['batch_id']}")
                            except Exception as e:
                                print(f"Error T2 {emb_key_suffix} B{stats['batch_id']}: {e}")

        #NER Metrics: entity count and confidence
        if 'mean_entity_count' in monitoring_configs:
            stats['mean_entity_count'] = batch_df['ner_entity_count'].mean() if 'ner_entity_count' in batch_df.columns else np.nan
        if 'entity_count' in monitoring_configs:
            stats['entity_count'] = batch_df['ner_entity_count'].sum(min_count=n) if 'ner_entity_count' in batch_df.columns else np.nan
        if 'std_ner_conf' in monitoring_configs or 'z_conf_ner' in self.config.get('mpsv_components', []):
            stats['std_ner_conf'] = batch_df['avg_ner_conf'].std() if 'avg_ner_conf' in batch_df.columns else np.nan

        #Classifier 2 Metrics: positivity proportion and confidence
        if 'prop_positive_entities' in monitoring_configs:
            stats['prop_positive_entities'] = (batch_df['pred_pos'] == 'Positive').mean() if 'pred_pos' in batch_df.columns else np.nan
        if 'std_conf_positive' in monitoring_configs or 'z_conf_pos' in self.config.get('mpsv_components', []):
            pos_rows = batch_df[batch_df['pred_pos'] == 'Positive'] if 'pred_pos' in batch_df.columns else pd.DataFrame()
            stats['std_conf_positive'] = pos_rows['conf_pos'].std() if not pos_rows.empty and 'conf_pos' in pos_rows else np.nan
        if 'std_conf_negative' in monitoring_configs or 'z_conf_neg' in self.config.get('mpsv_components', []):
            neg_rows = batch_df[batch_df['pred_pos'] == 'Negative'] if 'pred_pos' in batch_df.columns else pd.DataFrame()
            stats['std_conf_negative'] = neg_rows['conf_pos'].std() if not neg_rows.empty and 'conf_pos' in neg_rows else np.nan

        #Heuristic Metric: final diagnosis proportion
        if 'prop_final_positive' in monitoring_configs:
            stats['prop_final_positive'] = (batch_df['final_diagnosis_pred'] == 'Positive').mean() if 'final_diagnosis_pred' in batch_df.columns else np.nan

        #NLI Metrics: proportion and confidence by label
        if 'prop_contradiction' in monitoring_configs:
            stats['prop_contradiction'] = (batch_df['nli_pred'] == 'Contradiction').mean() if 'nli_pred' in batch_df.columns else np.nan
        if 'prop_neutral' in monitoring_configs:
            stats['prop_neutral'] = (batch_df['nli_pred'] == 'Neutral').mean() if 'nli_pred' in batch_df.columns else np.nan
        if 'prop_entailment' in monitoring_configs:
            stats['prop_entailment'] = (batch_df['nli_pred'] == 'Entailment').mean() if 'nli_pred' in batch_df.columns else np.nan
        if 'std_conf_entailment' in monitoring_configs or 'z_conf_ent' in self.config.get('mpsv_components', []):
            ent_rows = batch_df[batch_df['nli_pred'] == 'Entailment'] if 'nli_pred' in batch_df.columns else pd.DataFrame()
            stats['std_conf_entailment'] = ent_rows['nli_conf'].std() if not ent_rows.empty and 'nli_conf' in ent_rows else np.nan
        if 'std_conf_neutral' in monitoring_configs or 'z_conf_neu' in self.config.get('mpsv_components', []):
            neu_rows = batch_df[batch_df['nli_pred'] == 'Neutral'] if 'nli_pred' in batch_df.columns else pd.DataFrame()
            stats['std_conf_neutral'] = neu_rows['nli_conf'].std() if not neu_rows.empty and 'nli_conf' in neu_rows else np.nan
        if 'std_conf_contradiction' in monitoring_configs or 'z_conf_con' in self.config.get('mpsv_components', []):
            con_rows = batch_df[batch_df['nli_pred'] == 'Contradiction'] if 'nli_pred' in batch_df.columns else pd.DataFrame()
            stats['std_conf_contradiction'] = con_rows['nli_conf'].std() if not con_rows.empty and 'nli_conf' in con_rows else np.nan

        #LLM Metrics: confidence, perplexity, entropy
        if 'llm_confidence_score' in monitoring_configs or 'z_llm_conf' in self.config.get('mpsv_components', []):
            stats['llm_confidence_score'] = batch_df['llm_confidence_score'].mean(skipna=True) if 'llm_confidence_score' in batch_df.columns else np.nan

        if 'llm_perplexity' in monitoring_configs or 'z_llm_perp' in self.config.get('mpsv_components', []):
            #Filter out infinite perplexity values
            perp_data = batch_df['llm_perplexity'][np.isfinite(batch_df['llm_perplexity'])] if 'llm_perplexity' in batch_df.columns else pd.Series()
            stats['llm_perplexity'] = perp_data.mean() if not perp_data.empty else np.nan

        if 'llm_avg_entropy' in monitoring_configs or 'z_llm_ent' in self.config.get('mpsv_components', []):
            stats['llm_avg_entropy'] = batch_df['llm_avg_entropy'].mean(skipna=True) if 'llm_avg_entropy' in batch_df.columns else np.nan

        #Data Quality - Missing rate across all columns
        if 'missing_rate' in monitoring_configs:
            stats['missing_rate'] = batch_df.isna().mean().mean()
        return pd.Series(stats)
