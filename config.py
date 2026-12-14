"""Paper-method configuration and persisted, local baseline state."""
from scipy.stats import norm, beta, poisson, chi2, f, spearmanr, chi2_contingency, entropy, skew
import json
import os
import pickle
import hashlib
import math

class MonitoringConfig:
    """Read JSON settings. Load saved objects only on an explicit trust decision.

    Only pass load_trusted_baseline=True for files you control. A digest detects
    mismatched files, but cannot establish who created the pickle.
    """
    def __init__(self, config_file='sqc_config_paper.json', *, load_trusted_baseline=False):
        self.config_file = os.fspath(config_file) if config_file is not None else None
        self.config = self._load_config()
        self._baseline_unloaded = self.config.get('baseline_persisted') is True
        if load_trusted_baseline is True:
            self._restore_trusted_baseline()
            self._baseline_unloaded = False
        # Ensure essential keys exist
        self.config.setdefault('baseline_objects_file', 'baseline_objects.pkl')
        self.config.setdefault('model_objects', {})
        self.config.setdefault('chart_params', {})
        self.config.setdefault('mpsv_components', {})
        self.config.setdefault('monitoring_metric_configs', self._get_default_metric_configs())
        self.config.setdefault('embedding_dims', self._get_default_embedding_dims())
        self.config.setdefault('phase1_min_stable_batches', 20) # Ensure minimum exists

    def _load_config(self):
        """Load settings only. JSON cannot opt the caller into deserialisation."""
        defaults = self._get_default_config()
        if self.config_file is not None and os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    loaded_config = json.load(f)
                # Recursively update defaults with loaded config
                def update_recursive(d, u):
                    for k, v in u.items():
                        if k in ('monitoring_metric_configs', 'chart_params', 'mpsv_source_map',
                                 'phase0_review_evidence', 'model_objects'):
                            d[k] = v
                        elif isinstance(v, dict): d[k] = update_recursive(d.get(k, {}) if isinstance(d.get(k), dict) else {}, v)
                        else: d[k] = v
                    return d
                defaults = update_recursive(defaults, loaded_config)
            except Exception as e:
                raise ValueError("Cannot load paper configuration.") from e

        # Final check for essential keys
        defaults.setdefault('model_objects', {}); defaults.setdefault('chart_params', {})
        defaults.setdefault('mpsv_components', []); defaults.setdefault('monitoring_metric_configs', self._get_default_metric_configs())
        defaults.setdefault('embedding_dims', self._get_default_embedding_dims()); defaults.setdefault('phase1_min_stable_batches', 30)
        return defaults

    def _restore_trusted_baseline(self):
        expected = self.config.get('baseline_sha256')
        if self.config.get('baseline_persisted') is not True or not expected:
            raise ValueError('A saved baseline configuration and SHA-256 digest are required.')
        try:
            with open(self._objects_path(), 'rb') as stream:
                payload = stream.read()
        except OSError as exc:
            raise ValueError('Cannot read the saved baseline.') from exc
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError('Baseline digest does not match the saved configuration.')
        objects = pickle.loads(payload)
        if not isinstance(objects, dict):
            raise ValueError('Invalid saved baseline objects.')
        self.config['model_objects'] = objects

    def _get_default_embedding_dims(self):
         """Provides default embedding dimensions per model."""
         return {"st_relevance": 768, "ner": 512, "st_positivity": 768, "nli_model": 1024}


    def _get_default_config(self):
        """Defines the default configuration structure with all SQC params."""
        return {
            "baseline_start_date": None, "baseline_end_date": None, "subgroup_freq": "W",
            "reports_per_batch_aim": 30, "phase1_min_stable_batches": 20,
            "model_paths": {
                "st_relevance": "/app/models/st_relevance_model",
                "gliner": "/app/models/gliner_model",
                "st_positivity": "/app/models/st_positivity_model",
                "nli_model": "/app/models/nli_model",
                "tokenizer": "/app/models/tokenizer",
                "llm_model": "/app/models/tinyllama"
            },
            "embedding_dims": self._get_default_embedding_dims(),
            "pca_components": 5, "pca_variance_threshold": 0.85, "ewma_lambda": 0.1,
            "sqc_alpha": 0.0027, "correlation_threshold": 0.85,
            "phase1_max_iterations": 5, "baseline_fraction": 0.6,
            "random_seed": 42, "phase0_require_review": True,
            "phase0_review_evidence": {}, "phase0_excluded_metrics": [],
            "implementation_profile": "paper-methods-v1",
            "monitoring_metric_configs": self._get_default_metric_configs(),
            "mpsv_components": [], "chart_params": {},
            "baseline_objects_file": "baseline_objects.pkl", "model_objects": {},
            "nli_confidence_threshold_high": 0.9, "adwin_delta": 0.05, "mmd_gamma": None,
            "ks_alpha": 0.05, "chi2_alpha": 0.05,
            # --- Phase II Params (used by main script) ---
            "phase2_pre_drift_batches": 5, "phase2_drift_batches": 10, "phase2_post_drift_batches": 10
        }


    # Inside MonitoringConfig class:
    def _get_default_metric_configs(self):
        """Defines default metrics, chart types, and MPSV flags inclusion."""
        return {
            # Input
            "text_length": {"chart_type": "xbar_R"}, # Base key for chart type lookup
            "text_length_mean": {"in_mpsv": True},
            "text_length_range": {"in_mpsv": True},
            "oov_rate": {"chart_type": "p", "in_mpsv": True,
                         "denominator_key": "oov_token_count", "successes_key": "oov_count"},
            # Classifier 1 (Relevance)
            "prop_relevant": {"chart_type": "p", "in_mpsv": True},
            "mean_conf_relevant": {"chart_type": "EWMA", "ewma_key": "z_conf_rel"},
            "std_conf_relevant": {"chart_type": "S"},
            "z_conf_rel": {"in_mpsv": True}, # Actual MPSV component is the EWMA value
            "std_conf_nonrelevant": {"chart_type": "S", "in_mpsv": False},
            "mean_conf_nonrelevant": {"chart_type": "EWMA", "in_mpsv": True},
            # "z_conf_nrel": {"in_mpsv": False}, # Example: Not including this EWMA in MPSV
            "pca_pc1_emb_rel": {"chart_type": "EWMA", "ewma_key": "z_pc1_rel", "in_mpsv": False}, # Base PCA score for EWMA limits
            "z_pc1_rel": {"in_mpsv": False}, # EWMA value of PC1 score is in MPSV
            "pca_pc2_emb_rel": {"chart_type": "EWMA", "ewma_key": "z_pc2_rel", "in_mpsv": False},
            "z_pc2_rel": {"in_mpsv": False},
            "mean_conf_relevant_cusum": {"chart_type": "CUSUM"},
            # Add other PCs if monitoring/in MPSV, following pattern:
            "pca_pc3_emb_rel": {"chart_type": "EWMA", "ewma_key": "z_pc3_rel", "in_mpsv": False}, # Example: Include more PCs if desired
            "z_pc3_rel": {"in_mpsv": False},
            "pca_pc4_emb_rel": {"chart_type": "EWMA", "ewma_key": "z_pc4_rel", "in_mpsv": False},
            "z_pc4_rel": {"in_mpsv": False},
            "pca_pc5_emb_rel": {"chart_type": "EWMA", "ewma_key": "z_pc5_rel", "in_mpsv": False},
            "z_pc5_rel": {"in_mpsv": False},
            "T2_emb_rel": {"chart_type": "T2", "in_mpsv": False}, # Monitor overall T2 stat
            # NER
            "entity_count": {"chart_type": "c", "in_mpsv": True},
            "mean_entity_count": {"in_mpsv": False},
            "mean_ner_conf": {"chart_type": "EWMA", "ewma_key": "z_conf_ner"},
            "std_ner_conf": {"chart_type": "S"},
            "z_conf_ner": {"in_mpsv": True},
            "T2_emb_ner": {"chart_type": "T2", "in_mpsv": False},
            # Classifier 2 (Positivity)
            "prop_positive_entities": {"chart_type": "p", "in_mpsv": True},
            "mean_conf_positive": {"chart_type": "EWMA", "ewma_key": "z_conf_pos"},
            "std_conf_positive": {"chart_type": "S"},
            "z_conf_pos": {"in_mpsv": True},
            "std_conf_negative": {"chart_type": "S", "ewma_key": "z_conf_neg"}, # This tracks P(Positive) when pred=Negative
            # "z_conf_neg": {"in_mpsv": False},
            "T2_emb_pos": {"chart_type": "T2", "in_mpsv": False},
            # Heuristic
            "prop_final_positive": {"chart_type": "p", "in_mpsv": True},
            # NLI Comparator
            "prop_contradiction": {"chart_type": "p", "in_mpsv": True},
            "prop_neutral": {"chart_type": "p", "in_mpsv": True},
            "prop_entailment": {"chart_type": "p", "in_mpsv": True},
            "mean_conf_entailment": {"chart_type": "EWMA", "ewma_key": "z_conf_ent"},
            "std_conf_entailment": {"chart_type": "S"},
            "z_conf_ent": {"in_mpsv": True},
            "std_conf_contradiction": {"chart_type": "S", "ewma_key": "z_conf_con"},
            "std_conf_neutral": {"chart_type": "S", "ewma_key": "z_conf_neu"},
            "T2_emb_nli": {"chart_type": "T2", "in_mpsv": False},
            #LLM
            "llm_confidence_score": {"chart_type": "EWMA", "ewma_key": "z_llm_conf"},
            "z_llm_conf": {"in_mpsv": True},
            "llm_perplexity": {"chart_type": "EWMA", "ewma_key": "z_llm_perp"},
            "z_llm_perp": {"in_mpsv": True},
            "llm_avg_entropy": {"chart_type": "EWMA", "ewma_key": "z_llm_ent"},
            "z_llm_ent": {"in_mpsv": True}
        }


    def _objects_path(self, config=None):
        state = self.config if config is None else config
        value = state.get('baseline_objects_file', 'baseline_objects.pkl')
        if os.path.isabs(value):
            return value
        return os.path.join(os.path.dirname(os.path.abspath(self.config_file or '.')), value)

    def assert_paper_parameters(self):
        """Avoid describing overridden method parameters as paper parity."""
        expected = {'ewma_lambda': 0.1, 'sqc_alpha': 0.0027,
                    'correlation_threshold': 0.85, 'phase1_max_iterations': 5,
                    'baseline_fraction': 0.6}
        differences = {key: self.get(key) for key, value in expected.items()
                       if self.get(key) != value}
        if differences:
            raise ValueError(f"Parameters differ from the paper profile: {differences}")
        if self.get('reports_per_batch_aim', 30) < 30:
            raise ValueError('The paper requires at least 30 reports per batch')

    def save(self):
        """Saves configuration to JSON and model baseline objects to Pickle."""
        if self._baseline_unloaded and self.get_model_object('baseline_contract') is None:
            raise ValueError('Restore the trusted baseline or refit before saving these settings.')
        try:
            config_to_save = self.config.copy()
            model_objects_to_save = config_to_save.pop('model_objects', {})
            if self.config_file is None:
                raise ValueError('An explicit config path is required to save')
            obj_file = self._objects_path()
            # Remove any potentially non-serializable runtime objects if needed
            config_to_save.pop('_get_default_metric_configs', None)
            config_to_save.pop('_get_default_embedding_dims', None)
            os.makedirs(os.path.dirname(os.path.abspath(self.config_file)), exist_ok=True)
            os.makedirs(os.path.dirname(os.path.abspath(obj_file)), exist_ok=True)
            def portable(value):
                if isinstance(value, dict):
                    return {key: portable(item) for key, item in value.items()}
                if isinstance(value, (list, tuple, set)):
                    items = sorted(value) if isinstance(value, set) else value
                    return [portable(item) for item in items]
                if hasattr(value, 'tolist'):
                    return portable(value.tolist())
                if hasattr(value, 'item'):
                    return portable(value.item())
                if isinstance(value, float) and not math.isfinite(value):
                    return None
                return value
            payload = pickle.dumps(model_objects_to_save, protocol=4)
            config_to_save['baseline_sha256'] = hashlib.sha256(payload).hexdigest()
            config_to_save['baseline_persisted'] = True
            configuration_json = json.dumps(portable(config_to_save), indent=4, allow_nan=False)
            with open(obj_file + '.tmp', 'wb') as f: f.write(payload)
            os.replace(obj_file + '.tmp', obj_file)
            with open(self.config_file + '.tmp', 'w') as f: f.write(configuration_json)
            os.replace(self.config_file + '.tmp', self.config_file)
            self.config['baseline_sha256'] = config_to_save['baseline_sha256']
            self.config['baseline_persisted'] = True
            self._baseline_unloaded = False
            # Restore objects to runtime config
            self.config['model_objects'] = model_objects_to_save
        except Exception as e: raise RuntimeError('Could not save paper baseline') from e

    def get(self, key, default=None): return self.config.get(key, default)
    """Get config value by key"""
    def set(self, key, value): self.config[key] = value
    """Set config value by key"""
    def get_model_object(self, key): return self.config.setdefault('model_objects', {}).get(key)
    """Retrieve a stored model object by key"""
    def set_model_object(self, key, value): self.config.setdefault('model_objects', {})[key] = value
    """Store model object by key"""
    def get_chart_param(self, param_key): return self.config.setdefault('chart_params', {}).get(param_key)
    """Retrieve chart parameters by key"""
    def set_chart_param(self, param_key, params): self.config.setdefault('chart_params', {})[param_key] = params
    """Store chart parameters by key"""

    def finalize_mpsv_components(self):
        """Build the mpsv_components list from metrics flagged with 'in_mpsv'=True"""
        mpsv_list = [metric for metric, cfg in self.config.get('monitoring_metric_configs', {}).items() if cfg.get('in_mpsv', False)]
        self.config['mpsv_components'] = sorted(list(set(mpsv_list)))
        k = len(self.config['mpsv_components'])
        print(f"Finalized MPSV Components (k={k}): {self.config['mpsv_components']}")
        if k == 0: print("Warning: No components selected for MPSV!")
