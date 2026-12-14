"""Auditable Phase-0 screening before the shuffled Phase-I baseline.

Only confidence SD < 0.1 and class dominance > 0.95 are numeric paper
thresholds. Test alpha, minimum history, variance groups, ACF and CUSUM
parameters below are explicit implementation choices. Calibration, severe
bimodality, task-specific logical consistency and discriminative effect-size
assessment require recorded review evidence because the paper does not specify
executable decision rules for them.
"""
import math

import numpy as np
import pandas as pd
from scipy.stats import levene, norm


class Phase0ReviewRequired(ValueError):
    """An automated screen does not establish all of the paper's prerequisites."""


class Phase0Analyzer:
    DEFAULTS = {
        'confidence_sd_min': 0.1,
        'class_dominance_max': 0.95,
        'test_alpha': 0.05,
        'minimum_batches': 8,
        'variance_groups': 3,
        'acf_lag': 1,
        'cusum_k': 0.5,
        'cusum_h': 5.0,
    }
    MANUAL_CHECKS = (
        'confidence_calibration', 'severe_bimodality',
        'cross_component_consistency', 'discriminative_effect_size',
    )
    CONFIDENCE_METRICS = {
        'conf_rel': ('mean_conf_relevant', 'mean_conf_nonrelevant', 'z_conf_rel', 'z_conf_nrel',
                     'mean_conf_relevant_cusum', 'std_conf_relevant', 'std_conf_nonrelevant', 'conf_rel_std'),
        'avg_ner_conf': ('mean_ner_conf', 'z_conf_ner', 'std_ner_conf'),
        'conf_pos': ('mean_conf_positive', 'mean_conf_negative', 'z_conf_pos', 'z_conf_neg',
                     'std_conf_positive', 'std_conf_negative'),
        'nli_conf': ('mean_conf_entailment', 'mean_conf_contradiction', 'mean_conf_neutral',
                     'z_conf_ent', 'z_conf_con', 'z_conf_neu',
                     'std_conf_entailment', 'std_conf_contradiction', 'std_conf_neutral'),
        'llm_confidence_score': ('llm_confidence_score', 'z_llm_conf'),
    }
    PREDICTION_METRICS = {
        'pred_rel': ('prop_relevant',),
        'pred_pos': ('prop_positive_entities',),
        'final_diagnosis_pred': ('prop_final_positive',),
        'nli_pred': ('prop_entailment', 'prop_contradiction', 'prop_neutral'),
    }
    PREDICTION_LABELS = {
        'pred_rel': {'Relevant', 'Non-Relevant'},
        'pred_pos': {'Positive', 'Negative'},
        'final_diagnosis_pred': {'Positive', 'Negative'},
        'nli_pred': {'Entailment', 'Contradiction', 'Neutral'},
    }
    REQUIRED_OUTPUTS = tuple(CONFIDENCE_METRICS) + tuple(PREDICTION_METRICS) + (
        'ner_entity_count', 'text_length', 'llm_perplexity', 'llm_avg_entropy',
    )

    def __init__(self, config):
        self.config = config
        self.settings = dict(self.DEFAULTS)
        supplied = config.get('phase0_settings', {})
        unknown = set(supplied) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown Phase-0 settings: {sorted(unknown)}")
        self.settings.update(supplied)
        if self.settings['confidence_sd_min'] != 0.1 or self.settings['class_dominance_max'] != 0.95:
            raise ValueError('The paper profile fixes confidence_sd_min=0.1 and class_dominance_max=0.95.')
        if not 0 < self.settings['test_alpha'] < 1:
            raise ValueError('Phase-0 test_alpha must lie between zero and one.')
        if self.settings['minimum_batches'] < 4 or self.settings['variance_groups'] < 2:
            raise ValueError('Phase-0 screening requires at least four batches and two variance groups.')
        if self.settings['acf_lag'] < 1 or self.settings['cusum_k'] < 0 or self.settings['cusum_h'] <= 0:
            raise ValueError('Invalid Phase-0 ACF/CUSUM parameters.')

    @staticmethod
    def mann_kendall(values):
        """Two-sided, tie-corrected Mann-Kendall test with continuity correction."""
        x = np.asarray(values, dtype=float)
        n = len(x)
        score = sum(float(np.sign(x[i + 1:] - x[i]).sum()) for i in range(n - 1))
        counts = np.unique(x, return_counts=True)[1]
        variance = (n * (n - 1) * (2 * n + 5) -
                    np.sum(counts * (counts - 1) * (2 * counts + 5))) / 18.0
        if variance <= 0:
            return {'score': score, 'z': 0.0, 'p': 1.0}
        z = (score - np.sign(score)) / math.sqrt(variance)
        return {'score': score, 'z': float(z), 'p': float(2 * norm.sf(abs(z)))}

    def _temporal(self, values):
        x = np.asarray(values, dtype=float)
        settings = self.settings
        if len(x) < settings['minimum_batches']:
            return {'status': 'insufficient_history', 'n_batches': len(x),
                    'reasons': ['insufficient_history']}
        if not np.isfinite(x).all():
            return {'status': 'invalid', 'reasons': ['nonfinite_batch_metric']}
        sd = float(np.std(x, ddof=1))
        if sd == 0:
            return {'status': 'constant', 'reasons': ['no_observed_variation']}
        trend = self.mann_kendall(x)
        blocks = np.array_split(x, min(settings['variance_groups'], len(x) // 2))
        with np.errstate(divide='ignore', invalid='ignore'):
            variance_p = float(levene(*blocks, center='median').pvalue)
        # Equal within-block absolute deviations can make Levene undefined.
        # This is reported as unavailable rather than silently counted as passed.
        lag = int(settings['acf_lag'])
        if lag >= len(x) - 2:
            raise ValueError('Phase-0 acf_lag leaves fewer than three paired observations.')
        centered = x - x.mean()
        acf = float(np.dot(centered[:-lag], centered[lag:]) / np.dot(centered, centered))
        acf_limit = float(norm.ppf(1 - settings['test_alpha'] / 2) / np.sqrt(len(x)))
        standardized = centered / sd
        positive = negative = peak = 0.0
        for value in standardized:
            positive = max(0.0, positive + float(value) - settings['cusum_k'])
            negative = max(0.0, negative - float(value) - settings['cusum_k'])
            peak = max(peak, positive, negative)
        reasons = []
        if trend['p'] < settings['test_alpha']:
            reasons.append('mann_kendall_trend')
        if not np.isfinite(variance_p):
            reasons.append('levene_unavailable')
        elif variance_p < settings['test_alpha']:
            reasons.append('variance_heterogeneity')
        if abs(acf) > acf_limit:
            reasons.append('autocorrelation')
        if peak > settings['cusum_h']:
            reasons.append('cusum_change')
        return {'status': 'excluded' if reasons else 'passed', 'reasons': reasons,
                'n_batches': len(x), 'mann_kendall': trend, 'levene_p': variance_p if np.isfinite(variance_p) else None,
                'acf': acf, 'acf_limit': acf_limit, 'cusum_peak': peak}

    def analyze(self, processed_reports, batch_metrics=None):
        """Screen chronological baseline-period outputs, recording every exclusion."""
        from .data import DataLoader
        reports = DataLoader(self.config).assign_batches(processed_reports, 'timestamp', phase='phase0')
        if batch_metrics is None:
            from .metrics import MetricCalculator
            calculator = MetricCalculator(self.config, is_phase1_initial_calc=True)
            batch_metrics = pd.DataFrame([
                calculator.calculate_batch_metrics(group)
                for _, group in reports.groupby('batch_id', sort=True)
            ]).set_index('batch_id')
        else:
            batch_metrics = batch_metrics.copy()
            if 'batch_id' in batch_metrics:
                batch_metrics = batch_metrics.set_index('batch_id')
            if list(batch_metrics.index) != sorted(reports['batch_id'].unique().tolist()):
                raise ValueError('Phase-0 metric rows must match chronological batch IDs in order.')

        configs = self.config.get('monitoring_metric_configs', {})
        incomplete = ['missing_output:' + name for name in self.REQUIRED_OUTPUTS if name not in reports]
        if 'pipeline_error' in reports and reports['pipeline_error'].fillna(True).any():
            incomplete.append('pipeline_error')
        aliases = {}
        for metric, entry in configs.items():
            aliases[metric] = {metric}
            if entry.get('ewma_key'):
                aliases[metric].add(entry['ewma_key'])
        exclusions = {}

        def exclude(metrics, reason):
            for metric in metrics:
                for alias in aliases.get(metric, {metric}):
                    exclusions.setdefault(alias, []).append(reason)

        health = {}
        for column, metrics in self.CONFIDENCE_METRICS.items():
            if column not in reports:
                continue
            raw = reports[column].dropna()
            values = pd.to_numeric(raw, errors='coerce')
            reasons = []
            if values.empty or not np.isfinite(values).all():
                reasons.append('missing_or_nonfinite_confidence')
            elif ((values < 0) | (values > 1)).any():
                reasons.append('confidence_out_of_range')
            elif len(values) < 2 or values.std(ddof=1) < self.settings['confidence_sd_min']:
                reasons.append('confidence_concentration')
            health[column] = {'n': len(values), 'std': float(values.std(ddof=1)) if len(values) > 1 else None,
                              'reasons': reasons}
            for reason in reasons:
                exclude(metrics, reason)
        for column, metrics in self.PREDICTION_METRICS.items():
            if column not in reports:
                continue
            values = reports[column].dropna().astype(str)
            values = values[values.str.strip().ne('')]
            dominance = float(values.value_counts(normalize=True).max()) if not values.empty else None
            reasons = ['empty_predictions'] if values.empty else []
            if len(values) != len(reports):
                reasons.append('missing_predictions')
                incomplete.append('missing_predictions:' + column)
            if not set(values).issubset(self.PREDICTION_LABELS[column]):
                reasons.append('unknown_prediction_label')
                incomplete.append('unknown_prediction_label:' + column)
            if dominance is not None and dominance > self.settings['class_dominance_max']:
                reasons.append('single_class_dominance')
            health[column] = {'dominance': dominance, 'reasons': reasons}
            for reason in reasons:
                exclude(metrics, reason)

        for column, minimum, metrics in (
                ('ner_entity_count', 0, ('entity_count', 'mean_entity_count')),
                ('llm_perplexity', 1, ('llm_perplexity', 'z_llm_perp')),
                ('llm_avg_entropy', 0, ('llm_avg_entropy', 'z_llm_ent'))):
            if column not in reports:
                continue
            values = pd.to_numeric(reports[column], errors='coerce')
            invalid = ~np.isfinite(values) | (values < minimum)
            if column == 'ner_entity_count':
                invalid |= values != np.floor(values)
            reasons = ['invalid_numeric_output'] if invalid.any() else []
            health[column] = {'invalid_reports': int(invalid.sum()), 'reasons': reasons}
            for reason in reasons:
                exclude(metrics, reason)

        temporal = {}
        for metric in batch_metrics.columns:
            if metric in ('n', 'n_reports', 'batch_size'):
                continue
            values = pd.to_numeric(batch_metrics[metric], errors='coerce').to_numpy(dtype=float)
            result = self._temporal(values)
            temporal[metric] = result
            for reason in result['reasons']:
                exclude((metric,), reason)

        evidence = self.config.get('phase0_review_evidence', {})
        # Each attestation needs both a verdict and a traceable written rationale.
        unresolved = [name for name in self.MANUAL_CHECKS
                      if not isinstance(evidence, dict)
                      or not isinstance(evidence.get(name), dict)
                      or evidence[name].get('passed') is not True
                      or not isinstance(evidence[name].get('evidence'), str)
                      or not evidence[name]['evidence'].strip()]
        report = {
            'phase': 'phase0', 'reports': len(reports), 'batches': reports['batch_id'].nunique(),
            'settings': self.settings,
            'paper_thresholds': ['confidence_sd_min=0.1', 'class_dominance_max=0.95'],
            'implementation_choices': ['test_alpha', 'minimum_batches', 'variance_groups', 'acf_lag', 'cusum_k', 'cusum_h'],
            'health': health, 'temporal': temporal,
            'excluded_metrics': sorted(exclusions), 'exclusion_reasons': exclusions,
            'unresolved_review_checks': unresolved, 'review_evidence': evidence,
            'incomplete_automated_checks': incomplete,
            'complete': not unresolved and not incomplete,
            'scope': 'Operational diagnostics and documented review evidence; no historical case-study reproduction.',
        }
        self.config.set('phase0_excluded_metrics', report['excluded_metrics'])
        self.config.set_model_object('phase0_report', report)
        return report

    def require_review(self, report):
        required = self.config.get('phase0_require_review', True)
        if not isinstance(required, bool):
            raise ValueError('phase0_require_review must be a boolean.')
        missing = report['unresolved_review_checks'] + report.get('incomplete_automated_checks', [])
        if required and missing:
            raise Phase0ReviewRequired(
                'Phase-0 review or required outputs are incomplete: ' + ', '.join(missing))
