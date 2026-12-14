"""Evidence for Phase-0 decisions, without model or browser dependencies."""
import unittest

import numpy as np
import pandas as pd

from paper_sqc.config import MonitoringConfig
from paper_sqc.phase0 import Phase0Analyzer, Phase0ReviewRequired


class Phase0Tests(unittest.TestCase):
    def setUp(self):
        self.config = MonitoringConfig(None)
        self.config.set('monitoring_metric_configs', {
            'mean_conf_relevant': {'chart_type': 'EWMA', 'ewma_key': 'z_conf_rel'},
            'z_conf_rel': {'in_mpsv': True},
            'text_length_mean': {'in_mpsv': True},
            'prop_relevant': {'chart_type': 'p', 'in_mpsv': True},
        })
        self.reports = pd.DataFrame({
            'report_id': [f'r{i:03}' for i in range(300)],
            'timestamp': pd.date_range('2020-01-01', periods=300, freq='h'),
            'conf_rel': np.tile([0.55, 0.99], 150),
            'pred_rel': np.tile(['Relevant', 'Non-Relevant'], 150),
            'avg_ner_conf': np.tile([0.55, 0.99], 150),
            'conf_pos': np.tile([0.55, 0.99], 150),
            'nli_conf': np.tile([0.55, 0.99], 150),
            'llm_confidence_score': np.tile([0.55, 0.99], 150),
            'pred_pos': np.tile(['Positive', 'Negative'], 150),
            'final_diagnosis_pred': np.tile(['Positive', 'Negative'], 150),
            'nli_pred': np.tile(['Entailment', 'Contradiction', 'Neutral'], 100),
            'ner_entity_count': np.tile([0, 1, 2], 100),
            'text_length': np.tile([20, 40, 80], 100),
            'llm_perplexity': np.tile([2., 3., 4.], 100),
            'llm_avg_entropy': np.tile([0.2, 0.3, 0.4], 100),
        })
        self.values = [2.0, -1.0, 0.5, 1.3, -0.7, 0.0, 0.8, -1.4, 0.3, 1.1]

    def test_mann_kendall_known_monotone_score_and_ties(self):
        result = Phase0Analyzer.mann_kendall(np.arange(10))
        self.assertEqual(result['score'], 45)
        self.assertAlmostEqual(result['z'], 44 / np.sqrt(125))
        self.assertLess(result['p'], 0.001)
        self.assertEqual(Phase0Analyzer.mann_kendall([4] * 10)['p'], 1.0)

    def test_chronological_trend_excluded_and_alias_propagates(self):
        metrics = pd.DataFrame({'batch_id': range(10), 'mean_conf_relevant': np.linspace(0.1, 0.9, 10)})
        result = Phase0Analyzer(self.config).analyze(self.reports, metrics)
        self.assertIn('mann_kendall_trend', result['exclusion_reasons']['mean_conf_relevant'])
        self.assertIn('z_conf_rel', result['excluded_metrics'])
        self.assertEqual(self.config.get('phase0_excluded_metrics'), result['excluded_metrics'])

    def test_confidence_concentration_and_class_dominance(self):
        self.reports['conf_rel'] = 0.99
        self.reports['pred_rel'] = 'Relevant'
        metrics = pd.DataFrame({'batch_id': range(10), 'text_length_mean': self.values})
        result = Phase0Analyzer(self.config).analyze(self.reports, metrics)
        self.assertIn('confidence_concentration', result['exclusion_reasons']['z_conf_rel'])
        self.assertIn('single_class_dominance', result['exclusion_reasons']['prop_relevant'])

    def test_nonfinite_metric_cannot_silently_pass(self):
        metrics = pd.DataFrame({'batch_id': range(10), 'text_length_mean': [np.nan] + self.values[1:]})
        result = Phase0Analyzer(self.config).analyze(self.reports, metrics)
        self.assertIn('nonfinite_batch_metric', result['exclusion_reasons']['text_length_mean'])

    def test_failed_confidence_sources_disable_derived_sd_and_cusum_charts(self):
        from paper_sqc.monitoring import SQCAnalyzer
        derived = {
            'conf_rel': ('std_conf_relevant', 'std_conf_nonrelevant', 'mean_conf_relevant_cusum'),
            'avg_ner_conf': ('std_ner_conf',),
            'conf_pos': ('std_conf_positive', 'std_conf_negative'),
            'nli_conf': ('std_conf_entailment', 'std_conf_contradiction', 'std_conf_neutral'),
        }
        for source, metrics in derived.items():
            with self.subTest(source=source):
                reports = self.reports.copy()
                reports[source] = 0.99
                result = Phase0Analyzer(self.config).analyze(
                    reports, pd.DataFrame({'batch_id': range(10), 'text_length_mean': self.values}))
                analyzer = SQCAnalyzer(self.config)
                for metric in metrics:
                    self.assertIn('confidence_concentration', result['exclusion_reasons'][metric])
                    # Even a varying downstream series cannot reactivate a chart
                    # whose upstream confidence source failed the health screen.
                    kind = 'CUSUM' if metric.endswith('_cusum') else 'S'
                    chart = analyzer._calc_individual_limits(metric, kind, np.linspace(0.1, 0.2, 10))
                    self.assertTrue(chart['diagnostic_only'])
                    self.assertIn('Excluded by Phase 0', chart['reason'])
                if source == 'conf_rel':
                    control = analyzer._calc_individual_limits('std_ner_conf', 'S', np.linspace(0.1, 0.2, 10))
                    self.assertFalse(control['diagnostic_only'])

    def test_manual_requirements_need_evidence_and_explicit_verdict(self):
        metrics = pd.DataFrame({'batch_id': range(10), 'text_length_mean': self.values})
        analyzer = Phase0Analyzer(self.config)
        result = analyzer.analyze(self.reports, metrics)
        with self.assertRaises(Phase0ReviewRequired):
            analyzer.require_review(result)
        self.config.set('phase0_review_evidence', {name: {'passed': True, 'evidence': 'Synthetic fixture design reviewed.'}
                                                  for name in analyzer.MANUAL_CHECKS})
        reviewed = analyzer.analyze(self.reports, metrics)
        self.assertTrue(reviewed['complete'])
        analyzer.require_review(reviewed)

    def test_review_requires_a_boolean_verdict_and_nonblank_text(self):
        analyzer = Phase0Analyzer(self.config)
        metrics = pd.DataFrame({'batch_id': range(10), 'text_length_mean': self.values})
        valid = {'passed': True, 'evidence': 'Reviewed the synthetic fixture.'}
        evidence = dict.fromkeys(analyzer.MANUAL_CHECKS, valid)
        check = analyzer.MANUAL_CHECKS[0]
        malformed = [None, False, [], {}, 'reviewed']
        malformed.extend(dict(valid, evidence=value)
                         for value in (None, False, True, 1, [], ['note'], {}, '', '  \t'))
        malformed.extend(dict(valid, passed=value)
                         for value in (None, False, 1, 'true', ['yes']))
        for entry in malformed:
            with self.subTest(entry=entry):
                self.config.set('phase0_review_evidence', {**evidence, check: entry})
                report = analyzer.analyze(self.reports, metrics)
                self.assertFalse(report['complete'])
                self.assertEqual(report['unresolved_review_checks'], [check])
                with self.assertRaises(Phase0ReviewRequired):
                    analyzer.require_review(report)

    def test_malformed_review_container_leaves_all_checks_unresolved(self):
        analyzer = Phase0Analyzer(self.config)
        metrics = pd.DataFrame({'batch_id': range(10), 'text_length_mean': self.values})
        for value in (None, False, [], 'reviewed'):
            with self.subTest(value=value):
                self.config.set('phase0_review_evidence', value)
                report = analyzer.analyze(self.reports, metrics)
                self.assertFalse(report['complete'])
                self.assertEqual(report['unresolved_review_checks'], list(analyzer.MANUAL_CHECKS))
                with self.assertRaises(Phase0ReviewRequired):
                    analyzer.require_review(report)

    def test_non_boolean_review_flag_cannot_disable_the_gate(self):
        analyzer = Phase0Analyzer(self.config)
        report = analyzer.analyze(self.reports, pd.DataFrame({
            'batch_id': range(10), 'text_length_mean': self.values}))
        for value in (None, 0, 1, '', 'false', [], {}):
            with self.subTest(value=value):
                self.config.set('phase0_require_review', value)
                with self.assertRaisesRegex(ValueError, 'phase0_require_review'):
                    analyzer.require_review(report)

    def test_development_optout_does_not_claim_review_complete(self):
        self.config.set('phase0_require_review', False)
        analyzer = Phase0Analyzer(self.config)
        result = analyzer.analyze(self.reports, pd.DataFrame({'batch_id': range(10), 'text_length_mean': self.values}))
        analyzer.require_review(result)
        self.assertFalse(result['complete'])
        self.assertTrue(result['unresolved_review_checks'])

    def test_named_tests_return_observable_statistics(self):
        analyzer = Phase0Analyzer(self.config)
        result = analyzer._temporal(self.values)
        for key in ('mann_kendall', 'levene_p', 'acf', 'acf_limit', 'cusum_peak'):
            self.assertIn(key, result)
        changed = analyzer._temporal(np.r_[np.zeros(30), np.ones(30)])
        self.assertIn('cusum_change', changed['reasons'])
        self.assertIn('autocorrelation', changed['reasons'])

    def test_paper_thresholds_cannot_be_overridden_under_same_label(self):
        self.config.set('phase0_settings', {'confidence_sd_min': 0.01})
        with self.assertRaises(ValueError):
            Phase0Analyzer(self.config)

    def test_missing_generation_outputs_remain_incomplete_after_review(self):
        self.config.set('phase0_review_evidence', {
            name: {'passed': True, 'evidence': 'Review recorded.'}
            for name in Phase0Analyzer.MANUAL_CHECKS})
        reports = self.reports.drop(columns=['llm_perplexity'])
        analyzer = Phase0Analyzer(self.config)
        report = analyzer.analyze(reports, pd.DataFrame({'batch_id': range(10), 'text_length_mean': self.values}))
        self.assertFalse(report['complete'])
        self.assertIn('missing_output:llm_perplexity', report['incomplete_automated_checks'])
        with self.assertRaises(Phase0ReviewRequired):
            analyzer.require_review(report)

    def test_unknown_labels_and_invalid_generation_metrics_are_excluded(self):
        self.reports.loc[0, 'pred_rel'] = 'model_error'
        self.reports.loc[0, 'llm_perplexity'] = float('inf')
        report = Phase0Analyzer(self.config).analyze(
            self.reports, pd.DataFrame({'batch_id': range(10), 'text_length_mean': self.values}))
        self.assertIn('unknown_prediction_label', report['exclusion_reasons']['prop_relevant'])
        self.assertIn('unknown_prediction_label:pred_rel', report['incomplete_automated_checks'])
        self.assertFalse(report['complete'])
        self.assertIn('invalid_numeric_output', report['exclusion_reasons']['z_llm_perp'])


if __name__ == '__main__':
    unittest.main()
