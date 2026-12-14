"""Independent examples for paper configuration, metrics, attribution and IAS."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from paper_sqc.config import MonitoringConfig
from paper_sqc.actions import ActionStrategist
from paper_sqc.attribution import MYTDecomposition
from paper_sqc.metrics import MetricCalculator
from paper_sqc.evaluation import profile_similarity, match_attribution_profiles


class PaperContractTests(unittest.TestCase):
    def setUp(self):
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "paper.json"
        self.config = MonitoringConfig(self.path)

    def baseline(self):
        self.config.set_model_object('S_0', np.array([0., 0.]))
        self.config.set_model_object('Sigma_shrunk_inv', np.array([[1., -.75], [-.75, 1.]]))
        self.config.set_model_object('mpsv_components', ['a', 'b'])
        self.config.set_model_object('UCL_R', 1.3)
        self.config.set_model_object('NLI_Th_Conf_High', .9)

    def test_default_parameters_and_override_detection(self):
        self.config.assert_paper_parameters()
        self.assertEqual(self.config.get('ewma_lambda'), .1)
        self.assertAlmostEqual(100 * (1-self.config.get('sqc_alpha')), 99.73)
        self.assertEqual(self.config.get('phase1_max_iterations'), 5)
        self.assertEqual(self.config.get('correlation_threshold'), .85)
        self.config.set('ewma_lambda', .3)
        with self.assertRaises(ValueError):
            self.config.assert_paper_parameters()

    def test_persistence_retains_lists_thresholds_and_custom_baseline_path(self):
        self.baseline()
        self.config.set('baseline_objects_file', 'models/custom.pkl')
        self.config.set('mpsv_components', ['a', 'b'])
        self.config.set('monitoring_metric_configs', {'a': {'in_mpsv': True}})
        self.config.set_chart_param('a_EWMA', {'CL': .25, 'UCL': .75})
        self.config.save()
        restored = MonitoringConfig(self.path, load_trusted_baseline=True)
        self.assertEqual(restored.get('baseline_objects_file'), 'models/custom.pkl')
        self.assertEqual(restored.get('mpsv_components'), ['a', 'b'])
        self.assertEqual(restored.get('monitoring_metric_configs'), {'a': {'in_mpsv': True}})
        self.assertEqual(restored.get_chart_param('a_EWMA')['CL'], .25)
        np.testing.assert_array_equal(restored.get_model_object('Sigma_shrunk_inv'),
                                      [[1., -.75], [-.75, 1.]])
        self.assertEqual(restored.get_model_object('UCL_R'), 1.3)
        restored.assert_paper_parameters()

    def test_saved_baseline_digest_detects_inconsistent_file(self):
        self.baseline()
        self.config.save()
        Path(self.directory.name, 'baseline_objects.pkl').write_bytes(b'inconsistent')
        with self.assertRaisesRegex(ValueError, 'digest'):
            MonitoringConfig(self.path, load_trusted_baseline=True)

    def test_unavailable_chart_values_serialize_as_strict_json_null(self):
        self.baseline()
        self.config.set_chart_param('missing', {
            'valid': False, 'LCL': float('nan'), 'UCL': np.float64('inf'),
            'observations': np.array([1., float('-inf')]),
        })
        self.config.save()

        def reject_constant(token):
            raise ValueError(f'Nonstandard JSON token: {token}')

        document = json.loads(self.path.read_text(), parse_constant=reject_constant)
        self.assertEqual(document['chart_params']['missing'], {
            'valid': False, 'LCL': None, 'UCL': None, 'observations': [1., None],
        })
        restored = MonitoringConfig(self.path, load_trusted_baseline=True)
        self.assertFalse(restored.get_chart_param('missing')['valid'])
        self.assertEqual(restored.get_model_object('UCL_R'), 1.3)

    def test_invalid_saved_configuration_does_not_silently_reset(self):
        self.path.write_text('{not json')
        with self.assertRaises(ValueError):
            MonitoringConfig(self.path)

    def test_signed_myt_conserves_distance_and_percentage(self):
        self.baseline()
        squared, contributions = MYTDecomposition(self.config).decompose([1., 2.])
        self.assertAlmostEqual(squared, 2.)
        self.assertEqual(contributions, {'b': 125., 'a': -25.})
        self.assertAlmostEqual(sum(contributions.values()), 100.)

    def test_myt_named_vectors_align_labels(self):
        self.baseline()
        scorer = MYTDecomposition(self.config)
        self.assertEqual(scorer.decompose(pd.Series({'b': 2., 'a': 1.})),
                         scorer.decompose([1., 2.]))
        with self.assertRaises(ValueError):
            scorer.decompose(pd.Series({'a': 1., 'c': 2.}))

    def test_zero_and_invalid_attribution(self):
        self.baseline()
        scorer = MYTDecomposition(self.config)
        self.assertEqual(scorer.decompose([0., 0.]), (0., {'a': 0., 'b': 0.}))
        with self.assertRaises(ValueError):
            scorer.decompose([float('nan'), 1.])
        self.config.set_model_object('Sigma_shrunk_inv', [[1, 2], [2, 1]])
        with self.assertRaises(ValueError):
            MYTDecomposition(self.config)

    def test_complete_ias_truth_table_and_boundary(self):
        self.baseline()
        scorer = ActionStrategist(self.config)
        for abrs, label, confidence, expected in [
            (2., 'Contradiction', .9, 1), (2., 'Neutral', .5, 1),
            (2., 'Entailment', .95, 2), (1., 'Contradiction', .9, 2),
            (1., 'Neutral', .5, 3), (1., 'Entailment', .9, 4),
            (1., 'Entailment', .89, 3), (1.3, 'Contradiction', .9, 2),
        ]:
            with self.subTest(abrs=abrs, label=label, confidence=confidence):
                self.assertEqual(scorer.assign_tier({'nli_pred': label, 'nli_conf': confidence}, abrs), expected)

    def test_invalid_baseline_and_scores_cannot_pass(self):
        with self.assertRaises(ValueError):
            ActionStrategist(self.config)
        self.baseline()
        scorer = ActionStrategist(self.config)
        for value in [float('nan'), float('inf'), -1.]:
            with self.assertRaises(ValueError):
                scorer.assign_tier({'nli_pred': 'Entailment', 'nli_conf': 1.}, value)
        with self.assertRaises(ValueError):
            scorer.assign_tier({'nli_pred': 'Entailment', 'nli_conf': 2.}, 0.)
        with self.assertRaises(ValueError):
            scorer.assign_tier({'nli_pred': 'Unknown', 'nli_conf': .9}, 0.)

    def test_means_set_oov_and_event_totals(self):
        self.config.set_model_object('baseline_vocab', {'known'})
        self.config.set('monitoring_metric_configs', {
            name: {} for name in ['mean_conf_relevant', 'mean_conf_nonrelevant',
                'mean_conf_positive', 'mean_conf_entailment', 'mean_ner_conf',
                'oov_rate', 'entity_count', 'mean_entity_count']
        })
        frame = pd.DataFrame({
            'batch_id': [0, 0, 0], 'text': ['known unknown unknown', 'known other', 'known'],
            'pred_rel': ['Relevant', 'Relevant', 'Non-Relevant'], 'conf_rel': [.2, .8, .9],
            'pred_pos': ['Positive', 'Positive', 'Negative'], 'conf_pos': [.6, .8, .1],
            'nli_pred': ['Entailment', 'Neutral', 'Entailment'], 'nli_conf': [.8, .5, 1.],
            'avg_ner_conf': [.3, .6, .9], 'ner_entity_count': [1, 2, 0],
        })
        result = MetricCalculator(self.config, is_phase1_initial_calc=True).calculate_batch_metrics(frame)
        self.assertAlmostEqual(result['mean_conf_relevant'], .5)
        self.assertAlmostEqual(result['mean_conf_nonrelevant'], .9)
        self.assertAlmostEqual(result['mean_conf_positive'], .7)
        self.assertAlmostEqual(result['mean_conf_entailment'], .9)
        self.assertAlmostEqual(result['mean_ner_conf'], .6)
        self.assertEqual(result['entity_count'], 3)
        self.assertEqual(result['mean_entity_count'], 1)
        self.assertEqual(result['oov_count'], 2)
        self.assertEqual(result['oov_token_count'], 5)
        self.assertAlmostEqual(result['oov_rate'], .4)

    def test_profile_matching_uses_paper_weights(self):
        self.assertAlmostEqual(profile_similarity({'a': 100}, {'a': 50})['score'], 1.)
        self.assertAlmostEqual(profile_similarity({'a': 100}, {'a': -100})['score'], .8)
        self.assertAlmostEqual(profile_similarity({'a': 100}, {'b': 100})['score'], 0.)
        self.assertEqual(profile_similarity({}, {})['score'], 0.)
        ranked = match_attribution_profiles({'a': 100}, {8: {'b': 100}, 4: {'a': 100}})
        self.assertEqual([entry['batch_id'] for entry in ranked], [4, 8])

    def test_missing_class_confidence_is_not_fabricated(self):
        self.config.set('monitoring_metric_configs', {'mean_conf_entailment': {}})
        frame = pd.DataFrame({'batch_id': [0], 'nli_pred': ['Neutral'], 'nli_conf': [.9]})
        result = MetricCalculator(self.config, is_phase1_initial_calc=True).calculate_batch_metrics(frame)
        self.assertTrue(np.isnan(result['mean_conf_entailment']))


if __name__ == '__main__':
    unittest.main()
