"""Regression checks for model-specific baselines and interleaved streams."""
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

import numpy as np

from paper_sqc.examples.monitor_models import BATCH_SIZE, fit_monitors, main


class ModelExampleTests(unittest.TestCase):
    def test_two_models_score_stable_then_shifted_batches(self):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(), 0)
        summary = json.loads(output.getvalue())
        self.assertTrue(summary['validation_passed'])
        self.assertTrue(summary['synthetic'])
        self.assertEqual(summary['batch_size'], 30)
        self.assertEqual(set(summary['models']), {'example-classifier-v1', 'example-regressor-v1'})
        for model_id, scores in summary['models'].items():
            with self.subTest(model_id=model_id):
                stable, shifted = scores['stable'], scores['shifted']
                self.assertGreater(stable['UCL_R'], 0)
                self.assertEqual(stable['UCL_R'], shifted['UCL_R'])
                self.assertLessEqual(stable['ABRS'], stable['UCL_R'])
                self.assertFalse(stable['Signal_SQCGuard'])
                self.assertGreater(shifted['ABRS'], shifted['UCL_R'])
                self.assertTrue(shifted['Signal_SQCGuard'])

    def test_advancing_one_stream_preserves_other_stream_and_fitted_baselines(self):
        monitors = fit_monitors()
        classifier = monitors['example-classifier-v1']
        regressor = monitors['example-regressor-v1']
        self.assertIsNot(classifier.config, regressor.config)
        baseline = {}
        for model_id, monitor in monitors.items():
            self.assertEqual(monitor.config.get('model_identity'), model_id)
            self.assertEqual(monitor.config.get('phase1_stable_batches_count'), 30)
            baseline[model_id] = {
                key: monitor.config.get_model_object(key).copy()
                for key in ('S_0', 'Sigma_shrunk_inv', 'ewma_initial_values')
            }

        classifier.monitor_batch_statistics({'positive_rate': 28 / 30}, BATCH_SIZE)
        self.assertAlmostEqual(regressor.ewma_states['mae'], 1.0)
        regressor.monitor_batch_statistics({'mae': 2.2}, BATCH_SIZE)
        self.assertAlmostEqual(classifier.ewma_states['positive_rate'], 0.9 * 0.5 + 0.1 * 28 / 30)
        self.assertAlmostEqual(regressor.ewma_states['mae'], 1.12)
        for model_id, monitor in monitors.items():
            for key, original in baseline[model_id].items():
                np.testing.assert_array_equal(monitor.config.get_model_object(key), original)

    def test_wrong_model_metrics_fail_without_advancing_state(self):
        classifier = fit_monitors()['example-classifier-v1']
        before = classifier.ewma_states.copy()
        with self.assertRaisesRegex(ValueError, 'positive_rate'):
            classifier.monitor_batch_statistics({'mae': 1.0}, BATCH_SIZE)
        self.assertEqual(classifier.ewma_states, before)


if __name__ == '__main__':
    unittest.main()
