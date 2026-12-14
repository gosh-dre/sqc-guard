"""Real numerical workflow checks with only the model pipeline replaced."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from paper_sqc.application import run_workflow, _set_baseline_vocabulary
from paper_sqc.config import MonitoringConfig
from paper_sqc.data import DataLoader
from paper_sqc.phase0 import Phase0Analyzer, Phase0ReviewRequired


class FrozenPipeline:
    def __init__(self):
        self.calls = []

    def process_batch(self, batch):
        self.calls.append(batch['report_id'].tolist())
        result = batch.copy()
        index = np.array([int(value[1:]) for value in result['report_id']])
        for name in ('conf_rel', 'avg_ner_conf', 'conf_pos', 'llm_confidence_score'):
            result[name] = 0.2 + (index % 10) / 12
        result['pred_rel'] = np.where(index % 2, 'Relevant', 'Non-Relevant')
        result['pred_pos'] = np.where(index % 2, 'Positive', 'Negative')
        result['final_diagnosis_pred'] = result['pred_pos']
        result['ner_entity_count'] = index % 3
        result['llm_perplexity'] = 2 + index % 5
        result['llm_avg_entropy'] = 0.1 + (index % 7) / 10
        result['nli_pred'] = 'Entailment'
        result['nli_conf'] = 0.99
        return result


class BatchingTests(unittest.TestCase):
    def setUp(self):
        self.config = MonitoringConfig(None)
        self.loader = DataLoader(self.config)
        self.frame = pd.DataFrame({'report_id': [f'r{i:03}' for i in range(100)],
                                   'timestamp': pd.date_range('2019-12-30', periods=100, freq='D')})

    def test_global_split_crossing_year_boundary(self):
        before, after = self.loader.split_periods(self.frame.sample(frac=1, random_state=2))
        self.assertEqual((len(before), len(after)), (60, 40))
        self.assertLess(before['timestamp'].max(), after['timestamp'].min())
        self.assertEqual(before['report_id'].tolist(), self.frame['report_id'].iloc[:60].tolist())

    def test_phase0_and_phase2_order_phase1_reproducible_shuffle(self):
        frame = self.frame.iloc[:90]
        chronological = self.loader.assign_batches(frame, 'timestamp', 'phase0')
        phase1 = self.loader.assign_batches(frame, 'timestamp', 'phase1')
        repeat = self.loader.assign_batches(frame.sample(frac=1, random_state=3), 'timestamp', 'phase1')
        pd.testing.assert_frame_equal(phase1, repeat)
        self.assertNotEqual(phase1['report_id'].tolist(), chronological['report_id'].tolist())
        self.assertEqual(set(phase1['report_id']), set(chronological['report_id']))
        self.assertTrue((phase1.groupby('batch_id').size() == 30).all())

    def test_short_tail_is_buffered_not_merged(self):
        result = self.loader.assign_batches(self.frame, 'timestamp', 'phase2')
        self.assertEqual(len(result), 90)
        self.assertEqual(result.attrs['buffered_report_ids'], self.frame['report_id'].iloc[90:].tolist())
        self.assertTrue((result.groupby('batch_id').size() == 30).all())
        self.config.set('batch_remainder_policy', 'raise')
        with self.assertRaises(ValueError):
            self.loader.assign_batches(self.frame, 'timestamp', 'phase2')

    def test_small_data_invalid_timestamp_and_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            self.loader.split_periods(self.frame.iloc[:60])
        bad = self.frame.copy()
        bad.loc[0, 'timestamp'] = None
        with self.assertRaises(ValueError):
            self.loader.split_periods(bad)
        bad = self.frame.copy()
        bad.loc[0, 'report_id'] = bad.loc[1, 'report_id']
        with self.assertRaises(ValueError):
            self.loader.split_periods(bad)

    def test_year_numbers_are_years_not_nanoseconds(self):
        values = self.frame.copy()
        values['timestamp'] = [2018] * 50 + [2019] * 50
        result = self.loader.chronological(values)
        self.assertEqual(set(result['timestamp'].dt.year), {2018, 2019})

    def test_preprocessing_does_not_buffer_before_global_split(self):
        frame = pd.DataFrame({'Spec_ID': self.frame['report_id'],
                              'FullText': 'benign tissue specimen', 'timestamp': self.frame['timestamp']})
        untouched = frame.copy(deep=True)
        prepared = self.loader.load_and_preprocess_data(frame)
        self.assertEqual(len(prepared), 100)
        pd.testing.assert_frame_equal(frame, untouched)

    def test_baseline_vocabulary_never_includes_holdout_tokens(self):
        prepared = self.frame.copy()
        prepared['text'] = ['baseline tissue'] * 60 + ['future exclusive'] * 40
        baseline, holdout = self.loader.split_periods(prepared)
        source = _set_baseline_vocabulary(self.config, self.loader, baseline)
        self.assertEqual(source, 'baseline_period')
        self.assertEqual(self.config.get_model_object('baseline_vocab'), {'baseline', 'tissue'})
        self.assertNotIn('exclusive', self.config.get_model_object('baseline_vocab'))
        self.config.set('baseline_vocabulary', ['external', 'reference'])
        source = _set_baseline_vocabulary(self.config, self.loader, baseline)
        self.assertEqual(source, 'configured_baseline_vocabulary')
        self.assertEqual(self.config.get_model_object('baseline_vocab'), {'external', 'reference'})

    def test_invalid_supplied_vocabulary_is_not_silently_rebuilt(self):
        self.config.set('baseline_vocabulary', 'wrong_type')
        with self.assertRaises(ValueError):
            _set_baseline_vocabulary(self.config, self.loader, self.frame)


class WorkflowTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(901)
        lengths = rng.integers(30, 90, size=1000)
        lengths[600:] += 120
        return pd.DataFrame({'Spec_ID': [f'r{i:04}' for i in range(1000)],
                              'FullText': [' '.join(['tissue'] * int(n)) for n in lengths],
                              'timestamp': pd.date_range('2020-01-01', periods=1000, freq='h')})

    def config(self):
        config = MonitoringConfig(None)
        config.set('monitoring_metric_configs', {
            'text_length': {'chart_type': 'xbar_R'},
            'text_length_mean': {'in_mpsv': True},
            'text_length_range': {'in_mpsv': True},
        })
        config.set('phase1_min_stable_batches', 4)
        # These relaxed temporal choices are explicit fixture settings, not paper
        # parameters. Separate Phase0 tests exercise significance decisions.
        config.set('phase0_settings', {'test_alpha': 1e-8, 'cusum_h': 1e6})
        config.set('phase0_review_evidence', {
            name: {'passed': True, 'evidence': 'Synthetic input and frozen predictions; no clinical claim.'}
            for name in Phase0Analyzer.MANUAL_CHECKS
        })
        config.set('model_identity', 'frozen-model-output-fixture-v1')
        return config

    def test_real_fit_monitor_persist_and_replay_without_model_calls(self):
        config = self.config()
        config.set('baseline_vocabulary', ['frozen_reference'])
        runner = FrozenPipeline()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            first = run_workflow(self.fixture(), config, directory, pipeline_runner=runner)
            self.assertEqual(first['summary']['baseline_reports'], 600)
            self.assertEqual(first['summary']['monitoring_reports'], 400)
            self.assertEqual(first['summary']['monitoring_reports_processed'], 390)
            self.assertEqual(len(first['summary']['monitoring_buffered_report_ids']), 10)
            self.assertEqual(first['summary']['monitoring_batches'], 13)
            self.assertGreater(first['summary']['ABRS_signals'], 0)
            self.assertFalse(first['summary']['historical_results_reproduced'])
            self.assertEqual(config.get_model_object('baseline_vocab'), {'frozen_reference'})
            self.assertTrue(Path(directory, 'baseline_objects.pkl').exists())
            summary = json.loads(Path(directory, 'run_summary.json').read_text())
            self.assertEqual(summary['monitoring_batches'], 13)
            cache = FrozenPipeline()
            loaded = MonitoringConfig(str(Path(directory, 'paper_config.json')))
            self.assertEqual(loaded.get('monitoring_metric_configs'), config.get('monitoring_metric_configs'))
            replay = run_workflow(self.fixture(), loaded, directory, pipeline_runner=cache, resume=True)
            self.assertEqual(cache.calls, [])
            np.testing.assert_allclose(first['monitoring']['ABRS'], replay['monitoring']['ABRS'])
            np.testing.assert_array_equal(first['reports']['ias_tier'], replay['reports']['ias_tier'])

    def test_manual_phase0_gate_prevents_fit_and_phase2(self):
        config = self.config()
        config.set('phase0_review_evidence', {})
        runner = FrozenPipeline()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(Phase0ReviewRequired):
                run_workflow(self.fixture(), config, directory, pipeline_runner=runner)
            self.assertTrue(Path(directory, 'phase0_report.json').exists())
            self.assertFalse(Path(directory, 'baseline_objects.pkl').exists())
            self.assertEqual(sum(map(len, runner.calls)), 600)

    def test_modified_paper_parameter_refused_before_pipeline(self):
        config = self.config()
        config.set('ewma_lambda', 0.3)
        runner = FrozenPipeline()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                run_workflow(self.fixture(), config, directory, pipeline_runner=runner)
            self.assertEqual(runner.calls, [])

    def test_pipeline_error_marker_is_not_a_successful_zero_output(self):
        class FailedPipeline(FrozenPipeline):
            def process_batch(self, batch):
                result = super().process_batch(batch)
                result['pipeline_error'] = True
                return result
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'failed outputs'):
                run_workflow(self.fixture(), self.config(), directory, pipeline_runner=FailedPipeline())
            self.assertFalse(Path(directory, 'baseline_objects.pkl').exists())


if __name__ == '__main__':
    unittest.main()
