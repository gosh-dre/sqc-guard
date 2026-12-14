"""Public offline example exercises the real workflow without model imports."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from paper_sqc.config import MonitoringConfig
from paper_sqc.examples.run_example import (
    BASELINE_COUNT, FrozenOutputPipeline, build_config, build_inputs, expected_summary,
    run_example, validate_summary,
)


class ExampleTests(unittest.TestCase):
    def test_generator_and_adapter_are_deterministic_and_keep_the_default_profile(self):
        first_reports, first_outputs = build_inputs()
        reports, outputs = build_inputs()
        pd.testing.assert_frame_equal(first_reports, reports)
        pd.testing.assert_frame_equal(first_outputs, outputs)
        self.assertGreater(outputs['llm_perplexity'].iloc[BASELINE_COUNT:].min(),
                           outputs['llm_perplexity'].iloc[:BASELINE_COUNT].max())
        config, defaults = build_config(), MonitoringConfig(None)
        config.assert_paper_parameters()
        for key in ('monitoring_metric_configs', 'phase1_min_stable_batches',
                    'ewma_lambda', 'sqc_alpha', 'baseline_fraction', 'random_seed'):
            self.assertEqual(config.get(key), defaults.get(key))
        self.assertIsNone(config.get('phase0_settings'))
        self.assertTrue(config.get('phase0_require_review'))
        self.assertTrue(all(item['scope'] == 'synthetic-demonstration-only'
                            for item in config.get('phase0_review_evidence').values()))
        ids = first_outputs['report_id'].iloc[[8, 2, 19]].tolist()
        adapted = FrozenOutputPipeline(first_outputs).process_batch(pd.DataFrame({'report_id': ids}))
        self.assertEqual(adapted['report_id'].tolist(), ids)
        self.assertEqual(adapted['conf_rel'].tolist(), first_outputs.set_index('report_id').loc[ids, 'conf_rel'].tolist())

    def test_example_executes_actual_workflow_and_exports_readable_contract(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                patch.dict(sys.modules, {'paper_sqc.pipeline': None}):
            result = run_example(directory)
            output = Path(directory)
            self.assertTrue(result['validation']['passed'])
            self.assertEqual(result['validation']['frozen_reports_consumed'], 2400)
            expected = json.loads((output / 'expected_summary.json').read_text())
            self.assertEqual(expected, expected_summary())
            saved = json.loads((output / 'workflow/run_summary.json').read_text())
            self.assertTrue(validate_summary(saved, expected)['passed'])
            config = json.loads((output / 'example_config.json').read_text())
            self.assertEqual(config['mpsv_components'], [])
            self.assertEqual(config['model_identity'], expected['scenario'])
            inputs = pd.read_csv(output / 'input_reports.csv')
            frozen = pd.read_json(output / 'frozen_outputs.jsonl', lines=True)
            self.assertEqual(inputs.columns.tolist(), ['Spec_ID', 'FullText', 'timestamp'])
            self.assertEqual(inputs['Spec_ID'].tolist(), frozen['report_id'].tolist())
            for artifact in ('phase0_report.json', 'buffered_reports.json', 'paper_config.json',
                             'baseline_objects.pkl', 'baseline_processed.jsonl',
                             'monitoring_processed.jsonl', 'monitoring_results.json',
                             'myt_attributions.json', 'myt_matches.json', 'report_tiers.jsonl'):
                self.assertTrue((output / 'workflow' / artifact).is_file(), artifact)
            attributions = json.loads((output / 'workflow/myt_attributions.json').read_text())
            self.assertEqual(len(attributions), saved['ABRS_signals'])
            mutated = dict(saved, monitoring_reports_processed=959)
            with self.assertRaisesRegex(ValueError, 'monitoring_reports_processed'):
                validate_summary(mutated, expected)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory) / 'existing.txt'
            sentinel.write_text('preserve')
            with self.assertRaises(FileExistsError):
                run_example(directory)
            self.assertEqual(sentinel.read_text(), 'preserve')
            self.assertEqual(list(Path(directory).iterdir()), [sentinel])


if __name__ == '__main__':
    unittest.main()
