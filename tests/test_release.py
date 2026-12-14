"""Release checks for input handling, replay and private report data."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paper_sqc.application import main, run_workflow
from paper_sqc.config import MonitoringConfig
from paper_sqc.data import DataLoader
from paper_sqc.phase0 import Phase0ReviewRequired
from . import test_workflow as fixtures


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / 'results'
        fixture = fixtures.WorkflowTests()
        self.config = fixture.config()
        self.data = fixture.fixture()
        self.console = StringIO()
        self.enterContext(redirect_stdout(self.console))
        self.enterContext(redirect_stderr(self.console))

    def run_pipeline(self, *, resume=False):
        self.runner = fixtures.FrozenPipeline()
        return run_workflow(self.data, self.config, self.output,
                            pipeline_runner=self.runner, resume=resume)

    def snapshot(self):
        return {p.name: hashlib.sha256(p.read_bytes()).digest()
                for p in self.output.iterdir() if p.is_file()}

    def test_json_can_never_opt_in_to_unpickling(self):
        path = self.root / 'settings.json'
        objects = self.root / 'baseline_objects.pkl'
        objects.write_bytes(b'not a baseline')
        with patch('paper_sqc.config.pickle.loads') as deserialize:
            for settings in ({}, {'load_trusted_baseline': True, 'baseline_persisted': True,
                                  'baseline_sha256': hashlib.sha256(objects.read_bytes()).hexdigest()}):
                path.write_text(json.dumps(settings))
                self.assertEqual(MonitoringConfig(path).get('model_objects'), {})
            path.write_text('{"baseline_persisted": true}')
            with self.assertRaisesRegex(ValueError, 'digest'):
                MonitoringConfig(path, load_trusted_baseline=True)
            deserialize.assert_not_called()

    def test_report_import_rejects_pickle_and_invalid_identifiers(self):
        loader = DataLoader(self.config)
        with patch('paper_sqc.data.pd.read_pickle') as load:
            with self.assertRaisesRegex(ValueError, 'CSV'):
                loader.load_and_preprocess_data(self.root / 'reports.pkl')
            load.assert_not_called()
        for ids in (['   ', 'a'], [1, '1'], [None, 'a']):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, 'Report IDs'):
                loader.load_and_preprocess_data(self.data.iloc[:2].assign(Spec_ID=ids))

    def test_settings_only_save_preserves_the_existing_baseline(self):
        self.run_pipeline()
        before = self.snapshot()
        saved = self.output / 'paper_config.json'
        settings = MonitoringConfig(saved)
        self.assertIsNone(settings.get_model_object('S_0'))
        with self.assertRaisesRegex(ValueError, 'refit'):
            settings.save()
        self.assertEqual(before, self.snapshot())
        trusted = MonitoringConfig(saved, load_trusted_baseline=True)
        self.assertIsNotNone(trusted.get_model_object('S_0'))
        trusted.save()

    def test_resume_requires_a_real_model_identity(self):
        for identity in (None, '', '  ', True, ' REPLACE_WITH_MODEL_VERSION_OR_DIGEST '):
            self.config.set('model_identity', identity)
            with self.subTest(identity=identity), self.assertRaisesRegex(ValueError, 'model_identity'):
                self.run_pipeline(resume=True)
            self.assertFalse(self.output.exists())

    @unittest.skipUnless(find_spec('openpyxl') is not None, 'Install the excel extra to test XLSX.')
    def test_custom_xlsx_columns_keep_text_ids_and_chronology(self):
        reports = self.root / 'reports.xlsx'
        rows = self.data.iloc[:3].rename(columns={
            'Spec_ID': 'key', 'FullText': 'body', 'timestamp': 'time'})
        rows['key'] = ['0002', '0010', '0011']
        rows.iloc[::-1].to_excel(reports, index=False)
        prepared = DataLoader(self.config).load_and_preprocess_data(reports, 'key', 'body', 'time')
        self.assertEqual(prepared['report_id'].tolist(), rows['key'].tolist())

    def test_changed_inference_settings_never_reuse_predictions(self):
        self.run_pipeline()
        before = self.snapshot()
        for key, value in (
                ('model_identity', 'different-release'),
                ('model_paths', {'llm_model': 'other'}),
                ('embedding_dims', {'ner': 42}),
                ('relevance_label_map', {'0': 'Relevant'}),
                ('positivity_label_map', {'0': 'Positive'}),
                ('nli_label_map', {'0': 'Neutral'})):
            with self.subTest(key=key), patch.dict(self.config.config, {key: value}):
                with self.assertRaisesRegex(ValueError, 'model settings'):
                    self.run_pipeline(resume=True)
                self.assertFalse(self.runner.calls)
                self.assertEqual(before, self.snapshot())

    def test_raw_input_change_in_holdout_cannot_overwrite_baseline(self):
        self.run_pipeline()
        before = self.snapshot()
        # Case folding makes these processed strings identical.
        self.data.loc[900, 'FullText'] = self.data.loc[900, 'FullText'].upper()
        with self.assertRaisesRegex(ValueError, 'Cached inputs'):
            self.run_pipeline(resume=True)
        self.assertFalse(self.runner.calls)
        self.assertEqual(before, self.snapshot())

    def test_partial_monitoring_cache_rejected_before_rewriting_baseline(self):
        self.run_pipeline()
        path = self.output / 'monitoring_processed.jsonl'
        path.write_bytes(b''.join(path.read_bytes().splitlines(keepends=True)[:-1]))
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'Partial cached batch'):
            self.run_pipeline(resume=True)
        self.assertFalse(self.runner.calls)
        self.assertEqual(before, self.snapshot())

    def test_changed_prediction_with_identical_ids_is_rejected(self):
        self.run_pipeline()
        path = self.output / 'monitoring_processed.jsonl'
        lines = path.read_text().splitlines()
        row = json.loads(lines[0])
        row['nli_pred'] = 'Contradiction'
        lines[0] = json.dumps(row)
        path.write_text('\n'.join(lines) + '\n')
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'changed predictions'):
            self.run_pipeline(resume=True)
        self.assertFalse(self.runner.calls)
        self.assertEqual(before, self.snapshot())

    def test_interrupted_inference_resumes_from_last_complete_batch(self):
        original = fixtures.FrozenPipeline.process_batch

        def interrupted(runner, batch):
            if runner.calls:
                raise RuntimeError('synthetic interruption')
            return original(runner, batch)

        with patch.object(fixtures.FrozenPipeline, 'process_batch', interrupted):
            with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                self.run_pipeline()
        self.run_pipeline(resume=True)
        self.assertEqual(sum(map(len, self.runner.calls)), 600 + 390 - 30)
        self.run_pipeline(resume=True)
        self.assertEqual(self.runner.calls, [])

    def test_completing_phase0_review_reuses_only_baseline_predictions(self):
        with patch.dict(self.config.config, {'phase0_review_evidence': {}}):
            with self.assertRaises(Phase0ReviewRequired):
                self.run_pipeline()
        self.assertEqual(sum(map(len, self.runner.calls)), 600)
        result = self.run_pipeline(resume=True)
        self.assertEqual(sum(map(len, self.runner.calls)), 390)
        self.assertTrue(result['summary']['phase0_complete'])

    def test_cli_protects_excluded_and_buffered_ids_including_resume(self):
        self.data.loc[999, 'Spec_ID'] = 'PRIVATE-BUFFERED'
        self.data.loc[1000] = ['PRIVATE-EXCLUDED', '', self.data.loc[999, 'timestamp']]
        reports = self.root / 'reports.tsv'
        self.data.to_csv(reports, sep='\t', index=False)
        config = self.root / 'settings.json'
        config.write_text(json.dumps(self.config.config))
        args = ['--input', str(reports), '--config', str(config), '--output', str(self.output)]
        with patch('paper_sqc.pipeline.PipelineRunner', return_value=fixtures.FrozenPipeline()):
            self.assertEqual(main(args), 0)
            self.assertEqual(main([*args, '--resume']), 0)
        saved = json.loads((self.output / 'run_summary.json').read_text())
        self.assertIn('PRIVATE-BUFFERED', saved['monitoring_buffered_report_ids'])
        self.assertIn('PRIVATE-EXCLUDED', saved['preprocessing_excluded_report_ids'])
        self.assertIn('monitoring_batches', self.console.getvalue())
        self.assertNotIn('PRIVATE-', self.console.getvalue())
