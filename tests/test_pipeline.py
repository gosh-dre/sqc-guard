"""Frozen inference boundaries verify paper-adapter semantics without model imports."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import traceback
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from paper_sqc.io import get_processed_ids


PACKAGE = Path(__file__).resolve().parents[1]


def load_runner_class():
    def forbidden(name):
        raise AssertionError('Model dependencies must not be used in adapter tests: ' + name)
    sentinels = {}
    for name in ('torch', 'transformers', 'setfit', 'gliner'):
        module = ModuleType(name)
        module.__getattr__ = forbidden
        sentinels[name] = module
    spec = importlib.util.spec_from_file_location('paper_sqc._pipeline_contract', PACKAGE / 'pipeline.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, sentinels):
        spec.loader.exec_module(module)
    return module.PipelineRunner


class FrozenNLI:
    def __init__(self, labels=None, failure=None):
        self.labels = labels or ['ENTAILMENT', 'CONTRADICTION', 'NEUTRAL']
        self.failure = failure
        self.calls = []
        self.model = SimpleNamespace(config=SimpleNamespace(
            label2id={'ENTAILMENT': 0, 'CONTRADICTION': 1, 'NEUTRAL': 2}))

    def __call__(self, pairs, **kwargs):
        self.calls.append((pairs, kwargs))
        if self.failure:
            raise self.failure
        return [{'label': label, 'score': confidence}
                for label, confidence in zip(self.labels, [0.95, 0.90, 0.70])]


class FrozenTensor:
    """Only the tensor boundary used by NER, without importing a model library."""
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.ndim = self.values.ndim

    def to(self, device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values

    def __getitem__(self, index):
        return FrozenTensor(self.values[index])


class FrozenTokenBatch(dict):
    def to(self, device):
        return self


class AdapterContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Runner = load_runner_class()

    def runner(self, output=None):
        runner = self.Runner.__new__(self.Runner)
        runner.config = {'embedding_dims': {'nli_model': 2, 'st_relevance': 2},
                         'incremental_results_file': str(output) if output else None,
                         'save_embeddings_in_jsonl': False}
        runner.models_loaded = True
        runner.device = 'cpu'
        runner._run_st_relevance = lambda texts: (
            ['Relevant', 'Relevant', 'Non-Relevant'], [0.9, 0.8, 0.7], np.ones((3, 2)))
        entities = [[{'text': 'intermediate risk', 'start': 14, 'score': 0.8},
                     {'text': 'Wilms tumour', 'start': 0, 'score': 0.9}],
                    [{'text': 'residual tumour', 'start': 15, 'score': 0.85}], []]
        runner._run_ner = lambda texts: ([2, 1, 0], [0.85, 0.85, 0.0], np.ones((3, 2)), entities)
        runner._run_st_positivity = lambda spans: (
            ['Positive', 'Negative', 'Negative'], [0.9, 0.2, 0.1], np.ones((3, 2)))
        diagnoses = iter(['Wilms tumour', 'No residual tumour', 'Unclear'])
        def generate(text):
            runner.last_llm_metrics = {'confidence_score': 0.8, 'perplexity': 1.25, 'avg_entropy': 0.2}
            return next(diagnoses)
        runner._get_llm_diagnosis = generate
        runner.nli_pipeline = FrozenNLI()
        return runner

    @staticmethod
    def reports():
        return pd.DataFrame({'report_id': ['one', 'two', 'three'], 'batch_id': [7, 7, 7],
                             'text': ['Wilms tumour, intermediate risk.',
                                      'No evidence of residual tumour.', 'No diagnosis stated.'],
                             'timestamp': pd.to_datetime(['2026-01-01'] * 3)})

    def quiet_process(self, runner, data):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return runner.process_batch(data)

    def assert_private_failure(self, call, error_type, message):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                call()
            except error_type as error:
                self.assertRegex(str(error), message)
                # Include the default traceback that an uncaught library error
                # would show, including any explicitly chained exceptions.
                rendered = traceback.format_exc()
            else:
                self.fail('Expected an exception')
        self.assertNotIn('CANARY_', stdout.getvalue() + stderr.getvalue() + rendered)
        self.assertNotIn('Traceback', stderr.getvalue())

    def test_real_generation_and_saved_batch_keep_values_out_of_console(self):
        reports = self.reports()
        reports['batch_id'] = 'CANARY_BATCH'
        reports.loc[0, 'report_id'] = 'CANARY_ID'
        reports.loc[0, 'text'] += ' CANARY_TEXT'
        torch, nn, functional = (ModuleType(name) for name in ('torch', 'torch.nn', 'torch.nn.functional'))
        torch.nn, nn.functional = nn, functional
        torch.log, torch.max, torch.sum = np.log, np.max, np.sum
        functional.softmax = lambda scores, dim: np.array([[0.2, 0.8]])
        modules = {'torch': torch, 'torch.nn': nn, 'torch.nn.functional': functional}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'CANARY_PATH.jsonl'
            runner = self.runner(output)
            del runner._get_llm_diagnosis  # Exercise the real generation adapter.
            runner.llm_tokenizer = Mock(
                return_value={'input_ids': FrozenTensor([[3, 4]])},
                eos_token_id=1, unk_token_id=0)
            runner.llm_tokenizer.apply_chat_template.return_value = 'CANARY_PROMPT'
            runner.llm_tokenizer.convert_tokens_to_ids.return_value = 0
            runner.llm_tokenizer.decode.return_value = 'CANARY_DIAGNOSIS'
            runner.llm_model = Mock(device='cpu')
            runner.llm_model.generate.return_value = SimpleNamespace(
                sequences=np.array([[3, 4, 1]]), scores=[np.array([[0., 1.]])])
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.dict(sys.modules, modules), patch.dict(
                    self.Runner._get_llm_diagnosis.__globals__, {'pipeline': Mock()}):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    result = runner.process_batch(reports)
                self.assertEqual(result['llm_diagnosis_pred'].tolist(), ['CANARY_DIAGNOSIS'] * 3)
                self.assertEqual(json.loads(output.read_text().splitlines()[0])['report_id'], 'CANARY_ID')
                self.assertNotIn('CANARY_', stdout.getvalue() + stderr.getvalue())
                self.assertNotIn('Wilms tumour', stdout.getvalue() + stderr.getvalue())
                runner.llm_model.generate.side_effect = ValueError('CANARY_PROMPT')
                self.assert_private_failure(lambda: runner._get_llm_diagnosis(reports.loc[0, 'text']),
                                            RuntimeError, 'LLM diagnosis inference failed')
                self.assertEqual(runner.last_llm_metrics, {})

    def test_batch_exceptions_never_expose_model_data_or_output_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'CANARY_FILENAME'
            reports = self.reports()
            reports['batch_id'] = 'CANARY_BATCH'
            for nli, error_type, message in [
                    (FrozenNLI(failure=RuntimeError('CANARY_TEXT')), RuntimeError, 'NLI inference failed'),
                    (FrozenNLI(['CANARY_LABEL', 'NEUTRAL', 'NEUTRAL']), ValueError, 'nli_label_map'),
                    (Mock(model=None, return_value=[{'label': 'NEUTRAL', 'score': 'CANARY_SCORE'}] * 3),
                     ValueError, 'invalid confidence')]:
                with self.subTest(message=message):
                    runner = self.runner(output)
                    runner.nli_pipeline = nli
                    self.assert_private_failure(lambda: runner.process_batch(reports), error_type, message)
                    self.assertFalse(output.exists())
            runner = self.runner(output)
            runner._run_ner = Mock(side_effect=RuntimeError('CANARY_BACKEND_ERROR'))
            self.assert_private_failure(lambda: runner.process_batch(reports), RuntimeError, 'batch processing failed')
            self.assertFalse(output.exists())
            output.mkdir()
            self.assert_private_failure(lambda: self.runner(output).process_batch(reports), RuntimeError, 'persist')

    def test_jsonl_warnings_identify_line_numbers_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'CANARY_FILENAME'
            path.write_bytes(b'{"report_id":"CANARY_ID"}\n{"text":"CANARY_TEXT"\n'
                             b'{"extra":"CANARY_OTHER"}\n\xff\n{"report_id":"CANARY_LAST"}\n')
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(get_processed_ids(path), {'CANARY_ID', 'CANARY_LAST'})
                self.assertEqual(get_processed_ids(path.parent / 'CANARY_MISSING'), set())
                self.assertEqual(get_processed_ids(path.parent), set())
            self.assertNotIn('CANARY_', stdout.getvalue() + stderr.getvalue())
            for number in (2, 3, 4):
                self.assertIn(f'line {number}', stderr.getvalue())
            self.assertIn('Error reading', stderr.getvalue())

    def test_nli_receives_diagnosis_spans_and_preserves_categorical_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'output.jsonl'
            runner = self.runner(output)
            incoming = self.reports()
            before = incoming.copy(deep=True)
            processed = self.quiet_process(runner, incoming)
            expected = ['Wilms tumour; intermediate risk', 'Negated finding: residual tumour',
                        'No diagnosis span was extracted.']
            self.assertEqual(processed['final_diagnosis_text'].tolist(), expected)
            self.assertEqual(processed['final_diagnosis_pred'].tolist(), ['Positive', 'Negative', 'Negative'])
            self.assertEqual(processed['final_diagnosis_status'].tolist(),
                             ['positive_extraction', 'negative_extraction', 'no_extraction'])
            pairs, arguments = runner.nli_pipeline.calls[0]
            self.assertEqual(pairs, [
                {'text': expected[0], 'text_pair': 'Wilms tumour'},
                {'text': expected[1], 'text_pair': 'No residual tumour'},
                {'text': expected[2], 'text_pair': 'Unclear'}])
            self.assertEqual(arguments, {'batch_size': 16, 'truncation': True})
            self.assertEqual(processed['nli_pred'].tolist(), ['Entailment', 'Contradiction', 'Neutral'])
            self.assertEqual(processed['pipeline_error'].tolist(), [False, False, False])
            pd.testing.assert_frame_equal(incoming, before)
            records = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([row['final_diagnosis_text'] for row in records], expected)
            self.assertEqual(records[0]['extracted_entities_list'][0]['text'], 'intermediate risk')

    def test_unknown_nli_label_is_rejected_until_explicitly_mapped(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'failed.jsonl'
            runner = self.runner(output)
            runner.nli_pipeline = FrozenNLI(['LABEL_0', 'LABEL_1', 'LABEL_2'])
            with self.assertRaisesRegex(ValueError, 'nli_label_map'):
                self.quiet_process(runner, self.reports())
            self.assertFalse(output.exists())
            runner = self.runner(output)
            runner.nli_pipeline = FrozenNLI(['LABEL_0', 'LABEL_1', 'LABEL_2'])
            runner.config['nli_label_map'] = {'LABEL_0': 'Entailment', 'LABEL_1': 'Contradiction', 'LABEL_2': 'Neutral'}
            result = self.quiet_process(runner, self.reports())
            self.assertEqual(result['nli_pred'].tolist(), ['Entailment', 'Contradiction', 'Neutral'])

    def test_nli_failure_or_missing_model_never_becomes_neutral(self):
        for failure in ('missing', 'exception', 'short'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'failed.jsonl'
                runner = self.runner(output)
                if failure == 'missing':
                    runner.nli_pipeline = None
                elif failure == 'exception':
                    runner.nli_pipeline = FrozenNLI(failure=RuntimeError('inference failed'))
                else:
                    runner.nli_pipeline = FrozenNLI(['ENTAILMENT'])
                with self.assertRaises((RuntimeError, ValueError)):
                    self.quiet_process(runner, self.reports())
                self.assertFalse(output.exists())

    def test_stage_failure_or_wrong_output_length_cannot_persist_success(self):
        for failure in ('exception', 'short'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'failed.jsonl'
                runner = self.runner(output)
                if failure == 'exception':
                    def fail(texts):
                        raise RuntimeError('NER boundary failed')
                    runner._run_ner = fail
                else:
                    runner._run_st_relevance = lambda texts: (['Relevant'], [0.9], np.ones((1, 2)))
                with self.assertRaises((RuntimeError, ValueError)):
                    self.quiet_process(runner, self.reports())
                self.assertFalse(output.exists())

    def test_real_relevance_adapter_propagates_model_exception(self):
        runner = self.runner()
        def fail(*args, **kwargs):
            raise ValueError('model failure')
        runner.st_relevance_model = SimpleNamespace(model_head=object(),
                                                   model_body=SimpleNamespace(encode=fail))
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'relevance inference failed'):
                self.Runner._run_st_relevance(runner, ['report'])

    def ner_runner(self, layer):
        runner = self.runner()
        runner.config['embedding_dims']['ner'] = 2
        runner.gliner_model = SimpleNamespace(
            model=SimpleNamespace(token_rep_layer=layer),
            predict_entities=lambda *args, **kwargs: [
                {'text': 'tumour', 'start': 0, 'end': 6, 'score': 0.8}])
        runner.gliner_tokenizer = lambda *args, **kwargs: FrozenTokenBatch(
            input_ids=FrozenTensor([[101, 900, 102]]),
            attention_mask=FrozenTensor([[1, 1, 1]]))
        return runner

    def call_real_ner(self, runner):
        with patch.dict(self.Runner._run_ner.__globals__,
                        {'torch': SimpleNamespace(no_grad=nullcontext)}):
            return self.Runner._run_ner(runner, ['tumour'])

    def test_gliner_standard_and_biencoder_return_actual_cls_features(self):
        for interface in ('standard', 'biencoder'):
            with self.subTest(interface=interface):
                calls = []
                def encode(**kwargs):
                    calls.append(kwargs)
                    return FrozenTensor([[[2.0, -3.0], [4.0, 5.0], [6.0, 7.0]]])
                layer = encode if interface == 'standard' else SimpleNamespace(encode_text=encode)
                counts, confidences, embeddings, entities = self.call_real_ner(self.ner_runner(layer))
                self.assertEqual(counts, [1])
                self.assertEqual(confidences, [0.8])
                np.testing.assert_array_equal(embeddings, [[2.0, -3.0]])
                self.assertEqual(entities[0][0]['text'], 'tumour')
                self.assertEqual(len(calls), 1)
                np.testing.assert_array_equal(calls[0]['input_ids'].numpy(), [[101, 900, 102]])
                np.testing.assert_array_equal(calls[0]['attention_mask'].numpy(), [[1, 1, 1]])

    def test_gliner_unsupported_embedding_interface_is_explicit(self):
        with self.assertRaisesRegex(RuntimeError, 'NER inference failed') as caught:
            self.call_real_ner(self.ner_runner(object()))
        self.assertIn('Unsupported GLiNER embedding API', str(caught.exception.__cause__))

    def test_gliner_malformed_embeddings_cannot_become_zero_vectors(self):
        outputs = {
            'wrong_rank': FrozenTensor([[1.0, 2.0]]),
            'wrong_dimension': FrozenTensor([[[1.0], [2.0], [3.0]]]),
            'missing_tokens': FrozenTensor([[[1.0, 2.0]]]),
            'nonfinite': FrozenTensor([[[np.nan, 2.0], [3.0, 4.0], [5.0, 6.0]]]),
            'missing_tensor': None,
        }
        for reason, output in outputs.items():
            with self.subTest(reason=reason):
                runner = self.ner_runner(lambda **kwargs: output)
                with self.assertRaisesRegex(RuntimeError, 'NER inference failed') as caught:
                    self.call_real_ner(runner)
                self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_missing_generation_metrics_and_unfaithful_span_raise(self):
        runner = self.runner()
        runner._get_llm_diagnosis = lambda text: 'diagnosis'
        with self.assertRaisesRegex(ValueError, 'LLM'):
            self.quiet_process(runner, self.reports())
        with self.assertRaisesRegex(ValueError, 'absent'):
            self.Runner._diagnosis_texts(['Positive'], [[{'text': 'invented diagnosis'}]], ['actual report'])

    def test_persistence_failure_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(Path(directory))
            with self.assertRaisesRegex(RuntimeError, 'persist'):
                self.quiet_process(runner, self.reports())


if __name__ == '__main__':
    unittest.main()
