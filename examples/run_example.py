"""Run the real SQC workflow with deterministic synthetic reports and outputs.

From the package directory: python examples/run_example.py --output ./example-output
After installation: sqc-guard-example --output ./example-output

The output directory must be empty. No models are loaded or downloaded. The
generated CSV documents the input schema; frozen_outputs.jsonl documents the
model adapter's output schema. This is a software demonstration, not a clinical
experiment or a reproduction of the publication's reported results.
"""
import argparse
import json
from pathlib import Path


SEED = 901
REPORT_COUNT = 2400
BASELINE_COUNT = 1440
HOLDOUT_LENGTH_SHIFT = 120
HOLDOUT_PERPLEXITY_SHIFT = 20
EMBEDDING_DIMENSION = 6
MODEL_IDENTITY = 'synthetic-frozen-outputs-v2-seed901'
REFERENCE_VOCABULARY = ['tissue', 'sample', 'benign', 'reactive', 'normal']


def _bootstrap():
    """Support a direct source script and an installed console entry point."""
    if __package__:
        from ..run import bootstrap
    else:
        import importlib.util
        launcher = Path(__file__).resolve().parents[1] / 'run.py'
        spec = importlib.util.spec_from_file_location('_sqc_example_launcher', launcher)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        bootstrap = module.bootstrap
    # Preload stdlib platform before the source checkout can shadow that name.
    bootstrap()


def build_inputs():
    """Create synthetic data independent of batch order and inference calls."""
    _bootstrap()
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(SEED)
    lengths = rng.integers(45, 86, size=REPORT_COUNT)
    lengths[BASELINE_COUNT:] += HOLDOUT_LENGTH_SHIFT
    unknown_counts = rng.integers(1, 4, size=REPORT_COUNT)
    texts = []
    for length, unknown_count in zip(lengths, unknown_counts):
        # Unique-token OOV counts vary while the frozen reference stays fixed.
        tokens = REFERENCE_VOCABULARY + ['unfamiliar', 'unlisted', 'novel'][:unknown_count]
        texts.append(' '.join((tokens + ['tissue'] * int(length))[:int(length)]))
    ids = [f'synthetic-{index:04d}' for index in range(REPORT_COUNT)]
    reports = pd.DataFrame({
        'Spec_ID': ids, 'FullText': texts,
        'timestamp': pd.date_range('2020-01-01', periods=REPORT_COUNT, freq='h'),
    })
    frozen = pd.DataFrame({'report_id': ids})
    frozen['pred_rel'] = rng.choice(['Relevant', 'Non-Relevant'], REPORT_COUNT)
    frozen['pred_pos'] = rng.choice(['Positive', 'Negative'], REPORT_COUNT)
    frozen['ner_entity_count'] = rng.poisson(2, REPORT_COUNT)
    frozen['final_diagnosis_pred'] = np.where(
        frozen['pred_rel'].eq('Relevant') & frozen['pred_pos'].eq('Positive')
        & frozen['ner_entity_count'].gt(0), 'Positive', 'Negative')
    frozen['nli_pred'] = rng.choice(['Entailment', 'Contradiction', 'Neutral'], REPORT_COUNT)
    for column in ('conf_rel', 'avg_ner_conf', 'conf_pos', 'nli_conf', 'llm_confidence_score'):
        frozen[column] = rng.uniform(0.55, 0.99, REPORT_COUNT)
        # The synthetic correctness event has probability equal to confidence.
        # This is a generative convention, not observed clinical calibration.
        frozen[f'synthetic_correct_{column}'] = rng.random(REPORT_COUNT) < frozen[column]
    frozen['llm_perplexity'] = rng.uniform(2, 6, REPORT_COUNT)
    frozen.loc[BASELINE_COUNT:, 'llm_perplexity'] += HOLDOUT_PERPLEXITY_SHIFT
    frozen['llm_avg_entropy'] = rng.uniform(0.1, 1.1, REPORT_COUNT)
    for suffix in ('rel', 'ner', 'pos', 'nli'):
        frozen[f'embeddings_{suffix}'] = rng.normal(
            size=(REPORT_COUNT, EMBEDDING_DIMENSION)).tolist()
    frozen['pipeline_error'] = False
    return reports, frozen


def build_config():
    """Use the ordinary statistical profile with explicit synthetic evidence."""
    _bootstrap()
    from paper_sqc.config import MonitoringConfig

    config = MonitoringConfig(None)
    config.set('model_identity', MODEL_IDENTITY)
    config.set('baseline_vocabulary', REFERENCE_VOCABULARY.copy())
    config.set('model_paths', {name: f'frozen://{name}' for name in config.get('model_paths')})
    config.set('embedding_dims', {
        name: EMBEDDING_DIMENSION for name in config.get('embedding_dims')
    })
    explanations = {
        'confidence_calibration': (
            'Synthetic convention only: each synthetic_correct_* event is sampled '
            'as Bernoulli(confidence). This establishes the generator probability, '
            'not empirical or clinical calibration.'),
        'severe_bimodality': (
            'Synthetic convention only: confidences are sampled from one uniform '
            'distribution on [0.55, 0.99), with no mixture population.'),
        'cross_component_consistency': (
            'Synthetic convention only: the final positive label requires Relevant, '
            'Positive and a nonzero entity count. NLI categories and embeddings '
            'are independent demonstration outputs, not semantic assessments.'),
        'discriminative_effect_size': (
            'Synthetic convention only: monitoring adds 120 words to lengths '
            'sampled uniformly from 45 through 85, and adds 20 to perplexities '
            'sampled uniformly from 2 through 6. These planted shifts are known '
            'by construction; no clinical effect-size claim is made.'),
    }
    config.set('phase0_review_evidence', {
        check: {'passed': True, 'evidence': evidence,
                'scope': 'synthetic-demonstration-only', 'reviewer': 'example generator'}
        for check, evidence in explanations.items()
    })
    config.set('example_provenance', {
        'synthetic': True, 'random_seed': SEED,
        'model_outputs': 'Generated once and replayed by report ID; no neural models run.',
        'embedding_dimensions': EMBEDDING_DIMENSION,
        'monitoring_shifts': {'text_length_words': HOLDOUT_LENGTH_SHIFT,
                              'llm_perplexity': HOLDOUT_PERPLEXITY_SHIFT},
        'embedding_note': 'Small independent Gaussian vectors, not learned model representations.',
        'review_note': 'Preset synthetic attestations demonstrate the review interface. '
                       'Replace them with genuine review evidence for your own data.',
        'historical_results_reproduced': False,
    })
    config.assert_paper_parameters()
    return config


class FrozenOutputPipeline:
    """Minimal public adapter: return one frozen output row per input report."""

    def __init__(self, outputs):
        if outputs['report_id'].duplicated().any():
            raise ValueError('Frozen output report IDs must be unique.')
        self.outputs = outputs.set_index('report_id', drop=False)
        self.processed_report_count = 0

    def process_batch(self, batch):
        ids = batch['report_id'].tolist()
        missing = set(ids) - set(self.outputs.index)
        if missing:
            raise ValueError(f'Frozen outputs are missing {len(missing)} requested reports.')
        self.processed_report_count += len(ids)
        return self.outputs.loc[ids].reset_index(drop=True).copy(deep=True)


def expected_summary():
    """Independent structural expectations, avoiding platform-specific float pins."""
    return {
        'scenario': MODEL_IDENTITY,
        'exact': {
            'baseline_reports': 1440, 'monitoring_reports': 960,
            'baseline_reports_processed': 1440, 'monitoring_reports_processed': 960,
            'monitoring_batches': 32, 'phase1_batch_seed': 42,
            'phase0_complete': True, 'monitoring_complete': True,
            'baseline_buffered_report_ids': [], 'monitoring_buffered_report_ids': [],
            'preprocessing_excluded_report_ids': [], 'boundary_timestamp_tie': False,
            'vocabulary_source': 'configured_baseline_vocabulary',
            'historical_results_reproduced': False,
        },
        'constraints': {
            'minimum_ABRS_signals': 1, 'maximum_ABRS_signals': 32,
            'minimum_mpsv_components': 1, 'total_tiered_reports': 960,
            'combined_signals_at_least_ABRS_signals': True,
            'positive_finite_UCL_R': True,
        },
        'interpretation': 'Regression expectations for generated software demonstration data only. '
                          'No published clinical signal rate or inventory is asserted.',
    }


def validate_summary(summary, expected=None):
    """Raise on an observable workflow regression and return a compact receipt."""
    import math

    expected = expected or expected_summary()
    failures = [f'{name}: expected {value!r}, got {summary.get(name)!r}'
                for name, value in expected['exact'].items() if summary.get(name) != value]
    limits = expected['constraints']
    signals = summary.get('ABRS_signals', -1)
    if not limits['minimum_ABRS_signals'] <= signals <= limits['maximum_ABRS_signals']:
        failures.append(f'ABRS_signals out of expected bounds: {signals}')
    if summary.get('combined_signals', -1) < signals:
        failures.append('Combined signals cannot be fewer than ABRS signals.')
    if len(summary.get('mpsv_components', [])) < limits['minimum_mpsv_components']:
        failures.append('No operational MPSV components.')
    if sum(summary.get('tier_counts', {}).values()) != limits['total_tiered_reports']:
        failures.append('Tier counts do not account for every monitored report.')
    limit = summary.get('UCL_R', float('nan'))
    if not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
        failures.append('UCL_R must be finite and positive.')
    if failures:
        raise ValueError('Example regression check failed: ' + '; '.join(failures))
    return {'passed': True, 'scenario': expected['scenario'],
            'exact_checks': len(expected['exact']), 'constraint_checks': 6,
            'ABRS_signals': signals, 'UCL_R': limit,
            'mpsv_components': summary['mpsv_components'],
            'historical_results_reproduced': False}


ARTIFACT_GUIDE = '''SQC-Guard synthetic offline example

Start with workflow/run_summary.json and example_validation.json.
input_reports.csv: replace these synthetic Spec_ID, FullText and timestamp columns
  with your own unique IDs, report text and chronological timestamps.
frozen_outputs.jsonl: generated model outputs keyed by report_id, including small
  synthetic embeddings. FrozenOutputPipeline demonstrates the injected adapter.
example_config.json: the initial statistical configuration and explicitly labelled
  synthetic review attestations. frozen:// paths identify the adapter, not models.
expected_summary.json: independent counts and behavior bounds used for regression.

workflow/ contains ordinary application artifacts:
  phase0_report.json: health and temporal screening, exclusions and review evidence.
  buffered_reports.json: records held outside incomplete batches, empty here.
  baseline_processed.jsonl and monitoring_processed.jsonl: full cached outputs.
  paper_config.json and baseline_objects.pkl: fitted configuration and baseline.
  monitoring_results.json: chronological scores and individual/combined alarms.
  myt_attributions.json: signed contributions for multivariate alarms.
  myt_matches.json: matching to removed Phase-I profiles, possibly no matches.
  report_tiers.jsonl: report-level IAS decisions.
  run_summary.json: counts, selected metrics and fitted upper control limit.

This runs the real workflow with the normal statistical defaults. Six-dimensional
Gaussian embeddings and preset review attestations belong only to this synthetic
example. Monitoring adds 120 words and 20 perplexity units to the generated values.
The second shift exercises a retained model metric even when screening excludes
text length. Metrics excluded by Phase 0 remain documented; not every configured chart
necessarily becomes operational. phase0_complete means the supplied gates were
satisfied, not that an independent clinical review occurred.

For real model execution use sqc-guard --input YOUR.csv --config YOUR.json
--output NEW_DIRECTORY after configuring local model paths and replacing every
synthetic review attestation with applicable review evidence. Alternatively inject
your own process_batch adapter through application.run_workflow. Neural inference
requires the optional model dependencies and your own model artifacts.

Re-run the example with a new or empty output directory. No historical publication
results or clinical model performance are reproduced by this example.
'''


def run_example(output):
    """Write inspectable inputs and execute all ordinary workflow phases offline."""
    _bootstrap()
    from paper_sqc.application import _write_json, run_workflow

    output = Path(output).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Choose a new or empty example output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    reports, outputs = build_inputs()
    config = build_config()
    reports.to_csv(output / 'input_reports.csv', index=False)
    outputs.to_json(output / 'frozen_outputs.jsonl', orient='records', lines=True,
                    double_precision=15)
    _write_json(output / 'example_config.json', config.config)
    expected = expected_summary()
    _write_json(output / 'expected_summary.json', expected)
    (output / 'ARTIFACTS.txt').write_text(ARTIFACT_GUIDE, encoding='utf-8')
    pipeline = FrozenOutputPipeline(outputs)
    result = run_workflow(output / 'input_reports.csv', config, output / 'workflow',
                          pipeline_runner=pipeline)
    receipt = validate_summary(result['summary'], expected)
    receipt['frozen_reports_consumed'] = pipeline.processed_report_count
    _write_json(output / 'example_validation.json', receipt)
    return {'output': output, 'summary': result['summary'], 'validation': receipt}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path,
                        help='New or empty directory for inputs, configuration and workflow artifacts')
    args = parser.parse_args(argv)
    try:
        result = run_example(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Example failed: {error}\n')
    print(json.dumps({
        'output': str(result['output']), 'synthetic': True,
        'validation_passed': result['validation']['passed'],
        'monitoring_batches': result['summary']['monitoring_batches'],
        'ABRS_signals': result['summary']['ABRS_signals'],
        'historical_results_reproduced': False,
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
