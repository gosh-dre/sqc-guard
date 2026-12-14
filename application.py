"""Callable paper-method workflow, with real pipeline execution and cached replay.

The accepted manuscript fixes the phase order and statistical methods. Its
historical models, clinical records and experiment configuration are unavailable;
this application does not claim to reproduce its numerical results.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MonitoringConfig
from .data import DataLoader
from .phase0 import Phase0Analyzer


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(_json_value(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _input_fingerprint(reports, config, runner):
    """Bind both phases to the same ordered inputs and inference settings.

    An external runner's model_identity must version its weights and code.
    Updating review evidence alone must still allow Phase 0 replay.
    """
    fields = ('model_paths', 'model_identity', 'embedding_dims', 'relevance_label_map',
              'positivity_label_map', 'nli_label_map', 'reports_per_batch_aim')
    payload = {name: config.get(name) for name in fields}
    if runner is None:
        payload['pipeline_sha256'] = hashlib.sha256(
            Path(__file__).with_name('pipeline.py').read_bytes()).hexdigest()
    else:
        payload['adapter'] = f'{type(runner).__module__}.{type(runner).__qualname__}'
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    columns = ['report_id', 'timestamp', 'raw_text', 'text', 'text_length', 'batch_id']
    for row in reports[columns].itertuples(index=False, name=None):
        digest.update(json.dumps(row, default=str).encode())
        digest.update(b'\n')
    return digest.hexdigest()


def _set_baseline_vocabulary(config, loader, baseline_reports):
    """Freeze an explicit reference vocabulary, or declare the baseline fallback."""
    supplied = config.get('baseline_vocabulary')
    previous = config.get_model_object('baseline_vocab')
    if supplied is not None:
        if not isinstance(supplied, list):
            raise ValueError('baseline_vocabulary must be a JSON list of tokens.')
        vocabulary, source = supplied, 'configured_baseline_vocabulary'
    elif previous is not None:
        if not isinstance(previous, (set, list, tuple)):
            raise ValueError('Persisted baseline_vocab must be a collection of tokens.')
        vocabulary, source = previous, 'persisted_baseline_vocab'
    else:
        vocabulary = loader.build_vocab_from_data(baseline_reports)
        source = 'baseline_period'
    if not vocabulary or any(not isinstance(word, str) or not word.strip() for word in vocabulary):
        raise ValueError('The reference vocabulary must contain nonempty string tokens.')
    config.set_model_object('baseline_vocab', set(vocabulary))
    loader.baseline_vocab = set(vocabulary)
    return source


def _read_cache(reports, cache_path, fingerprint, resume):
    """Validate existing cache files before changing any earlier run outputs."""
    manifest_path = cache_path.with_suffix('.manifest.json')
    if not cache_path.exists() and not manifest_path.exists():
        return pd.DataFrame(), hashlib.sha256()
    if not resume:
        raise FileExistsError('Output cache already exists. Use a new output directory or --resume.')
    if not manifest_path.is_file():
        raise ValueError('Missing cache manifest. Use a new output directory.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (not isinstance(manifest, dict) or manifest.get('input_sha256') != fingerprint
            or manifest.get('phase') != cache_path.stem
            or manifest.get('reports') != len(reports)):
        raise ValueError('Cached inputs or model settings differ. Use a new output directory.')
    if not cache_path.is_file():
        raise ValueError('Missing inference cache. Use a new output directory.')
    with cache_path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256')
    if digest.hexdigest() != manifest.get('cache_sha256'):
        raise ValueError('Partial cached batch or changed predictions. Use a new output directory.')
    try:
        cached = pd.read_json(cache_path, lines=True, dtype={'report_id': str}, precise_float=True)
    except ValueError:
        raise ValueError('Invalid inference cache. Use a new output directory.') from None
    if 'report_id' not in cached or cached['report_id'].duplicated().any():
        raise ValueError('Missing or duplicate cached report IDs.')
    if not cached['report_id'].isin(reports['report_id']).all():
        raise ValueError('Cache contains reports outside this phase.')
    if 'pipeline_error' in cached and cached['pipeline_error'].fillna(True).any():
        raise ValueError('Cached pipeline errors. Use a new output directory.')
    present = reports['report_id'].isin(cached['report_id'])
    if present.groupby(reports['batch_id']).nunique().gt(1).any():
        raise ValueError('Partial cached batch. Use a new output directory.')
    return cached, digest


def _process_reports(reports, runner, config, cache_path, cache, fingerprint):
    """Infer missing batches and replay complete batches in chronological order."""
    cached, digest = cache
    previous = config.get('incremental_results_file')
    config.set('incremental_results_file', None)
    # The application owns JSONL serialization, including embeddings needed to
    # refit and replay. The legacy runner's optional embedding omission is unsafe.
    pieces = []
    cached_ids = set(cached['report_id']) if not cached.empty else set()
    try:
        for batch_id, batch in reports.groupby('batch_id', sort=True):
            ids = set(batch['report_id'])
            present = ids & cached_ids
            if present:
                result = cached[cached['report_id'].isin(ids)].copy()
            else:
                result = runner.process_batch(batch.copy())
                if result is None or result.empty:
                    raise ValueError(f'Pipeline returned no reports for batch {batch_id}.')
                if 'report_id' not in result:
                    raise ValueError('Pipeline result has no report IDs.')
                result = result.copy()
                result['report_id'] = result['report_id'].astype(str)
                if result['report_id'].duplicated().any() or set(result['report_id']) != ids:
                    raise ValueError(f'Pipeline changed report membership in batch {batch_id}.')
                if 'pipeline_error' in result and result['pipeline_error'].fillna(True).any():
                    raise ValueError(f'Pipeline marked failed outputs in batch {batch_id}.')
            # Restore the input fields for both new predictions and cached rows.
            inputs = batch.set_index('report_id')
            for field in ('timestamp', 'text', 'text_length', 'raw_text', 'batch_id'):
                result[field] = result['report_id'].map(inputs[field])
            if not present:
                lines = ''.join(json.dumps(_json_value(row), allow_nan=False) + '\n'
                                for row in result.to_dict(orient='records'))
                payload = lines.encode('utf-8')
                with cache_path.open('ab') as stream:
                    stream.write(payload)
                # Checkpoint only whole batches. Continue hashing verified bytes
                # on resume rather than re-reading the growing file each time.
                digest.update(payload)
                _write_json(cache_path.with_suffix('.manifest.json'), {
                    'input_sha256': fingerprint, 'phase': cache_path.stem,
                    'reports': len(reports), 'model_identity': config.get('model_identity'),
                    'cache_sha256': digest.hexdigest()})
            result = batch[['report_id']].merge(result, on='report_id', how='left', validate='one_to_one')
            for column in ('embeddings_rel', 'embeddings_ner', 'embeddings_pos', 'embeddings_nli'):
                if column in result:
                    result[column] = result[column].map(lambda x: np.asarray(x) if isinstance(x, list) else x)
            pieces.append(result)
    finally:
        config.set('incremental_results_file', previous)
    return pd.concat(pieces, ignore_index=True)


def run_workflow(data, config, output_dir, *, pipeline_runner=None,
                 id_col='Spec_ID', text_col='FullText', timestamp_col='timestamp',
                 resume=False, make_plots=False):
    """Execute Phase0/I/II and return in-memory results plus persisted evidence.

    `pipeline_runner` is an optional injection point for frozen model outputs in
    tests. Omitting it instantiates the original real PipelineRunner.
    """
    from .metrics import MetricCalculator
    from .monitoring import SQCAnalyzer
    from .attribution import MYTDecomposition
    from .actions import ActionStrategist

    config.assert_paper_parameters()
    identity = config.get('model_identity')
    if resume and (not isinstance(identity, str) or not identity.strip()
                   or identity.strip().upper() == 'REPLACE_WITH_MODEL_VERSION_OR_DIGEST'):
        raise ValueError('Cache resume requires a real model_identity in configuration.')
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config.set('output_dir', str(output))
    config.set('plots_dir', str(output / 'plots'))
    config.set('baseline_objects_file', str(output / 'baseline_objects.pkl'))
    # Config and its fitted baseline are saved together in the selected output.
    config.config_file = str(output / 'paper_config.json')
    loader = DataLoader(config)
    prepared = loader.load_and_preprocess_data(data, id_col=id_col, text_col=text_col,
                                               timestamp_col=timestamp_col)
    baseline_reports, monitoring_reports = loader.split_periods(prepared)
    baseline_input = loader.assign_batches(baseline_reports, 'timestamp', phase='phase0')
    monitoring_input = loader.assign_batches(monitoring_reports, 'timestamp', phase='phase2')
    baseline_buffer = baseline_input.attrs.get('buffered_report_ids', [])
    monitoring_buffer = monitoring_input.attrs.get('buffered_report_ids', [])
    fingerprint = _input_fingerprint(prepared, config, pipeline_runner)
    baseline_path = output / 'baseline_processed.jsonl'
    monitoring_path = output / 'monitoring_processed.jsonl'
    baseline_cache = _read_cache(baseline_input, baseline_path, fingerprint, resume)
    monitoring_cache = _read_cache(monitoring_input, monitoring_path, fingerprint, resume)
    _write_json(output / 'buffered_reports.json', {
        'baseline_report_ids': baseline_buffer, 'monitoring_report_ids': monitoring_buffer,
        'preprocessing_excluded_report_ids': prepared.attrs.get('preprocessing_excluded_report_ids', []),
        'reason': 'Incomplete fixed-size batches are held out, never merged or moved across periods.',
    })
    vocabulary_source = _set_baseline_vocabulary(config, loader, baseline_input)
    if pipeline_runner is None:
        from .pipeline import PipelineRunner
        pipeline_runner = PipelineRunner(config)
    pipeline_runner.config = config
    baseline_processed = _process_reports(baseline_input, pipeline_runner, config,
                                          baseline_path, baseline_cache, fingerprint)
    del baseline_cache
    phase0 = Phase0Analyzer(config)
    phase0_report = phase0.analyze(baseline_processed)
    _write_json(output / 'phase0_report.json', phase0_report)
    phase0.require_review(phase0_report)

    phase1_input = loader.assign_batches(baseline_processed, 'timestamp', phase='phase1')
    analyzer = SQCAnalyzer(config)
    analyzer.perform_phase1_analysis(
        phase1_input, save_results=False,
        max_stability_iterations=config.get('phase1_max_iterations', 5))
    if config.get_model_object('S_0') is None or config.get_model_object('UCL_R') is None:
        raise ValueError('Phase-I fitting did not establish a valid locked baseline.')
    config.save()
    monitoring_processed = _process_reports(monitoring_input, pipeline_runner, config,
                                            monitoring_path, monitoring_cache, fingerprint)
    del monitoring_cache
    monitor = SQCAnalyzer(config)
    monitor.reset_ewma_states()
    monitor.reset_cusum_states()
    calculator = MetricCalculator(config)
    strategist = ActionStrategist(config)
    decomposer = MYTDecomposition(config)
    monitoring_results, reports_with_tiers, attributions = [], [], {}
    for batch_id, batch in monitoring_processed.groupby('batch_id', sort=True):
        result = monitor.monitor_batch(batch, calculator)
        monitoring_results.append(result)
        tiers = strategist.stratify_batch(batch, result['ABRS'])
        reports_with_tiers.append(tiers)
        # A univariate-only alarm does not imply an ABRS decomposition alarm.
        if result.get('Signal_ABRS', False):
            score_squared, contributions = decomposer.decompose(result['S_t'])
            attributions[int(batch_id)] = {'ABRS_squared': score_squared, 'contributions': contributions}
    results = pd.DataFrame(monitoring_results)
    tiered = pd.concat(reports_with_tiers, ignore_index=True)
    from .evaluation import match_attribution_profiles
    removed_states = config.get_model_object('phase1_removed_mpsv_states')
    removed_profiles = {}
    if isinstance(removed_states, pd.DataFrame):
        for batch_id, state in removed_states.iterrows():
            _, contributions = decomposer.decompose(state.to_numpy(dtype=float))
            removed_profiles[int(batch_id)] = contributions
    matches = {
        'interpretation': 'Removed Phase-I states replayed under the final locked baseline; top-three contributor convention is an implementation choice.',
        'phase1_profiles': removed_profiles,
        'phase2_matches': {batch_id: match_attribution_profiles(
            entry['contributions'], removed_profiles, top_k=3)
            for batch_id, entry in list(attributions.items())[:5]},
    }
    _write_json(output / 'myt_matches.json', matches)
    _write_json(output / 'monitoring_results.json', results.to_dict(orient='records'))
    _write_json(output / 'myt_attributions.json', attributions)
    # The cache is inference-only. Enriched results are a separate replayable artifact.
    (output / 'report_tiers.jsonl').write_text(''.join(
        json.dumps(_json_value(row), allow_nan=False) + '\n'
        for row in tiered[['report_id', 'timestamp', 'batch_id', 'ias_tier']].to_dict(orient='records')))
    summary = {
        'method_reference': '10.1007/978-3-032-37682-4_15',
        'baseline_reports': len(baseline_reports), 'monitoring_reports': len(monitoring_reports),
        'preprocessing_excluded_report_ids': prepared.attrs.get('preprocessing_excluded_report_ids', []),
        'baseline_end': baseline_reports['timestamp'].max(),
        'monitoring_start': monitoring_reports['timestamp'].min(),
        'boundary_timestamp_tie': bool(baseline_reports['timestamp'].max() == monitoring_reports['timestamp'].min()),
        'phase0_complete': phase0_report['complete'],
        'phase0_excluded_metrics': phase0_report['excluded_metrics'],
        'vocabulary_source': vocabulary_source,
        'vocabulary_note': ('Vocabulary was built from baseline-period reports only; baseline OOV is consequently zero and cannot enter MPSV.'
                            if vocabulary_source == 'baseline_period' else
                            'The supplied reference vocabulary is frozen across baseline and monitoring periods.'),
        'phase1_batch_seed': config.get('random_seed', 42),
        'batch_remainder_policy': config.get('batch_remainder_policy', 'buffer'),
        'baseline_reports_processed': len(baseline_input),
        'monitoring_reports_processed': len(monitoring_input),
        'baseline_buffered_report_ids': baseline_buffer,
        'monitoring_buffered_report_ids': monitoring_buffer,
        'mpsv_components': config.get('mpsv_components'),
        'UCL_R': config.get_model_object('UCL_R'),
        'monitoring_batches': len(results),
        'ABRS_signals': int(results['Signal_ABRS'].sum()),
        'combined_signals': int(results['Signal_SQCGuard'].sum()),
        'monitoring_complete': bool(results['monitoring_complete'].all()),
        'tier_counts': tiered['ias_tier'].value_counts().sort_index().to_dict(),
        'historical_results_reproduced': False,
        'interpretation': 'Accepted-paper methods with recorded implementation choices; historical experiment artifacts unavailable.',
    }
    _write_json(output / 'run_summary.json', summary)
    if make_plots:
        from .plotting import Plotter
        plotter = Plotter(config)
        plotter.plots_dir = str(output / 'plots')
        Path(plotter.plots_dir).mkdir(parents=True, exist_ok=True)
        plotter.plot_abrs_chart(results)
        plotter.plot_ias_summary(tiered)
        for batch_id, entry in attributions.items():
            plotter.plot_myt_contributions(entry['contributions'], f'MYT Batch {batch_id}')
            default_path = Path(plotter.plots_dir) / 'myt_decomp.html'
            if default_path.exists():
                default_path.replace(Path(plotter.plots_dir) / f'myt_batch_{batch_id}.html')
    return {'summary': summary, 'phase0': phase0_report, 'phase1': phase1_input,
            'monitoring': results, 'reports': tiered, 'attributions': attributions,
            'attribution_matches': matches}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='CSV, TSV or XLSX with report IDs, text and timestamps')
    parser.add_argument('--output', required=True, type=Path, help='Directory for config, baseline and result artifacts')
    parser.add_argument('--config', type=Path, help='Optional explicit configuration JSON')
    parser.add_argument('--id-column', default='Spec_ID')
    parser.add_argument('--text-column', default='FullText')
    parser.add_argument('--timestamp-column', default='timestamp')
    parser.add_argument('--resume', action='store_true', help='Reuse matching cached inference; requires model_identity')
    parser.add_argument('--plots', action='store_true', help='Render optional Plotly charts after monitoring')
    args = parser.parse_args(argv)
    if args.config is not None and not args.config.is_file():
        parser.error('--config must name an existing configuration file')
    config = MonitoringConfig(str(args.config or args.output / 'paper_config.json'))
    result = run_workflow(args.input, config, args.output, id_col=args.id_column,
                          text_col=args.text_column, timestamp_col=args.timestamp_column,
                          resume=args.resume, make_plots=args.plots)
    # Detailed report identifiers belong in the protected output directory.
    fields = ('baseline_reports_processed', 'monitoring_reports_processed',
              'monitoring_batches', 'phase0_complete', 'monitoring_complete',
              'UCL_R', 'ABRS_signals', 'combined_signals', 'tier_counts')
    print(json.dumps(_json_value({key: result['summary'][key] for key in fields}), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
