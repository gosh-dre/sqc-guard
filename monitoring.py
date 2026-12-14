"""Paper-method Phase-I fitting and locked Phase-II surveillance.

All selected MPSV coordinates are EWMA-smoothed. Both phases start the
recurrence at the retained raw component means. The reference centroid and
Ledoit-Wolf covariance are fitted to the resulting Phase-I smoothed states.
The detailed paper's univariate 3-sigma refinement rule takes precedence over
its less specific description of multivariate refinement in the abstract.
"""
from math import sqrt

import numpy as np
import pandas as pd
from scipy.stats import f
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .constants import get_const
from .diagnostics import select_uncorrelated_metrics
from .metrics import MetricCalculator


class SQCAnalyzer:
    def __init__(self, config):
        self.config = config
        self.ewma_states = {}
        self.chart_ewma_states = {}
        self.cusum_states = {}
        self.flagged_unstable_batches = set()

    def _lambda(self):
        value = float(self.config.get('ewma_lambda', 0.1))
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError('ewma_lambda must be finite and in (0, 1].')
        return value

    @staticmethod
    def empirical_ucl(distances, alpha=0.0027):
        """The empirical percentile, with no theoretical replacement or floor."""
        values = np.asarray(distances, dtype=float)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError('Control-limit distances must be a nonempty finite vector.')
        if (values < 0).any() or not np.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError('Distances must be nonnegative and alpha must be in (0, 1).')
        return float(np.percentile(values, 100 * (1 - alpha)))

    @staticmethod
    def _distance(vector, centre, precision):
        vector, centre = np.asarray(vector, dtype=float), np.asarray(centre, dtype=float)
        precision = np.asarray(precision, dtype=float)
        if (vector.ndim != 1 or vector.shape != centre.shape or not len(vector)
                or precision.shape != (len(vector), len(vector))):
            raise ValueError('MPSV, baseline and precision dimensions do not match.')
        if not all(np.isfinite(x).all() for x in (vector, centre, precision)):
            raise ValueError('MPSV and baseline parameters must be finite.')
        if not np.allclose(precision, precision.T) or np.linalg.eigvalsh(precision).min() <= 0:
            raise ValueError('Baseline precision must be symmetric positive definite.')
        delta = vector - centre
        squared = float(delta @ precision @ delta)
        if squared < -1e-10:
            raise ValueError('A negative squared Mahalanobis distance is invalid.')
        return sqrt(max(0.0, squared))

    def _smooth(self, frame, initial):
        """Apply the same recurrence used by prospective monitoring."""
        state = np.asarray(initial, dtype=float).copy()
        output = []
        weight = self._lambda()
        for row in np.asarray(frame, dtype=float):
            state = weight * row + (1 - weight) * state
            output.append(state.copy())
        return pd.DataFrame(output, index=frame.index, columns=frame.columns)

    def _source_for(self, component):
        explicit = self.config.get('mpsv_source_map', {})
        if component in explicit:
            return explicit[component]
        configs = self.config.get('monitoring_metric_configs', {})
        return next((name for name, cfg in configs.items()
                     if cfg.get('ewma_key') == component), component)

    def _phase0_excluded(self, component, source):
        excluded = set(self.config.get('phase0_excluded_metrics', []))
        base = source.rsplit('_', 1)[0] if source.endswith(('_mean', '_range')) else source
        configs = self.config.get('monitoring_metric_configs', {})
        alias = configs.get(source, {}).get('ewma_key')
        return bool({component, source, base, alias} & excluded)

    def _validate_baseline_contract(self):
        contract = self.config.get_model_object('baseline_contract')
        if not isinstance(contract, dict):
            raise ValueError('A saved paper-method baseline contract is required.')
        components = self.config.get_model_object('mpsv_components')
        sources = self.config.get_model_object('mpsv_source_map')
        if (self._lambda() != contract.get('ewma_lambda')
                or components != contract.get('mpsv_components')
                or self.config.get('mpsv_components') != contract.get('mpsv_components')
                or sources != contract.get('mpsv_source_map')):
            raise ValueError('The locked baseline lambda, selected order or source mapping changed; refit explicitly.')
        if {name: self._source_for(name) for name in components} != sources:
            raise ValueError('The configured metric source mapping changed after baseline fitting.')
        return contract

    def _calc_cusum_limits(self, metric_key, data_series, target_value=None):
        return self._calc_individual_limits(metric_key, 'CUSUM', data_series,
                                            target_value=target_value)

    def _calc_individual_limits(self, metric_key, chart_subtype, data_series,
                                range_series=None, subgroup_size=None, *,
                                batch_sizes=None, target_value=None, successes=None):
        """Store chart limits together with their validity and source coordinate.

        Invalid normal approximations remain diagnostic records. They cannot
        enter the MPSV or produce an operational univariate alarm.
        """
        cfg = self.config.get('monitoring_metric_configs', {}).get(metric_key, {})
        subtype = chart_subtype
        chart_type = cfg.get('chart_type', subtype)
        source = metric_key
        if subtype in ('xbar', 'R'):
            source = metric_key + ('_mean' if subtype == 'xbar' else '_range')
        key = cfg.get('ewma_key', metric_key) if subtype == 'EWMA' else f'{metric_key}_{subtype}'
        if subtype == 'CUSUM':
            key = f'{metric_key}_cusum'
        params = dict(CL=np.nan, UCL=np.nan, LCL=np.nan, valid=False,
                      diagnostic_only=False, reason='', metric=metric_key,
                      source_metric=source, chart_type=subtype,
                      denominator_key=cfg.get('denominator_key', 'batch_size'))
        series = pd.to_numeric(pd.Series(data_series), errors='coerce')
        values = series.to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all():
            params['reason'] = 'Missing or nonfinite baseline observations.'
            self.config.set_chart_param(key, params)
            return params
        centre = float(values.mean())
        sizes = np.asarray(batch_sizes if batch_sizes is not None else
                           np.full(len(values), subgroup_size or self.config.get('reports_per_batch_aim', 30)),
                           dtype=float)
        if sizes.shape != values.shape or not np.isfinite(sizes).all() or (sizes <= 0).any():
            raise ValueError('Every batch needs a finite, positive sample size.')
        params.update(CL=centre, valid=True, baseline_batch_sizes=sizes.tolist())
        n = int(subgroup_size or self.config.get('reports_per_batch_aim', 30))
        if subtype == 'p':
            if ((values < 0) | (values > 1)).any():
                params.update(valid=False, reason='Proportions must be in [0, 1].')
            else:
                p = float(np.average(values, weights=sizes))
                if successes is not None:
                    counts = np.asarray(successes, dtype=float)
                    if (counts.shape != values.shape or not np.isfinite(counts).all()
                            or (counts < 0).any() or (counts > sizes).any()
                            or not np.allclose(counts / sizes, values)):
                        raise ValueError('Proportion counts must match the supplied rates and exposures.')
                    p = float(counts.sum() / sizes.sum())
                avg_n = float(sizes.mean())
                width = 3 * sqrt(p * (1 - p) / avg_n)
                params.update(CL=p, UCL=min(1.0, p + width), LCL=max(0.0, p - width),
                              pooled_proportion=p)
                if ((sizes * p < 5) | (sizes * (1 - p) < 5)).any():
                    params.update(valid=False, reason='p-chart requires n*p and n*(1-p) >= 5 for every batch.')
        elif subtype in ('c', 'u'):
            if (values < 0).any():
                params.update(valid=False, reason='Event counts/rates must be nonnegative.')
            elif subtype == 'c':
                width = 3 * sqrt(centre)
                params.update(UCL=centre + width, LCL=max(0.0, centre - width))
                if centre < 5:
                    params.update(valid=False, reason='c-chart requires mean batch event count >= 5.')
                if not np.all(sizes == sizes[0]):
                    params.update(valid=False, reason='c-chart requires equal batch exposure; use a u-chart for unequal exposure.')
            else:
                rate = float(np.average(values, weights=sizes))
                width = 3 * sqrt(rate / float(sizes.mean()))
                params.update(CL=rate, UCL=rate + width, LCL=max(0.0, rate - width), pooled_rate=rate)
                if (sizes * rate < 5).any():
                    params.update(valid=False, reason='u-chart requires expected batch event count >= 5.')
        elif subtype in ('xbar', 'R'):
            if not np.all(sizes == n):
                params.update(valid=False, reason='Xbar-R constants require equal subgroup sizes matching n.')
            if subtype == 'xbar':
                ranges = np.asarray(range_series, dtype=float)
                constant = get_const('A2', n)
                if ranges.shape != values.shape or not np.isfinite(ranges).all() or (ranges < 0).any() or constant is None:
                    params.update(valid=False, reason='Valid subgroup ranges and an A2 constant are required.')
                else:
                    width = constant * float(ranges.mean())
                    params.update(UCL=centre + width, LCL=centre - width)
            else:
                d3, d4 = get_const('D3', n), get_const('D4', n)
                if (values < 0).any() or d3 is None or d4 is None:
                    params.update(valid=False, reason='Nonnegative ranges and D3/D4 constants are required.')
                else:
                    params.update(UCL=d4 * centre, LCL=d3 * centre)
        elif subtype in ('EWMA', 'CUSUM'):
            if len(values) < 2:
                params.update(valid=False, reason='At least two observations are required for dispersion.')
            else:
                sigma = float(np.std(values, ddof=1))
                if sigma <= 0:
                    params.update(valid=False, reason='Zero baseline dispersion.')
                elif subtype == 'EWMA':
                    width = 3 * sigma * sqrt(self._lambda() / (2 - self._lambda()))
                    params.update(UCL=centre + width, LCL=centre - width, sigma=sigma)
                else:
                    target = centre if target_value is None else float(target_value)
                    params.update(target=target, k=0.5 * sigma, h=4 * sigma,
                                  UCL=target + 4 * sigma, LCL=target - 4 * sigma)
        elif subtype == 'S':
            c4 = get_const('c4', n)
            if c4 is None or c4 <= 0 or (values < 0).any():
                params.update(valid=False, reason='Nonnegative deviations and a c4 constant are required.')
            else:
                delta = 3 * sqrt(1 - c4 ** 2) / c4
                params.update(UCL=(1 + delta) * centre, LCL=max(0.0, 1 - delta) * centre)
        elif subtype == 'T2':
            dimensions = cfg.get('dimensions')
            count = len(values)
            if dimensions is None or not 0 < int(dimensions) < count - 1:
                params.update(valid=False, reason='T2 needs an explicit dimension and more baseline batches than dimension+1.')
            else:
                dimensions = int(dimensions)
                limit = dimensions * (count ** 2 - 1) / (count * (count - dimensions))
                limit *= f.ppf(1 - float(self.config.get('sqc_alpha', 0.0027)), dimensions, count - dimensions)
                params.update(UCL=float(limit), LCL=0.0)
        else:
            params.update(valid=False, reason=f'Unsupported chart type: {chart_type}.')
        params['diagnostic_only'] = not params['valid'] or self._phase0_excluded(metric_key, source)
        if self._phase0_excluded(metric_key, source):
            params['reason'] = (params['reason'] + ' Excluded by Phase 0.').strip()
        self.config.set_chart_param(key, params)
        return params

    def _fit_charts(self, stats):
        self.config.set('chart_params', {})
        sizes = stats['batch_size'].to_numpy(dtype=float)
        for metric, cfg in self.config.get('monitoring_metric_configs', {}).items():
            kind = cfg.get('chart_type')
            if not kind:
                continue
            if kind == 'xbar_R':
                mean_key, range_key = f'{metric}_mean', f'{metric}_range'
                means = stats[mean_key] if mean_key in stats else pd.Series(dtype=float)
                ranges = stats[range_key] if range_key in stats else pd.Series(dtype=float)
                self._calc_individual_limits(metric, 'xbar', means, ranges, batch_sizes=sizes if len(means) else None)
                self._calc_individual_limits(metric, 'R', ranges, batch_sizes=sizes if len(ranges) else None)
            else:
                values = stats[metric] if metric in stats else pd.Series(dtype=float)
                metric_sizes = sizes
                successes = None
                if kind == 'p' and cfg.get('denominator_key'):
                    exposure_key = cfg['denominator_key']
                    success_key = cfg.get('successes_key')
                    if exposure_key not in stats or (success_key and success_key not in stats):
                        values = pd.Series(dtype=float)
                    else:
                        metric_sizes = stats[exposure_key].to_numpy(dtype=float)
                        if not np.isfinite(metric_sizes).all() or (metric_sizes <= 0).any():
                            values = pd.Series(dtype=float)
                        if success_key:
                            successes = stats[success_key].to_numpy(dtype=float)
                self._calc_individual_limits(metric, kind, values,
                    batch_sizes=metric_sizes if len(values) else None,
                    successes=successes if len(values) else None)

    def _chart_values(self, stats, params):
        source = params['source_metric']
        if source not in stats:
            return pd.Series(np.nan, index=stats.index)
        values = stats[source].astype(float)
        if params['chart_type'] == 'EWMA':
            return self._smooth(values.to_frame(), [params['CL']])[source]
        return values

    @staticmethod
    def _limits_for_size(params, size):
        if params['chart_type'] == 'p':
            p = params['CL']
            width = 3 * sqrt(p * (1 - p) / size)
            return max(0.0, p - width), min(1.0, p + width)
        if params['chart_type'] == 'u':
            width = 3 * sqrt(params['CL'] / size)
            return max(0.0, params['CL'] - width), params['CL'] + width
        return params['LCL'], params['UCL']

    def _check_stability(self, batch_stats_df):
        unstable = set()
        for params in self.config.get('chart_params', {}).values():
            if not params.get('valid') or params.get('diagnostic_only'):
                continue
            values = self._chart_values(batch_stats_df, params)
            if params['chart_type'] == 'CUSUM':
                high = low = 0.0
                for batch_id, value in values.items():
                    high = max(0.0, high + value - params['target'] - params['k'])
                    low = max(0.0, low - value + params['target'] - params['k'])
                    if high > params['h'] or low > params['h']:
                        unstable.add(batch_id)
            else:
                for batch_id, value in values.items():
                    exposure_key = params.get('denominator_key', 'batch_size')
                    lower, upper = self._limits_for_size(params, float(batch_stats_df.at[batch_id, exposure_key]))
                    if np.isfinite(value) and (value < lower or value > upper):
                        unstable.add(batch_id)
        return list(unstable)

    def _candidate_states(self, stats):
        configs = self.config.get('monitoring_metric_configs', {})
        candidates = self.config.get('mpsv_candidates')
        if candidates is None:
            candidates = [name for name, cfg in configs.items() if cfg.get('in_mpsv', False)]
        if not candidates:
            raise ValueError('No MPSV candidates are configured.')
        sources, excluded = {}, {}
        chart_params = list(self.config.get('chart_params', {}).values())
        raw = pd.DataFrame(index=stats.index)
        for component in dict.fromkeys(candidates):
            source = self._source_for(component)
            related = [p for p in chart_params if p.get('source_metric') == source]
            if self._phase0_excluded(component, source):
                excluded[component] = 'Excluded by Phase 0.'
            elif any(not p.get('valid') for p in related):
                excluded[component] = 'Chart assumptions failed: ' + '; '.join(p['reason'] for p in related if not p.get('valid'))
            elif source not in stats:
                excluded[component] = f'Missing source metric {source}.'
            elif not np.isfinite(stats[source].to_numpy(dtype=float)).all():
                excluded[component] = 'Source contains nonfinite baseline values.'
            elif stats[source].std(ddof=0) <= 0:
                excluded[component] = 'Source has zero baseline variance.'
            else:
                sources[component] = source
                raw[component] = stats[source].astype(float)
        if raw.empty:
            self.config.set('mpsv_exclusions', excluded)
            raise ValueError('No eligible, finite, varying MPSV components remain.')
        initial = raw.mean(axis=0)
        smooth = self._smooth(raw, initial.to_numpy())
        selected = select_uncorrelated_metrics(smooth, list(smooth.columns),
                    float(self.config.get('correlation_threshold', 0.85)))
        for name in smooth.columns:
            if name not in selected:
                excluded[name] = 'Removed by pairwise correlation screening.'
        if not selected:
            raise ValueError('Correlation screening left no MPSV components.')
        self.config.set('mpsv_exclusions', excluded)
        return smooth[selected], initial[selected], {k: sources[k] for k in selected}

    def fit_batch_statistics(self, batch_stats, save_results=False, max_stability_iterations=5,
                             report_data=None):
        """Fit from explicit per-batch metrics, useful for reproducible experiments.

        The frame must contain batch_size; batch_id may be its index or a column.
        Failure clears the operational baseline, rather than retaining stale fits.
        """
        objects = self.config.get('model_objects', {})
        for key in ('S_0', 'Sigma_shrunk_inv', 'UCL_R', 'mpsv_components', 'ewma_initial_values',
                    'phase1_ABRS_values', 'phase1_stable_batch_ids', 'mpsv_source_map',
                    'baseline_contract', 'phase1_removed_mpsv_states'):
            objects.pop(key, None)
        self.ewma_states = {}
        self.config.set('chart_params', {})
        stats = batch_stats.copy()
        if 'batch_id' in stats:
            stats = stats.set_index('batch_id')
        if stats.empty or not stats.index.is_unique or stats.index.hasnans:
            raise ValueError('Phase I needs nonempty, unique, nonmissing batch IDs.')
        if ('batch_size' not in stats or not np.isfinite(stats['batch_size']).all()
                or (stats['batch_size'] < 30).any()
                or (stats['batch_size'] != np.floor(stats['batch_size'])).any()):
            raise ValueError('Phase I requires actual integer batch sizes of at least 30 reports.')
        minimum = max(2, int(self.config.get('phase1_min_stable_batches', 20)))
        passes = int(max_stability_iterations)
        if not 1 <= passes <= 5:
            raise ValueError('Phase-I refinement permits between one and five passes.')
        self.flagged_unstable_batches = set()
        stable = stats.copy()
        converged = False
        for iteration in range(passes):
            if len(stable) < minimum:
                raise ValueError(f'Insufficient stable Phase-I batches: {len(stable)} < {minimum}.')
            self._fit_charts(stable)
            unstable = self._check_stability(stable)
            if not unstable:
                converged = True
                break
            self.flagged_unstable_batches.update(unstable)
            stable = stable.drop(index=unstable)
        self.config.set('phase1_refinement_passes', iteration + 1)
        self.config.set('phase1_removed_batch_ids', list(self.flagged_unstable_batches))
        if not converged:
            raise ValueError('Phase-I refinement did not converge within the permitted passes.')
        states, initial, sources = self._candidate_states(stable)
        covariance = LedoitWolf(assume_centered=False).fit(states.to_numpy())
        centre = states.mean(axis=0).to_numpy()
        precision = covariance.precision_
        if (not np.isfinite(covariance.covariance_).all()
                or np.linalg.eigvalsh(covariance.covariance_).min() <= 0):
            raise ValueError('The fitted baseline covariance is singular or nonfinite.')
        distances = [self._distance(row, centre, precision) for row in states.to_numpy()]
        limit = self.empirical_ucl(distances, float(self.config.get('sqc_alpha', 0.0027)))
        threshold = float(self.config.get('nli_confidence_threshold_high', 0.9))
        if report_data is not None and {'batch_id', 'nli_pred', 'nli_conf'} <= set(report_data):
            confidence = report_data.loc[report_data['batch_id'].isin(stable.index)
                         & report_data['nli_pred'].eq('Entailment'), 'nli_conf']
            confidence = pd.to_numeric(confidence, errors='coerce').dropna()
            if len(confidence):
                if not np.isfinite(confidence).all() or not confidence.between(0, 1).all():
                    raise ValueError('Entailment confidences must be finite probabilities.')
                threshold = float(confidence.quantile(0.9))
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('The entailment confidence threshold must be a probability.')
        all_raw = pd.DataFrame({name: stats[source].astype(float) for name, source in sources.items()},
                               index=stats.index)
        if not np.isfinite(all_raw.to_numpy()).all():
            raise ValueError('Cannot replay removed batches with missing selected coordinates.')
        replayed = self._smooth(all_raw, initial.to_numpy())
        removed_states = replayed.loc[replayed.index.isin(self.flagged_unstable_batches)].copy()
        baseline = dict(S_0=centre, Sigma_shrunk_inv=precision,
                        Sigma_shrunk=covariance.covariance_, UCL_R=limit,
                        mpsv_components=list(states.columns), mpsv_source_map=sources,
                        ewma_initial_values=initial.to_numpy(),
                        phase1_ABRS_values=distances, phase1_stable_batch_ids=list(stable.index),
                        phase1_mpsv_states=states, NLI_Th_Conf_High=threshold,
                        phase1_removed_mpsv_states=removed_states,
                        phase1_removed_mpsv_interpretation=(
                            'Diagnostic counterfactual: replay all original Phase-I batches '
                            'in their supplied order using final selected coordinates, final raw-mean '
                            'EWMA initial state, and the final fitted baseline. Not the original removal score.'),
                        baseline_contract=dict(ewma_lambda=self._lambda(),
                            mpsv_components=list(states.columns), mpsv_source_map=dict(sources),
                            ewma_initialization='retained raw component means; both phases',
                            reference_fit='centroid and Ledoit-Wolf covariance of smoothed Phase-I states'),
                        flagged_unstable_batches=list(self.flagged_unstable_batches))
        for key, value in baseline.items():
            self.config.set_model_object(key, value)
        self.config.set('mpsv_components', list(states.columns))
        self.config.set('phase1_stable_batches_count', len(stable))
        self.reset_ewma_states()
        self.reset_cusum_states()
        if save_results:
            self.config.save()
        return stable

    def _get_all_phase1_embeddings(self, data, key):
        column = f'embeddings_{key}'
        if column not in data:
            return None
        arrays = [np.asarray(value, dtype=float) for value in data[column]]
        if not arrays or any(a.ndim != 1 or not len(a) or not np.isfinite(a).all() for a in arrays):
            raise ValueError(f'Invalid embeddings in {column}.')
        if len({a.shape for a in arrays}) != 1:
            raise ValueError(f'Inconsistent embedding dimensions in {column}.')
        return np.vstack(arrays)

    def _prepare_embeddings(self, reports):
        configs = self.config.get('monitoring_metric_configs', {})
        scalers, pcas, means, precisions = {}, {}, {}, {}
        for suffix in ('rel', 'ner', 'pos', 'nli'):
            key = f'emb_{suffix}'
            related = [name for name in configs if name.endswith(key)]
            if not related:
                continue
            values = self._get_all_phase1_embeddings(reports, suffix)
            if values is None or len(values) < 2:
                continue
            if any(name.startswith('pca_pc') for name in related):
                scaler = StandardScaler().fit(values)
                scalers[key] = scaler
                count = min(int(self.config.get('pca_components', 5)), *values.shape)
                pcas[key] = PCA(n_components=count).fit(scaler.transform(values))
            if f'T2_{key}' in related:
                fit = LedoitWolf().fit(values)
                if np.linalg.eigvalsh(fit.covariance_).min() <= 0:
                    continue
                means[key], precisions[key] = values.mean(axis=0), fit.precision_
        for key, value in [('scalers', scalers), ('pcas', pcas), ('global_means', means), ('inv_covs', precisions)]:
            self.config.set_model_object(key, value)

    def perform_phase1_analysis(self, phase1_processed_data, save_results=True, max_stability_iterations=5):
        if phase1_processed_data.empty or 'batch_id' not in phase1_processed_data or phase1_processed_data['batch_id'].isna().any():
            raise ValueError('Phase I requires nonempty reports with valid batch IDs.')
        self._prepare_embeddings(phase1_processed_data)
        calculator = MetricCalculator(self.config, is_phase1_initial_calc=False)
        rows = []
        for batch_id, reports in phase1_processed_data.groupby('batch_id', sort=True):
            row = dict(calculator.calculate_batch_metrics(reports))
            row.update(batch_id=batch_id, batch_size=len(reports))
            rows.append(row)
        return self.fit_batch_statistics(pd.DataFrame(rows), save_results,
                                         max_stability_iterations, phase1_processed_data)

    def reset_ewma_states(self):
        components = self.config.get_model_object('mpsv_components')
        initial = self.config.get_model_object('ewma_initial_values')
        if not components or initial is None:
            self.ewma_states = {}
            self.chart_ewma_states = {}
            return
        self._validate_baseline_contract()
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (len(components),) or not np.isfinite(initial).all():
            raise ValueError('A valid saved EWMA initial state is required.')
        self.ewma_states = dict(zip(components, initial))
        self.chart_ewma_states = {key: p['CL'] for key, p in self.config.get('chart_params', {}).items()
                                  if p.get('chart_type') == 'EWMA' and p.get('valid')}

    def reset_cusum_states(self):
        self.cusum_states = {key: (0.0, 0.0) for key, p in self.config.get('chart_params', {}).items()
                             if p.get('chart_type') == 'CUSUM' and p.get('valid')}

    def monitor_batch_statistics(self, current_stats, batch_size):
        """Score one batch; a malformed batch does not advance EWMA/CUSUM state."""
        stats = dict(current_stats)
        if not np.isfinite(batch_size) or batch_size < 30 or batch_size != int(batch_size):
            raise ValueError('The monitored batch must contain at least 30 reports.')
        components = self.config.get_model_object('mpsv_components')
        centre = self.config.get_model_object('S_0')
        precision = self.config.get_model_object('Sigma_shrunk_inv')
        limit = self.config.get_model_object('UCL_R')
        initial = self.config.get_model_object('ewma_initial_values')
        sources = self.config.get_model_object('mpsv_source_map')
        if (not components or centre is None or precision is None or limit is None
                or initial is None or sources is None):
            raise ValueError('A complete fitted paper-method baseline is required.')
        self._validate_baseline_contract()
        if not np.isfinite(limit) or limit < 0:
            raise ValueError('The empirical control limit must be finite and nonnegative.')
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (len(components),) or not np.isfinite(initial).all():
            raise ValueError('The saved EWMA initial state is invalid.')
        proposed = {}
        for i, name in enumerate(components):
            value = stats.get(sources[name])
            if value is None or not np.isfinite(value):
                raise ValueError(f'Missing or nonfinite monitored metric: {sources[name]}.')
            source_cfg = self.config.get('monitoring_metric_configs', {}).get(sources[name], {})
            if source_cfg.get('chart_type') == 'p' and not 0 <= value <= 1:
                raise ValueError(f'Monitored proportion is outside [0, 1]: {sources[name]}.')
            if source_cfg.get('chart_type') in ('c', 'u') and value < 0:
                raise ValueError(f'Monitored count/rate is negative: {sources[name]}.')
            previous = self.ewma_states.get(name, initial[i])
            proposed[name] = self._lambda() * float(value) + (1 - self._lambda()) * previous
        vector = np.array([proposed[name] for name in components])
        distance = self._distance(vector, centre, precision)
        chart_states = self.chart_ewma_states.copy()
        cusum = self.cusum_states.copy()
        flags, diagnostics, unavailable = {}, {}, {}
        for key, params in self.config.get('chart_params', {}).items():
            value = stats.get(params.get('source_metric'))
            if not params.get('valid'):
                diagnostics[key] = {'signal': None, 'reason': params.get('reason', 'Invalid chart.')}
                continue
            if value is None or not np.isfinite(value):
                if params.get('diagnostic_only'):
                    diagnostics[key] = {'signal': None, 'reason': 'Diagnostic observation unavailable.'}
                else:
                    unavailable[key] = 'Missing or nonfinite observation.'
                continue
            kind = params['chart_type']
            exposure_key = params.get('denominator_key', 'batch_size')
            exposure = batch_size if exposure_key == 'batch_size' else stats.get(exposure_key)
            if exposure is None or not np.isfinite(exposure) or exposure <= 0:
                unavailable[key] = 'Missing or invalid current chart exposure.'
                continue
            if kind == 'p' and (exposure * params['CL'] < 5 or exposure * (1 - params['CL']) < 5):
                unavailable[key] = 'Current batch violates p-chart normal-approximation assumptions.'
                continue
            if kind in ('c', 'xbar', 'R') and batch_size != params['baseline_batch_sizes'][0]:
                unavailable[key] = 'Current subgroup size/exposure differs from baseline.'
                continue
            if kind == 'EWMA':
                previous = chart_states.get(key, params['CL'])
                value = self._lambda() * value + (1 - self._lambda()) * previous
                chart_states[key] = value
            if kind == 'CUSUM':
                high, low = cusum.get(key, (0.0, 0.0))
                high = max(0.0, high + value - params['target'] - params['k'])
                low = max(0.0, low - value + params['target'] - params['k'])
                cusum[key] = (high, low)
                flag = bool(high > params['h'] or low > params['h'])
            else:
                lower, upper = self._limits_for_size(params, exposure)
                flag = bool(value < lower or value > upper)
            if params.get('diagnostic_only'):
                diagnostics[key] = {'signal': flag, 'reason': params.get('reason', '')}
            else:
                flags[key] = flag
        self.ewma_states, self.chart_ewma_states, self.cusum_states = proposed, chart_states, cusum
        abrs_signal = bool(distance > limit)
        univariate_signal = any(flags.values())
        result = dict(stats)
        result.update(ABRS=distance, Signal_ABRS=abrs_signal,
                      Signal_Univariate=univariate_signal,
                      Signal_SQCGuard=abrs_signal or univariate_signal,
                      S_t=vector, univariate_signals=flags, diagnostic_signals=diagnostics,
                      unavailable_charts=unavailable, monitoring_complete=not unavailable)
        return result

    def monitor_batch(self, batch_processed_data, metric_calculator):
        if batch_processed_data.empty:
            raise ValueError('Cannot monitor an empty batch.')
        return self.monitor_batch_statistics(metric_calculator.calculate_batch_metrics(batch_processed_data),
                                             len(batch_processed_data))

    def plot_phase1_charts(self, stable_batch_stats, phase1_abrs_values, stable_batch_ids):
        from .plotting import Plotter
        plotter = Plotter(self.config)
        scores = pd.DataFrame({'batch_id': stable_batch_ids, 'ABRS': phase1_abrs_values})
        scores['Signal_SQCGuard'] = scores['ABRS'] > self.config.get_model_object('UCL_R')
        plotter.plot_abrs_chart(scores, title='Phase I empirical ABRS baseline')
