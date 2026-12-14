"""Hand-calculated contracts for the paper-method statistical core."""
import unittest

import numpy as np
import pandas as pd

from paper_sqc.diagnostics import check_multicollinearity, select_uncorrelated_metrics
from paper_sqc.monitoring import SQCAnalyzer


class MemoryConfig:
    """Storage boundary only; computations remain the production implementation."""
    def __init__(self, metrics=None, **overrides):
        self.config = dict(ewma_lambda=0.1, sqc_alpha=0.0027,
                           phase1_min_stable_batches=2, reports_per_batch_aim=30,
                           correlation_threshold=0.85,
                           monitoring_metric_configs=metrics or {},
                           model_objects={}, chart_params={})
        self.config.update(overrides)

    def get(self, key, default=None):
        return self.config.get(key, default)

    def set(self, key, value):
        self.config[key] = value

    def get_model_object(self, key):
        return self.config['model_objects'].get(key)

    def set_model_object(self, key, value):
        self.config['model_objects'][key] = value

    def get_chart_param(self, key):
        return self.config['chart_params'].get(key)

    def set_chart_param(self, key, value):
        self.config['chart_params'][key] = value

    def save(self):
        raise AssertionError('Numerical tests must not persist artifacts.')


def locked_analyzer(names=('x',), limit=1.3, metrics=None):
    cfg = MemoryConfig(metrics)
    cfg.set('mpsv_components', list(names))
    cfg.config['model_objects'].update(
        mpsv_components=list(names), mpsv_source_map={name: name for name in names},
        S_0=np.zeros(len(names)), Sigma_shrunk_inv=np.eye(len(names)),
        ewma_initial_values=np.zeros(len(names)), UCL_R=limit,
        baseline_contract={'ewma_lambda': 0.1, 'mpsv_components': list(names),
                           'mpsv_source_map': {name: name for name in names}})
    analyzer = SQCAnalyzer(cfg)
    analyzer.reset_ewma_states()
    return analyzer


class MonitoringContracts(unittest.TestCase):
    def test_empirical_limit_keeps_1_30_and_uses_99_73_percentile(self):
        self.assertEqual(SQCAnalyzer.empirical_ucl([1.3, 1.3]), 1.3)
        # Linear interpolation between two sorted observations at quantile .9973.
        self.assertAlmostEqual(SQCAnalyzer.empirical_ucl([0.0, 2.0]), 1.9946)

    def test_text_coordinates_enter_actual_distance_and_all_coordinates_smooth(self):
        analyzer = locked_analyzer(('text_length_mean', 'text_length_range', 'x'))
        result = analyzer.monitor_batch_statistics(
            {'batch_id': 1, 'text_length_mean': 30.0, 'text_length_range': 40.0, 'x': 0.0}, 30)
        np.testing.assert_allclose(result['S_t'], [3.0, 4.0, 0.0])
        self.assertAlmostEqual(result['ABRS'], 5.0)
        self.assertTrue(result['Signal_ABRS'])
        self.assertTrue(result['Signal_SQCGuard'])
        result = analyzer.monitor_batch_statistics(
            {'batch_id': 2, 'text_length_mean': 0.0, 'text_length_range': 0.0, 'x': 0.0}, 30)
        np.testing.assert_allclose(result['S_t'], [2.7, 3.6, 0.0])
        self.assertAlmostEqual(result['ABRS'], 4.5)

    def test_one_dimension_uses_full_limit_without_fallback_multiplier(self):
        analyzer = locked_analyzer(limit=1.3)
        result = analyzer.monitor_batch_statistics({'batch_id': 0, 'x': 10.0}, 30)
        self.assertAlmostEqual(result['ABRS'], 1.0)
        self.assertFalse(result['Signal_ABRS'])
        analyzer.reset_ewma_states()
        result = analyzer.monitor_batch_statistics({'batch_id': 1, 'x': 14.0}, 30)
        self.assertAlmostEqual(result['ABRS'], 1.4)
        self.assertTrue(result['Signal_ABRS'])

    def test_signed_metric_is_preserved(self):
        analyzer = locked_analyzer()
        result = analyzer.monitor_batch_statistics({'x': -30.0}, 30)
        np.testing.assert_allclose(result['S_t'], [-3.0])
        self.assertAlmostEqual(result['ABRS'], 3.0)

    def test_fit_starts_from_raw_mean_and_centres_smoothed_states(self):
        cfg = MemoryConfig({'x': {'in_mpsv': True}})
        analyzer = SQCAnalyzer(cfg)
        frame = pd.DataFrame({'batch_id': [0, 1], 'batch_size': [30, 30], 'x': [0.0, 20.0]})
        analyzer.fit_batch_statistics(frame)
        np.testing.assert_allclose(cfg.get_model_object('ewma_initial_values'), [10.0])
        np.testing.assert_allclose(cfg.get_model_object('phase1_mpsv_states')['x'], [9.0, 10.1])
        np.testing.assert_allclose(cfg.get_model_object('S_0'), [9.55])
        np.testing.assert_allclose(cfg.get_model_object('Sigma_shrunk'), [[0.3025]])
        self.assertAlmostEqual(cfg.get_model_object('UCL_R'), 1.0)
        # Phase II uses the same starting state as the first Phase-I recurrence.
        result = analyzer.monitor_batch_statistics({'x': 0.0}, 30)
        np.testing.assert_allclose(result['S_t'], [9.0])
        self.assertAlmostEqual(result['ABRS'], 1.0)

    def test_valid_univariate_signal_is_or_combined_without_abrs_signal(self):
        analyzer = locked_analyzer(metrics={'prop': {'chart_type': 'p'}})
        params = analyzer._calc_individual_limits('prop', 'p', pd.Series([0.5, 0.5]),
                                                  batch_sizes=[30, 30])
        self.assertTrue(params['valid'])
        self.assertAlmostEqual(params['UCL'], 0.5 + 3 * np.sqrt(0.25 / 30))
        result = analyzer.monitor_batch_statistics({'x': 0.0, 'prop': 0.9}, 30)
        self.assertFalse(result['Signal_ABRS'])
        self.assertTrue(result['Signal_Univariate'])
        self.assertTrue(result['Signal_SQCGuard'])
        self.assertTrue(result['univariate_signals']['prop_p'])

    def test_pooled_p_chart_uses_actual_sizes(self):
        analyzer = SQCAnalyzer(MemoryConfig({'p': {'chart_type': 'p'}}))
        params = analyzer._calc_individual_limits('p', 'p', pd.Series([0.4, 0.6]),
                                                  batch_sizes=[30, 60])
        self.assertTrue(params['valid'])
        self.assertAlmostEqual(params['CL'], 48 / 90)
        lower, upper = analyzer._limits_for_size(params, 60)
        self.assertAlmostEqual(upper, 48 / 90 + 3 * np.sqrt((48 / 90) * (42 / 90) / 60))
        self.assertAlmostEqual(lower, 48 / 90 - 3 * np.sqrt((48 / 90) * (42 / 90) / 60))

    def test_oov_chart_uses_token_exposure_in_fit_and_monitoring(self):
        metrics = {'x': {'in_mpsv': True},
                   'oov_rate': {'chart_type': 'p', 'denominator_key': 'oov_token_count',
                                'successes_key': 'oov_count'}}
        cfg = MemoryConfig(metrics)
        analyzer = SQCAnalyzer(cfg)
        analyzer.fit_batch_statistics(pd.DataFrame({
            'batch_id': [0, 1], 'batch_size': [30, 30], 'x': [0.0, 20.0],
            'oov_rate': [0.1, 0.2], 'oov_token_count': [40, 120], 'oov_count': [4, 24]}))
        chart = cfg.get_chart_param('oov_rate_p')
        self.assertTrue(chart['valid'])
        self.assertAlmostEqual(chart['CL'], 28 / 160)
        self.assertEqual(chart['baseline_batch_sizes'], [40.0, 120.0])
        result = analyzer.monitor_batch_statistics(
            {'x': 10.0, 'oov_rate': 0.5, 'oov_token_count': 120, 'oov_count': 60}, 30)
        self.assertTrue(result['univariate_signals']['oov_rate_p'])

    def test_minimum_report_batch_size_is_enforced_at_public_boundaries(self):
        analyzer = locked_analyzer()
        with self.assertRaisesRegex(ValueError, '30'):
            analyzer.monitor_batch_statistics({'x': 1.0}, 29)
        analyzer = SQCAnalyzer(MemoryConfig({'x': {'in_mpsv': True}}))
        with self.assertRaisesRegex(ValueError, '30'):
            analyzer.fit_batch_statistics(pd.DataFrame({'batch_id': [0, 1],
                'batch_size': [30, 29], 'x': [0.0, 2.0]}))

    def test_invalid_count_and_proportion_and_phase0_alias_leave_mpsv(self):
        metrics = {'x': {'in_mpsv': True},
                   'p': {'chart_type': 'p', 'in_mpsv': True},
                   'count': {'chart_type': 'c', 'in_mpsv': True},
                   'mean_conf': {'ewma_key': 'z_conf'},
                   'z_conf': {'in_mpsv': True}}
        cfg = MemoryConfig(metrics, phase0_excluded_metrics=['mean_conf'])
        analyzer = SQCAnalyzer(cfg)
        analyzer.fit_batch_statistics(pd.DataFrame({
            'batch_id': [0, 1, 2, 3], 'batch_size': [30] * 4,
            'x': [-1.0, 0.2, -0.2, 1.0], 'p': [0.01, 0.02, 0.03, 0.04],
            'count': [1.0, 2.0, 1.0, 2.0], 'mean_conf': [0.1, 0.4, 0.2, 0.9]}))
        self.assertEqual(cfg.get_model_object('mpsv_components'), ['x'])
        self.assertEqual(set(cfg.get('mpsv_exclusions')), {'p', 'count', 'z_conf'})
        self.assertFalse(cfg.get_chart_param('p_p')['valid'])
        self.assertFalse(cfg.get_chart_param('count_c')['valid'])
        self.assertTrue(cfg.get_chart_param('count_c')['diagnostic_only'])

    def test_c_chart_rejects_variable_exposure(self):
        analyzer = SQCAnalyzer(MemoryConfig({'count': {'chart_type': 'c'}}))
        params = analyzer._calc_individual_limits('count', 'c', pd.Series([10.0, 20.0]),
                                                  batch_sizes=[30, 60])
        self.assertFalse(params['valid'])
        self.assertIn('exposure', params['reason'])

    def test_current_xbar_subgroup_size_must_match_fitted_limits(self):
        analyzer = locked_analyzer(metrics={'text_length': {'chart_type': 'xbar_R'}})
        params = analyzer._calc_individual_limits('text_length', 'xbar',
            pd.Series([10.0, 10.0]), pd.Series([4.0, 4.0]), batch_sizes=[30, 30])
        self.assertTrue(params['valid'])
        result = analyzer.monitor_batch_statistics({'x': 0.0, 'text_length_mean': 100.0}, 31)
        self.assertIn('text_length_xbar', result['unavailable_charts'])
        self.assertFalse(result['monitoring_complete'])
        self.assertFalse(result['Signal_Univariate'])

    def test_phase0_alias_excludes_underlying_chart_and_missing_diagnostic_is_explicit(self):
        analyzer = locked_analyzer(metrics={'mean_conf': {'chart_type': 'EWMA', 'ewma_key': 'z_conf'}})
        analyzer.config.set('phase0_excluded_metrics', ['z_conf'])
        params = analyzer._calc_individual_limits('mean_conf', 'EWMA', pd.Series([0.2, 0.8]))
        self.assertTrue(params['valid'])
        self.assertTrue(params['diagnostic_only'])
        result = analyzer.monitor_batch_statistics({'x': 0.0}, 30)
        self.assertEqual(result['unavailable_charts'], {})
        self.assertIn('z_conf', result['diagnostic_signals'])
        self.assertTrue(result['monitoring_complete'])
        self.assertFalse(result['Signal_Univariate'])

    def test_correlation_selection_uses_point_85_and_not_point_7(self):
        x = np.array([-1.0, -1.0, 1.0, 1.0])
        orthogonal = np.array([-1.0, 1.0, -1.0, 1.0])
        y = 0.8 * x + 0.6 * orthogonal
        frame = pd.DataFrame({'x': x, 'y': y})
        self.assertEqual(select_uncorrelated_metrics(frame, ['x', 'y']), ['x', 'y'])
        self.assertEqual(select_uncorrelated_metrics(frame, ['x', 'y'], 0.7), ['x'])
        with self.assertRaises(ValueError):
            select_uncorrelated_metrics(pd.DataFrame({'x': [1.0, 1.0]}), ['x'])

    def test_vif_uses_dimensionless_correlation_and_is_scale_invariant(self):
        result = check_multicollinearity(pd.DataFrame({
            'x': [-1.0, -1.0, 1.0, 1.0], 'y': [-10.0, 10.0, -10.0, 10.0]}))
        self.assertAlmostEqual(result['vif_scores']['x'], 1.0)
        self.assertAlmostEqual(result['vif_scores']['y'], 1.0)

    def test_nonfinite_batch_does_not_advance_state(self):
        analyzer = locked_analyzer(('x', 'y'))
        before = analyzer.ewma_states.copy()
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            analyzer.monitor_batch_statistics({'x': 1.0, 'y': np.nan}, 30)
        self.assertEqual(before, analyzer.ewma_states)
        with self.assertRaises(ValueError):
            analyzer.monitor_batch_statistics({'x': 1.0, 'y': 2.0}, 0)
        self.assertEqual(before, analyzer.ewma_states)

    def test_locked_baseline_rejects_changed_lambda_and_coordinate_order(self):
        analyzer = locked_analyzer(('x', 'y'))
        analyzer.config.set('ewma_lambda', 0.3)
        with self.assertRaisesRegex(ValueError, 'locked baseline'):
            analyzer.monitor_batch_statistics({'x': 1.0, 'y': 2.0}, 30)
        with self.assertRaisesRegex(ValueError, 'locked baseline'):
            analyzer.reset_ewma_states()
        analyzer.config.set('ewma_lambda', 0.1)
        analyzer.config.set('mpsv_components', ['y', 'x'])
        with self.assertRaisesRegex(ValueError, 'locked baseline'):
            analyzer.monitor_batch_statistics({'x': 1.0, 'y': 2.0}, 30)

    def test_missing_singular_and_nonfinite_baselines_are_rejected(self):
        analyzer = SQCAnalyzer(MemoryConfig())
        with self.assertRaisesRegex(ValueError, 'complete fitted'):
            analyzer.monitor_batch_statistics({'x': 1.0}, 30)
        for precision in (np.zeros((1, 1)), np.array([[np.nan]]), np.array([[-1.0]])):
            analyzer = locked_analyzer()
            analyzer.config.set_model_object('Sigma_shrunk_inv', precision)
            with self.assertRaises(ValueError):
                analyzer.monitor_batch_statistics({'x': 1.0}, 30)

    def test_empty_or_constant_fit_does_not_publish_baseline(self):
        cfg = MemoryConfig({'x': {'in_mpsv': True}})
        analyzer = SQCAnalyzer(cfg)
        for frame in (pd.DataFrame(), pd.DataFrame({'batch_id': [0, 1],
                      'batch_size': [30, 30], 'x': [2.0, 2.0]})):
            with self.assertRaises(ValueError):
                analyzer.fit_batch_statistics(frame)
            self.assertIsNone(cfg.get_model_object('S_0'))
            self.assertIsNone(cfg.get_model_object('UCL_R'))

    def test_more_than_five_refinement_passes_are_rejected(self):
        analyzer = SQCAnalyzer(MemoryConfig({'x': {'in_mpsv': True}}))
        with self.assertRaisesRegex(ValueError, 'five'):
            analyzer.fit_batch_statistics(pd.DataFrame({'batch_id': [0, 1],
                'batch_size': [30, 30], 'x': [0.0, 2.0]}), max_stability_iterations=6)

    def test_removed_batch_profiles_are_replayed_under_final_baseline(self):
        cfg = MemoryConfig({'x': {'in_mpsv': True}, 'events': {'chart_type': 'c'}})
        analyzer = SQCAnalyzer(cfg)
        x = [0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 20.0]
        analyzer.fit_batch_statistics(pd.DataFrame({
            'batch_id': list(range(10)), 'batch_size': [30] * 10, 'x': x,
            'events': [9, 10, 11, 9, 10, 11, 9, 10, 11, 100]}))
        self.assertEqual(cfg.get('phase1_removed_batch_ids'), [9])
        self.assertEqual(cfg.get('phase1_refinement_passes'), 2)
        removed = cfg.get_model_object('phase1_removed_mpsv_states')
        self.assertEqual(list(removed.index), [9])
        expected = 0.9 ** 10 * (8 / 9) + 0.1 * sum(
            0.9 ** (9 - index) * value for index, value in enumerate(x))
        self.assertAlmostEqual(removed.at[9, 'x'], expected)
        self.assertIn('counterfactual', cfg.get_model_object('phase1_removed_mpsv_interpretation'))


if __name__ == '__main__':
    unittest.main()
