"""Paper-method SQC implementation, with explicit assumptions and lazy imports."""
from importlib import import_module

from .run import bootstrap as _bootstrap
_bootstrap()


_EXPORTS = {
    "get_processed_ids": "io",
    "get_adaptive_batch_config": "io",
    "MonitoringConfig": "config",
    "DataLoader": "data",
    "DataLoaderSimulator": "simulation",
    "PipelineRunner": "pipeline",
    "MetricCalculator": "metrics",
    "check_multicollinearity": "diagnostics",
    "select_uncorrelated_metrics": "diagnostics",
    "SQC_CONSTANTS_TABLE": "constants",
    "get_const": "constants",
    "SQCAnalyzer": "monitoring",
    "MYTDecomposition": "attribution",
    "ActionStrategist": "actions",
    "Evaluator": "evaluation",
    "Plotter": "plotting"
}
_EXPORTS['Phase0Analyzer'] = 'phase0'
__all__ = list(_EXPORTS)

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f'.{_EXPORTS[name]}', __name__), name)
    globals()[name] = value
    return value
