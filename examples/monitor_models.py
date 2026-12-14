"""Monitor synthetic classifier predictions and regression errors independently.

Run `python examples/monitor_models.py` from the source directory or
`python -m paper_sqc.examples.monitor_models` after installation.

The inputs are batch summaries. The statistical API starts at Phase I, so
there is no NLP inference, Phase 0 review or report-level triage here.
"""
import json
from pathlib import Path

if not __package__:
    from run_example import _bootstrap
    _bootstrap()

import pandas as pd

from paper_sqc import MonitoringConfig, SQCAnalyzer


BATCH_SIZE = 30


def fit_monitors():
    """Fit one baseline per model version using only historical batches."""
    history = [
        ('classifier.json', 'positive_rate', [n / BATCH_SIZE for n in (13, 14, 15, 16, 17)] * 6),
        ('regressor.json', 'mae', [1.1, 0.9, 1.0, 1.2, 0.8] * 6),
    ]
    monitors = {}
    for filename, metric, values in history:
        config = MonitoringConfig(Path(__file__).with_name(filename))
        model_id = config.get('model_identity')
        if model_id in monitors:
            raise ValueError(f'Duplicate model identity: {model_id}')

        monitor = SQCAnalyzer(config)
        monitor.fit_batch_statistics(pd.DataFrame({
            'batch_id': range(len(values)), 'batch_size': BATCH_SIZE, metric: values,
        }))
        monitors[model_id] = monitor
    return monitors


def run_example():
    """Route each new batch to its existing monitor in arrival order."""
    monitors = fit_monitors()
    # Positive rate needs predictions alone. Mean absolute error (MAE) needs
    # observed outcomes paired with the corresponding regression predictions.
    batches = [
        ('example-classifier-v1', 'stable', {'positive_rate': 15 / BATCH_SIZE}),
        ('example-regressor-v1', 'stable', {'mae': 1.0}),
        ('example-classifier-v1', 'shifted', {'positive_rate': 28 / BATCH_SIZE}),
        ('example-regressor-v1', 'shifted', {'mae': 2.2}),
    ]
    results = {}
    for model_id, scenario, metrics in batches:
        monitor = monitors[model_id]
        score = monitor.monitor_batch_statistics(metrics, batch_size=BATCH_SIZE)
        if not score['monitoring_complete'] or score['Signal_SQCGuard'] != (scenario == 'shifted'):
            raise ValueError(f'Unexpected monitoring result for {model_id}, {scenario}')
        results.setdefault(model_id, {})[scenario] = {
            'metrics': metrics,
            'ABRS': score['ABRS'],
            'UCL_R': monitor.config.get_model_object('UCL_R'),
            'Signal_SQCGuard': score['Signal_SQCGuard'],
        }
    return {'synthetic': True, 'validation_passed': True, 'batch_size': BATCH_SIZE,
            'models': results}


def main():
    print(json.dumps(run_example(), indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
