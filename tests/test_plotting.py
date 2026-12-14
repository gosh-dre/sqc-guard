"""Check optional Plotly exports without opening a browser or accessing a network."""
from html.parser import HTMLParser
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from paper_sqc.config import MonitoringConfig


class ScriptSources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []

    def handle_starttag(self, tag, attrs):
        if tag == 'script' and 'src' in dict(attrs):
            self.sources.append(dict(attrs)['src'])


@unittest.skipUnless(find_spec('plotly') is not None, 'Install the plots extra to test charts.')
class PlottingTests(unittest.TestCase):
    def setUp(self):
        from paper_sqc.plotting import Plotter

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.config = MonitoringConfig(None)
        self.config.set('output_dir', str(self.output))
        self.config.set('plots_dir', str(self.output))
        self.plotter = Plotter(self.config)

    def test_myt_preserves_signed_terms_and_shows_the_full_range(self):
        from plotly.graph_objects import Figure

        for values in ((-20.0, 120.0), (0.0, 0.0), (40.0, 60.0)):
            with self.subTest(values=values), patch.object(Figure, 'write_html', autospec=True) as write:
                self.plotter.plot_myt_contributions({'first': values[0], 'second': values[1]})
                figure = write.call_args.args[0]
                self.assertEqual(tuple(figure.data[0].x), values)
                self.assertEqual(tuple(figure.data[0].text), tuple(f'{v:.1f}%' for v in values))
                lower, upper = figure.layout.xaxis.range
                self.assertLess(lower, min(0, *values))
                self.assertGreater(upper, max(0, *values))

    def test_every_chart_uses_the_local_plotly_bundle(self):
        from plotly.offline import get_plotlyjs

        self.config.set_model_object('UCL_R', 1.0)
        self.config.set_chart_param('limits', {'CL': 1.0, 'LCL': 0.2, 'UCL': 1.8})
        batches = pd.DataFrame({'batch_id': [0, 1], 'ABRS': [0.5, 2.0]})
        self.plotter.plot_abrs_chart(batches)
        self.plotter.plot_individual_chart(batches, 'ABRS', 'limits', 'Example chart')
        self.plotter.plot_myt_contributions({'first': -20.0, 'second': 120.0})
        self.plotter.plot_ias_summary(pd.DataFrame({'ias_tier': [1, 2, 3, 4]}))

        bundle = self.output / 'plotly.min.js'
        self.assertEqual(bundle.read_text(encoding='utf-8'), get_plotlyjs())
        for name in ('abrs.html', 'chart_ABRS_limits.html', 'myt_decomp.html', 'ias_summary.html'):
            with self.subTest(chart=name):
                parser = ScriptSources()
                parser.feed((self.output / name).read_text(encoding='utf-8'))
                parser.close()
                self.assertEqual(parser.sources, [bundle.name])


if __name__ == '__main__':
    unittest.main()
