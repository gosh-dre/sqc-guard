"""Source-folder and installed-layout boundaries, using only stdlib subprocesses."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1]


class SourceLayoutTests(unittest.TestCase):
    def make_source(self, parent, name='renamed source-checkout'):
        package = parent / name
        package.mkdir()
        for filename in ('run.py', '__init__.py', 'verify.py'):
            shutil.copy2(SOURCE / filename, package / filename)
        # Exercise the real lazy public API without numerical or model imports.
        (package / 'config.py').write_text('class MonitoringConfig: pass\n')
        return package

    def run_python(self, parent, *arguments):
        environment = os.environ.copy()
        environment['PYTHONDONTWRITEBYTECODE'] = '1'
        result = subprocess.run(
            [sys.executable, *arguments], cwd=parent, env=environment,
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_renamed_source_executes_public_initializer_and_ignores_platform_shadow(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            package = self.make_source(parent)
            (parent / 'platform.py').write_text("raise AssertionError('shadow platform imported')\n")
            script = '''
import importlib.util
from pathlib import Path
import sys
launcher = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('source_launcher', launcher)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
original_path = list(sys.path)
assert module.bootstrap() == launcher.parent
import paper_sqc
from paper_sqc import MonitoringConfig
assert 'MonitoringConfig' in paper_sqc.__all__
assert MonitoringConfig.__module__ == 'paper_sqc.config'
assert Path(paper_sqc.__file__).resolve() == launcher.parent / '__init__.py'
assert module.bootstrap() == launcher.parent
assert sys.path == original_path
import platform
assert callable(platform.python_implementation)
assert platform.python_implementation()
'''
            self.run_python(parent, '-c', script, str(package / 'run.py'))

    def test_normal_installed_package_layout_preserves_public_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            self.make_source(parent, 'paper_sqc')
            self.run_python(parent, '-c', '''
from paper_sqc import MonitoringConfig, __all__
from paper_sqc.run import bootstrap
from pathlib import Path
assert 'MonitoringConfig' in __all__
assert MonitoringConfig.__module__ == 'paper_sqc.config'
assert bootstrap() == Path.cwd().resolve() / 'paper_sqc'
''')

    def test_preloaded_foreign_platform_is_rejected_without_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            package = self.make_source(parent)
            self.run_python(parent, '-c', '''
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
spec = importlib.util.spec_from_file_location('source_launcher', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
foreign = ModuleType('platform')
foreign.__file__ = str(Path.cwd() / 'platform.py')
foreign.python_implementation = lambda: 'wrong module'
sys.modules['platform'] = foreign
try:
    module.bootstrap()
except RuntimeError as error:
    assert 'non-standard platform' in str(error)
else:
    raise AssertionError('foreign platform was accepted')
assert sys.modules['platform'] is foreign
assert 'paper_sqc' not in sys.modules
''', str(package / 'run.py'))

    def test_source_does_not_silently_reuse_a_different_package(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            package = self.make_source(parent)
            self.run_python(parent, '-c', '''
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
spec = importlib.util.spec_from_file_location('source_launcher', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
foreign = ModuleType('paper_sqc')
foreign.__file__ = str(Path.cwd() / 'another-installation' / '__init__.py')
sys.modules['paper_sqc'] = foreign
try:
    module.bootstrap()
except RuntimeError as error:
    assert 'another location' in str(error)
else:
    raise AssertionError('a different package installation was reused')
assert sys.modules['paper_sqc'] is foreign
''', str(package / 'run.py'))

    def test_verifier_uses_renamed_source_tests_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            package = self.make_source(parent)
            tests = package / 'tests'
            tests.mkdir()
            (tests / '__init__.py').write_text('')
            (tests / 'test_contract.py').write_text('''
import unittest
from paper_sqc import MonitoringConfig
class PublicContract(unittest.TestCase):
    def test_source_import(self):
        self.assertEqual(MonitoringConfig.__module__, 'paper_sqc.config')
''')
            result = self.run_python(parent, str(package / 'verify.py'),
                                     '--pattern', 'test_contract.py')
            self.assertIn('Ran 1 test', result.stderr)


if __name__ == '__main__':
    unittest.main()
