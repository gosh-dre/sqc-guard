"""Run paper-method contracts and offline workflow tests, without model loading."""
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

if __package__:
    from .run import bootstrap
else:
    from run import bootstrap

package = bootstrap()
import unittest

if __name__ == "__main__":
    import argparse
    import hashlib
    import importlib.metadata
    import json
    from datetime import datetime, timezone
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Write a machine-readable test receipt")
    parser.add_argument("--pattern", default="test_*.py", help="Optional unittest filename pattern")
    args = parser.parse_args()
    # Import tests through the canonical package, not a name inferred from the
    # checkout's physical directory (which may contain spaces or hyphens).
    test_files = sorted(path for path in (package / 'tests').rglob(args.pattern)
                        if path.is_file() and path.suffix == '.py')
    if not test_files:
        parser.error('No source test files matched --pattern in this package.')
    test_modules = ['paper_sqc.' + '.'.join(path.relative_to(package).with_suffix('').parts)
                    for path in test_files]
    suite = unittest.defaultTestLoader.loadTestsFromNames(test_modules)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.report:
        try:
            import resource
        except ImportError:
            peak_bytes = None  # The resource module is unavailable on Windows.
        else:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_bytes = peak if sys.platform == "darwin" else peak * 1024
        source_files = sorted([
            *package.glob('*.py'),
            *(package / 'tests').rglob('*.py'),
            *(package / 'examples').rglob('*.py'),
            *(package / 'examples').glob('*.json'),
        ])
        receipt = {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "passed": result.wasSuccessful(), "tests_run": result.testsRun,
            "failures": len(result.failures), "errors": len(result.errors),
            "skipped": len(result.skipped), "python": sys.version,
            "dependencies": {name: importlib.metadata.version(name)
                             for name in ("numpy", "pandas", "scipy", "scikit-learn")},
            "peak_rss_bytes": peak_bytes,
            "paper_doi": "10.1007/978-3-032-37682-4_15",
            "accepted_source_sha256": "d34cd3c91867efa03d09d62d6ba1ccebbadd79fa85b8de13fa83209454d20e72",
            "source_sha256": {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in source_files},
            "scope": "Paper-method contracts and synthetic offline workflow; inference boundaries replaced in tests",
            "historical_results_reproduced": False,
            "not_executed": ["real model inference", "clinical datasets", "rendered plots", "published experiment reproduction"],
        }
        args.report.write_text(json.dumps(receipt, indent=2) + "\n")
    raise SystemExit(not result.wasSuccessful())
