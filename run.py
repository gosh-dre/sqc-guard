"""Launch a source checkout of any name, or an installed paper_sqc package."""
from importlib import machinery, util
from pathlib import Path
import sys
import sysconfig


def _preload_stdlib_platform():
    """Resolve platform against Python's stdlib, independent of the checkout/CWD."""
    spec = machinery.PathFinder.find_spec('platform', [sysconfig.get_path('stdlib')])
    if spec is None or spec.loader is None or spec.origin is None:
        raise RuntimeError('Could not locate platform in the Python standard library.')
    loaded = sys.modules.get('platform')
    if loaded is not None:
        origin = getattr(loaded, '__file__', None)
        if origin is None or Path(origin).resolve() != Path(spec.origin).resolve():
            raise RuntimeError('A non-standard platform module was already imported.')
        return
    module = util.module_from_spec(spec)
    sys.modules['platform'] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get('platform') is module:
            del sys.modules['platform']
        raise


def bootstrap():
    """Load the real package initializer and return its source directory.

    Source checkouts need not be named paper_sqc. A package spec supplies the
    canonical import name and search path without adding a parent repo to
    sys.path. Normal wheel imports already have this package registered.
    """
    package = Path(__file__).resolve().parent
    initializer = package / '__init__.py'
    _preload_stdlib_platform()
    loaded = sys.modules.get('paper_sqc')
    if loaded is not None:
        origin = getattr(loaded, '__file__', None)
        if origin is None or Path(origin).resolve() != initializer:
            raise RuntimeError('paper_sqc is already imported from another location; '
                               'use a fresh interpreter for this source checkout.')
        return package

    spec = util.spec_from_file_location(
        'paper_sqc', initializer, submodule_search_locations=[str(package)])
    if spec is None or spec.loader is None:
        raise RuntimeError('Could not create the paper_sqc package specification.')
    module = util.module_from_spec(spec)
    previous_modules = set(sys.modules)
    sys.modules['paper_sqc'] = module
    try:
        # __init__ calls bootstrap again. The registered package above permits
        # that recursion while this call still executes every public export.
        spec.loader.exec_module(module)
    except BaseException:
        for name in set(sys.modules) - previous_modules:
            if name == 'paper_sqc' or name.startswith('paper_sqc.'):
                sys.modules.pop(name, None)
        raise
    return package


def main():
    bootstrap()
    from paper_sqc.application import main as application_main
    return application_main()


if __name__ == "__main__":
    raise SystemExit(main())
