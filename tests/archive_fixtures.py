"""Boundaries between recipe unit tests and tests of completed experiment runs."""
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
import unittest
from unittest.mock import patch


def requires_files(*paths):
    """Declare the actual earlier checkpoint or prediction file an integration needs."""
    for path in paths:
        if not Path(path).is_file():
            return unittest.skip(f'Historical integration needs {path}')
    return lambda test: test


def archived_inputs(manifest):
    """Run the original archive assertions only when all pinned input files exist."""
    def decorate(test):
        @wraps(test)
        def run(*args, **kwargs):
            metadata = json.loads(Path('docs', manifest).read_text())
            paths = metadata.get('historical_sha256', metadata.get('source_sha256'))
            if not paths:
                raise AssertionError(f'No pinned input paths in {manifest}')
            for path in paths:
                if not Path(path).is_file():
                    raise unittest.SkipTest(f'Historical integration needs {path} (from {manifest})')
            return test(*args, **kwargs)
        return run
    return decorate


def recipe_only(*modules):
    """Isolate recipe construction from file inventories, tested separately."""
    def decorate(test):
        @wraps(test)
        def run(*args, **kwargs):
            with ExitStack() as stack:
                for module in modules:
                    stack.enter_context(patch(f'experiments.{module}.fingerprints', return_value={}))
                return test(*args, **kwargs)
        return run
    return decorate
