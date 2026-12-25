"""Every Lean regression file is built by CI, and every Python test is run.

`FinalRegressions` is the nightly set and `CoreRegressions` the pull-request
set. A file under `tests/lean` that neither names is never compiled by CI.
"""
from pathlib import Path
import re
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]


def modules(name):
    libraries = tomllib.loads((ROOT / 'lakefile.toml').read_text())['lean_lib']
    return [glob for row in libraries if row['name'] == name for glob in row['globs']]


class RegressionRegistrationTests(unittest.TestCase):
    def test_every_regression_file_is_in_the_nightly_set(self):
        files = {f'tests.lean.{path.stem}' for path in (ROOT / 'tests/lean').glob('*.lean')}
        nightly = modules('FinalRegressions')
        self.assertEqual(len(nightly), len(set(nightly)))
        self.assertEqual(files - set(nightly), set())
        self.assertEqual(set(nightly) - files, set())

    def test_the_other_sets_are_parts_of_the_nightly_set(self):
        nightly = set(modules('FinalRegressions'))
        for name in ('CoreRegressions', 'FPFrontendRegressions'):
            part = modules(name)
            self.assertTrue(part)
            self.assertEqual(len(part), len(set(part)))
            self.assertEqual(set(part) - nightly, set())

    def test_every_python_test_is_named_by_a_workflow(self):
        workflows = ''.join(path.read_text() for path in
                            (ROOT / '.github/workflows').glob('*.yml'))
        missing = sorted(path.stem for path in (ROOT / 'scripts').glob('test_*.py')
                         if not re.search(rf'\b{path.stem}\b', workflows))
        self.assertEqual(missing, [])



if __name__ == '__main__':
    unittest.main()
