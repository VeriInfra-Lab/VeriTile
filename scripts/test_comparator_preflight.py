"""The proof gate rejects unavailable isolation before snapshot preparation."""
import subprocess
import unittest
from unittest.mock import patch

from scripts import comparator_common


class ComparatorPreflightTests(unittest.TestCase):
    def probe(self, systemd=0, sandbox=0):
        results = [
            subprocess.CompletedProcess([], systemd, stderr='no user bus' if systemd else ''),
            subprocess.CompletedProcess([], sandbox, stderr='no bubblewrap' if sandbox else ''),
        ]
        return patch('scripts.comparator_common.subprocess.run', side_effect=results)

    @patch('scripts.comparator_common.shutil.which', side_effect=lambda name: '/tools/' + name)
    def test_user_bus_and_bubblewrap_are_required(self, _which):
        for systemd, sandbox in [
                (1, 0), (0, 1), (1, 1)]:
            with self.subTest(systemd=systemd, sandbox=sandbox), \
                    self.probe(systemd, sandbox) as run:
                with self.assertRaises(ValueError) as failure:
                    comparator_common.require_tools()
                self.assertEqual(run.call_count, 2)
                self.assertEqual('no user bus' in str(failure.exception), bool(systemd))
                self.assertEqual('no bubblewrap' in str(failure.exception), bool(sandbox))
                self.assertIn('--property=RestrictAddressFamilies=~AF_UNIX', run.call_args_list[0].args[0])
                self.assertEqual(run.call_args_list[1].args[0],
                                 ['bwrap', '--ro-bind', '/', '/', '--unshare-all',
                                  '--die-with-parent', '--new-session', '/usr/bin/true'])

    @patch('scripts.comparator_common.shutil.which', side_effect=lambda name: '/tools/' + name)
    def test_success_requires_both_probes(self, _which):
        with self.probe() as run:
            self.assertEqual(comparator_common.require_tools(), '/tools/comparator')
            self.assertEqual(run.call_count, 2)

    @patch('scripts.comparator_common.shutil.which', return_value=None)
    @patch('scripts.comparator_common.subprocess.run')
    def test_missing_tool_cannot_reach_a_sandbox_probe(self, run, _which):
        with self.assertRaisesRegex(ValueError, 'Official comparator is required'):
            comparator_common.require_tools()
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
