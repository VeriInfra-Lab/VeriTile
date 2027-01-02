"""Integration tests for routine gates using the real official comparator."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ComparatorGateTests(unittest.TestCase):
    def test_kernel_isolation_denies_writes_tcp_and_unix_sockets(self):
        filesystem = '''
import errno
from pathlib import Path
import sys
try:
    Path(sys.argv[1]).write_text("changed")
except OSError as error:
    if error.errno not in (errno.EACCES, errno.EROFS):
        raise
    print("filesystem denied")
else:
    raise SystemExit("read-only filesystem allowed a write")
'''
        tcp = '''
import errno
import os
import socket
import sys
if os.readlink("/proc/self/ns/net") == sys.argv[2]:
    raise SystemExit("shared host network namespace")
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
    connection.settimeout(2)
    try:
        connection.connect(("127.0.0.1", int(sys.argv[1])))
    except OSError as error:
        if error.errno not in (errno.ECONNREFUSED, errno.ENETUNREACH):
            raise
    else:
        raise SystemExit("TCP access to host was allowed")
print("TCP denied")
'''
        unix = '''
import errno
import socket
try:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
except OSError as error:
    if error.errno != errno.EAFNOSUPPORT:
        raise
    print("AF_UNIX denied")
else:
    connection.close()
    raise SystemExit("AF_UNIX was allowed")
'''
        with tempfile.TemporaryDirectory(prefix='veritile-isolation-test-') as temp, \
                socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener, \
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
            marker = Path(temp) / 'read-only.txt'
            marker.write_text('original')
            listener.bind(('127.0.0.1', 0))
            listener.listen(1)
            sandbox = ['bwrap', '--ro-bind', '/', '/', '--unshare-all', '--die-with-parent',
                       '--new-session', sys.executable, '-c']
            probes = [
                ('filesystem denied', sandbox + [filesystem, str(marker)]),
                ('TCP denied', sandbox + [tcp, str(listener.getsockname()[1]),
                                          os.readlink('/proc/self/ns/net')]),
                ('AF_UNIX denied', ['systemd-run', '--user', '--pipe', '--wait', '--collect',
                                   '--property=RestrictAddressFamilies=~AF_UNIX',
                                   sys.executable, '-c', unix]),
            ]
            for expected, command in probes:
                with self.subTest(control=expected):
                    result = subprocess.run(command, text=True, capture_output=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)
            self.assertEqual(marker.read_text(), 'original')

    def project(self, root, source):
        (root / 'scripts' / 'bench').mkdir(parents=True)
        (root / 'bench/tritonbench_g/fixture').mkdir(parents=True)
        for name in ('check_comparator.py', 'comparator_common.py', 'check-artifact.sh', 'source_axioms.py'):
            shutil.copyfile(ROOT / 'scripts' / name, root / 'scripts' / name)
        for name in ('audit_trust_prep.py', 'audit_source.py', 'pointer_header.py', 'lean_import_scan.py',
                     'check_ports.sh', 'audit_trust.sh', 'check_worker_results.py', 'port_layout.py'):
            shutil.copyfile(ROOT / 'scripts' / 'bench' / name, root / 'scripts' / 'bench' / name)
        # The trust-path fixture has a real Lean command boundary without
        # importing this project's Mathlib-heavy library into tiny regressions.
        (root / 'VeriTile/Meta').mkdir(parents=True)
        (root / 'VeriTile/Meta/StatementAudit.lean').write_text(
            'import Lean\nopen Lean Elab Command\n'
            'elab "#auditModuleAxioms" : command => pure ()\n'
            'elab "#auditModuleSpecs" : command => pure ()\n')
        (root / 'bench/tritonbench_g/fixture/Fixture.lean').write_text(source)
        shutil.copyfile(ROOT / 'lean-toolchain', root / 'lean-toolchain')
        (root / 'lakefile.toml').write_text(
            'name = "comparatorgates"\n[[lean_lib]]\nname = "VeriTile"\nglobs = ["VeriTile.+"]\n'
            '[[lean_lib]]\nname = "VeriTileFull"\nglobs = []\n')
        (root / 'lake-manifest.json').write_text(json.dumps({
            'version': '1.1.0', 'packagesDir': '.lake/packages', 'packages': [],
            'name': 'comparatorgates', 'lakeDir': '.lake'}))
        subprocess.run(['git', 'init', '-q', str(root)], check=True)

    def run_check(self, source, script=None, library=False, env=None, dependencies=None):
        with tempfile.TemporaryDirectory(prefix='veritile-check-regression-') as temp:
            root = Path(temp)
            self.project(root, source)
            for name, body in (dependencies or {}).items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body)
            if library:
                (root / 'VeriTile/Fixture.lean').write_text(source)
                (root / 'scripts/kernel-manifest.tsv').write_text(
                    'fixture\tVeriTile/Fixture.lean\ttarget\tcorrect\tproven\tinternal\t-\t-\tFixture\tRegression\n')
                # Keep the artifact's unrelated documentation checks empty;
                # compile, inventory, and comparator remain real executions.
                (root / 'scripts/artifact-doc-terms.tsv').write_text('')
                (root / 'scripts/artifact-axiom-whitelist.txt').write_text(
                    'VeriTile/Fixture.lean:injected\n' if 'axiom injected' in source else '')
                (root / 'site/scripts').mkdir(parents=True)
                (root / 'site/scripts/check-doc-api.py').write_text('pass\n')
                command = ['bash', 'scripts/check-artifact.sh']
            elif script:
                command = ['bash', script, 'fixture']
            else:
                command = ['python3', 'scripts/check_comparator.py', '--file',
                           'bench/tritonbench_g/fixture/Fixture.lean']
            result = subprocess.run(command, cwd=root, text=True, capture_output=True,
                                    timeout=120, env={**os.environ, **(env or {})})
            reports = [json.loads(p.read_text()) for p in root.glob('Logs/*/*/result.json')]
            inventories = [json.loads(p.read_text()) for p in root.glob('Logs/*/*/targets.json')]
            return result, reports, inventories

    def test_private_quoted_and_macro_generated_targets(self):
        result, reports, inventories = self.run_check(
            'private theorem «a.b» : True := True.intro\n'
            'macro "fixtureTheorem" : command => `(theorem generated : True := True.intro)\n'
            'fixtureTheorem\n', script='scripts/bench/check_ports.sh')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(reports), 1)
        self.assertTrue(reports[0]['accepted'])
        self.assertGreaterEqual(reports[0]['theorem_count'], 2)
        self.assertTrue(any('a.b' in name for name in inventories[0]['theorems']))

    def test_module_header_and_private_imports_are_replayed(self):
        source = '''module
public import Init
import all Init.Data.Nat.Power2.Basic

public section
namespace Settings
theorem nextPower_covers (n : Nat) : n ≤ n.nextPowerOfTwo := by
  apply go 1 (by decide)
where
  go (power : Nat) (positive : 0 < power) : n ≤ Nat.nextPowerOfTwo.go n power positive := by
    unfold Nat.nextPowerOfTwo.go
    split
    · exact go (power * 2) (Nat.mul_pos positive (by decide))
    · apply Nat.le_of_not_gt; assumption
  termination_by n - power
  decreasing_by simp_wf; apply Nat.nextPowerOfTwo_dec <;> assumption
end Settings
'''
        result, reports, inventories = self.run_check(
            source, script='scripts/bench/audit_trust.sh')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(reports[0]['accepted'])
        names = inventories[0]['theorems']
        self.assertTrue(any(name.endswith('Settings.nextPower_covers') for name in names), names)
        self.assertTrue(any('.nextPower_covers.go' in name for name in names), names)

    def test_string_literal_reduction_is_replayed(self):
        result, reports, _ = self.run_check('''
def strTag (s : String) : Nat := if s = "live" then 1 else 0
theorem strTag_live : strTag "live" = 1 := rfl
theorem dtype_distinct : ("int32" = "int64") = False := by decide
theorem region_distinct : ("Q" = "O") = False := by decide
theorem append_literal : "abc" ++ "def" = "abcdef" := by decide
''', script='scripts/bench/audit_trust.sh')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(reports[0]['accepted'])
        self.assertGreaterEqual(reports[0]['theorem_count'], 4)

    def test_core_module_audit_rejects_axioms_and_specifications(self):
        for declaration, diagnostic in [
            ('axiom injected : False\ntheorem target : False := injected\n', 'axiom'),
            ('theorem target : False := by sorry\n', 'DISALLOWED axiom'),
            ('def expectedSpec : Nat := 0\n', 'specification declarations'),
            ('def VeriTile.Triton.ComputeKernel : Nat := 0\n', 'kernel declarations')]:
            with self.subTest(declaration=declaration):
                result, reports, _ = self.run_check(
                    'module\npublic import Init\npublic section\n' + declaration,
                    script='scripts/bench/audit_trust.sh')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)
                self.assertFalse(any(report['accepted'] for report in reports))

    def test_compiling_unapproved_proofs_fail_in_every_gate(self):
        for script in ('scripts/bench/check_ports.sh', 'scripts/bench/audit_trust.sh', None):
            with self.subTest(script=script):
                # This compiles without warnings. It is deliberately not named
                # *_correct: comparator must cover more than the headline net.
                result, reports, _ = self.run_check(
                    'axiom injected : False\ntheorem target : False := injected\n',
                    script=script, library=script is None)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(len(reports), 1, result.stdout + result.stderr)
                self.assertFalse(reports[0]['accepted'])
                self.assertIn('Illegal axiom detected', result.stderr)

    def test_realized_private_match_equations_are_replayed(self):
        result, reports, inventories = self.run_check('''
structure Model where
  binary : Nat → Option Nat → Nat
  choose : Option Nat → Nat
private def model : Model where
  binary := fun x y => match x, y with
    | 0, none => 1
    | 0, some _ => 2
    | _, _ => 3
  choose := fun x => match x with
    | some n => n
    | none => 0
theorem binary_none : model.binary 0 none = 1 := by simp [model]
theorem binary_some : model.binary 0 (some 7) = 2 := by simp [model]
theorem chosen : model.choose (some 7) = 7 := by simp [model]
''')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(reports[0]['accepted'])
        names = inventories[0]['theorems']
        self.assertTrue(any('model.match_' in n and '.eq_' in n for n in names), names)
        self.assertTrue({'binary_none', 'binary_some', 'chosen'}.issubset(names))

    def test_sorry_rejected(self):
        result, reports, _ = self.run_check('theorem target : True := by sorry\n')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('sorryAx', result.stderr)

    def test_public_entry_replay_checks_imported_proof_dependencies(self):
        for helper, accepted in [
            ('theorem helper : True := True.intro\n', True),
            ('axiom injected : True\ntheorem helper : True := injected\n', False)]:
            with self.subTest(accepted=accepted):
                result, reports, inventories = self.run_check(
                    'import VeriTile.Helper\ntheorem target : True := helper\n',
                    dependencies={'VeriTile/Helper.lean': helper})
                self.assertEqual(inventories[0]['theorems'], ['target'])
                self.assertEqual(result.returncode == 0, accepted, result.stdout + result.stderr)
                self.assertEqual(reports[0]['accepted'], accepted)
                if not accepted:
                    self.assertIn('Illegal axiom detected', result.stderr)
        self.assertFalse(reports[0]['accepted'])

    def test_library_manifest_passes(self):
        result, reports, _ = self.run_check('theorem target : True := True.intro\n', library=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(reports[0]['theorem_count'], 1)

    def test_definition_only_fixture_reports_zero_targets(self):
        result, reports, inventories = self.run_check('def value : Nat := 42\n', script='scripts/bench/audit_trust.sh')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(reports[0]['theorem_count'], 0)
        self.assertEqual(inventories[0]['aliases'], ['veritile_comparator_empty_module'])

    def test_missing_comparator_is_a_failure(self):
        result, reports, _ = self.run_check('theorem target : True := True.intro\n',
                                            env={'COMPARATOR_BIN': '/missing/comparator'})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Official comparator is required', result.stderr)
        self.assertEqual(reports, [])


if __name__ == '__main__':
    unittest.main()
