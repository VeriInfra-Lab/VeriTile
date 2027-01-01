"""Failure-injection regressions for the standalone audit gates."""
import importlib.util
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


coverage = load('coverage_manifest', 'scripts/bench/check_proof_gap_manifest.py')
sheets = load('spec_sheets', 'scripts/spec_sheet.py')


class AuditGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Negative runner fixtures use no real benchmark task. Core checkouts
        # create their temporary parent and remove it after the tests.
        parent = ROOT / 'bench/tritonbench_g'
        if not parent.exists():
            parent.mkdir()
            cls.addClassCleanup(parent.rmdir)
        # The split-example fixtures import this module, which is not part of
        # the library build that the audit job runs first.
        build = subprocess.run(['lake', 'build', 'bench.examples.VectorAdd.Kernels'], cwd=ROOT,
                               text=True, capture_output=True, timeout=600)
        if build.returncode:
            raise AssertionError(build.stdout + build.stderr)

    def test_default_port_entry_forwards_scope_concurrency_and_exit_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'scripts' / 'bench').mkdir(parents=True)
            shutil.copy2(ROOT / 'scripts/bench/check_ports.sh', root / 'scripts/bench/check_ports.sh')
            entry = root / 'scripts/bench/audit_trust.sh'
            entry.write_text('printf "%s|%s\\n" "$*" "$AUDIT_TRUST_JOBS"\nexit 17\n')
            result = subprocess.run([str(root / 'scripts/bench/check_ports.sh')], cwd=root,
                                    env={**os.environ, 'CHECK_PORTS_JOBS': '2'},
                                    text=True, capture_output=True)
            self.assertEqual(result.stdout.strip(), '--final-inventory|2')
            self.assertEqual(result.returncode, 17)

    def setUp(self):
        self.fixture = tempfile.TemporaryDirectory()
        self.addCleanup(self.fixture.cleanup)
        self.fixture_root = Path(self.fixture.name)
        for name in ('scripts/bench/check_ports.sh', 'scripts/bench/audit_trust.sh', 'scripts/bench/port_layout.py',
                     'scripts/bench/audit_source.py', 'scripts/bench/pointer_header.py', 'scripts/bench/lean_import_scan.py',
                     'scripts/bench/check_worker_results.py'):
            target = self.fixture_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        for task, real_entry, helpers in [
            ('vector_addition', 'RealCorrect', ['Real']),
            ('mean_reduction', 'Correct', ['Candidate', 'Source']),
        ]:
            directory = self.fixture_root / 'bench/tritonbench_g' / task
            (directory / 'Proofs').mkdir(parents=True)
            for name in [real_entry, 'FPEquiv', 'Kernels', *['Proofs/' + h for h in helpers]]:
                (directory / (name + '.lean')).write_text('-- Synthetic worker-accounting fixture.\n')

    def run_gate(self, script, env):
        return subprocess.run([str(self.fixture_root / script), 'vector_addition', 'mean_reduction'],
                              cwd=self.fixture_root, env={**os.environ, **env}, text=True,
                              capture_output=True, timeout=20)

    def test_invalid_concurrency(self):
        for script, variable in [('scripts/bench/check_ports.sh', 'CHECK_PORTS_JOBS'),
                                 ('scripts/bench/audit_trust.sh', 'AUDIT_TRUST_JOBS')]:
            for value in ['invalid', '0', '-1']:
                with self.subTest(script=script, value=value):
                    result = self.run_gate(script, {variable: value})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('positive integer', result.stderr)

    def test_worker_failures_and_result_accounting(self):
        for script, variable, targets in [
            ('scripts/bench/check_ports.sh', 'CHECK_PORTS_JOBS', [
                'vector_addition/RealCorrect.lean', 'vector_addition/FPEquiv.lean',
                'vector_addition/Kernels.lean', 'vector_addition/Proofs/Real.lean',
                'mean_reduction/Correct.lean', 'mean_reduction/FPEquiv.lean',
                'mean_reduction/Kernels.lean', 'mean_reduction/Proofs/Candidate.lean',
                'mean_reduction/Proofs/Source.lean']),
            ('scripts/bench/audit_trust.sh', 'AUDIT_TRUST_JOBS', [
                'bench/tritonbench_g/vector_addition/RealCorrect.lean',
                'bench/tritonbench_g/vector_addition/FPEquiv.lean',
                'bench/tritonbench_g/vector_addition/Kernels.lean',
                'bench/tritonbench_g/vector_addition/Proofs/Real.lean',
                'bench/tritonbench_g/mean_reduction/Correct.lean',
                'bench/tritonbench_g/mean_reduction/FPEquiv.lean',
                'bench/tritonbench_g/mean_reduction/Kernels.lean',
                'bench/tritonbench_g/mean_reduction/Proofs/Candidate.lean',
                'bench/tritonbench_g/mean_reduction/Proofs/Source.lean'])]:
            first = f'  ok    {targets[0]}\n'
            complete = ''.join(f'  ok    {target}\n' for target in targets)
            without_helper = ''.join(f'  ok    {target}\n' for target in targets
                                     if not target.endswith('/Proofs/Real.lean'))
            fixtures = [('launch-failure', '', 'exit 127', False),
                        ('killed-worker', '', 'kill -TERM $$', False),
                        ('no-results', '', 'exit 0', False),
                        ('partial-results', first, 'exit 0', False),
                        ('missing-nested-proof', without_helper, 'exit 0', False),
                        ('duplicate-results', first * 2, 'exit 0', False),
                        ('unexpected-result', first + '  ok    surprise\n', 'exit 0', False),
                        ('all-results', complete, 'exit 0', True)]
            for name, output, ending, success in fixtures:
                with self.subTest(script=script, fault=name), tempfile.TemporaryDirectory() as temp:
                    launcher = Path(temp) / 'xargs'
                    launcher.write_text("#!/bin/sh\ncat >/dev/null\nprintf '%s' '" + output + "'\n" + ending + '\n')
                    launcher.chmod(0o755)
                    result = self.run_gate(script, {variable: '2', 'PATH': temp + os.pathsep + os.environ['PATH']})
                    self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)

    def test_modified_axioms_are_rejected_by_real_whitelist_function(self):
        source = (ROOT / 'scripts/check-artifact.sh').read_text()
        start = source.index('check_axioms() {')
        function = source[start:source.index('\n}\n', start) + 3]
        for declaration in ['private axiom hidden : False', 'protected axiom hidden : False',
                            'private\naxiom hidden : False', '@[simp] axiom hidden : False',
                            'macro "hiddenAxiom" : command => `(axiom hidden : False)\nhiddenAxiom']:
            with self.subTest(declaration=declaration), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                (directory / 'VeriTile').mkdir()
                (directory / 'VeriTile/Fixture.lean').write_text(declaration + '\n')
                self.compile_axiom_fixture(directory)
                harness = (f'set -o pipefail\nSCRIPT_DIR={ROOT / "scripts"}\nAXIOM_WHITELIST=empty.txt\nfailures=0\n'
                           'ok() { :; }\nfail() { failures=$((failures + 1)); }\n'
                           + function + '\ncheck_axioms\nexit "$failures"\n')
                result = subprocess.run(['bash', '-c', harness], cwd=directory, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'Fixture.lean:hidden', result.stderr)

    def test_literal_delimiters_do_not_hide_axioms(self):
        source = (ROOT / 'scripts/check-artifact.sh').read_text()
        start = source.index('check_axioms() {')
        function = source[start:source.index('\n}\n', start) + 3]
        prefixes = ['def marker : String := "/-"',
                    'def marker : String := r#"\\" /-"#',
                    r'def marker : String := "\"/-"',
                    r'''def marker : Char := '"' ''',
                    'def «/-» : Nat := 1',
                    'def marker : String := s!"{"/-"}"',
                    '/- outer /- nested -/ " -/']
        for prefix in prefixes:
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                (directory / 'VeriTile').mkdir()
                (directory / 'VeriTile/Fixture.lean').write_text(
                    prefix + '\nprivate axiom hidden : False\n')
                self.compile_axiom_fixture(directory)
                harness = (f'set -o pipefail\nSCRIPT_DIR={ROOT / "scripts"}\nAXIOM_WHITELIST=empty.txt\nfailures=0\n'
                           'ok() { :; }\nfail() { failures=$((failures + 1)); }\n'
                           + function + '\ncheck_axioms\nexit "$failures"\n')
                result = subprocess.run(['bash', '-c', harness], cwd=directory, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'Fixture.lean:hidden', result.stderr)

    def compile_axiom_fixture(self, directory):
        path = directory / 'VeriTile/Fixture.lean'
        path.write_text('namespace Fixture\n' + path.read_text() + '\nend Fixture\n')
        compiled = subprocess.run(['lake', 'env', 'lean', '-R', str(directory),
                                   '-o', str(path.with_suffix('.olean')), str(path)],
                                  cwd=ROOT, text=True, capture_output=True, timeout=90)
        self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)

    def test_literals_and_comments_do_not_create_fake_declarations(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / 'VeriTile').mkdir()
            (directory / 'VeriTile/Fixture.lean').write_text(
                'def text : String := "\naxiom fake : False\n"\n'
                '/- outer /- nested -/ axiom fakeAgain : False -/\n'
                "def prime' : Nat := 1\n")
            self.compile_axiom_fixture(directory)
            result = subprocess.run(['python3', 'scripts/source_axioms.py',
                                     str(directory / 'VeriTile')], cwd=ROOT,
                                    text=True, capture_output=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.strip(), '')

    def test_real_runner_rejects_hidden_axioms_and_circular_specs(self):
        # The runner snapshots all sources and .lake once per invocation.
        # Stage every fixture first, keeping a separate Lean module per case.
        cases = {}

        def add_case(declaration, source, *markers):
            temp = tempfile.TemporaryDirectory(prefix='_audit-regression-',
                                               dir=ROOT / 'bench/tritonbench_g')
            self.addCleanup(temp.cleanup)
            path = Path(temp.name) / 'Fixture.lean'
            path.write_text(source)
            cases[path.relative_to(ROOT)] = (declaration, markers)

        for declaration in [
            'specification\n  missedHeadline : False := injected',
            'specification αβ : False := injected',
            'private specification hidden : False := injected',
            '@[simp] specification «quoted headline» : False := injected',
            'macro "headlineFixture" : command => `(specification generated : False := injected)\nheadlineFixture',
            'macro "headlineFixture" : command => `(theorem generated_correct : False := injected)\nheadlineFixture',
            'theorem\n  legacy_correct : False := injected',
        ]:
            add_case(declaration,
                     'import VeriTile.Meta.StatementAudit\nnamespace Nested\n'
                     'private axiom injected : False\n' + declaration + '\nend Nested\n',
                     'DISALLOWED axioms', 'injected')

        for declaration in [
            'macro "specFixture" : command => `(def generatedSpec : ComputeKernel := kernel)\nspecFixture',
            'macro "specFixture" : command => `(@[kernel_spec] def generated : Nat := kernel.toAlgKernel.inputs.length)\nspecFixture',
        ]:
            add_case(declaration,
                     'import VeriTile.Triton.Core\nimport VeriTile.Meta.StatementAudit\n'
                     'open VeriTile.Triton\ndef kernel : ComputeKernel := .mk [] [] []\n'
                     + declaration + '\n', 'SELF-REFERENTIAL')

        # Bound the whole batch, including xargs workers and snapshot copies.
        # subprocess.run(timeout=...) would kill only the outer shell.
        targets = [path.parent.name for path in cases]
        result = subprocess.run(
            ['timeout', '--verbose', '--kill-after=10s', '600s',
             'bash', 'scripts/bench/audit_trust.sh', *targets],
            cwd=ROOT, text=True, capture_output=True,
            env={**os.environ, 'AUDIT_TRUST_JOBS': '1', 'TMPDIR': str(self.fixture_root)})
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

        # A different fixture's error must never satisfy this case.
        reports = result.stdout.splitlines()
        failures = result.stderr.splitlines()
        logs = set()
        for path, (declaration, markers) in cases.items():
            with self.subTest(declaration=declaration):
                self.assertIn(f'  FAIL  {path}', reports, result.stdout + result.stderr)
                prefix = f'[FAIL] {path}: elaboration/inventory failed; logs: '
                matches = [Path(line.removeprefix(prefix)) for line in failures if line.startswith(prefix)]
                self.assertEqual(len(matches), 1, result.stderr)
                log = matches[0]
                logs.add(log)
                diagnostics = (log / 'build.log').read_text()
                for marker in markers:
                    self.assertIn(marker, diagnostics)
        self.assertEqual(len(logs), len(cases))
        self.assertEqual(len({log.parent for log in logs}), 1, 'Expected a single comparator snapshot')

    def test_unannotated_proof_is_not_promoted(self):
        self.assertEqual(coverage.classify('kernel_correctness', 'a checked theorem')[0], 'unreviewed')

    def test_lean_rejects_specs_without_discovered_kernels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'MissingKernel.lean'
            path.write_text('import VeriTile.Meta.StatementAudit\n'
                            'def expectedSpec : Nat := 1\n#auditModuleSpecs\n')
            result = subprocess.run(['lake', 'env', 'lean', str(path)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=90)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('specifications but no ComputeKernel', result.stdout)

    def test_split_example_audit_checks_imported_sources_and_local_kernels(self):
        prep = load('split_example_audit_prep', 'scripts/bench/audit_trust_prep.py')
        prefix = ('import bench.examples.VectorAdd.Kernels\n'
                  'import VeriTile.Meta.StatementAudit\n'
                  'open VeriTile.Triton\n'
                  'open VeriTile.Bench.Examples.VectorAdd.Kernels\n'
                  'def localKernel : ComputeKernel := .mk [] [] []\n')
        cases = [
            ('Correct.lean', 'def expectedSpec : Nat := 42\n', True, 'localKernel'),
            ('Correct.lean', 'def sourceAliasForAudit := add_kernel "x" "y" "out" 1\n'
             'def expectedSpec := sourceAliasForAudit.toAlgKernel.inputs.length\n', False,
             'SELF-REFERENTIAL'),
            ('Correct.lean', 'def expectedSpec := localKernel.toAlgKernel.inputs.length\n', False,
             'SELF-REFERENTIAL'),
            ('Proofs/Real.lean', 'def expectedSpec : Nat := 42\n', True, 'localKernel'),
            ('Proofs/Real.lean', 'def sourceAliasForAudit := add_kernel "x" "y" "out" 1\n'
             'def expectedSpec := sourceAliasForAudit.toAlgKernel.inputs.length\n', False,
             'SELF-REFERENTIAL'),
        ]
        for relative, declaration, accepted, marker in cases:
            with self.subTest(relative=relative, declaration=declaration), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / 'SplitAudit.lean'
                path.write_text(prep.prepare_source(
                    prefix + declaration, 'bench/examples/VectorAdd/' + relative,
                    manifest=Path(temp) / 'absent.tsv'))
                result = subprocess.run(['lake', 'env', 'lean', str(path)], cwd=ROOT,
                                        text=True, capture_output=True, timeout=90)
                self.assertEqual(result.returncode == 0, accepted, result.stdout + result.stderr)
                self.assertIn(marker, result.stdout)
                if accepted or 'sourceAliasForAudit' in declaration:
                    self.assertIn('VectorAdd.Kernels.add_kernel', result.stdout)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'UnknownSource.lean'
            path.write_text('import VeriTile.Meta.StatementAudit\n'
                            '#auditModuleSpecs from [bench.examples.Missing.Kernels]\n')
            result = subprocess.run(['lake', 'env', 'lean', str(path)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=90)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('kernel module is not imported', result.stdout)

    def test_standalone_spec_is_independent_even_without_selected_kernel_modules(self):
        cases = [
            ('@[standalone_spec] def expectedSpec (n : Nat) : Prop := n = n\n', True, 'independentSpecs=1'),
            ('@[standalone_spec] def expectedSpec := '
             '(VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel "x" "y" "out" 1).toAlgKernel.inputs.length\n',
             False, 'SELF-REFERENTIAL'),
            ('@[standalone_spec, kernel_spec] def expectedSpec (n : Nat) : Prop := n = n\n',
             False, 'cannot also be a kernel specification'),
        ]
        for declaration, accepted, marker in cases:
            with self.subTest(declaration=declaration), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / 'ScalarAudit.lean'
                path.write_text('import VeriTile.Meta.StatementAudit\n'
                                'import bench.examples.VectorAdd.Kernels\n' +
                                declaration + '#auditModuleSpecs\n')
                result = subprocess.run(['lake', 'env', 'lean', str(path)], cwd=ROOT,
                                        text=True, capture_output=True, timeout=90)
                self.assertEqual(result.returncode == 0, accepted, result.stdout + result.stderr)
                self.assertIn(marker, result.stdout)

    @unittest.skipUnless((ROOT / 'bench/tritonbench_g/softmax_triton1/Kernels.lean').is_file(),
                         'The real benchmark-source regression runs in VeriTileBench.')
    def test_split_benchmark_audit_checks_actual_imported_source(self):
        prep = load('split_benchmark_audit_prep', 'scripts/bench/audit_trust_prep.py')
        prefix = ('import bench.tritonbench_g.softmax_triton1.Kernels\n'
                  'open VeriTile.Bench.Repairs.SoftmaxTriton1\n')
        for relative in ['Correct.lean', 'Proofs/Real.lean']:
            for circular in [False, True]:
                with self.subTest(relative=relative, circular=circular), tempfile.TemporaryDirectory() as temp:
                    body = ('(softmax_kernel "y" "x" 0 0 4 1 4 1 4 4).toAlgKernel.inputs.length'
                            if circular else '42')
                    path = Path(temp) / 'SplitBenchmarkAudit.lean'
                    path.write_text(prep.prepare_source(
                        prefix + f'def expectedSpec : Nat := {body}\n',
                        'bench/tritonbench_g/softmax_triton1/' + relative,
                        manifest=Path(temp) / 'absent.tsv'))
                    result = subprocess.run(['lake', 'env', 'lean', str(path)], cwd=ROOT,
                                            text=True, capture_output=True, timeout=90)
                    self.assertEqual(result.returncode == 0, not circular, result.stdout + result.stderr)
                    self.assertIn('SoftmaxTriton1.softmax_kernel', result.stdout)
                    if circular:
                        self.assertIn('SELF-REFERENTIAL', result.stdout)

    def test_spec_sheet_collisions_are_port_qualified_and_preflighted(self):
        paths = ['rms_norm_triton/RmsNormTriton.lean', 'rmsnorm_triton/RmsnormTriton.lean']
        sheets.check_output_names(paths)
        self.assertNotEqual(*(sheets.sheet_name(p).casefold() for p in paths))
        with self.assertRaises(ValueError):
            sheets.check_output_names(['port/Example.lean', 'Port/example.lean'])


if __name__ == '__main__':
    unittest.main()
