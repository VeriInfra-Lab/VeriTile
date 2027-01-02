"""Original online softmax recurrence and its scalar-derived prefix invariant."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OnlineSoftmaxFPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run(
            ['lake', 'build', 'bench.examples.OnlineSoftmax.FPEquiv',
             'bench.examples.OnlineSoftmax.Proofs.RealCorrect', 'VeriTile.Meta.StatementAudit'],
            cwd=ROOT, text=True, capture_output=True, timeout=300)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    # Listing the assumptions of the public statement takes about three minutes.
    def check_lean(self, source):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'OnlineSoftmaxCheck.lean'
            path.write_text(source)
            result = subprocess.run(['lake', '--log-level=error', 'lean', str(path)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('warning:', result.stdout)
        return result.stdout

    def test_original_source_and_real_spec_independence(self):
        output = self.check_lean('''
import bench.examples.OnlineSoftmax.Proofs.FP
import bench.examples.OnlineSoftmax.Proofs.RealCorrect
open VeriTile Triton VeriTile.Bench.Examples
example (x y : RegionName) (N : Nat) :
    (OnlineSoftmax.SourceDecomposition.normalizerSource x y N).surfaceBody =
      OnlineSoftmaxFPExecution.initialCode ++
        [.forLoop "i" N (OnlineSoftmaxFPExecution.body x N)] :=
  OnlineSoftmaxFPExecution.kernel_body x y N
example (x y : RegionName) (N : Nat) :
    (OnlineSoftmax.Kernels.onlineSoftmaxKernel x y N).surfaceBody =
      (OnlineSoftmax.SourceDecomposition.normalizerSource x y N).surfaceBody ++
        OnlineSoftmaxFPExecution.normalizationBody x y N :=
  OnlineSoftmaxFPExecution.full_kernel_body x y N
example (x y : RegionName) (N : Nat) :
    (OnlineSoftmaxFPContract.online x y N).io.kernel =
      OnlineSoftmax.Kernels.onlineSoftmaxKernel x y N := rfl
example (N : Nat) :
    (OnlineSoftmax.onlineSoftmaxIO N).kernel =
      (OnlineSoftmax.Kernels.onlineSoftmaxKernel "x" "y" N).eraseDType := rfl
example (N : Nat) :
    (OnlineSoftmax.batchSoftmaxIO N).kernel =
      (OnlineSoftmax.Kernels.batchSoftmaxKernel "x" "y" N).eraseDType := rfl
''')
        self.assertEqual(output, '')
        self.check_lean('''
import bench.examples.OnlineSoftmax.Proofs.FP
open Lean Elab Command in
run_cmd do
  let env ← getEnv
  if env.contains `VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_correctness then
    throwError "FP recurrence proof imported its correctness counterpart"
''')

    def test_iterations_outputs_observations_domains_and_memory(self):
        self.check_lean((ROOT / 'tests/lean/FPOnlineSoftmax.lean').read_text())

    def test_public_output_spec_uses_only_admitted_scalar_atoms(self):
        output = self.check_lean('''
import bench.examples.OnlineSoftmax.FPEquiv
#print_fp_assumptions VeriTile.Bench.Examples.OnlineSoftmaxFPEquiv.online_softmax_equiv
open Lean Elab Command in
run_cmd do
  let env ← getEnv
  if env.contains `VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_correctness then
    throwError "FP specification imported its correctness counterpart"
''')
        empirical = output
        self.assertNotIn('Strict model certificates used by ', output)
        self.assertEqual(set(empirical.splitlines()[1:]), {
            '  add_assoc', '  mul_assoc',
            '  mul_distrib', '  cancel', '  add_zero',
            '  div_mul_rcp', '  mul_rcp_cancel', '  exp_sub(libdevice.exp)',
            '  add_commute', '  mul_commute', '  mul_one'})
        for atom in ('add_commute', 'mul_commute'):
            self.assertIn(f'  {atom}', empirical.splitlines())


if __name__ == '__main__':
    unittest.main()
