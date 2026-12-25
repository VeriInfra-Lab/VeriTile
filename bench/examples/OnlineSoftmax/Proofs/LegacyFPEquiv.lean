import bench.examples.OnlineSoftmax.IO
import bench.examples.OnlineSoftmax.Contract
import bench.examples.OnlineSoftmax.Kernels
/- Complete two-pass online softmax versus the batch output, using admitted
numerical rules. Both use libdevice.exp:
the measured tl.exp exp-sub relation
failed the configured bias gate (0.1608954387 ULP > 0.05). -/
import bench.examples.OnlineSoftmax.Proofs.FP
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.Examples.OnlineSoftmaxFPEquiv
open VeriTile.Bench.Examples.OnlineSoftmax.Kernels
open VeriTile Triton FP.Exponential OnlineSoftmaxFPContract
open scoped VeriTile.Spec
open _root_.VeriTile.Triton.FP.Equational (Schedules)
open FP.GuardExpression
open SoftmaxStableFPContract (rowPlan center)
open OnlineSoftmaxFPComparison (rowExpressions)

/-- Both public programs now write the same output row. -/
def batch (x y : RegionName) (N : Nat) : FP.Kernel₁ where
  io := batchIO x y N
  profile := FP.fp32
  domain := requirements x N
  comparisons := []

def online (x y : RegionName) (N : Nat) : FP.Kernel₁ :=
  { batch x y N with io := (batch x y N).io.withKernel (onlineSoftmaxKernel x y N) }

open VeriTile.Triton (BlockSize)

/-- Both kernels terminate, store the same normalized output row, and
preserve every other memory cell. The row length remains symbolic and positive;
`R` records every numerical rule the proof uses. -/
specification online_softmax_equiv (N : Nat) (hBlock : BlockSize N) (R : Rules) :
    batch "x" "y" N ≡[R] online "x" "y" N := by
  apply Spec.FloatingPoint.ofNumerical
    (lhs := batch "x" "y" N) (rhs := online "x" "y" N)
    (structural := fun _ _ => False) rfl rfl
  apply FP.Kernel₁.ofExecution
  exact output_equivalent (hBlock := hBlock.pow) (hBlock' := hBlock.le) R "x" "y" N hBlock.pos

#print_fp_assumptions online_softmax_equiv
#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Bench.Examples.OnlineSoftmaxFPEquiv
