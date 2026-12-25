import bench.examples.SoftmaxReciprocal.IO
import bench.examples.SoftmaxReciprocal.Contract
import bench.examples.SoftmaxReciprocal.Kernels
import bench.examples.SoftmaxReciprocal.Proofs.FP
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.Reciprocal
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit

/-! FP equivalence of the sources in Kernels.lean.
The IO contracts and required numerical domains are stated below; detailed
execution and scalar derivations are in Proofs/FP.lean. -/

namespace VeriTile.Bench.Examples.SoftmaxReciprocalFPEquiv
open VeriTile.Bench.Examples.SoftmaxReciprocal.Kernels
open VeriTile Triton
open FP.Structural FP.Guarded

set_option maxHeartbeats 1600000

open scoped VeriTile.Spec

def originalIO (B : Nat) : FP.PrefixKernel₁ where
  io := typedIO B
  domain := domain B
  defaultPrecision := none -- The source explicitly tags its floating operations.

def reciprocalIO (B : Nat) : FP.PrefixKernel₁ :=
  { originalIO B with io := (originalIO B).io.withKernel (reciprocalKernel "x" "y" B) }

open VeriTile.Triton (BlockSize)

specification softmax_reciprocal_equiv (R : Rules) (B : Nat) (hBlock : BlockSize B) :
    originalIO B ≡[R] reciprocalIO B := by
  apply Spec.FloatingPoint.ofNumerical (lhs := originalIO B) (rhs := reciprocalIO B)
    (structural := fun _ _ => False) rfl rfl
  exact Execution.equivalent (hBlock := hBlock.pow) (hBlock' := hBlock.le) R B hBlock.pos

#print_fp_assumptions softmax_reciprocal_equiv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.SoftmaxReciprocalFPEquiv
