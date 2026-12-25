import bench.examples.LogExp.RealCorrect
import bench.examples.LogExp.Proofs.NoOverflow

/-! LogExp on Triton 3.7.1: every standard launch computes the identity,
with Triton's integers and `debug` off or on (`io ⊨[M] f`). Both follow from
the real correctness theorems and freedom from integer overflow. The
floating-point rounding is not part of these statements. -/

namespace VeriTile.Bench.Examples.LogExp.Correct
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- `log (exp x)`. -/
specification original_triton (xReg yReg : RegionName) (B : Nat) (M : TritonConfig) :
    originalIO xReg yReg B ⊨[M] fun xs i => xs i :=
  KernelIO₁.Implements.toTriton (fun _ h => original_correct xReg yReg B (original_standard h).1)
    (original_noOverflow xReg yReg B) M

/-- The piecewise kernel. -/
specification optimized_triton (xReg yReg : RegionName) (B : Nat) (M : TritonConfig) :
    optimizedIO xReg yReg B ⊨[M] fun xs i => xs i :=
  KernelIO₁.Implements.toTriton (fun _ h => optimized_correct xReg yReg B (optimized_standard h).1)
    (optimized_noOverflow xReg yReg B) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.LogExp.Correct
