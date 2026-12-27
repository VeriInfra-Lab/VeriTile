import bench.examples.HyperConnectionsWidth.Proofs.RealCorrect
import bench.examples.HyperConnectionsWidth.Proofs.NoOverflow

/-! HyperConnectionsWidth on Triton 3.7.1: every standard launch computes the
residual mix and the branch input, with Triton's integers and `debug` off or on
(`io ⊨[M] f`). The statements include memory safety. They follow from the
lemmas over mathematical integers in Proofs/RealCorrect.lean and from
`io.RunsSafely` in Proofs/NoOverflow.lean. The fp32 rounding is not part of
them. -/

noncomputable section

namespace VeriTile.Bench.Examples.HyperConnectionsWidth
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₃ₓ₂

/-- The scalar kernel. -/
specification mhc_width_triton (tau : ℝ) (hτ : tau ≠ 0) (M : TritonConfig) :
    mhcWidthIO tau ⊨[M] fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) :=
  KernelIO₃ₓ₂.Implements.toTriton (fun _ _ => mhc_width_correctness tau hτ)
    (scalar_runsSafely tau hτ) M

#guard_msgs (drop info) in
#stmtSurfaceSubset mhc_width_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  mhcWidthIO, VeriTile.Triton.KernelIO₃ₓ₂.ImplementsOn, VeriTile.Triton.KernelIO₃ₓ₂.StandardLaunch,
  VeriTile.Triton.KernelIO₃ₓ₂.B1, VeriTile.Triton.KernelIO₃ₓ₂.B2, VeriTile.Triton.KernelIO₃ₓ₂.B3,
  VeriTile.Triton.KernelIO₃ₓ₂.Bout1, VeriTile.Triton.KernelIO₃ₓ₂.Bout2]

/-- The optimized scalar kernel. -/
specification mhc_width_optimized_triton (tau : ℝ) (hτ : tau ≠ 0) (M : TritonConfig) :
    optimizedIO tau ⊨[M] fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) :=
  KernelIO₃ₓ₂.Implements.toTriton (fun _ _ => mhc_width_optimized_correctness tau hτ)
    (optimized_runsSafely tau hτ) M

#guard_msgs (drop info) in
#stmtSurfaceSubset mhc_width_optimized_triton ⊆ [VeriTile.Spec.Triton, VeriTile.Triton.TritonConfig,
  optimizedIO, VeriTile.Triton.KernelIO₃ₓ₂.ImplementsOn, VeriTile.Triton.KernelIO₃ₓ₂.StandardLaunch,
  VeriTile.Triton.KernelIO₃ₓ₂.B1, VeriTile.Triton.KernelIO₃ₓ₂.B2, VeriTile.Triton.KernelIO₃ₓ₂.B3,
  VeriTile.Triton.KernelIO₃ₓ₂.Bout1, VeriTile.Triton.KernelIO₃ₓ₂.Bout2]

end VeriTile.Bench.Examples.HyperConnectionsWidth

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
open VeriTile Triton LogSinkhorn
open scoped VeriTile.Triton.KernelIO₃ₓ₂

/-- Both matrix kernels. -/
specification mhc_width_matrix_triton (optimized : Bool) (S T D iters : Nat) (tau : ℝ)
    (hτ : tau ≠ 0) (M : TritonConfig) :
    matrixIO optimized S T D iters tau ⊨[M] fun res hres hpre =>
      (fun i => ((residualFormula (matrixTile res) (matrixTile hres) tau iters).data
        (matrixIndex i)).unbotD 0,
       fun i => ((branchFormula (matrixTile res) (matrixTile hpre) tau iters).data
        (matrixIndex i)).unbotD 0) :=
  KernelIO₃ₓ₂.Implements.toTriton
    (fun _ h => mhc_width_matrix_flat_correctness optimized S T D iters tau (standard_facts h).1 hτ)
    (matrix_runsSafely optimized S T D iters tau hτ) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
