import bench.examples.HyperConnectionsDepth.RealCorrect
import bench.examples.HyperConnectionsDepth.Proofs.NoOverflow

/-! HyperConnectionsDepth on Triton 3.7.1: every standard launch computes the
connection, with Triton's integers and `debug` off or on (`io ⊨[M] f`). The
statements follow from the real correctness theorems and freedom from integer
overflow. The fp32 rounding is not part of them. -/

noncomputable section

namespace VeriTile.Bench.Examples.HyperConnectionsDepth
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₃

/-- The scalar kernel. -/
specification mhc_depth_triton (tau : ℝ) (hτ : tau ≠ 0) (M : TritonConfig) :
    mhcDepthIO tau ⊨[M] fun resMix branchOut hPost _ =>
      resMix 0 + Real.exp (hPost 0 / tau) * branchOut 0 :=
  KernelIO₃.Implements.toTriton (fun _ _ => mhc_depth_correctness tau hτ)
    (scalar_noOverflow tau hτ) M

/-- The optimized scalar kernel. -/
specification mhc_depth_optimized_triton (tau : ℝ) (hτ : tau ≠ 0) (M : TritonConfig) :
    optimizedIO tau ⊨[M] fun resMix branchOut hPost _ =>
      resMix 0 + Real.exp (hPost 0 / tau) * branchOut 0 :=
  KernelIO₃.Implements.toTriton (fun _ _ => mhc_depth_optimized_correctness tau hτ)
    (optimized_noOverflow tau hτ) M

end VeriTile.Bench.Examples.HyperConnectionsDepth

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
open VeriTile Triton LogSinkhorn
open scoped VeriTile.Triton.KernelIO₃

/-- Both matrix kernels. -/
specification mhc_depth_matrix_triton (optimized : Bool) (S T D iters : Nat) (tau : ℝ)
    (hτ : tau ≠ 0) (M : TritonConfig) :
    matrixIO optimized S T D iters tau ⊨[M] fun res branch logits i =>
      ((formula (matrixTile res) (matrixTile branch) (matrixTile logits) tau iters).data
        (matrixIndex i)).unbotD 0 :=
  KernelIO₃.Implements.toTriton
    (fun _ h => mhc_depth_matrix_flat_correctness optimized S T D iters tau (standard_facts h).1 hτ)
    (matrix_noOverflow optimized S T D iters tau hτ) M

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
