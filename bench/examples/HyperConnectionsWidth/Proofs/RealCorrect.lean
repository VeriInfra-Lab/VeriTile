import bench.examples.HyperConnectionsWidth.IO
import bench.examples.HyperConnectionsWidth.Kernels
import bench.examples.HyperConnectionsWidth.Proofs.Real
import bench.examples.HyperConnectionsWidth.Proofs.Domain
import VeriTile.Triton.Math.Sinkhorn
import VeriTile.Triton.Math.MatrixRewrite
import VeriTile.Triton.Core
import VeriTile.Triton.Semantics
import VeriTile.Triton.Float
import VeriTile.Triton.DSL
import VeriTile.Triton.Memory.KernelSpec
import VeriTile.Meta.Specification
import VeriTile.Meta.StatementAudit

/-! Lemmas over the reals about the sources in Kernels.lean, with mathematical
integers. They are steps towards the correctness theorems in
../TritonCorrect.lean, which use Triton's integers and include memory safety.
Execution and memory lemmas are in Real.lean. Numerical casts are interpreted
over the reals. -/

namespace VeriTile.Bench.Examples.HyperConnectionsWidth

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType
  VeriTile.Triton.ComputeKernel.toAlgorithm? VeriTile.Triton.ComputeStmt.toAlgorithm?
  VeriTile.Triton.ComputeStmt.listToAlgorithm?

@[simp] private theorem source_except_ok_bind {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType

open VeriTile.Triton
open VeriTile.Triton.KernelIO₃ₓ₂ (Implements)
open scoped VeriTile.Triton.KernelIO₃ₓ₂

/-- The scalar width kernel computes the residual mix and branch input independently. -/
theorem mhc_width_correctness (tau : ℝ) (hτ : tau ≠ 0) :
    Spec.Real (mhcWidthIO tau ⊨ fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0,
       fun _ => Real.exp (hPre 0 / tau) * res 0)) := by
  have _domain := scalar_domain hτ
  refine KernelIO₃ₓ₂.Implements.intro _ ?_ ?_ ?_
  · exact mhcWidth_flattenOk tau
  · intro bounds s h1 h2 h3 h4 h5
    exact mhcWidth_traceSafe tau bounds s h1 h2 h3 h4 h5
  · intro s₀ res hRes hPre h1 h2 h3
    exact mhcWidth_region_run tau hτ s₀ res hRes hPre h1 h2 h3

section Optimized

set_option maxHeartbeats 5000000

attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

/-- The optimized implementation computes the same independent real formula. -/
theorem mhc_width_optimized_correctness (tau : ℝ) (hτ : tau ≠ 0) :
    Spec.Real (optimizedIO tau ⊨ fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0,
       fun _ => Real.exp (hPre 0 / tau) * res 0)) := by
  have _domain := scalar_domain hτ
  refine KernelIO₃ₓ₂.Implements.intro _
    ?_ ?_ ?_
  · exact optimized_flattenOk tau
  · intro bounds s h1 h2 h3 h4 h5
    exact optimized_traceSafe tau hτ bounds s h1 h2 h3 h4 h5
  · intro s res hRes hPre h1 h2 h3
    change ∃ s1, exec (optimizedKernel tau).toAlgKernel s = some s1 ∧ _
    rw [optimized_exec _ hτ]
    exact mhcWidth_region_run tau hτ s res hRes hPre h1 h2 h3

#axiomsClean mhc_width_optimized_correctness

end Optimized

#axiomsClean mhc_width_correctness

end VeriTile.Bench.Examples.HyperConnectionsWidth

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
open VeriTile Triton LogSinkhorn
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels

set_option maxHeartbeats 6400000

set_option linter.unusedSimpArgs false

noncomputable def residualFormula (res : Tile .real [S, D]) (logits : Tile .real [S, S])
    (tau : ℝ) (iters : Nat) : Tile .real [S, D] := Tile.dot [] (weights (scale logits tau) iters) res

noncomputable def branchFormula (res : Tile .real [S, D]) (logits : Tile .real [S, T])
    (tau : ℝ) (iters : Nat) : Tile .real [T, D] :=
  Tile.dot [] (Tile.transpose [] (weights (scale logits tau) iters)) res

theorem mhc_width_matrix_correct (S T D iters : Nat) (tau : ℝ)
    (hShape : MatrixShapes S T D)
    (hτ : tau ≠ 0) (s : BlockState) :
    Spec.Real (∃ t, exec (matrixOriginal S T D iters tau) s = some t ∧
      (∀ i : TileIndex [S, D], t.readMem "res_mix" (s.pid * (S * D) + i.1.val * D + i.2.1.val) =
        ((residualFormula (readMatrix s "res" (s.pid * (S * D)) S D)
          (readMatrix s "h_res" 0 S S) tau iters).data i)) ∧
      (∀ i : TileIndex [T, D], t.readMem "branch_in" (s.pid * (T * D) + i.1.val * D + i.2.1.val) =
        ((branchFormula (readMatrix s "res" (s.pid * (S * D)) S D)
          (readMatrix s "h_pre" 0 S T) tau iters).data i)) ∧
      (∀ (r : RegionName) o,
        (r ≠ "res_mix" ∨ ∀ i : TileIndex [S, D], o ≠ s.pid * (S * D) + i.1.val * D + i.2.1.val) →
        (r ≠ "branch_in" ∨ ∀ i : TileIndex [T, D], o ≠ s.pid * (T * D) + i.1.val * D + i.2.1.val) →
        t.mem r o = s.mem r o)) := by
  have _residual := residual_domain (Nat.pos_of_isPowerOfTwo hShape.1) hτ iters
  have _branch := branch_domain (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.1) hτ iters
  exact matrix_original_run S T D iters tau hShape s

#axiomsClean mhc_width_matrix_correct

theorem mhc_width_matrix_optimized_correct (S T D iters : Nat) (tau : ℝ)
    (hShape : MatrixShapes S T D)
    (hτ : tau ≠ 0) (s : BlockState) :
    Spec.Real (∃ t, exec (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau) s = some t ∧
      (∀ i : TileIndex [S, D], t.readMem "res_mix" (s.pid * (S * D) + i.1.val * D + i.2.1.val) =
        ((residualFormula (readMatrix s "res" (s.pid * (S * D)) S D)
          (readMatrix s "h_res" 0 S S) tau iters).data i)) ∧
      (∀ i : TileIndex [T, D], t.readMem "branch_in" (s.pid * (T * D) + i.1.val * D + i.2.1.val) =
        ((branchFormula (readMatrix s "res" (s.pid * (S * D)) S D)
          (readMatrix s "h_pre" 0 S T) tau iters).data i)) ∧
      (∀ (r : RegionName) o,
        (r ≠ "res_mix" ∨ ∀ i : TileIndex [S, D], o ≠ s.pid * (S * D) + i.1.val * D + i.2.1.val) →
        (r ≠ "branch_in" ∨ ∀ i : TileIndex [T, D], o ≠ s.pid * (T * D) + i.1.val * D + i.2.1.val) →
        t.mem r o = s.mem r o)) := by
  have _residual := residual_domain (Nat.pos_of_isPowerOfTwo hShape.1) hτ iters
  have _branch := branch_domain (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.1) hτ iters
  exact matrix_optimized_run S T D iters tau hShape s

#axiomsClean mhc_width_matrix_optimized_correct

open scoped VeriTile.Triton.KernelIO₃ₓ₂

/-- The complete pointer kernel computes both independent matrix formulas and
preserves every flat cell outside their output windows. -/
theorem mhc_width_matrix_flat_correctness (optimized : Bool)
    (S T D iters : Nat) (tau : ℝ) (hShape : MatrixShapes S T D)
    (hτ : tau ≠ 0) :
    Spec.Real (matrixIO optimized S T D iters tau ⊨ fun res hres hpre =>
      (fun i => ((residualFormula (matrixTile res) (matrixTile hres) tau iters).data
        (matrixIndex i)).unbotD 0,
       fun i => ((branchFormula (matrixTile res) (matrixTile hpre) tau iters).data
        (matrixIndex i)).unbotD 0)) := by
  have _residual := residual_domain (Nat.pos_of_isPowerOfTwo hShape.1) hτ iters
  have _branch := branch_domain (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.1) hτ iters
  refine KernelIO₃ₓ₂.Implements.intro _ ?_ ?_ ?_
  · simpa only [matrixIO, apply_ite] using Memory.flattenOk optimized S T D iters tau
  · intro bounds s h1 h2 h3 h4 h5
    simp only [matrixIO, Nat.zero_add] at h1 h2 h3 h4 h5
    simpa only [matrixIO, apply_ite] using Memory.traceSafe optimized S T D iters tau bounds s h1 h2 h3 h4 h5
  · intro s xs ys zs hx hy hz
    simpa only [matrixIO, apply_ite, residualFormula, branchFormula] using
      matrix_region_run optimized S T D iters tau hShape (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.1) hτ s xs ys zs hx hy hz

#axiomsClean mhc_width_matrix_flat_correctness

end VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
