import bench.examples.HyperConnectionsDepth.Kernels
import VeriTile.Triton.Semantics.ShapeValid

/-! Triton's launch-time shape condition for the HyperConnectionsDepth matrix
kernels. Both the real proofs and the floating-point proofs use it; neither
imports the other. -/

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
open VeriTile Triton
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels

/-- Triton's launch-time shape condition for the matrix kernels: every tile
dimension is a power of two and every two-dimensional tile has at most 2^20
elements (Triton rejects other block shapes at compile time). -/
def MatrixShapes (S T D : Nat) : Prop :=
  S.isPowerOfTwo ∧ T.isPowerOfTwo ∧ D.isPowerOfTwo ∧
    S * S ≤ 1048576 ∧ S * T ≤ 1048576 ∧ S * D ≤ 1048576 ∧ T * D ≤ 1048576

theorem MatrixShapes.facts {S T D : Nat} (h : MatrixShapes S T D) :
    S.isPowerOfTwo ∧ T.isPowerOfTwo ∧ D.isPowerOfTwo ∧
    S * S ≤ 1048576 ∧ S * T ≤ 1048576 ∧ S * D ≤ 1048576 ∧ T * D ≤ 1048576 ∧
    T * S ≤ 1048576 ∧ D * S ≤ 1048576 ∧ D * T ≤ 1048576 ∧
    S ≤ 1048576 ∧ T ≤ 1048576 ∧ D ≤ 1048576 := by
  obtain ⟨hS, hT, hD, h1, h2, h3, h4⟩ := h
  have pS := Nat.pos_of_isPowerOfTwo hS
  refine ⟨hS, hT, hD, h1, h2, h3, h4, by rwa [Nat.mul_comm], by rwa [Nat.mul_comm],
    by rwa [Nat.mul_comm], ?_, ?_, ?_⟩
  · exact le_trans (Nat.le_mul_of_pos_right S pS) h1
  · exact le_trans (Nat.le_mul_of_pos_left T pS) h2
  · exact le_trans (Nat.le_mul_of_pos_left D pS) h3

/-- Under `MatrixShapes`, both matrix sources are shape-valid. -/
theorem matrixOriginal_computeShapesValid {S T D iters : Nat} {tau : ℝ} (h : MatrixShapes S T D) :
    (matrixOriginal S T D iters tau).ShapesValid := by
  obtain ⟨hS, hT, hD, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := h.facts
  simp [matrixOriginal, matrixKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis, *]

theorem matrixOptimized_computeShapesValid {S T D iters : Nat} {tau : ℝ} (h : MatrixShapes S T D) :
    (matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D iters tau).ShapesValid := by
  obtain ⟨hS, hT, hD, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := h.facts
  simp [matrixOptimizedKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis, *]

end VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
