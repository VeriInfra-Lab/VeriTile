import bench.examples.HyperConnectionsDepth.IO
import bench.examples.HyperConnectionsDepth.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow
import VeriTile.Triton.Memory.StrictLoop

/-! HyperConnectionsDepth computes no integer outside its Triton type.

The scalar kernels address `pid` and `0` and compute no integer. The matrix
kernels compute `pid * (S * D) + s * D + d`, `pid * (T * D) + t * D + d` and
`t * S + s` in int32. Each window ends by 2^31 in a standard launch, so every
partial sum is an int32 value. -/

noncomputable section

namespace VeriTile.Bench.Examples.HyperConnectionsDepth
open VeriTile Triton
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.ok_bind_eq

section Scalar

set_option maxHeartbeats 5000000

/-- The scalar kernels compute no integer: the offsets are `pid` and `0`. -/
private theorem scalar_agree (optimized : Bool) (tau : ℝ) (s : BlockState) :
    stepStmtsR strictInt
        (if optimized then (optimizedKernel tau).toAlgKernel
         else (mhcDepthConnectionKernel "res_mix" "branch_out" "h_post" "out" 1 1 1 0 tau).toAlgKernel).body s =
      stepStmts (if optimized then (optimizedKernel tau).toAlgKernel
         else (mhcDepthConnectionKernel "res_mix" "branch_out" "h_post" "out" 1 1 1 0 tau).toAlgKernel).body s := by
  cases optimized <;>
  simp [optimizedKernel, scalarKernel, mhcDepthConnectionKernel, ComputeKernel.toAlgKernel,
    stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
    BlockState.writeMemTypedR, Option.bind]

theorem scalar_noOverflow (tau : ℝ) (hτ : tau ≠ 0) : (mhcDepthIO tau).NoOverflow := by
  refine .intro _ (mhcDepth_flattenOk tau)
    (fun b s _ h1 h2 h3 h4 _ => mhcDepth_traceSafe tau b s h1 h2 h3 h4)
    fun xs ys zs s _ hx hy hz => ?_
  obtain ⟨t, ht, -⟩ := mhcDepth_region_run tau hτ s xs ys zs hx hy hz
  exact .of_agree (scalar_agree Bool.false tau s) ht

theorem optimized_noOverflow (tau : ℝ) (hτ : tau ≠ 0) : (optimizedIO tau).NoOverflow := by
  refine .intro _ (optimized_flattenOk tau)
    (fun b s _ h1 h2 h3 h4 _ => optimized_traceSafe tau hτ b s h1 h2 h3 h4)
    fun xs ys zs s _ hx hy hz => ?_
  obtain ⟨t, ht, -⟩ := mhcDepth_region_run tau hτ s xs ys zs hx hy hz
  exact .of_agree (scalar_agree Bool.true tau s) ((optimized_exec tau hτ s).trans ht)

end Scalar

end VeriTile.Bench.Examples.HyperConnectionsDepth

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
open VeriTile Triton LogSinkhorn
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels

attribute [local simp] ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.ok_bind_eq

set_option linter.unusedSimpArgs false

set_option maxHeartbeats 6400000

/-- The named sizes are int32 beside the tensors they meet: `D`, `S`,
`S * D` and `T * D`. Triton rejects a larger one. -/
private theorem const_fits {S T D : Nat} (hShape : MatrixShapes S T D) :
    (∀ v ∈ [D, S, S * D, T * D],
      IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
        (Tile.scalar v : Tile .nat []).data = some (Tile.scalar v : Tile .nat []).data) := by
  obtain ⟨-, -, -, -, hSD, hTD, -, -, -, hS, -, hD⟩ := hShape.facts
  intro v hv
  refine IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => ?_
  simp only [Tile.scalar, IntCheck.i32_hi]
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl <;> omega

private theorem body_strict_eq (A B : Nat) (t : BlockState) :
    stepStmtsR strictInt (LogSinkhorn.body A B) t = stepStmts (LogSinkhorn.body A B) t := by
  simp [LogSinkhorn.body, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def]
  rfl

/-- The shared prefix (14 statements) and Sinkhorn loop of both matrix
kernels run identically in the strict integer mode and in the exact
semantics; the loop leaves every register the suffix reads. -/
private theorem prefix_loop_strict (S T D iters : Nat) (tau : ℝ)
    (s : BlockState) (hShape : MatrixShapes S T D)
    (hres : s.pid * (S * D) + S * D ≤ 2147483648)
    (hbranch : s.pid * (T * D) + T * D ≤ 2147483648) :
    ∃ a t, stepStmts ((matrixOriginal S T D iters tau).body.take 14) s = some a ∧
      stepStmtsR strictInt ((matrixOriginal S T D iters tau).body.take 14) s = some a ∧
      stepStmt (.forLoop "iter" iters (LogSinkhorn.body T S)) a = some t ∧
      stepStmtR strictInt (.forLoop "iter" iters (LogSinkhorn.body T S)) a = some t ∧
      (∃ z, t.regs .real [T, S] "z" = some z) ∧ (∃ u, t.regs .real [T] "u" = some u) ∧
      (∃ v, t.regs .real [S] "v" = some v) ∧ (∃ x, t.regs .real [S, D] "res_mix" = some x) ∧
      (∃ y, t.regs .real [T, D] "branch_out" = some y) ∧
      t.regs .nat [] "b" = some (Tile.scalar s.pid) ∧
      t.regs .nat [S] "offs_s" = some (Tile.vec (fun i => i.val)) ∧
      t.regs .nat [D] "offs_d" = some (Tile.vec (fun i => i.val)) ∧ t.pids = s.pids := by
  have cD := const_fits hShape D (by simp)
  have cS := const_fits hShape S (by simp)
  have cSD := const_fits hShape (S * D) (by simp)
  have cTD := const_fits hShape (T * D) (by simp)
  obtain ⟨hS, hT, hD, -, -, -, hTS, -, -, -, -, -⟩ := hShape.facts
  have pS := Nat.pos_of_isPowerOfTwo hS
  have pD := Nat.pos_of_isPowerOfTwo hD
  simp only [BlockState.pid_eq] at hres hbranch
  obtain ⟨r1, r2, r3⟩ := rowMajor_i32 ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D)) S D
    (by push_cast; rfl) pD hres
  obtain ⟨b1, b2, b3⟩ := rowMajor_i32 ((s.pids 0 : Int) * ((T : Int) * (D : Int))) (s.pids 0 * (T * D)) T D
    (by push_cast; rfl) pD hbranch
  obtain ⟨h1, -, h3⟩ := rowMajor_i32 0 0 T S (by simp) pS (by omega)
  have rs := fitAll_i32_scalar ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D))
    (by push_cast; rfl) (by nlinarith)
  have bs := fitAll_i32_scalar ((s.pids 0 : Int) * ((T : Int) * (D : Int))) (s.pids 0 * (T * D))
    (by push_cast; rfl) (by nlinarith)
  simp only [zero_add] at h3
  obtain ⟨a, ha, hz, hu, hv, hres0, hbranch0, hb, hs, hd, hm, hp⟩ := prefix_run S T D iters tau s
  obtain ⟨t, ht, hz', hu', hv', hmem, hpids, hr⟩ :=
    loop_run (scale (readMatrix s "h_post" 0 T S) tau) iters a hz hu hv
  refine ⟨a, t, ha, ?_, ht, ?_, ⟨_, hz'⟩, ⟨_, hu'⟩, ⟨_, hv'⟩,
    ⟨_, (hr .real [S, D] "res_mix" (by decide) (by decide) (by decide)).trans hres0⟩,
    ⟨_, (hr .real [T, D] "branch_out" (by decide) (by decide) (by decide)).trans hbranch0⟩,
    (hr .nat [] "b" (by decide) (by decide) (by decide)).trans hb,
    (hr .nat [S] "offs_s" (by decide) (by decide) (by decide)).trans hs,
    (hr .nat [D] "offs_d" (by decide) (by decide) (by decide)).trans hd, hpids.trans hp⟩
  · rw [← ha]
    simp [matrixOriginal, matrixKernel, ComputeKernel.body, ComputeKernel.toAlgKernel, List.take,
      stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
      NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, TileShape.insertAxis, cD, cS, cSD, cTD, r1, r2, r3, b1, b2, b3, h1, h3, rs, bs]
  · rw [stepStmtR, stepForLoopAuxR_eq_of_body _ "iter" iters _ (fun _ => True)
      (fun t k _ _ => body_strict_eq T S _) (fun _ _ _ _ _ _ => trivial)]
    · rw [← stepForLoopAux.forLoop_unfold]; exact ht
    · trivial

private theorem original_body (S T D iters : Nat) (tau : ℝ) :
    (matrixOriginal S T D iters tau).toAlgKernel.body =
      (matrixOriginal S T D iters tau).body.take 14 ++
        .forLoop "iter" iters (LogSinkhorn.body T S) :: (matrixOriginal S T D iters tau).body.drop 15 :=
  rfl

private theorem optimized_body (S T D iters : Nat) (tau : ℝ) :
    (matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D iters tau).toAlgKernel.body =
      (matrixOriginal S T D iters tau).body.take 14 ++
        .forLoop "iter" iters (LogSinkhorn.body T S) ::
          (matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D iters tau).body.drop 15 :=
  rfl

/-- Both matrix kernels step identically in the strict integer mode and in the
exact semantics while both of the program's windows end by `2^31`. -/
theorem matrix_agree (optimized : Bool) (S T D iters : Nat) (tau : ℝ)
    (s : BlockState) (hShape : MatrixShapes S T D)
    (hres : s.pid * (S * D) + S * D ≤ 2147483648)
    (hbranch : s.pid * (T * D) + T * D ≤ 2147483648) :
    stepStmtsR strictInt (matrixIO optimized S T D iters tau).kernel.toAlgKernel.body s =
      stepStmts (matrixIO optimized S T D iters tau).kernel.toAlgKernel.body s := by
  have cD := const_fits hShape D (by simp)
  have cS := const_fits hShape S (by simp)
  have cSD := const_fits hShape (S * D) (by simp)
  have cTD := const_fits hShape (T * D) (by simp)
  obtain ⟨a, t, ha, hpre, ht, hloop, ⟨_, hz⟩, ⟨_, hu⟩, ⟨_, hv⟩, ⟨_, hx⟩, ⟨_, hy⟩, hb, hs, hd, hp⟩ :=
    prefix_loop_strict S T D iters tau s hShape hres hbranch
  obtain ⟨hS, hT, hD, -, -, -, hTS, -, -, -, -, -⟩ := hShape.facts
  have pS := Nat.pos_of_isPowerOfTwo hS
  have pD := Nat.pos_of_isPowerOfTwo hD
  simp only [BlockState.pid_eq] at hres hbranch
  obtain ⟨r1, r2, r3⟩ := rowMajor_i32 ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D)) S D
    (by push_cast; rfl) pD hres
  have rs := fitAll_i32_scalar ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D))
    (by push_cast; rfl) (by nlinarith)
  cases optimized
  all_goals
    simp only [matrixIO, Bool.false_eq_true, ↓reduceIte]
    first | rw [original_body] | rw [optimized_body]
    rw [stepStmtsR_append, hpre, stepStmts.append_some ha]
    change stepStmtsR strictInt _ a = _
    simp only [stepStmtsR, hloop, stepStmts.cons_some ht]
    simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
      ComputeKernel.toAlgKernel, List.drop,
      stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
      hz, hu, hv, hx, hy, hb, hs, hd, hp, Option.bind,
      NumericDType.add, NumericDType.mul, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, TileShape.insertAxis, cD, cS, cSD, cTD, r1, r2, r3, rs, BlockState.writeMemTypedR]

/-- The sizes and windows of a standard launch of the matrix kernels. -/
theorem standard_facts {optimized : Bool} {S T D iters pid : Nat} {tau : ℝ}
    (h : (matrixIO optimized S T D iters tau).StandardLaunch pid) :
    MatrixShapes S T D ∧ pid * (S * D) + S * D ≤ 2147483648 ∧
      pid * (T * D) + T * D ≤ 2147483648 := by
  cases optimized
  all_goals
    obtain ⟨⟨h1, -⟩, h3⟩ := h
    simp [matrixIO, matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.toAlgKernel,
      Kernel.ShapesValid, TileShape.eraseAxis] at h1
    simp [matrixIO] at h3
    rw [Nat.mul_comm T S] at h1
    simp only [MatrixShapes]
    tauto

theorem matrix_noOverflow (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (hτ : tau ≠ 0) :
    (matrixIO optimized S T D iters tau).NoOverflow := by
  refine .intro _ (by simpa only [matrixIO, apply_ite] using Memory.flattenOk optimized S T D iters tau)
    (fun b s _ h1 h2 h3 h4 _ => ?_) fun xs ys zs s hP hx hy hz => ?_
  · simp only [matrixIO, Nat.zero_add] at h1 h2 h3 h4
    simpa only [matrixIO, apply_ite] using Memory.traceSafe optimized S T D iters tau b s h1 h2 h3 h4
  · obtain ⟨hShape, hS, hT⟩ := standard_facts hP
    obtain ⟨t, ht, -⟩ := matrix_region_run optimized S T D iters tau hShape
      (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.1) hτ s xs ys zs
      (by simpa only [matrixIO] using hx) (by simpa only [matrixIO] using hy)
      (by simpa only [matrixIO] using hz)
    refine .of_agree (matrix_agree optimized S T D iters tau s hShape hS hT) (s' := t) ?_
    simpa only [matrixIO, apply_ite] using ht

end VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
