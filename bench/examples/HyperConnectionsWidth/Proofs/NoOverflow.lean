import bench.examples.HyperConnectionsWidth.IO
import bench.examples.HyperConnectionsWidth.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow
import VeriTile.Triton.Memory.StrictLoop

/-! HyperConnectionsWidth computes no integer outside its Triton type.

The scalar kernels address `pid` and `0` and compute no integer. The matrix
kernels compute `pid * (S * D) + s * D + d`, `pid * (T * D) + t * D + d`,
`s * S + s'` and `s * T + t` in int32. Each window ends by 2^31 in a standard
launch, so every partial sum is an int32 value. -/

noncomputable section

namespace VeriTile.Bench.Examples.HyperConnectionsWidth
open VeriTile Triton
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.ok_bind_eq

section Scalar

set_option maxHeartbeats 5000000

/-- The scalar kernels compute no integer: the offsets are `pid` and `0`. -/
private theorem scalar_agree (optimized : Bool) (tau : ℝ) (s : BlockState) :
    stepStmtsR strictInt
        (if optimized then (optimizedKernel tau).toAlgKernel
         else (mhcWidthConnectionKernel "res" "h_res" "h_pre" "res_mix" "branch_in" 1 1 1 0 tau).toAlgKernel).body s =
      stepStmts (if optimized then (optimizedKernel tau).toAlgKernel
         else (mhcWidthConnectionKernel "res" "h_res" "h_pre" "res_mix" "branch_in" 1 1 1 0 tau).toAlgKernel).body s := by
  cases optimized <;>
  simp [optimizedKernel, scalarKernel, mhcWidthConnectionKernel, ComputeKernel.toAlgKernel,
    stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
    BlockState.writeMemTypedR, Option.bind]

theorem scalar_noOverflow (tau : ℝ) (hτ : tau ≠ 0) : (mhcWidthIO tau).NoOverflow := by
  refine .intro _ (mhcWidth_flattenOk tau)
    (fun b s _ h1 h2 h3 h4 h5 => mhcWidth_traceSafe tau b s h1 h2 h3 h4 h5)
    fun xs ys zs s _ hx hy hz => ?_
  obtain ⟨t, ht, -⟩ := mhcWidth_region_run tau hτ s xs ys zs hx hy hz
  exact .of_agree (scalar_agree Bool.false tau s) ht

theorem optimized_noOverflow (tau : ℝ) (hτ : tau ≠ 0) : (optimizedIO tau).NoOverflow := by
  refine .intro _ (optimized_flattenOk tau)
    (fun b s _ h1 h2 h3 h4 h5 => optimized_traceSafe tau hτ b s h1 h2 h3 h4 h5)
    fun xs ys zs s _ hx hy hz => ?_
  obtain ⟨t, ht, -⟩ := mhcWidth_region_run tau hτ s xs ys zs hx hy hz
  exact .of_agree (scalar_agree Bool.true tau s) ((optimized_exec tau hτ s).trans ht)

end Scalar

end VeriTile.Bench.Examples.HyperConnectionsWidth

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
open VeriTile Triton LogSinkhorn
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels

attribute [local simp] ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.ok_bind_eq

set_option linter.unusedSimpArgs false

private theorem fit {sh : TileShape} (v : TileIndex sh → Int) (n : TileIndex sh → Nat)
    (hv : ∀ i, v i = (n i : Int)) (h : ∀ i, n i < 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck) v = some v :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide) n hv fun i => by
    simp only [IntCheck.i32_hi]
    have := h i
    omega

/-- The int32 offsets of a row-major `A × B` window at `base`: every partial
sum Triton computes lies below `base + A * B`. -/
private theorem window_fits (baseZ : Int) (base A B : Nat) (hbase : baseZ = (base : Int))
    (hB : 0 < B) (hw : base + A * B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
          (fun i : TileIndex [A, 1] => ((i.1.val : Nat) : Int) * (B : Int)) =
        some (fun i : TileIndex [A, 1] => ((i.1.val : Nat) : Int) * (B : Int)) ∧
      IntCheck.fitAll .strict (IntType.i32 : IntCheck)
          (fun i : TileIndex [A, 1] => baseZ + ((i.1.val : Nat) : Int) * (B : Int)) =
        some (fun i : TileIndex [A, 1] => baseZ + ((i.1.val : Nat) : Int) * (B : Int)) ∧
      IntCheck.fitAll .strict (IntType.i32 : IntCheck)
          (fun i : TileIndex [A, B] =>
            baseZ + ((i.1.val : Nat) : Int) * (B : Int) + ((i.2.1.val : Nat) : Int)) =
        some (fun i : TileIndex [A, B] =>
            baseZ + ((i.1.val : Nat) : Int) * (B : Int) + ((i.2.1.val : Nat) : Int)) := by
  subst hbase
  have hlt : ∀ (a : Fin A) (b : Fin B), base + a.val * B + b.val < 2147483648 := fun a b =>
    lt_of_lt_of_le (TraceProofs.matrix_offset_lt base A B a b) hw
  refine ⟨fit _ (fun i => i.1.val * B) (fun _ => by push_cast; rfl) fun i => ?_,
    fit _ (fun i => base + i.1.val * B) (fun _ => by push_cast; rfl) fun i => ?_,
    fit _ (fun i => base + i.1.val * B + i.2.1.val) (fun _ => by push_cast; rfl)
      fun i => hlt i.1 i.2.1⟩
  · have := hlt i.1 ⟨0, hB⟩; simp only at this ⊢; omega
  · have := hlt i.1 ⟨0, hB⟩; simp only at this ⊢; omega

/-- The named sizes are int32 beside the tensors they meet: `D`, `S`, `T`,
`S * D` and `T * D`. Triton rejects a larger one. -/
private theorem const_fits {S T D : Nat} (hShape : MatrixShapes S T D) :
    (∀ v ∈ [D, S, T, S * D, T * D],
      IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
        (Tile.scalar v : Tile .nat []).data = some (Tile.scalar v : Tile .nat []).data) := by
  obtain ⟨-, -, -, -, -, hSD, hTD, -, -, -, hS, hT, hD⟩ := hShape.facts
  intro v hv
  refine IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => ?_
  simp only [Tile.scalar, IntCheck.i32_hi]
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl <;> omega

private theorem scalar_fits (z : Int) (v : Nat) (hz : z = (v : Int)) (h : v < 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck) (Tile.scalar z : Tile .int []).data =
      some (Tile.scalar z : Tile .int []).data :=
  fit _ (fun _ => v) (fun _ => hz) fun _ => h

private theorem body_strict_eq (A B : Nat) (t : BlockState) :
    stepStmtsR (MachineModel.strict .triv) (LogSinkhorn.body A B) t = stepStmts (LogSinkhorn.body A B) t := by
  simp [LogSinkhorn.body, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def]
  rfl

private theorem loop_strict_eq (A B iters : Nat) (t : BlockState) :
    stepStmtR (MachineModel.strict .triv) (.forLoop "iter" iters (LogSinkhorn.body A B)) t =
      stepStmt (.forLoop "iter" iters (LogSinkhorn.body A B)) t := by
  rw [stepStmtR, stepForLoopAux.forLoop_unfold, stepForLoopAuxR_eq_of_body _ "iter" iters _
    (fun _ => True) (fun t k _ _ => body_strict_eq A B _) (fun _ _ _ _ _ _ => trivial)]
  trivial

private theorem original_body (S T D iters : Nat) (tau : ℝ) :
    (matrixOriginal S T D iters tau).toAlgKernel.body =
      (matrixOriginal S T D iters tau).body.take 12 ++
        .forLoop "iter" iters (LogSinkhorn.body S S) ::
        (((matrixOriginal S T D iters tau).body.drop 13).take 7 ++
        .forLoop "iter" iters (LogSinkhorn.body S T) :: (matrixOriginal S T D iters tau).body.drop 21) :=
  rfl

private theorem optimized_body (S T D iters : Nat) (tau : ℝ) :
    (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).toAlgKernel.body =
      (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).body.take 12 ++
        .forLoop "iter" iters (LogSinkhorn.body S S) ::
        (((matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).body.drop 13).take 7 ++
        .forLoop "iter" iters (LogSinkhorn.body S T) ::
          (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).body.drop 21) :=
  rfl

set_option maxHeartbeats 6400000 in
/-- The strict integer run and the mathematical run take the same steps. -/
theorem matrix_agree (optimized : Bool) (S T D iters : Nat) (tau : ℝ)
    (s : BlockState) (hShape : MatrixShapes S T D)
    (hres : s.pid * (S * D) + S * D ≤ 2147483648)
    (hbranch : s.pid * (T * D) + T * D ≤ 2147483648) :
    stepStmtsR strictInt (matrixIO optimized S T D iters tau).kernel.toAlgKernel.body s =
      stepStmts (matrixIO optimized S T D iters tau).kernel.toAlgKernel.body s := by
  have cD := const_fits hShape D (by simp)
  have cS := const_fits hShape S (by simp)
  have cT := const_fits hShape T (by simp)
  have cSD := const_fits hShape (S * D) (by simp)
  have cTD := const_fits hShape (T * D) (by simp)
  obtain ⟨hS, hT, hD, hSS, hST, -, -, -, -, -, -, -, -⟩ := hShape.facts
  have pS := Nat.pos_of_isPowerOfTwo hS
  have pT := Nat.pos_of_isPowerOfTwo hT
  have pD := Nat.pos_of_isPowerOfTwo hD
  simp only [BlockState.pid_eq] at hres hbranch
  obtain ⟨r1, r2, r3⟩ := window_fits ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D)) S D
    (by push_cast; rfl) pD hres
  obtain ⟨b1, b2, b3⟩ := window_fits ((s.pids 0 : Int) * ((T : Int) * (D : Int))) (s.pids 0 * (T * D)) T D
    (by push_cast; rfl) pD hbranch
  obtain ⟨h1, -, h3⟩ := window_fits 0 0 S S (by simp) pS (by omega)
  obtain ⟨p1, -, p3⟩ := window_fits 0 0 S T (by simp) pT (by omega)
  have rs := scalar_fits ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D))
    (by push_cast; rfl) (by nlinarith)
  have bs := scalar_fits ((s.pids 0 : Int) * ((T : Int) * (D : Int))) (s.pids 0 * (T * D))
    (by push_cast; rfl) (by nlinarith)
  simp only [zero_add] at h3 p3
  cases optimized
  all_goals
    simp only [matrixIO, Bool.false_eq_true, ↓reduceIte]
    first | rw [original_body] | rw [optimized_body]
    apply stepStmtsR_eq_append
    · simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body, ComputeKernel.toAlgKernel,
        List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def,
        BlockState.setReg, NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, r1, r2, r3, h1, h3, rs]
    intro a ha
    simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body, ComputeKernel.toAlgKernel,
        List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def,
        BlockState.setReg, NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR] at ha
    subst ha
    apply stepStmtsR_eq_cons _ _ _ _ (loop_strict_eq S S iters _)
    intro t1 ht1
    have hr := LogSinkhorn.loop_register S S iters _ t1 ht1
    have hx1 := hr .real [S, D] "residuals" (by decide) (by decide) (by decide)
    have hb1 := hr .nat [] "b" (by decide) (by decide) (by decide)
    have hs1 := hr .nat [S] "offs_s" (by decide) (by decide) (by decide)
    have ht1' := hr .nat [T] "offs_t" (by decide) (by decide) (by decide)
    have hd1 := hr .nat [D] "offs_d" (by decide) (by decide) (by decide)
    have hp1 : t1.pids 0 = s.pids 0 := by simpa using stepStmt_pid ht1
    apply stepStmtsR_eq_append
    · cases hz : t1.regs .real [S, S] "z" <;> cases hu : t1.regs .real [S] "u" <;>
        cases hv : t1.regs .real [S] "v" <;>
        simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body, ComputeKernel.toAlgKernel,
        List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def,
        BlockState.setReg, NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, hz, hu, hv, hx1, hb1, hs1, ht1', hd1, hp1, p1, p3]
    intro q hq
    cases hz : t1.regs .real [S, S] "z" <;> cases hu : t1.regs .real [S] "u" <;>
      cases hv : t1.regs .real [S] "v" <;>
      simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body, ComputeKernel.toAlgKernel,
        List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def,
        BlockState.setReg, NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, hz, hu, hv, hx1, hb1, hs1, ht1', hd1, hp1] at hq
    subst hq
    apply stepStmtsR_eq_cons _ _ _ _ (loop_strict_eq S T iters _)
    intro t2 ht2
    have hr2 := LogSinkhorn.loop_register S T iters _ t2 ht2
    have hx2 := hr2 .real [S, D] "residuals" (by decide) (by decide) (by decide)
    have hm2 := hr2 .real [S, D] "res_mix" (by decide) (by decide) (by decide)
    have hb2 := hr2 .nat [] "b" (by decide) (by decide) (by decide)
    have hs2 := hr2 .nat [S] "offs_s" (by decide) (by decide) (by decide)
    have ht2' := hr2 .nat [T] "offs_t" (by decide) (by decide) (by decide)
    have hd2 := hr2 .nat [D] "offs_d" (by decide) (by decide) (by decide)
    have hp2 : t2.pids 0 = s.pids 0 := by
      have := stepStmt_pid ht2
      simp only [BlockState.pid_eq] at this
      rw [this]
      exact hp1
    cases hz2 : t2.regs .real [S, T] "z" <;> cases hu2 : t2.regs .real [S] "u" <;>
      cases hv2 : t2.regs .real [T] "v" <;>
      simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body, ComputeKernel.toAlgKernel,
        List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def,
        BlockState.setReg, NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, hz2, hu2, hv2, hx2, hm2, hb2, hs2, ht2', hd2, hp2, hx1, hb1, hs1,
        ht1', hd1, r1, r2, r3, rs, b1, b2, b3, bs]

set_option maxHeartbeats 6400000 in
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
    simp only [MatrixShapes]
    tauto

theorem matrix_noOverflow (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (hτ : tau ≠ 0) :
    (matrixIO optimized S T D iters tau).NoOverflow := by
  refine .intro _ (by simpa only [matrixIO, apply_ite] using Memory.flattenOk optimized S T D iters tau)
    (fun b s _ h1 h2 h3 h4 h5 => ?_) fun xs ys zs s hP hx hy hz => ?_
  · simp only [matrixIO, Nat.zero_add] at h1 h2 h3 h4 h5
    simpa only [matrixIO, apply_ite] using Memory.traceSafe optimized S T D iters tau b s h1 h2 h3 h4 h5
  · obtain ⟨hShape, hS, hT⟩ := standard_facts hP
    obtain ⟨t, ht, -⟩ := matrix_region_run optimized S T D iters tau hShape
      (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.1) hτ s xs ys zs
      (by simpa only [matrixIO] using hx) (by simpa only [matrixIO] using hy)
      (by simpa only [matrixIO] using hz)
    refine .of_agree (matrix_agree optimized S T D iters tau s hShape hS hT) (s' := t) ?_
    simpa only [matrixIO, apply_ite] using ht

end VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
