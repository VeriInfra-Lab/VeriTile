import bench.examples.HyperConnectionsWidth.Proofs.Real
import VeriTile.Triton.Memory.StrictLoop

/-! HyperConnectionsWidth's kernels in Triton 3.7.1's integer semantics.

The matrix kernels compute `pid * (S * D) + s * D + d`,
`pid * (T * D) + t * D + d`, `s * S + s'` and `s * T + t` in int32. The proofs
below run them in the strict integer mode, where each int32 result must lie
in its type: segment by segment (prefix, Sinkhorn loop, middle, Sinkhorn
loop, suffix), each steps as in the exact semantics. -/

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType
  VeriTile.Triton.ComputeKernel.toAlgorithm? VeriTile.Triton.ComputeStmt.toAlgorithm?
  VeriTile.Triton.ComputeStmt.listToAlgorithm?

@[simp] private theorem except_ok_bind' {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
open VeriTile Triton LogSinkhorn
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels

set_option maxHeartbeats 6400000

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

private theorem body_strict_eq (R : RoundingModel) (A B : Nat) (t : BlockState) :
    stepStmtsR (MachineModel.strict R) (LogSinkhorn.body A B) t = stepStmts (LogSinkhorn.body A B) t := by
  simp [LogSinkhorn.body, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def]
  rfl

private theorem loop_strict_eq (R : RoundingModel) (A B iters : Nat) (t : BlockState) :
    stepStmtR (MachineModel.strict R) (.forLoop "iter" iters (LogSinkhorn.body A B)) t =
      stepStmt (.forLoop "iter" iters (LogSinkhorn.body A B)) t := by
  rw [stepStmtR, stepForLoopAux.forLoop_unfold, stepForLoopAuxR_eq_of_body _ "iter" iters _
    (fun _ => True) (fun t k _ _ => body_strict_eq R A B _) (fun _ _ _ _ _ _ => trivial)]
  trivial

private theorem loop_agree (R : RoundingModel) (bounds : RegionBounds) (A B iters : Nat)
    (t : BlockState) :
    stepStmtR (MachineModel.strict R) (.forLoop "iter" iters (LogSinkhorn.body A B)) t =
        stepStmt (.forLoop "iter" iters (LogSinkhorn.body A B)) t ∧
      Stmt.TraceSafeR (MachineModel.strict R) bounds (.forLoop "iter" iters (LogSinkhorn.body A B)) t := by
  refine ⟨loop_strict_eq R A B iters t, ?_⟩
  rw [Stmt.TraceSafeR]
  refine forLoopTraceSafeR_of_body _ bounds "iter" iters _ (fun _ => True) (fun t k _ _ => ?_)
    (fun t k _ _ => body_strict_eq R A B _) (fun _ _ _ _ _ _ => trivial) 0 t trivial
  simp [LogSinkhorn.body, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, stepStmtR,
    evalOpR.eq_def]
  cases hz : t.regs .real [A, B] "z" <;> cases hv : t.regs .real [B] "v" <;>
    simp [hz, hv, BlockState.setReg, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
      stepStmtR, evalOpR.eq_def, Option.bind]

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

/-- Both matrix kernels step identically in the strict integer mode and in the
exact semantics, and are trace-safe there, while both of the program's output
windows end by `2^31`. -/
theorem matrix_strict_agree (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState) (hShape : MatrixShapes S T D)
    (hres : s.pid * (S * D) + S * D ≤ 2147483648)
    (hbranch : s.pid * (T * D) + T * D ≤ 2147483648)
    (hresb : s.pid * (S * D) + S * D ≤ bounds "res")
    (hhres : S * S ≤ bounds "h_res") (hhpre : S * T ≤ bounds "h_pre")
    (hmixb : s.pid * (S * D) + S * D ≤ bounds "res_mix")
    (hbrb : s.pid * (T * D) + T * D ≤ bounds "branch_in") :
    stepStmtsR (MachineModel.strict R)
        (if optimized then
          (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).toAlgKernel
         else (matrixOriginal S T D iters tau).toAlgKernel).body s =
      stepStmts (if optimized then
          (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).toAlgKernel
         else (matrixOriginal S T D iters tau).toAlgKernel).body s ∧
    Stmt.TraceSafeListR (MachineModel.strict R) bounds
        (if optimized then
          (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).toAlgKernel
         else (matrixOriginal S T D iters tau).toAlgKernel).body s := by
  have cD := const_fits hShape D (by simp)
  have cS := const_fits hShape S (by simp)
  have cT := const_fits hShape T (by simp)
  have cSD := const_fits hShape (S * D) (by simp)
  have cTD := const_fits hShape (T * D) (by simp)
  obtain ⟨hS, hT, hD, hSS, hST, -, -, -, -, -, -, -, -⟩ := hShape.facts
  have pS := Nat.pos_of_isPowerOfTwo hS
  have pT := Nat.pos_of_isPowerOfTwo hT
  have pD := Nat.pos_of_isPowerOfTwo hD
  simp only [BlockState.pid_eq] at hres hbranch hresb hmixb hbrb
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
  have hh0 : 0 + S * S ≤ bounds "h_res" := by simpa using hhres
  have hp0 : 0 + S * T ≤ bounds "h_pre" := by simpa using hhpre
  cases optimized
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte]
    first | rw [original_body] | rw [optimized_body]
    apply strictAgree_append
    · constructor
      · simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
        ComputeKernel.toAlgKernel, List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt,
        evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
        NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, r1, r2, r3, h1, h3, rs]
      · simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
        ComputeKernel.toAlgKernel, List.take, List.drop,
        Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
        MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
        memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
        NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, r1, r2, r3, h1, h3, rs]
        exact ⟨fun i j => lt_of_lt_of_le (TraceProofs.matrix_offset_lt _ S D i j) hresb,
          fun i j => by simpa using lt_of_lt_of_le (TraceProofs.matrix_offset_lt 0 S S i j) hh0⟩
    intro a ha
    simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
        ComputeKernel.toAlgKernel, List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt,
        evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
        NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR] at ha
    subst ha
    apply strictAgree_cons _ _ _ _ _ (loop_agree R bounds S S iters _)
    intro t1 ht1
    have hr := LogSinkhorn.loop_register S S iters _ t1 ht1
    have hx1 := hr .real [S, D] "residuals" (by decide) (by decide) (by decide)
    have hb1 := hr .nat [] "b" (by decide) (by decide) (by decide)
    have hs1 := hr .nat [S] "offs_s" (by decide) (by decide) (by decide)
    have ht1' := hr .nat [T] "offs_t" (by decide) (by decide) (by decide)
    have hd1 := hr .nat [D] "offs_d" (by decide) (by decide) (by decide)
    have hp1 : t1.pids 0 = s.pids 0 := by simpa using stepStmt_pid ht1
    apply strictAgree_append
    · cases hz : t1.regs .real [S, S] "z" <;> cases hu : t1.regs .real [S] "u" <;>
        cases hv : t1.regs .real [S] "v" <;>
        refine ⟨by simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
        ComputeKernel.toAlgKernel, List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt,
        evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
        NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, hz, hu, hv, hx1, hb1, hs1, ht1', hd1, hp1, p1, p3], ?_⟩ <;>
        simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
        ComputeKernel.toAlgKernel, List.take, List.drop,
        Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
        MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
        memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
        NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, hz, hu, hv, hx1, hb1, hs1, ht1', hd1, hp1, p1, p3]
      all_goals exact fun i j => lt_of_lt_of_le (by simpa using TraceProofs.matrix_offset_lt 0 S T i j) hhpre
    intro q hq
    cases hz : t1.regs .real [S, S] "z" <;> cases hu : t1.regs .real [S] "u" <;>
      cases hv : t1.regs .real [S] "v" <;>
      simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
        ComputeKernel.toAlgKernel, List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt,
        evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
        NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, hz, hu, hv, hx1, hb1, hs1, ht1', hd1, hp1] at hq
    subst hq
    apply strictAgree_cons _ _ _ _ _ (loop_agree R bounds S T iters _)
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
      refine ⟨by simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
        ComputeKernel.toAlgKernel, List.take, List.drop, stepStmtsR, stepStmts, stepStmtR, stepStmt,
        evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
        NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, hz2, hu2, hv2, hx2, hm2, hb2, hs2, ht2', hd2, hp2, hx1, hb1, hs1,
        ht1', hd1, cD, cS, cT, cSD, cTD, r1, r2, r3, rs, b1, b2, b3, bs], ?_⟩ <;>
      simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
        ComputeKernel.toAlgKernel, List.take, List.drop,
        Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
        MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
        memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
        NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
        TileShape.dropInsertedIndex, TileShape.insertAxis, BlockState.writeMemTypedR, cD, cS, cT, cSD, cTD, hz2, hu2, hv2, hx2, hm2, hb2, hs2, ht2', hd2, hp2, hx1, hb1, hs1, ht1',
        hd1, cD, cS, cT, cSD, cTD, r1, r2, r3, rs, b1, b2, b3, bs]
    all_goals exact ⟨fun i j => lt_of_lt_of_le (TraceProofs.matrix_offset_lt _ S D i j) hmixb,
      fun i j => lt_of_lt_of_le (TraceProofs.matrix_offset_lt _ T D i j) hbrb⟩

end VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect

namespace VeriTile.Bench.Examples.HyperConnectionsWidth
open VeriTile Triton
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels

/-- The scalar kernels compute no integer: the offsets are `pid` and `0`. -/
theorem scalar_strict_eq (optimized : Bool) (tau : ℝ) (R : RoundingModel) (s : BlockState) :
    stepStmtsR (MachineModel.strict R)
        (if optimized then (optimizedKernel tau).toAlgKernel
         else (mhcWidthConnectionKernel "res" "h_res" "h_pre" "res_mix" "branch_in" 1 1 1 0 tau).toAlgKernel).body s =
      stepStmts (if optimized then (optimizedKernel tau).toAlgKernel
         else (mhcWidthConnectionKernel "res" "h_res" "h_pre" "res_mix" "branch_in" 1 1 1 0 tau).toAlgKernel).body s := by
  cases optimized <;>
  simp [optimizedKernel, scalarKernel, mhcWidthConnectionKernel, ComputeKernel.toAlgKernel,
    stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
    BlockState.writeMemTypedR, Option.bind]

theorem scalar_traceSafe_strict (optimized : Bool) (tau : ℝ) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (h1 : s.pid + 1 ≤ bounds "res") (h2 : 1 ≤ bounds "h_res") (h3 : 1 ≤ bounds "h_pre")
    (h4 : s.pid + 1 ≤ bounds "res_mix") (h5 : s.pid + 1 ≤ bounds "branch_in") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (if optimized then (optimizedKernel tau).toAlgKernel
       else (mhcWidthConnectionKernel "res" "h_res" "h_pre" "res_mix" "branch_in" 1 1 1 0 tau).toAlgKernel) s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h1 h4 h5
  cases optimized <;>
  simp [optimizedKernel, scalarKernel, mhcWidthConnectionKernel, ComputeKernel.toAlgKernel,
    Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
    MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
    memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg, Option.bind,
    BlockState.writeMemTypedR]
  all_goals exact ⟨Nat.lt_of_succ_le h1, h2, h3, Nat.lt_of_succ_le h4, Nat.lt_of_succ_le h5⟩

end VeriTile.Bench.Examples.HyperConnectionsWidth
