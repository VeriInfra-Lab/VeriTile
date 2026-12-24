import bench.examples.HyperConnectionsDepth.Proofs.Real
import VeriTile.Triton.Memory.StrictLoop

/-! HyperConnectionsDepth's kernels in Triton 3.7.1's integer semantics. -/

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType
  VeriTile.Triton.ComputeKernel.toAlgorithm? VeriTile.Triton.ComputeStmt.toAlgorithm?
  VeriTile.Triton.ComputeStmt.listToAlgorithm?

@[simp] private theorem except_ok_bind' {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

namespace VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect
open VeriTile Triton LogSinkhorn
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels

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

/-- The named sizes are int32 beside the tensors they meet: `D`, `S`,
`S * D` and `T * D`. Triton rejects a larger one. -/
private theorem const_fits {S T D : Nat} (hShape : MatrixShapes S T D) :
    (∀ v ∈ [D, S, S * D, T * D],
      IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
        (Tile.scalar v : Tile .nat []).data = some (Tile.scalar v : Tile .nat []).data) := by
  obtain ⟨-, -, -, -, -, hSD, hTD, -, -, -, hS, -, hD⟩ := hShape.facts
  intro v hv
  refine IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => ?_
  simp only [Tile.scalar, IntCheck.i32_hi]
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl <;> omega

private theorem scalar_fits (z : Int) (v : Nat) (hz : z = (v : Int)) (h : v < 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck) (Tile.scalar z : Tile .int []).data =
      some (Tile.scalar z : Tile .int []).data :=
  fit _ (fun _ => v) (fun _ => hz) fun _ => h

private theorem body_strict_eq (R : RoundingModel) (A B : Nat) (t : BlockState) :
    stepStmtsR (MachineModel.strict R) (LogSinkhorn.body A B) t = stepStmts (LogSinkhorn.body A B) t := by
  simp [LogSinkhorn.body, stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def]
  rfl

/-- The shared prefix (14 statements) and Sinkhorn loop of both matrix
kernels run identically in the strict integer mode and in the exact
semantics; the loop leaves every register the suffix reads. -/
private theorem prefix_loop_strict (S T D iters : Nat) (tau : ℝ) (R : RoundingModel)
    (s : BlockState) (hShape : MatrixShapes S T D)
    (hres : s.pid * (S * D) + S * D ≤ 2147483648)
    (hbranch : s.pid * (T * D) + T * D ≤ 2147483648) :
    ∃ a t, stepStmts ((matrixOriginal S T D iters tau).body.take 14) s = some a ∧
      stepStmtsR (MachineModel.strict R) ((matrixOriginal S T D iters tau).body.take 14) s = some a ∧
      stepStmt (.forLoop "iter" iters (LogSinkhorn.body T S)) a = some t ∧
      stepStmtR (MachineModel.strict R) (.forLoop "iter" iters (LogSinkhorn.body T S)) a = some t ∧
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
  obtain ⟨hS, hT, hD, -, -, -, -, hTS, -, -, -, -, -⟩ := hShape.facts
  have pS := Nat.pos_of_isPowerOfTwo hS
  have pD := Nat.pos_of_isPowerOfTwo hD
  simp only [BlockState.pid_eq] at hres hbranch
  obtain ⟨r1, r2, r3⟩ := window_fits ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D)) S D
    (by push_cast; rfl) pD hres
  obtain ⟨b1, b2, b3⟩ := window_fits ((s.pids 0 : Int) * ((T : Int) * (D : Int))) (s.pids 0 * (T * D)) T D
    (by push_cast; rfl) pD hbranch
  obtain ⟨h1, -, h3⟩ := window_fits 0 0 T S (by simp) pS (by omega)
  have rs := scalar_fits ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D))
    (by push_cast; rfl) (by nlinarith)
  have bs := scalar_fits ((s.pids 0 : Int) * ((T : Int) * (D : Int))) (s.pids 0 * (T * D))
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
      (fun t k _ _ => body_strict_eq R T S _) (fun _ _ _ _ _ _ => trivial)]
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
theorem matrix_strict_eq (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (R : RoundingModel)
    (s : BlockState) (hShape : MatrixShapes S T D)
    (hres : s.pid * (S * D) + S * D ≤ 2147483648)
    (hbranch : s.pid * (T * D) + T * D ≤ 2147483648) :
    stepStmtsR (MachineModel.strict R)
        (if optimized then (matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D iters tau).toAlgKernel
         else (matrixOriginal S T D iters tau).toAlgKernel).body s =
      stepStmts (if optimized then (matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D iters tau).toAlgKernel
         else (matrixOriginal S T D iters tau).toAlgKernel).body s := by
  have cD := const_fits hShape D (by simp)
  have cS := const_fits hShape S (by simp)
  have cSD := const_fits hShape (S * D) (by simp)
  have cTD := const_fits hShape (T * D) (by simp)
  obtain ⟨a, t, ha, hpre, ht, hloop, ⟨_, hz⟩, ⟨_, hu⟩, ⟨_, hv⟩, ⟨_, hx⟩, ⟨_, hy⟩, hb, hs, hd, hp⟩ :=
    prefix_loop_strict S T D iters tau R s hShape hres hbranch
  obtain ⟨hS, hT, hD, -, -, -, -, hTS, -, -, -, -, -⟩ := hShape.facts
  have pS := Nat.pos_of_isPowerOfTwo hS
  have pD := Nat.pos_of_isPowerOfTwo hD
  simp only [BlockState.pid_eq] at hres hbranch
  obtain ⟨r1, r2, r3⟩ := window_fits ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D)) S D
    (by push_cast; rfl) pD hres
  have rs := scalar_fits ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D))
    (by push_cast; rfl) (by nlinarith)
  cases optimized
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte]
    first | rw [original_body] | rw [optimized_body]
    rw [stepStmtsR_append, hpre, stepStmts.append_some ha]
    change stepStmtsR (MachineModel.strict R) _ a = _
    simp only [stepStmtsR, hloop, stepStmts.cons_some ht]
    simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
      ComputeKernel.toAlgKernel, List.drop,
      stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
      hz, hu, hv, hx, hy, hb, hs, hd, hp, Option.bind,
      NumericDType.add, NumericDType.mul, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, TileShape.insertAxis, cD, cS, cSD, cTD, r1, r2, r3, rs, BlockState.writeMemTypedR]

/-- Both matrix kernels are trace-safe in the strict integer mode. -/
theorem matrix_traceSafe_strict (optimized : Bool) (S T D iters : Nat) (tau : ℝ)
    (R : RoundingModel) (bounds : RegionBounds) (s : BlockState) (hShape : MatrixShapes S T D)
    (hres : s.pid * (S * D) + S * D ≤ 2147483648)
    (hbranch : s.pid * (T * D) + T * D ≤ 2147483648)
    (hresb : s.pid * (S * D) + S * D ≤ bounds "res_mix")
    (hbranchb : s.pid * (T * D) + T * D ≤ bounds "branch_out")
    (hpost : T * S ≤ bounds "h_post")
    (hout : s.pid * (S * D) + S * D ≤ bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (if optimized then (matrixOptimizedKernel "res_mix" "branch_out" "h_post" "out" S T D iters tau).toAlgKernel
       else (matrixOriginal S T D iters tau).toAlgKernel) s := by
  have cD := const_fits hShape D (by simp)
  have cS := const_fits hShape S (by simp)
  have cSD := const_fits hShape (S * D) (by simp)
  have cTD := const_fits hShape (T * D) (by simp)
  obtain ⟨a, t, ha, hpre, ht, hloop, ⟨_, hz⟩, ⟨_, hu⟩, ⟨_, hv⟩, ⟨_, hx⟩, ⟨_, hy⟩, hb, hs, hd, hp⟩ :=
    prefix_loop_strict S T D iters tau R s hShape hres hbranch
  obtain ⟨hS, hT, hD, -, -, -, -, hTS, -, -, -, -, -⟩ := hShape.facts
  have pS := Nat.pos_of_isPowerOfTwo hS
  have pD := Nat.pos_of_isPowerOfTwo hD
  simp only [BlockState.pid_eq] at hres hbranch hresb hbranchb hout
  obtain ⟨r1, r2, r3⟩ := window_fits ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D)) S D
    (by push_cast; rfl) pD hres
  obtain ⟨b1, b2, b3⟩ := window_fits ((s.pids 0 : Int) * ((T : Int) * (D : Int))) (s.pids 0 * (T * D)) T D
    (by push_cast; rfl) pD hbranch
  obtain ⟨h1, -, h3⟩ := window_fits 0 0 T S (by simp) pS (by omega)
  have rs := scalar_fits ((s.pids 0 : Int) * ((S : Int) * (D : Int))) (s.pids 0 * (S * D))
    (by push_cast; rfl) (by nlinarith)
  have bs := scalar_fits ((s.pids 0 : Int) * ((T : Int) * (D : Int))) (s.pids 0 * (T * D))
    (by push_cast; rfl) (by nlinarith)
  simp only [zero_add] at h3
  have hpreSafe : Stmt.TraceSafeListR (MachineModel.strict R) bounds
      ((matrixOriginal S T D iters tau).body.take 14) s := by
    simp [matrixOriginal, matrixKernel, ComputeKernel.body, ComputeKernel.toAlgKernel, List.take,
      Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
      MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
      memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
      NumericDType.add, NumericDType.mul, Option.bind, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, TileShape.insertAxis, cD, cS, cSD, cTD, r1, r2, r3, b1, b2, b3, h1, h3, rs, bs]
    exact ⟨fun i j => lt_of_lt_of_le (TraceProofs.matrix_offset_lt _ S D i j) hresb,
      fun i j => lt_of_lt_of_le (TraceProofs.matrix_offset_lt _ T D i j) hbranchb,
      fun i j => by
        have hp0 : 0 + T * S ≤ bounds "h_post" := by simpa using hpost
        simpa using lt_of_lt_of_le (TraceProofs.matrix_offset_lt 0 T S i j) hp0⟩
  have hloopSafe : Stmt.TraceSafeR (MachineModel.strict R) bounds
      (.forLoop "iter" iters (LogSinkhorn.body T S)) a := by
    rw [Stmt.TraceSafeR]
    refine forLoopTraceSafeR_of_body _ bounds "iter" iters _ (fun _ => True) (fun t k _ _ => ?_)
      (fun t k _ _ => body_strict_eq R T S _) (fun _ _ _ _ _ _ => trivial) 0 a trivial
    simp [LogSinkhorn.body, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, stepStmtR,
      evalOpR.eq_def]
    cases hz : t.regs .real [T, S] "z" <;> cases hv : t.regs .real [S] "v" <;>
      simp [hz, hv, BlockState.setReg, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
        stepStmtR, evalOpR.eq_def, Option.bind]
  unfold Kernel.TraceSafeR
  cases optimized
  all_goals
    simp only [Bool.false_eq_true, ↓reduceIte]
    first | rw [original_body] | rw [optimized_body]
    refine Stmt.TraceSafeListR.append_intro _ s hpreSafe fun a' ha' => ?_
    rw [hpre] at ha'
    cases ha'
    refine Stmt.TraceSafeListR.cons_intro hloopSafe fun t' ht' => ?_
    rw [hloop] at ht'
    cases ht'
    simp [matrixOriginal, matrixKernel, matrixOptimizedKernel, ComputeKernel.body,
      ComputeKernel.toAlgKernel, List.drop,
      Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
      MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
      memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
      hz, hu, hv, hx, hy, hb, hs, hd, hp, Option.bind,
      NumericDType.add, NumericDType.mul, Tile.bop, Tile.expandDim,
      TileShape.dropInsertedIndex, TileShape.insertAxis, cD, cS, cSD, cTD, r1, r2, r3, rs, BlockState.writeMemTypedR]
    exact fun i j => lt_of_lt_of_le (TraceProofs.matrix_offset_lt _ S D i j) hout

end VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect

namespace VeriTile.Bench.Examples.HyperConnectionsDepth
open VeriTile Triton
open VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels

/-- The scalar kernels compute no integer: the offsets are `pid` and `0`. -/
theorem scalar_strict_eq (optimized : Bool) (tau : ℝ) (R : RoundingModel) (s : BlockState) :
    stepStmtsR (MachineModel.strict R)
        (if optimized then (optimizedKernel tau).toAlgKernel
         else (mhcDepthConnectionKernel "res_mix" "branch_out" "h_post" "out" 1 1 1 0 tau).toAlgKernel).body s =
      stepStmts (if optimized then (optimizedKernel tau).toAlgKernel
         else (mhcDepthConnectionKernel "res_mix" "branch_out" "h_post" "out" 1 1 1 0 tau).toAlgKernel).body s := by
  cases optimized <;>
  simp [optimizedKernel, scalarKernel, mhcDepthConnectionKernel, ComputeKernel.toAlgKernel,
    stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp.eq_def, BlockState.setReg,
    BlockState.writeMemTypedR, Option.bind]

theorem scalar_traceSafe_strict (optimized : Bool) (tau : ℝ) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (h1 : s.pid + 1 ≤ bounds "res_mix") (h2 : s.pid + 1 ≤ bounds "branch_out")
    (h3 : 1 ≤ bounds "h_post") (h4 : s.pid + 1 ≤ bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (if optimized then (optimizedKernel tau).toAlgKernel
       else (mhcDepthConnectionKernel "res_mix" "branch_out" "h_post" "out" 1 1 1 0 tau).toAlgKernel) s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h1 h2 h4
  cases optimized <;>
  simp [optimizedKernel, scalarKernel, mhcDepthConnectionKernel, ComputeKernel.toAlgKernel,
    Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
    MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
    memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg, Option.bind]
  all_goals exact ⟨Nat.lt_of_succ_le h1, Nat.lt_of_succ_le h2, h3, Nat.lt_of_succ_le h4⟩

end VeriTile.Bench.Examples.HyperConnectionsDepth
