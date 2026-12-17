import bench.examples.OnlineSoftmax.Proofs.Real

/-! OnlineSoftmax's two kernels in Triton 3.7.1's integer semantics.

The offsets `pid * B + tl.arange(0, B)` and the online loop's `pid * N + i`
are int32 in Triton. The proofs below run the type-erased kernels in the strict integer mode, where each int32
result must lie in its type; the launch bound `grid * B ≤ 2^31` provides
that. -/

namespace VeriTile.Bench.Examples.OnlineSoftmax
open VeriTile Triton Triton.TiledSoftmax

attribute [local simp] ComputeKernel.seq ComputeKernel.surfaceBody
  ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType
attribute [local simp] Kernels.batchSoftmaxKernel Kernels.stableSoftmaxKernel

@[simp] private theorem except_ok_bind' {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

private theorem i32_start (B p : Nat) (hgrid : p * B + B ≤ 2147483648) :
    IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar (p * B) : Tile .nat []).data =
        some (Tile.scalar (p * B) : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    rcases Nat.eq_zero_or_pos B with hB | hB
    · subst hB; simp
    · omega

private theorem i32_lanes (B p : Nat) (hgrid : p * B + B ≤ 2147483648) :
    IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => p * B + i.1.val) =
        some (fun i : TileIndex [B] => p * B + i.1.val) :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun i => by
    simp only [IntCheck.i32_hi]
    have := i.1.isLt
    omega

set_option maxHeartbeats 1600000 in
/-- The erased batch kernel in the strict integer mode. -/
theorem batch_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B)
    (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ s1, execR (MachineModel.strict R)
        (Kernels.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).eraseDType.toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "y" (s.pid * B + i.val) =
        Real.exp (xs i - TiledSoftmax.tileMax hB xs) /
          ∑ j, Real.exp (xs j - TiledSoftmax.tileMax hB xs)) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  replace hBlock : (n + 1).isPowerOfTwo := hBlock
  replace hBlock' : n < 1048576 := hBlock'
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div, NumericDType.sub,
    Tile.reduceSumDrop, Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, hBlock, hBlock', i32_start (n+1) _ hgrid, i32_lanes (n+1) _ hgrid,
    BlockState.writeMemTypedR]
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hx, TiledSoftmax.tileMax]
    rfl
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "y"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the erased batch kernel. -/
theorem batch_traceSafe_strict (B : Nat) (hB : 0 < B) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : s.pid * B + B ≤ bounds "x") (hy : s.pid * B + B ≤ bounds "y") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (Kernels.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).eraseDType.toAlgKernel s := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div, NumericDType.sub,
    Tile.reduceSumDrop, Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, i32_start (n+1) _ hgrid, i32_lanes (n+1) _ hgrid]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy⟩

theorem batch_erased_flattenOk (B : Nat) :
    (Kernels.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).eraseDType.toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk.eq_def]

attribute [local simp] RealSource.onlineSoftmaxKernel Kernels.onlineSoftmaxKernel

private theorem i32_scalar (v : Nat) (h : v < 2147483648) :
    IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar v : Tile .nat []).data = some (Tile.scalar v : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

/-- A loop whose body steps identically in the strict integer mode and in the
exact semantics while the `pid` register holds `p`, and whose body keeps that
register, runs identically as a whole. -/
theorem loopR_eq_of_body (R : RoundingModel) (N p : Nat) (body : List Stmt)
    (hbody : ∀ (t : BlockState) (k : Nat), t.regs .nat [] "pid" = some (Tile.scalar p) → k < N →
      stepStmtsR (MachineModel.strict R) body (t.setReg "i" .nat [] (Tile.scalar k)) =
        stepStmts body (t.setReg "i" .nat [] (Tile.scalar k)))
    (hpres : ∀ t t' : BlockState, stepStmts body t = some t' →
      t'.regs .nat [] "pid" = t.regs .nat [] "pid") :
    ∀ (start : Nat) (t : BlockState), t.regs .nat [] "pid" = some (Tile.scalar p) →
      stepForLoopAuxR (MachineModel.strict R) "i" start N body t =
        stepForLoopAux "i" start N body t
  | start, t, hpid => by
      rw [stepForLoopAuxR, stepForLoopAux]
      by_cases hlt : start < N
      · simp only [if_pos hlt]
        rw [hbody t start hpid hlt]
        cases h : stepStmts body (t.setReg "i" .nat [] (Tile.scalar start)) with
        | none => rfl
        | some s' =>
            exact loopR_eq_of_body R N p body hbody hpres (start + 1) s'
              (by rw [hpres _ _ h]; simp [BlockState.setReg, hpid])
      · simp only [if_neg hlt]
  termination_by start => N - start

/-- The online kernel steps identically in the strict integer mode and in the
exact semantics while `pid * N + N ≤ 2^31`. -/
theorem online_strict_eq (N : Nat) (R : RoundingModel) (s : BlockState)
    (hgrid : s.pid * N + N ≤ 2147483648) :
    stepStmtsR (MachineModel.strict R) (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel.body s =
      stepStmts (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel.body s := by
  simp only [BlockState.pid_eq] at hgrid
  simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
    Tile.bop, NumericDType.nat_add, NumericDType.nat_mul, Tile.vec]
  rw [loopR_eq_of_body R N (s.pids 0) _ ?hb ?hp 0 _ (by simp)]
  case hb =>
    intro t k hpid hk
    simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
      hpid, Tile.bop, NumericDType.nat_add, NumericDType.nat_mul,
      i32_scalar (s.pids 0 * N) (by omega), i32_scalar (s.pids 0 * N + k) (by omega)]
    rfl
  case hp =>
    intro t t' h
    obtain ⟨u1, h1, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v1, _, rfl⟩ := TraceProofs.assign_inv h1
    obtain ⟨u2, h2, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v2, _, rfl⟩ := TraceProofs.assign_inv h2
    obtain ⟨u3, h3, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v3, _, rfl⟩ := TraceProofs.assign_inv h3
    obtain ⟨u4, h4, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v4, _, rfl⟩ := TraceProofs.assign_inv h4
    have ht := Option.some.inj (by simpa using h)
    subst t'
    simp [BlockState.setReg]
  split
  · rename_i s' hL
    simp only [hL]
    have hp' : s'.pids 0 = s.pids 0 := by simpa using stepForLoopAux_pid hL
    simp [hp', i32_start N _ hgrid, i32_lanes N _ hgrid]
    rfl
  · rename_i hL
    simp [hL]

/-- Strict-mode safety of a loop whose body is safe, steps as in the exact
semantics and keeps the `pid` register, while that register holds `p`. -/
theorem loopTraceSafeR_of_body (R : RoundingModel) (bounds : RegionBounds) (N p : Nat)
    (body : List Stmt)
    (hsafe : ∀ (t : BlockState) (k : Nat), t.regs .nat [] "pid" = some (Tile.scalar p) → k < N →
      Stmt.TraceSafeListR (MachineModel.strict R) bounds body (t.setReg "i" .nat [] (Tile.scalar k)))
    (hbody : ∀ (t : BlockState) (k : Nat), t.regs .nat [] "pid" = some (Tile.scalar p) → k < N →
      stepStmtsR (MachineModel.strict R) body (t.setReg "i" .nat [] (Tile.scalar k)) =
        stepStmts body (t.setReg "i" .nat [] (Tile.scalar k)))
    (hpres : ∀ t t' : BlockState, stepStmts body t = some t' →
      t'.regs .nat [] "pid" = t.regs .nat [] "pid") :
    ∀ (start : Nat) (t : BlockState), t.regs .nat [] "pid" = some (Tile.scalar p) →
      Stmt.forLoopTraceSafeR (MachineModel.strict R) bounds "i" start N body t
  | start, t, hpid => by
      rw [Stmt.forLoopTraceSafeR]
      by_cases hlt : start < N
      · rw [if_pos hlt]
        refine ⟨hsafe t start hpid hlt, ?_⟩
        rw [hbody t start hpid hlt]
        cases h : stepStmts body (t.setReg "i" .nat [] (Tile.scalar start)) with
        | none => trivial
        | some s' =>
            exact loopTraceSafeR_of_body R bounds N p body hsafe hbody hpres (start + 1) s'
              (by rw [hpres _ _ h]; simp [BlockState.setReg, hpid])
      · rw [if_neg hlt]; trivial
  termination_by start => N - start

theorem online_traceSafe_strict (N : Nat) (R : RoundingModel) (bounds : RegionBounds)
    (s : BlockState) (hgrid : s.pid * N + N ≤ 2147483648)
    (hx : s.pid * N + N ≤ bounds "x") (hy : s.pid * N + N ≤ bounds "y") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hgrid hx hy
  simp [Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
    MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
    memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg, Tile.bop,
    NumericDType.nat_add, NumericDType.nat_mul, Tile.vec]
  refine ⟨loopTraceSafeR_of_body R bounds N (s.pids 0) _ ?hs ?hb ?hp 0 _ (by simp), ?_⟩
  case hs =>
    intro t k hpid hk
    simp [Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MemAccess.SafeAtR,
      stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR,
      MaskOpt.ActiveR, BlockState.setReg, hpid, Tile.bop, NumericDType.nat_add,
      NumericDType.nat_mul, i32_scalar (s.pids 0 * N) (by omega),
      i32_scalar (s.pids 0 * N + k) (by omega)]
    refine ⟨lt_of_lt_of_le (Nat.add_lt_add_left hk _) hx, ?_⟩
    cases hM : t.regs .real [] "m" <;> cases hL : t.regs .real [] "l" <;>
      simp [hM, hL, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, stepStmtR,
        evalOpR.eq_def, BlockState.setReg]
  case hb =>
    intro t k hpid hk
    simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
      hpid, Tile.bop, NumericDType.nat_add, NumericDType.nat_mul,
      i32_scalar (s.pids 0 * N) (by omega), i32_scalar (s.pids 0 * N + k) (by omega)]
    rfl
  case hp =>
    intro t t' h
    obtain ⟨u1, h1, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v1, _, rfl⟩ := TraceProofs.assign_inv h1
    obtain ⟨u2, h2, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v2, _, rfl⟩ := TraceProofs.assign_inv h2
    obtain ⟨u3, h3, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v3, _, rfl⟩ := TraceProofs.assign_inv h3
    obtain ⟨u4, h4, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v4, _, rfl⟩ := TraceProofs.assign_inv h4
    have ht := Option.some.inj (by simpa using h)
    subst t'
    simp [BlockState.setReg]
  rw [loopR_eq_of_body R N (s.pids 0) _ ?hb2 ?hp2 0 _ (by simp)]
  case hb2 =>
    intro t k hpid hk
    simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
      hpid, Tile.bop, NumericDType.nat_add, NumericDType.nat_mul,
      i32_scalar (s.pids 0 * N) (by omega), i32_scalar (s.pids 0 * N + k) (by omega)]
    rfl
  case hp2 =>
    intro t t' h
    obtain ⟨u1, h1, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v1, _, rfl⟩ := TraceProofs.assign_inv h1
    obtain ⟨u2, h2, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v2, _, rfl⟩ := TraceProofs.assign_inv h2
    obtain ⟨u3, h3, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v3, _, rfl⟩ := TraceProofs.assign_inv h3
    obtain ⟨u4, h4, h⟩ := TraceProofs.cons_inv h
    obtain ⟨v4, _, rfl⟩ := TraceProofs.assign_inv h4
    have ht := Option.some.inj (by simpa using h)
    subst t'
    simp [BlockState.setReg]
  split
  · rename_i s' hL
    have hp' : s'.pids 0 = s.pids 0 := by simpa using stepForLoopAux_pid hL
    simp [hp', i32_start N _ hgrid, i32_lanes N _ hgrid]
    refine ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, ?_⟩
    cases hM : s'.regs .real [] "m" <;> cases hL : s'.regs .real [] "l" <;>
      simp [hM, hL, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, stepStmtR,
        evalOpR.eq_def, BlockState.setReg, MemAccess.SafeAtR, MemAccess.ActiveAddressSafeR,
        memAccessActiveAddressSafeR, MaskOpt.ActiveR, Tile.uop, Tile.bop]
    all_goals exact fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy
  · trivial

end VeriTile.Bench.Examples.OnlineSoftmax
