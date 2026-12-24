import bench.examples.OnlineSoftmax.Proofs.Real
import VeriTile.Triton.Memory.StrictLoop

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

/-- The named block size is an int32 beside `pid`; Triton rejects a larger one. -/
private theorem i32_const (B : Nat) (hB : B ≤ 2147483647) :
    IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
      (Tile.scalar B : Tile .nat []).data = some (Tile.scalar B : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

private theorem i32_start (B p : Nat) (hgrid : p * B + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar ((p : Int) * (B : Int)) : Tile .int []).data =
        some (Tile.scalar ((p : Int) * (B : Int)) : Tile .int []).data :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => p * B) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    rcases Nat.eq_zero_or_pos B with hB | hB
    · subst hB; simp
    · omega

private theorem i32_lanes (B p : Nat) (hgrid : p * B + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => (p : Int) * (B : Int) + ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => (p : Int) * (B : Int) + ((i.1.val : Nat) : Int)) :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => p * B + i.1.val) (fun _ => by simp) fun i => by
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
        Ext.fin (Real.exp (xs i - TiledSoftmax.tileMax hB xs) /
          ∑ j, Real.exp (xs j - TiledSoftmax.tileMax hB xs))) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  have hconst := i32_const B (by omega)
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div, NumericDType.sub,
    Tile.reduceSumDrop, Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, hBlock, hBlock', hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid,
    BlockState.writeMemTypedR]
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hx, TiledSoftmax.tileMax]
    rw [Ext.realDiv_fin_pos]
    swap
    · exact Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ _⟩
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
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : s.pid * B + B ≤ bounds "x") (hy : s.pid * B + B ≤ bounds "y") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (Kernels.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).eraseDType.toAlgKernel s := by
  have hconst := i32_const B hBc
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div, NumericDType.sub,
    Tile.reduceSumDrop, Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy⟩

theorem batch_erased_flattenOk (B : Nat) :
    (Kernels.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).eraseDType.toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk.eq_def]

attribute [local simp] RealSource.onlineSoftmaxKernel Kernels.onlineSoftmaxKernel

private theorem i32_scalar (z : Int) (v : Nat) (hz : z = (v : Int)) (h : v < 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar z : Tile .int []).data = some (Tile.scalar z : Tile .int []).data :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide) (fun _ => v) (fun _ => hz)
    fun _ => by
      simp only [IntCheck.i32_hi]
      omega

/-- The online kernel steps identically in the strict integer mode and in the
exact semantics while `pid * N + N ≤ 2^31`. -/
theorem online_strict_eq (N : Nat) (R : RoundingModel) (s : BlockState)
    (hN : N ≤ 2147483647) (hgrid : s.pid * N + N ≤ 2147483648) :
    stepStmtsR (MachineModel.strict R) (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel.body s =
      stepStmts (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel.body s := by
  simp only [BlockState.pid_eq] at hgrid
  simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
    Tile.bop, NumericDType.add, NumericDType.mul, Tile.vec]
  rw [stepForLoopAuxR_eq_of_body _ "i" N _ (fun t => t.regs .nat [] "pid" = some (Tile.scalar (s.pids 0)))
    ?hb ?hp 0 _ (by simp)]
  case hb =>
    intro t k hpid hk
    simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
      hpid, Tile.bop, NumericDType.add, NumericDType.mul,
      i32_const N hN, i32_scalar ((s.pids 0 : Int) * (N : Int)) (s.pids 0 * N) (by push_cast; rfl) (by omega), i32_scalar ((s.pids 0 : Int) * (N : Int) + (k : Int)) (s.pids 0 * N + k) (by push_cast; rfl) (by omega)]
    rfl
  case hp =>
    intro t t' k hpid _ h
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
    simp [BlockState.setReg, hpid]
  split
  · rename_i s' hL
    simp only [hL]
    have hp' : s'.pids 0 = s.pids 0 := by simpa using stepForLoopAux_pid hL
    simp [hp', i32_const N hN, i32_start N _ hgrid, i32_lanes N _ hgrid]
    rfl
  · rename_i hL
    simp [hL]

theorem online_traceSafe_strict (N : Nat) (R : RoundingModel) (bounds : RegionBounds)
    (s : BlockState) (hNc : N ≤ 2147483647) (hgrid : s.pid * N + N ≤ 2147483648)
    (hx : s.pid * N + N ≤ bounds "x") (hy : s.pid * N + N ≤ bounds "y") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hgrid hx hy
  simp [Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MaskOpt.SafeAtR,
    MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR,
    memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg, Tile.bop,
    NumericDType.add, NumericDType.mul, Tile.vec]
  refine ⟨forLoopTraceSafeR_of_body _ bounds "i" N _
    (fun t => t.regs .nat [] "pid" = some (Tile.scalar (s.pids 0))) ?hs ?hb ?hp 0 _ (by simp), ?_⟩
  case hs =>
    intro t k hpid hk
    simp [Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, MemAccess.SafeAtR,
      stepStmtR, evalOpR.eq_def, MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR,
      MaskOpt.ActiveR, BlockState.setReg, hpid, Tile.bop, NumericDType.add,
      NumericDType.mul, i32_const N hNc, i32_scalar ((s.pids 0 : Int) * (N : Int)) (s.pids 0 * N) (by push_cast; rfl) (by omega),
      i32_scalar ((s.pids 0 : Int) * (N : Int) + (k : Int)) (s.pids 0 * N + k) (by push_cast; rfl) (by omega)]
    refine ⟨lt_of_lt_of_le (Nat.add_lt_add_left hk _) hx, ?_⟩
    cases hM : t.regs .real [] "m" <;> cases hL : t.regs .real [] "l" <;>
      simp [hM, hL, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, stepStmtR,
        evalOpR.eq_def, BlockState.setReg]
  case hb =>
    intro t k hpid hk
    simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
      hpid, Tile.bop, NumericDType.add, NumericDType.mul,
      i32_const N hNc, i32_scalar ((s.pids 0 : Int) * (N : Int)) (s.pids 0 * N) (by push_cast; rfl) (by omega), i32_scalar ((s.pids 0 : Int) * (N : Int) + (k : Int)) (s.pids 0 * N + k) (by push_cast; rfl) (by omega)]
    rfl
  case hp =>
    intro t t' k hpid _ h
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
    simp [BlockState.setReg, hpid]
  rw [stepForLoopAuxR_eq_of_body _ "i" N _ (fun t => t.regs .nat [] "pid" = some (Tile.scalar (s.pids 0)))
    ?hb2 ?hp2 0 _ (by simp)]
  case hb2 =>
    intro t k hpid hk
    simp [stepStmtsR, stepStmts, stepStmtR, stepStmt, evalOpR.eq_def, evalOp, BlockState.setReg,
      hpid, Tile.bop, NumericDType.add, NumericDType.mul,
      i32_const N hNc, i32_scalar ((s.pids 0 : Int) * (N : Int)) (s.pids 0 * N) (by push_cast; rfl) (by omega), i32_scalar ((s.pids 0 : Int) * (N : Int) + (k : Int)) (s.pids 0 * N + k) (by push_cast; rfl) (by omega)]
    rfl
  case hp2 =>
    intro t t' k hpid _ h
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
    simp [BlockState.setReg, hpid]
  split
  · rename_i s' hL
    have hp' : s'.pids 0 = s.pids 0 := by simpa using stepForLoopAux_pid hL
    simp [hp', i32_const N hNc, i32_start N _ hgrid, i32_lanes N _ hgrid]
    refine ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, ?_⟩
    cases hM : s'.regs .real [] "m" <;> cases hL : s'.regs .real [] "l" <;>
      simp [hM, hL, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def, stepStmtR,
        evalOpR.eq_def, BlockState.setReg, MemAccess.SafeAtR, MemAccess.ActiveAddressSafeR,
        memAccessActiveAddressSafeR, MaskOpt.ActiveR, Tile.uop, Tile.bop]
    all_goals exact fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy
  · trivial

end VeriTile.Bench.Examples.OnlineSoftmax
