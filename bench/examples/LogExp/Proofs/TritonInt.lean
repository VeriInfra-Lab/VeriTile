import bench.examples.LogExp.Proofs.Real
import VeriTile.Triton

/-! LogExp in Triton 3.7.1's integer semantics.

The offsets `pid * blockSize + tl.arange(0, blockSize)` are int32 in Triton.
The proofs below run the type-erased kernels in the strict integer mode,
where each int32 result must lie in its type; the launch bound
`grid * B ≤ 2^31` provides that. -/

noncomputable section

namespace VeriTile.Bench.Examples.LogExp.Correct
open VeriTile Triton

set_option maxHeartbeats 1600000

attribute [local simp] ComputeKernel.seq ComputeKernel.surfaceBody
  ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType

@[simp] private theorem except_ok_bind' {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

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

/-- The named block size is an int32 beside `pid`; Triton rejects a larger one. -/
private theorem i32_const (B : Nat) (hB : B ≤ 2147483647) :
    IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
      (Tile.scalar B : Tile .nat []).data = some (Tile.scalar B : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

theorem original_erased_flattenOk (xReg yReg : RegionName) (B : Nat) :
    (log_expKernel xReg yReg B).eraseDType.toAlgKernel.FlattenOk := by
  simp [log_expKernel, Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

theorem optimized_erased_flattenOk (xReg yReg : RegionName) (B : Nat) :
    (log_exp_guardedKernel xReg yReg B).eraseDType.toAlgKernel.FlattenOk := by
  simp [log_exp_guardedKernel, Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

theorem original_traceSafe_strict (xReg yReg : RegionName) (B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hB : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid * B + B ≤ bounds yReg) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (log_expKernel xReg yReg B).eraseDType.toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [log_expKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, i32_const B hB,
    i32_start B _ hgrid, i32_lanes B _ hgrid]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy⟩

theorem optimized_traceSafe_strict (xReg yReg : RegionName) (B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hB : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid * B + B ≤ bounds yReg) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (log_exp_guardedKernel xReg yReg B).eraseDType.toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [log_exp_guardedKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, i32_const B hB,
    i32_start B _ hgrid, i32_lanes B _ hgrid]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy⟩

theorem original_strict_run (xReg yReg : RegionName) (B : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ i : Fin B, s.readMem xReg (s.pid * B + i.val) = xs i) :
    ∃ t, execR (MachineModel.strict R) (log_expKernel xReg yReg B).eraseDType.toAlgKernel s
        = some t ∧
      (∀ i : Fin B, t.readMem yReg (s.pid * B + i.val) = xs i) ∧
      (∀ (r : RegionName) o, (r ≠ yReg ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        t.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [log_expKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, hBlock, hBlock',
    i32_const B (by omega), i32_start B _ hgrid, i32_lanes B _ hgrid, BlockState.writeMemTypedR]
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hx, FloatDType.cast]
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = yReg
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

theorem optimized_strict_run (xReg yReg : RegionName) (B : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ i : Fin B, s.readMem xReg (s.pid * B + i.val) = xs i) :
    ∃ t, execR (MachineModel.strict R)
        (log_exp_guardedKernel xReg yReg B).eraseDType.toAlgKernel s = some t ∧
      (∀ i : Fin B, t.readMem yReg (s.pid * B + i.val) = xs i) ∧
      (∀ (r : RegionName) o, (r ≠ yReg ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        t.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [log_exp_guardedKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, hBlock, hBlock',
    i32_const B (by omega), i32_start B _ hgrid, i32_lanes B _ hgrid, BlockState.writeMemTypedR]
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hx, Ext.realExp, Ext.realLog, FloatDType.cast]
    intro h
    rw [if_neg (fun hc => absurd (h hc.1) (not_lt.mpr hc.2))]
    simp [(Real.exp_pos (xs i)).not_gt, (Real.exp_pos (xs i)).ne']
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = yReg
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

end VeriTile.Bench.Examples.LogExp.Correct
