import bench.examples.AdamUpdateGridLaunch.Proofs.Real

/-! The Adam (Lion) update in Triton 3.7.1's integer semantics.

`offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` is int32 in Triton and
is computed for every lane before the mask `offsets < n_elements`. The proofs
below run the type-erased kernel in the strict integer mode, where each int32
result must lie in its type; the bound `pid * B + B ≤ 2^31` provides that. -/

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch
open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels
open VeriTile.Examples
open VeriTile Triton

set_option maxHeartbeats 5000000

attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  ComputeDType.eraseDType

@[simp] private theorem except_ok_bind_adam {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- The named block size is an int32 beside `pid`; Triton rejects a larger one. -/
private theorem i32_const (B : Nat) (hB : B ≤ 2147483647) :
    IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
      (Tile.scalar B : Tile .nat []).data = some (Tile.scalar B : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

private theorem i32_start (B p : Nat) (hB : 0 < B) (hgrid : p * B + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar ((p : Int) * (B : Int)) : Tile .int []).data =
        some (Tile.scalar ((p : Int) * (B : Int)) : Tile .int []).data :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => p * B) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

private theorem i32_lanes (B p : Nat) (hgrid : p * B + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => (p : Int) * (B : Int) + ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => (p : Int) * (B : Int) + ((i.1.val : Nat) : Int)) :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => p * B + i.1.val) (fun _ => by simp) fun i => by
    simp only [IntCheck.i32_hi]
    have := i.1.isLt
    omega

private theorem adam_strict_isSome (lr wd beta1 beta2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (R : RoundingModel) (s : BlockState)
    (hgrid : s.pids 0 * B + B ≤ 2147483648) :
    (execR (MachineModel.strict R)
      (update_fn_kernel ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩ lr wd beta1 beta2 n B).eraseDType.toAlgKernel
      s).isSome := by
  have hB : 0 < B := Nat.pos_of_isPowerOfTwo hBlock
  simp [update_fn_kernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def, BlockState.writeMemTypedR,
      i32_const B (by omega), i32_start B _ hB hgrid, i32_lanes B _ hgrid,
      Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
      NumericDType.add, NumericDType.mul, NumericDType.sub,
      ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, hBlock, hBlock']

/-- The erased Adam (Lion) kernel in the strict integer mode: the run, both
in-place outputs on the active lanes, and the frame. -/
theorem adam_strict_run (lr wd beta1 beta2 : ℝ) (n B : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (R : RoundingModel) (s : BlockState) (xs ys zs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ j : Fin B, s.pid * B + j.val < n → s.readMem ⟨"p"⟩ (s.pid * B + j.val) = xs j)
    (hy : ∀ j : Fin B, s.pid * B + j.val < n → s.readMem ⟨"grad"⟩ (s.pid * B + j.val) = ys j)
    (hz : ∀ j : Fin B, s.pid * B + j.val < n →
      s.readMem ⟨"exp_avg"⟩ (s.pid * B + j.val) = zs j) :
    ∃ s1, execR (MachineModel.strict R)
        (update_fn_kernel ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩ lr wd beta1 beta2 n B).eraseDType.toAlgKernel
        s = some s1
      ∧ (∀ j : Fin B, s.pid * B + j.val < n →
          s1.readMem ⟨"p"⟩ (s.pid * B + j.val)
            = TiledOptimizer.lionParam (xs j) (zs j) (ys j) lr wd beta1)
      ∧ (∀ j : Fin B, s.pid * B + j.val < n →
          s1.readMem ⟨"exp_avg"⟩ (s.pid * B + j.val)
            = TiledOptimizer.lionMomentum (zs j) (ys j) beta2)
      ∧ (∀ r o,
          (r ≠ ⟨"p"⟩ ∨ ∀ j : Fin B, s.pid * B + j.val < n → o ≠ s.pid * B + j.val) →
          (r ≠ ⟨"exp_avg"⟩ ∨ ∀ j : Fin B, s.pid * B + j.val < n → o ≠ s.pid * B + j.val) →
          s1.mem r o = s.mem r o) := by
  have hB : 0 < B := Nat.pos_of_isPowerOfTwo hBlock
  have hne : (⟨"exp_avg"⟩ : RegionName) ≠ ⟨"p"⟩ := by decide
  simp only [BlockState.pid_eq] at hgrid hx hy hz ⊢
  obtain ⟨s1, hs1⟩ := Option.isSome_iff_exists.mp
    (adam_strict_isSome lr wd beta1 beta2 n B hBlock hBlock' R s hgrid)
  have hw : BlockState.WriteWithin (adamWritesFP ⟨"p"⟩ ⟨"exp_avg"⟩ n B s) s s1 := by
    have hE := hs1
    simp [update_fn_kernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def, BlockState.writeMemTypedR,
      i32_const B (by omega), i32_start B _ hB hgrid, i32_lanes B _ hgrid,
      Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
      NumericDType.add, NumericDType.mul, NumericDType.sub,
      ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, hBlock, hBlock'] at hE
    subst hE
    refine BlockState.writeWithin_trans (s₁ := ?mid1) ?hsp ?houter
    case houter =>
      refine BlockState.foldl_writeMem_prop_writeWithin (region := ⟨"exp_avg"⟩)
        (active := fun i : TileIndex [B] => s.pids 0 * B + i.1.val < n) _ _ _ _ ?_
      intro i _ hact
      exact Or.inr ⟨rfl, i, hact, rfl⟩
    case hsp =>
      refine BlockState.writeWithin_trans (s₁ := ?mid2) ?hbase ?hinner
      case hinner =>
        refine BlockState.foldl_writeMem_prop_writeWithin (region := ⟨"p"⟩)
          (active := fun i : TileIndex [B] => s.pids 0 * B + i.1.val < n) _ _ _ _ ?_
        intro i _ hact
        exact Or.inl ⟨rfl, i, hact, rfl⟩
      case hbase =>
        intro r o _
        simp [BlockState.setReg_mem]
  refine ⟨s1, hs1, ?_, ?_, fun r o h1 h2 => ?_⟩
  rotate_left 2
  · refine (hw r o ?_).symm
    rintro (⟨rfl, i, hact, ho⟩ | ⟨rfl, i, hact, ho⟩)
    · rcases h1 with hne | hno
      · exact hne rfl
      · exact hno i.1 (by simpa [BlockState.pid_eq] using hact)
          (by simpa [BlockState.pid_eq] using ho.symm)
    · rcases h2 with hne | hno
      · exact hne rfl
      · exact hno i.1 (by simpa [BlockState.pid_eq] using hact)
          (by simpa [BlockState.pid_eq] using ho.symm)
  all_goals
    have hE := hs1
    simp [update_fn_kernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def, BlockState.writeMemTypedR,
      i32_const B (by omega), i32_start B _ hB hgrid, i32_lanes B _ hgrid,
      Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
      NumericDType.add, NumericDType.mul, NumericDType.sub,
      ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, hBlock, hBlock'] at hE
    subst hE
  · intro j hj
    rw [BlockState.foldl_writeMem_const_region_prop_masked_readMem_other
          ⟨"exp_avg"⟩ _ _ _ _ _ _ _ (by decide)]
    rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _
          (BlockState.tileIndex1d_base_offset_injective _) (j, PUnit.unit)]
    unfold TiledOptimizer.lionParam TiledOptimizer.lionUpdateDir
    simp only [hj, if_true, Option.map₂, Option.map, Option.bind, Ext.map]
    rw [hx j hj, hy j hj, hz j hj]
    set m := zs j
    set g := ys j
    set p := xs j
    have heq : (m - g) * beta1 + g = beta1 * m + (1 - beta1) * g := by ring
    simp only [show (1.0 : ℝ) = 1 by norm_num, show (0.0 : ℝ) = 0 by norm_num,
      Ext.some_eq_coe, ← Ext.coe_mul, ← Ext.coe_add,
      ← Ext.coe_zero, ← Ext.coe_one, Ext.coe_lt_coe, Ext.coe_eq_coe]
    by_cases hz0 : (m - g) * beta1 + g = 0
    · have hd : beta1 * m + (1 - beta1) * g = 0 := heq ▸ hz0
      simp [hz0, hd, Ext.some_eq_coe, Ext.unbotD_coe, FloatDType.cast, FloatDType.ofReal]
      try simp only [← Ext.coe_mul, ← Ext.coe_add, Ext.unbotD_coe]
      ring
    · by_cases hp : 0 < (m - g) * beta1 + g
      · have hd : 0 < beta1 * m + (1 - beta1) * g := heq ▸ hp
        simp [hz0, hp, Real.sign_of_pos hd, Ext.some_eq_coe, Ext.unbotD_coe,
          FloatDType.cast, FloatDType.ofReal]
        try simp only [← Ext.coe_mul, ← Ext.coe_add, Ext.unbotD_coe]
        ring
      · have negative : (m - g) * beta1 + g < 0 := lt_of_le_of_ne (not_lt.mp hp) hz0
        have hd : beta1 * m + (1 - beta1) * g < 0 := heq ▸ negative
        simp [hz0, hp, Real.sign_of_neg hd, Ext.some_eq_coe, Ext.unbotD_coe,
          FloatDType.cast, FloatDType.ofReal]
        try simp only [← Ext.coe_mul, ← Ext.coe_add, Ext.unbotD_coe]
        ring
  · intro j hj
    rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _
          (BlockState.tileIndex1d_base_offset_injective _) (j, PUnit.unit)]
    rw [BlockState.foldl_writeMem_const_region_prop_masked_readMem_other
          ⟨"p"⟩ _ _ _ _ _ _ _ hne] at *
    simp only [hj, if_true, TiledOptimizer.lionMomentum, Option.map₂, Option.map, Option.bind,
      Ext.map, Ext.some_eq_coe, Ext.unbotD_coe]
    rw [hy j hj, hz j hj]
    simp [Ext.realSub, Ext.realMul, Ext.realAdd] <;> ring

theorem adam_erased_flattenOk (lr wd beta1 beta2 : ℝ) (n B : Nat) :
    ((update_fn_kernel ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
      lr wd beta1 beta2 n B).eraseDType.toAlgKernel).FlattenOk := by
  unfold Kernel.FlattenOk
  simp [update_fn_kernel, StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk, Op.FlattenOk.eq_def]

/-- The strict-mode safety walk of the erased kernel. -/
theorem adam_traceSafe_strict (lr wd beta1 beta2 : ℝ) (n B : Nat) (hB : 0 < B)
    (R : RoundingModel) (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hp : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds ⟨"p"⟩)
    (hg : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds ⟨"grad"⟩)
    (he : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds ⟨"exp_avg"⟩) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      ((update_fn_kernel ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩
        lr wd beta1 beta2 n B).eraseDType.toAlgKernel) s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hgrid hp hg he
  simp [update_fn_kernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.writeMemTypedR,
    i32_const B hBc, i32_start B _ hB hgrid, i32_lanes B _ hgrid,
    Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
    NumericDType.add, NumericDType.mul, NumericDType.sub,
    ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, BlockState.setReg]
  exact ⟨hp, hg, he, hp, he⟩

private theorem i32_lanes' (B p : Nat) (hgrid : p * B + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => ((i.1.val : Nat) : Int) + (p : Int) * (B : Int)) =
        some (fun i : TileIndex [B] => ((i.1.val : Nat) : Int) + (p : Int) * (B : Int)) :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => i.1.val + p * B) (fun _ => by simp) fun i => by
    simp only [IntCheck.i32_hi]
    have := i.1.isLt
    omega

/-- The optimized kernel (`exp_avg = grad + diff * beta2`) runs to the same
state as the original in the strict integer mode. -/
theorem optimized_strict_exec (lr wd beta1 beta2 : ℝ) (n B : Nat) (hB : 0 < B)
    (R : RoundingModel) (s : BlockState) (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648) :
    execR (MachineModel.strict R) (optimizedKernel lr wd beta1 beta2 n B).eraseDType.toAlgKernel s =
      execR (MachineModel.strict R)
        (update_fn_kernel ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩ lr wd beta1 beta2 n B).eraseDType.toAlgKernel
        s := by
  simp only [BlockState.pid_eq] at hgrid
  simp [optimizedKernel, commuted_updateKernel, update_fn_kernel, execR, stepStmtsR, stepStmtR,
    evalOpR.eq_def, BlockState.writeMemTypedR, i32_const B hBc, i32_start B _ hB hgrid, i32_lanes B _ hgrid,
    i32_lanes' B _ hgrid, Tile.bop, Tile.cop, Tile.select, Tile.ptrAdd, Tile.ptrLanesValid_iff,
    NumericDType.add, NumericDType.mul, NumericDType.sub,
    ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, add_comm, optional_add_comm]

theorem optimized_erased_flattenOk (lr wd beta1 beta2 : ℝ) (n B : Nat) :
    ((optimizedKernel lr wd beta1 beta2 n B).eraseDType.toAlgKernel).FlattenOk := by
  unfold Kernel.FlattenOk
  simp [optimizedKernel, commuted_updateKernel, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk, Op.FlattenOk.eq_def]

/-- The strict-mode safety walk of the erased optimized kernel. -/
theorem optimized_traceSafe_strict (lr wd beta1 beta2 : ℝ) (n B : Nat) (hB : 0 < B)
    (R : RoundingModel) (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hp : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds ⟨"p"⟩)
    (hg : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds ⟨"grad"⟩)
    (he : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds ⟨"exp_avg"⟩) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      ((optimizedKernel lr wd beta1 beta2 n B).eraseDType.toAlgKernel) s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hgrid hp hg he
  simp [optimizedKernel, commuted_updateKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR,
    Op.SafeAtR.eq_def, MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.writeMemTypedR,
    i32_const B hBc, i32_start B _ hB hgrid, i32_lanes B _ hgrid,
    Tile.bop, Tile.cop, Tile.ptrAdd, Tile.ptrLanesValid_iff, Tile.select,
    NumericDType.add, NumericDType.mul, NumericDType.sub,
    ComparableDType.lt, ComparableDType.gt, ComparableDType.ne, BlockState.setReg]
  exact ⟨hp, hg, he, hp, he⟩

end VeriTile.Bench.Examples.AdamUpdateGridLaunch
