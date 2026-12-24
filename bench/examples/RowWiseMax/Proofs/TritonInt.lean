import bench.examples.RowWiseMax.Proofs.Real
import VeriTile.Triton

/-! RowWiseMax in Triton 3.7.1's integer semantics.

The load `x + row * nCol + cols` adds `row * nCol` and `cols` to the pointer
one at a time, so the int32 product `row * nCol` is the only offset result
that can overflow. The proofs below run the type-erased kernels in the strict
integer mode, where each int32 result must lie in its type; the bound
`pid * nCol < 2^31` provides that. -/

namespace VeriTile.Bench.Examples.RowWiseMax
open VeriTile.Bench.Examples.RowWiseMax.Kernels
open VeriTile Triton

attribute [local simp] ComputeKernel.seq ComputeKernel.surfaceBody
  ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- The named column count is an int32 beside `pid`; Triton rejects a larger one. -/
private theorem i32_const (B : Nat) (hB : B ≤ 2147483647) :
    IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
      (Tile.scalar B : Tile .nat []).data = some (Tile.scalar B : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

private theorem i32_start (c p : Nat) (hgrid : p * c < 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar ((p : Int) * (c : Int)) : Tile .int []).data =
        some (Tile.scalar ((p : Int) * (c : Int)) : Tile .int []).data :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => p * c) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

set_option maxHeartbeats 1600000 in
theorem rowWiseMax_strict_run (nCol B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hCol : nCol < 2147483648) (hgrid : s.pid * nCol < 2147483648)
    (hx : ∀ i : Fin B, s.readMem ⟨"x"⟩ (s.pid * nCol + i.val) = xs i) :
    ∃ t, execR (MachineModel.strict R) (row_wise_maxKernel ⟨"x"⟩ ⟨"y"⟩ nCol B).eraseDType.toAlgKernel s
        = some t ∧
      (∀ i : Fin 1, t.readMem ⟨"y"⟩ (s.pid + i.val) = TiledReduction.tileMax hB xs) ∧
      (∀ (r : RegionName) o, (r ≠ ⟨"y"⟩ ∨ ∀ i : Fin 1, o ≠ s.pid + i.val) →
        t.mem r o = s.mem r o) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  replace hBlock : (n + 1).isPowerOfTwo := hBlock
  replace hBlock' : n < 1048576 := hBlock'
  simp only [BlockState.pid_eq] at hgrid
  simp [row_wise_maxKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, hBlock, hBlock', i32_const nCol (by omega), i32_start nCol _ hgrid,
    BlockState.writeMemTypedR]
  refine ⟨?_, ?_⟩
  · simp only [BlockState.pid_eq] at hx
    simp [TiledReduction.tileMax, hx]
    rfl
  · intro r o hmiss
    rw [BlockState.writeMem_mem]
    apply if_neg
    rintro ⟨hr, ho⟩
    rcases hmiss with hr' | ho'
    · exact hr' hr
    · exact ho' ho

set_option maxHeartbeats 1600000 in
theorem rowWiseMax_traceSafe_strict (nCol B : Nat) (hB : 0 < B) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hCol : nCol < 2147483648) (hgrid : s.pid * nCol < 2147483648)
    (hx : s.pid * nCol + B ≤ bounds ⟨"x"⟩) (hy : s.pid + 1 ≤ bounds ⟨"y"⟩) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (row_wise_maxKernel ⟨"x"⟩ ⟨"y"⟩ nCol B).eraseDType.toAlgKernel s := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [row_wise_maxKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.setReg, Tile.bop, NumericDType.add, NumericDType.mul,
    i32_const nCol (by omega), i32_start nCol _ hgrid, Tile.reduceMaxDrop, TileShape.axisDim,
    TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, hy⟩

theorem rowWiseMax_erased_flattenOk (nCol B : Nat) :
    (row_wise_maxKernel ⟨"x"⟩ ⟨"y"⟩ nCol B).eraseDType.toAlgKernel.FlattenOk := by
  simp [row_wise_maxKernel, Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

set_option maxHeartbeats 1600000 in
theorem inlined_strict_run (nCol B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hCol : nCol < 2147483648) (hgrid : s.pid * nCol < 2147483648)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * nCol + i.val) = xs i) :
    ∃ t, execR (MachineModel.strict R) (row_wise_max_inlinedKernel "x" "y" nCol B).eraseDType.toAlgKernel s
        = some t ∧
      (∀ i : Fin 1, t.readMem "y" (s.pid + i.val) = TiledReduction.tileMax hB xs) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin 1, o ≠ s.pid + i.val) →
        t.mem r o = s.mem r o) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  replace hBlock : (n + 1).isPowerOfTwo := hBlock
  replace hBlock' : n < 1048576 := hBlock'
  simp only [BlockState.pid_eq] at hgrid
  simp [row_wise_max_inlinedKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, hBlock, hBlock', i32_const nCol (by omega), i32_start nCol _ hgrid,
    BlockState.writeMemTypedR]
  refine ⟨?_, ?_⟩
  · simp only [BlockState.pid_eq] at hx
    simp [TiledReduction.tileMax, hx]
    rfl
  · intro r o hmiss
    rw [BlockState.writeMem_mem]
    apply if_neg
    rintro ⟨hr, ho⟩
    rcases hmiss with hr' | ho'
    · exact hr' hr
    · exact ho' ho

set_option maxHeartbeats 1600000 in
theorem inlined_traceSafe_strict (nCol B : Nat) (hB : 0 < B) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hCol : nCol < 2147483648) (hgrid : s.pid * nCol < 2147483648)
    (hx : s.pid * nCol + B ≤ bounds "x") (hy : s.pid + 1 ≤ bounds "y") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (row_wise_max_inlinedKernel "x" "y" nCol B).eraseDType.toAlgKernel s := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [row_wise_max_inlinedKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.setReg, Tile.bop, NumericDType.add, NumericDType.mul,
    i32_const nCol (by omega), i32_start nCol _ hgrid, Tile.reduceMaxDrop, TileShape.axisDim,
    TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, hy⟩

theorem inlined_erased_flattenOk (nCol B : Nat) :
    (row_wise_max_inlinedKernel "x" "y" nCol B).eraseDType.toAlgKernel.FlattenOk := by
  simp [row_wise_max_inlinedKernel, Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

end VeriTile.Bench.Examples.RowWiseMax
