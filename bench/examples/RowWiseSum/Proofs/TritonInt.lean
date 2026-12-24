import bench.examples.RowWiseSum.Proofs.Real
import VeriTile.Triton

/-! RowWiseSum in Triton 3.7.1's integer semantics.

The load `x + row * nCol + cols` adds `row * nCol` and `cols` to the pointer
one at a time, so the int32 product `row * nCol` is the only offset result
that can overflow. The proofs below run the type-erased kernels in the strict
integer mode, where each int32 result must lie in its type; the bound
`pid * nCol < 2^31` provides that. -/

namespace VeriTile.Bench.Examples.RowWiseSum
open VeriTile.Bench.Examples.RowWiseSum.Kernels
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
/-- The erased row-wise sum run in the strict integer mode. Only
`row * nCol` is an int32 result: the pointer form `x + row * nCol + cols`
adds the two offsets to the pointer one at a time. -/
theorem rowWiseSum_strict_run (nCol B : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (R : RoundingModel) (s₀ : BlockState) (xs : Fin B → ℝ)
    (hCol : nCol < 2147483648) (hgrid : s₀.pid * nCol < 2147483648)
    (hx : ∀ j : Fin B, s₀.readMem ⟨"x"⟩ (s₀.pid * nCol + j.val) = xs j) :
    ∃ s1, execR (MachineModel.strict R)
        (row_wise_sumKernel ⟨"x"⟩ ⟨"y"⟩ nCol B).eraseDType.toAlgKernel s₀ = some s1
      ∧ (∀ j : Fin 1, s1.readMem ⟨"y"⟩ (s₀.pid + j.val) = ∑ k, xs k)
      ∧ (∀ r o,
          (r ≠ ⟨"y"⟩ ∨ ∀ j : Fin 1, o ≠ s₀.pid + j.val) →
          s1.mem r o = s₀.mem r o) := by
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [row_wise_sumKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, hBlock, hBlock',
    i32_const nCol (by omega), i32_start nCol _ hgrid, BlockState.writeMemTypedR,
    Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, hx]
  refine ⟨rfl, fun r o hmiss => ?_⟩
  rw [BlockState.writeMem_mem]
  exact if_neg (fun hc => by rcases hmiss with h | h <;> simp_all)

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the row-wise sum. -/
theorem rowWiseSum_traceSafe_strict (nCol B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hCol : nCol < 2147483648) (hgrid : s.pid * nCol < 2147483648)
    (hx : s.pid * nCol + B ≤ bounds ⟨"x"⟩) (hy : s.pid + 1 ≤ bounds ⟨"y"⟩) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (row_wise_sumKernel ⟨"x"⟩ ⟨"y"⟩ nCol B).eraseDType.toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [row_wise_sumKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.setReg, Tile.bop, NumericDType.add, NumericDType.mul,
    i32_const nCol (by omega), i32_start nCol _ hgrid, Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim,
    TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, hy⟩

theorem rowWiseSum_erased_flattenOk (nCol B : Nat) :
    (row_wise_sumKernel ⟨"x"⟩ ⟨"y"⟩ nCol B).eraseDType.toAlgKernel.FlattenOk := by
  simp [row_wise_sumKernel, Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

set_option maxHeartbeats 1600000 in
/-- The erased reversed row-wise sum in the strict integer mode. -/
theorem reversed_strict_run (nCol B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hCol : nCol < 2147483648) (hgrid : s.pid * nCol < 2147483648)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * nCol + i.val) = xs i) :
    ∃ t, execR (MachineModel.strict R)
        (row_wise_sum_reversedKernel "x" "y" nCol B).eraseDType.toAlgKernel s = some t ∧
      (∀ i : Fin 1, t.readMem "y" (s.pid + i.val) = ∑ k, xs k) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin 1, o ≠ s.pid + i.val) →
        t.mem r o = s.mem r o) := by
  have hrev (i : Fin B) : s.readMem "x" (s.pid * nCol + (B - 1 - i.val)) = xs i.rev := by
    simpa only [Fin.val_rev, Nat.sub_sub, Nat.add_comm] using hx i.rev
  have hB1 : 1 ≤ B := hB
  simp only [BlockState.pid_eq] at hgrid
  simp [row_wise_sum_reversedKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Region.cast, Tile.bop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, hB1, hBlock, hBlock', i32_const nCol (by omega), i32_start nCol _ hgrid,
    BlockState.writeMemTypedR]
  have hlast : IntCheck.fitAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
      (Tile.scalar ((B : Int) - 1) : Tile .int []).data =
        some (Tile.scalar ((B : Int) - 1) : Tile .int []).data :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide) (fun _ => B - 1)
      (fun _ => by show _ = ((B - 1 : Nat) : Int); simp only [Tile.scalar]; omega) fun _ => by
        simp only [IntCheck.i32_hi]; omega
  have hcols : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => (B : Int) - 1 - ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => (B : Int) - 1 - ((i.1.val : Nat) : Int)) :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => B - 1 - i.1.val)
      (fun i => by have := i.1.isLt; show _ = ((B - 1 - i.1.val : Nat) : Int); omega) fun i => by
        simp only [IntCheck.i32_hi]; omega
  have haddr (x : Fin B) : Int.toNat ((s.pids 0 : Int) * (nCol : Int) + ((B : Int) - 1 - ((x.val : Nat) : Int)))
      = s.pids 0 * nCol + (B - 1 - x.val) := by
    rw [Int.toNat_natImage_add_sub (by have := x.isLt; omega)]
    simp
  have hnonneg (p nc : Nat) (x : Fin B) :
      (0 : Int) ≤ (p : Int) * (nc : Int) + ((B : Int) - 1 - ((x.val : Nat) : Int)) := by
    have := x.isLt
    have := Int.mul_nonneg (Int.natCast_nonneg p) (Int.natCast_nonneg nc)
    omega
  simp [i32_const nCol (by omega), i32_start nCol _ hgrid, hlast, hcols, haddr, hnonneg]
  refine ⟨?_, ?_⟩
  · simpa [← BlockState.pid_eq, hrev] using Equiv.sum_comp Fin.revPerm xs
  · intro r o hmiss
    rw [BlockState.writeMem_mem]
    apply if_neg
    rintro ⟨hr, ho⟩
    rcases hmiss with hr' | ho'
    · exact hr' hr
    · exact ho' ho

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the reversed row-wise sum. -/
theorem reversed_traceSafe_strict (nCol B : Nat) (hB : 0 < B) (hBlock' : B ≤ 1048576)
    (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hCol : nCol < 2147483648) (hgrid : s.pid * nCol < 2147483648)
    (hx : s.pid * nCol + B ≤ bounds "x") (hy : s.pid + 1 ≤ bounds "y") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (row_wise_sum_reversedKernel "x" "y" nCol B).eraseDType.toAlgKernel s := by
  have hB1 : 1 ≤ B := hB
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [hB1, row_wise_sum_reversedKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR,
    Op.SafeAtR.eq_def, MaskOpt.SafeAtR, MemAccess.SafeAtR, MemAccess.ActiveAddressSafeR,
    memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg, stepStmtR, evalOpR.eq_def,
    Region.cast, Tile.bop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  have hlast : IntCheck.fitAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
      (Tile.scalar ((B : Int) - 1) : Tile .int []).data =
        some (Tile.scalar ((B : Int) - 1) : Tile .int []).data :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide) (fun _ => B - 1)
      (fun _ => by show _ = ((B - 1 : Nat) : Int); simp only [Tile.scalar]; omega) fun _ => by
        simp only [IntCheck.i32_hi]; omega
  have hcols : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => (B : Int) - 1 - ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => (B : Int) - 1 - ((i.1.val : Nat) : Int)) :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => B - 1 - i.1.val)
      (fun i => by have := i.1.isLt; show _ = ((B - 1 - i.1.val : Nat) : Int); omega) fun i => by
        simp only [IntCheck.i32_hi]; omega
  have haddr (x : Fin B) : Int.toNat ((s.pids 0 : Int) * (nCol : Int) + ((B : Int) - 1 - ((x.val : Nat) : Int)))
      = s.pids 0 * nCol + (B - 1 - x.val) := by
    rw [Int.toNat_natImage_add_sub (by have := x.isLt; omega)]
    simp
  have hnonneg (p nc : Nat) (x : Fin B) :
      (0 : Int) ≤ (p : Int) * (nc : Int) + ((B : Int) - 1 - ((x.val : Nat) : Int)) := by
    have := x.isLt
    have := Int.mul_nonneg (Int.natCast_nonneg p) (Int.natCast_nonneg nc)
    omega
  simp [i32_const nCol (by omega), i32_start nCol _ hgrid, hlast, hcols, haddr, hnonneg]
  refine ⟨?_, ?_⟩
  · intro i
    have hi : B - 1 - i.val < B := by omega
    exact lt_of_lt_of_le (Nat.add_lt_add_left hi _) hx
  · exact Nat.lt_of_add_one_le hy

theorem reversed_erased_flattenOk (nCol B : Nat) :
    (row_wise_sum_reversedKernel "x" "y" nCol B).eraseDType.toAlgKernel.FlattenOk := by
  simp [row_wise_sum_reversedKernel, Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

end VeriTile.Bench.Examples.RowWiseSum
