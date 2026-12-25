import bench.examples.FlatVectorAdd.Proofs.Real

/-! FlatVectorAdd in Triton 3.7.1's integer semantics.

The offsets `pid * blockSize + tl.arange(0, blockSize)` are int32 in Triton,
computed for every lane before the mask `offsets < nElements` is applied.
The proofs below run the type-erased kernel in the strict integer mode,
where each int32 result must lie in its type; the launch bound
`grid * B ≤ 2^31` provides that. -/

namespace VeriTile.Bench.Examples.FlatVectorAdd
open VeriTile.Bench.Examples.FlatVectorAdd.Kernels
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

/-- The erased kernel has no statement the flattening bridge rejects. -/
theorem flat_add_erased_flattenOk (B n : Nat) :
    (flat_vector_addKernel "x" "y" "out" B n).eraseDType.toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, flat_vector_addKernel, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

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

/-- A masked scatter-store `foldl` leaves every cell it does not actively hit
unchanged. -/
private theorem foldl_masked_store_preserve {α : Type} {region : RegionName}
    (offsetFn : α → Nat) (valueFn : α → Ext) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (o : Nat) (l : List α) (s : BlockState)
    (hnot : ∀ k ∈ l, P k → ¬(region = r ∧ offsetFn k = o)) :
    (l.foldl (fun acc k =>
        if P k then acc.writeMem region (offsetFn k) (valueFn k) else acc)
      s).mem r o = s.mem r o := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
      rw [List.foldl_cons]
      by_cases hP : P hd
      · rw [if_pos hP,
          ih _ (fun k hk => hnot k (List.mem_cons_of_mem hd hk)),
          BlockState.writeMem_mem]
        exact if_neg (fun hc =>
          hnot hd List.mem_cons_self hP ⟨hc.1.symm, hc.2.symm⟩)
      · rw [if_neg hP]
        exact ih _ (fun k hk => hnot k (List.mem_cons_of_mem hd hk))

/-- The erased kernel run in the strict integer mode: each active lane of the
output tile holds the sum, and nothing else changes. -/
theorem flat_add_strict_run (B n : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs ys : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (hxs : ∀ j : Fin B, s.pid * B + j.val < n → s.readMem "x" (s.pid * B + j.val) = xs j)
    (hys : ∀ j : Fin B, s.pid * B + j.val < n → s.readMem "y" (s.pid * B + j.val) = ys j) :
    ∃ s1, execR (MachineModel.strict R)
        (flat_vector_addKernel "x" "y" "out" B n).eraseDType.toAlgKernel s = some s1 ∧
      (∀ j : Fin B, s.pid * B + j.val < n →
        s1.readMem "out" (s.pid * B + j.val) = xs j + ys j) ∧
      (∀ (r : RegionName) o, (r ≠ "out" ∨ ∀ j : Fin B, s.pid * B + j.val < n →
          o ≠ s.pid * B + j.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hys hgrid ⊢
  simp [flat_vector_addKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    hBlock, hBlock', i32_const B (by omega), i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid, BlockState.writeMemTypedR]
  refine ⟨fun j hj => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _ hinj (j, PUnit.unit)]
    simp [hj, hxs j hj, hys j hj]
  · refine Eq.trans (foldl_masked_store_preserve _ _ _ r o _ _ ?_) rfl
    intro k _ hk hc
    rcases hmiss with hr | ho
    · exact hr hc.1.symm
    · exact ho k.1 hk hc.2.symm

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk: each active access is inside its region. -/
theorem flat_add_traceSafe_strict (B n : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (hx : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "x")
    (hy : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "y")
    (ho : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (flat_vector_addKernel "x" "y" "out" B n).eraseDType.toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy ho hgrid
  simp [flat_vector_addKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    i32_const B hBc, i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid]
  exact ⟨hx, hy, ho⟩

/-- The commuted kernel (`y + x`) has no statement the flattening bridge rejects. -/
theorem flat_add_commuted_erased_flattenOk (B n : Nat) :
    (flat_vector_add_commutedKernel "x" "y" "out" B n).eraseDType.toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, flat_vector_add_commutedKernel, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

/-- The erased commuted kernel (`y + x`) run in the strict integer mode: each active lane of the
output tile holds the sum, and nothing else changes. -/
theorem flat_add_commuted_strict_run (B n : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs ys : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (hxs : ∀ j : Fin B, s.pid * B + j.val < n → s.readMem "x" (s.pid * B + j.val) = xs j)
    (hys : ∀ j : Fin B, s.pid * B + j.val < n → s.readMem "y" (s.pid * B + j.val) = ys j) :
    ∃ s1, execR (MachineModel.strict R)
        (flat_vector_add_commutedKernel "x" "y" "out" B n).eraseDType.toAlgKernel s = some s1 ∧
      (∀ j : Fin B, s.pid * B + j.val < n →
        s1.readMem "out" (s.pid * B + j.val) = xs j + ys j) ∧
      (∀ (r : RegionName) o, (r ≠ "out" ∨ ∀ j : Fin B, s.pid * B + j.val < n →
          o ≠ s.pid * B + j.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hys hgrid ⊢
  simp [flat_vector_add_commutedKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    hBlock, hBlock', i32_const B (by omega), i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid, BlockState.writeMemTypedR]
  refine ⟨fun j hj => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _ hinj (j, PUnit.unit)]
    simpa [hj, hxs j hj, hys j hj] using add_comm (ys j) (xs j)
  · refine Eq.trans (foldl_masked_store_preserve _ _ _ r o _ _ ?_) rfl
    intro k _ hk hc
    rcases hmiss with hr | ho
    · exact hr hc.1.symm
    · exact ho k.1 hk hc.2.symm

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the commuted kernel. -/
theorem flat_add_commuted_traceSafe_strict (B n : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (hx : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "x")
    (hy : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "y")
    (ho : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (flat_vector_add_commutedKernel "x" "y" "out" B n).eraseDType.toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy ho hgrid
  simp [flat_vector_add_commutedKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    i32_const B hBc, i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid]
  exact ⟨hx, hy, ho⟩

end VeriTile.Bench.Examples.FlatVectorAdd
