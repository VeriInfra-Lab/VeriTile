import bench.examples.VectorAdd.Proofs.Real

/-! VectorAdd in Triton 3.7.1's integer semantics.

The kernel's offsets `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` are int32
in Triton. The proofs below run the type-erased kernel in the strict integer
mode, where each int32 result must lie in its type; the launch bound
`grid * B ≤ 2^31` provides that. The simulation theorem then carries the run
to Triton's default configuration (`triton R`) and to `debug=True`. -/

namespace VeriTile.Bench.Examples.VectorAdd
open VeriTile.Bench.Examples.VectorAdd.Kernels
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
theorem add_erased_flattenOk (B : Nat) :
    (add_kernel "x" "y" "out" B).eraseDType.toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, add_kernel, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

/-- The named block size is an int32 beside `pid`; Triton rejects a larger one. -/
private theorem i32_const (B : Nat) (hB : B ≤ 2147483647) :
    IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
      (Tile.scalar B : Tile .nat []).data = some (Tile.scalar B : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

/-- The erased kernel run in the strict integer mode: every lane of the
output tile holds the sum, and nothing else changes. -/
theorem add_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs ys : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hxs : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i)
    (hys : ∀ i : Fin B, s.readMem "y" (s.pid * B + i.val) = ys i) :
    ∃ s1, execR (MachineModel.strict R)
        (add_kernel "x" "y" "out" B).eraseDType.toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "out" (s.pid * B + i.val) = xs i + ys i) ∧
      (∀ (r : RegionName) o, (r ≠ "out" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hys hgrid ⊢
  -- The two int32 results: the block start and each lane's offset.
  have hstart : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar (((s.pids 0 : Nat) : Int) * (B : Int)) : Tile .int []).data =
        some (Tile.scalar (((s.pids 0 : Nat) : Int) * (B : Int)) : Tile .int []).data :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => s.pids 0 * B) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
      simp only [Tile.scalar, IntCheck.i32_hi]
      rcases Nat.eq_zero_or_pos B with hB | hB
      · subst hB; simp
      · omega
  have hlanes : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => ((s.pids 0 : Nat) : Int) * (B : Int) + ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => ((s.pids 0 : Nat) : Int) * (B : Int) + ((i.1.val : Nat) : Int)) :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) (fun _ => by simp) fun i => by
      simp only [IntCheck.i32_hi]
      have := i.1.isLt
      omega
  simp [add_kernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, hBlock, hBlock', i32_const B (by omega), hstart, hlanes,
    BlockState.writeMemTypedR]
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hxs, hys]
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "out"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk: each access is inside its region. -/
theorem add_traceSafe_strict (B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (h0 : s.pid * B + B ≤ bounds "x")
    (h1 : s.pid * B + B ≤ bounds "y")
    (h2 : s.pid * B + B ≤ bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (add_kernel "x" "y" "out" B).eraseDType.toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h0 h1 h2 hgrid
  have hstart : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar (((s.pids 0 : Nat) : Int) * (B : Int)) : Tile .int []).data =
        some (Tile.scalar (((s.pids 0 : Nat) : Int) * (B : Int)) : Tile .int []).data :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => s.pids 0 * B) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
      simp only [Tile.scalar, IntCheck.i32_hi]
      rcases Nat.eq_zero_or_pos B with hB | hB
      · subst hB; simp
      · omega
  have hlanes : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => ((s.pids 0 : Nat) : Int) * (B : Int) + ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => ((s.pids 0 : Nat) : Int) * (B : Int) + ((i.1.val : Nat) : Int)) :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) (fun _ => by simp) fun i => by
      simp only [IntCheck.i32_hi]
      have := i.1.isLt
      omega
  simp [add_kernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, i32_const B hBc, hstart, hlanes]
  refine ⟨fun a => ?_, fun a => ?_, fun a => ?_⟩ <;>
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) (by assumption)

theorem commuted_erased_flattenOk (B : Nat) :
    (add_commuted_kernel "x" "y" "out" B).eraseDType.toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, add_commuted_kernel, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

/-- The erased commuted kernel (`y + x`) run in the strict integer mode. -/
theorem commuted_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs ys : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hxs : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i)
    (hys : ∀ i : Fin B, s.readMem "y" (s.pid * B + i.val) = ys i) :
    ∃ s1, execR (MachineModel.strict R)
        (add_commuted_kernel "x" "y" "out" B).eraseDType.toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "out" (s.pid * B + i.val) = xs i + ys i) ∧
      (∀ (r : RegionName) o, (r ≠ "out" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hys hgrid ⊢
  -- The two int32 results: the block start and each lane's offset.
  have hstart : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar (((s.pids 0 : Nat) : Int) * (B : Int)) : Tile .int []).data =
        some (Tile.scalar (((s.pids 0 : Nat) : Int) * (B : Int)) : Tile .int []).data :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => s.pids 0 * B) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
      simp only [Tile.scalar, IntCheck.i32_hi]
      rcases Nat.eq_zero_or_pos B with hB | hB
      · subst hB; simp
      · omega
  have hlanes : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => ((s.pids 0 : Nat) : Int) * (B : Int) + ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => ((s.pids 0 : Nat) : Int) * (B : Int) + ((i.1.val : Nat) : Int)) :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) (fun _ => by simp) fun i => by
      simp only [IntCheck.i32_hi]
      have := i.1.isLt
      omega
  simp [add_commuted_kernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, hBlock, hBlock', i32_const B (by omega), hstart, hlanes,
    BlockState.writeMemTypedR]
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simpa [hxs, hys] using add_comm (ys i) (xs i)
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "out"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the commuted kernel. -/
theorem commuted_traceSafe_strict (B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (h0 : s.pid * B + B ≤ bounds "x")
    (h1 : s.pid * B + B ≤ bounds "y")
    (h2 : s.pid * B + B ≤ bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (add_commuted_kernel "x" "y" "out" B).eraseDType.toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h0 h1 h2 hgrid
  have hstart : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar (((s.pids 0 : Nat) : Int) * (B : Int)) : Tile .int []).data =
        some (Tile.scalar (((s.pids 0 : Nat) : Int) * (B : Int)) : Tile .int []).data :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => s.pids 0 * B) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
      simp only [Tile.scalar, IntCheck.i32_hi]
      rcases Nat.eq_zero_or_pos B with hB | hB
      · subst hB; simp
      · omega
  have hlanes : IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => ((s.pids 0 : Nat) : Int) * (B : Int) + ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => ((s.pids 0 : Nat) : Int) * (B : Int) + ((i.1.val : Nat) : Int)) :=
    IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) (fun _ => by simp) fun i => by
      simp only [IntCheck.i32_hi]
      have := i.1.isLt
      omega
  simp [add_commuted_kernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, i32_const B hBc, hstart, hlanes]
  refine ⟨fun a => ?_, fun a => ?_, fun a => ?_⟩ <;>
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) (by assumption)

end VeriTile.Bench.Examples.VectorAdd
