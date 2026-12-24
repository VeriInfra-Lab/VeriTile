import bench.examples.StableLogSumExp.Proofs.Real

/-! StableLogSumExp in Triton 3.7.1's integer semantics.

The offsets `pid * blockSize + tl.arange(0, blockSize)` are int32 in Triton.
The proofs below run the type-erased kernels in the strict integer mode,
where each int32 result must lie in its type; the launch bound
`grid * B ≤ 2^31` provides that. -/

namespace VeriTile.Bench.Examples.StableLogSumExpCorrect
open VeriTile.Bench.Examples.StableLogSumExp.Kernels
open VeriTile Triton Triton.TiledLogSumExp

attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType
attribute [local simp] direct_log_sum_expKernel guarded_log_sum_expKernel

@[simp] private theorem except_ok_bind_int {α β ε : Type _} (a : α)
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

theorem direct_traceSafe_strict (xReg yReg : RegionName) (B : Nat) (hB : 0 < B) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid + 1 ≤ bounds yReg) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds (directMathKernel xReg yReg B).toAlgKernel s := by
  have hconst := i32_const B hBc
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [directMathKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR,
    MaskOpt.ActiveR, BlockState.setReg,
    hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid, Tile.bop, Tile.uop, Tile.vec,
    NumericDType.add, NumericDType.mul,
    Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, hy⟩

theorem direct_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ s1, execR (MachineModel.strict R) (directMathKernel "x" "y" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin 1, s1.readMem "y" (s.pid + i.val) = Real.log (∑ i, Real.exp (xs i))) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin 1, o ≠ s.pid + i.val) →
        s1.mem r o = s.mem r o) := by
  have hconst := i32_const B (by omega)
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [directMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
    Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hBlock, hBlock']
  refine ⟨?_, ?_⟩
  · simp [hx]
    rw [Ext.realLog_some]
    swap
    · exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
    rfl
  · intro r o hmiss
    rw [BlockState.writeMem_mem]
    apply if_neg
    rintro ⟨rfl, rfl⟩
    rcases hmiss with h | h
    · exact h rfl
    · exact h rfl

section Candidate
set_option maxHeartbeats 2400000

theorem candidate_traceSafe_strict (xReg yReg : RegionName) (B : Nat) (hB : 0 < B) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid + 1 ≤ bounds yReg) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds (guarded_log_sum_expKernel xReg yReg B).eraseDType.toAlgKernel s := by
  have hconst := i32_const B hBc
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [guarded_log_sum_expKernel, ComputeKernel.eraseDType, ComputeKernel.toAlgKernel,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeExpr.toAlgorithm?,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR,
    MaskOpt.ActiveR, BlockState.setReg,
    hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid, Tile.bop, Tile.uop, Tile.cop, Tile.vec,
    NumericDType.add, NumericDType.mul, NumericDType.sub,
    Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, hy⟩

set_option maxRecDepth 8000 in

theorem candidate_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ t, execR (MachineModel.strict R) (guarded_log_sum_expKernel "x" "y" B).eraseDType.toAlgKernel s = some t ∧
      (∀ i : Fin 1, t.readMem "y" (s.pid + i.val) = Real.log (∑ j, Real.exp (xs j))) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin 1, o ≠ s.pid + i.val) →
        t.mem r o = s.mem r o) := by
  have hconst := i32_const B (by omega)
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [guarded_log_sum_expKernel, ComputeKernel.eraseDType, ComputeKernel.toAlgKernel,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeExpr.toAlgorithm?,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hBlock, hBlock']
  refine ⟨?_, ?_⟩
  · have hs (m : ℝ) : Real.log (∑ i, Real.exp (xs i - m)) + m =
        Real.log (∑ i, Real.exp (xs i)) := by
      rw [add_comm]
      exact (log_sum_exp_shift_invariant hB xs m).symm
    have hp (m : ℝ) : Real.log ((∑ i, Real.exp (xs i - m)) * Real.exp m) =
        Real.log (∑ i, Real.exp (xs i)) := by
      have hpos : 0 < ∑ i, Real.exp (xs i - m) :=
        Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨⟨0, hB⟩, Finset.mem_univ _⟩
      rw [Real.log_mul (ne_of_gt hpos) (Real.exp_ne_zero m), Real.log_exp]
      exact hs m
    simp [hx, Ext.realExp]
    split
    · rw [Ext.realLog_some]
      swap
      · exact mul_pos (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)
          (Real.exp_pos _)
      simp_all
      exact hp _
    · rw [Ext.realLog_some]
      swap
      · exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
      simp_all
      exact hs _
  · intro r o hmiss
    rw [BlockState.writeMem_mem]
    apply if_neg
    rintro ⟨rfl, rfl⟩
    rcases hmiss with h | h
    · exact h rfl
    · exact h rfl

end Candidate

end VeriTile.Bench.Examples.StableLogSumExpCorrect
