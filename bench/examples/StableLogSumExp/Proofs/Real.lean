import bench.examples.StableLogSumExp.Kernels
import VeriTile.Triton
import VeriTile.Meta.StatementAudit

/-! Real proof support for the direct and conditional log-sum-exp kernels.
Projection, execution, memory bounds and frame lemmas are collected here.
The IO definitions and public mathematical formulas are in ../TritonCorrect.lean. -/

namespace VeriTile.Bench.Examples.StableLogSumExpCorrect
open VeriTile.Bench.Examples.StableLogSumExp.Kernels
open VeriTile Triton Triton.TiledLogSumExp

/- Only the current shared source is executable. Mathematical views below are
its dtype erasure; these local reductions expose that view to execution proofs. -/
attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType
attribute [local simp] direct_log_sum_expKernel guarded_log_sum_expKernel

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- Executable real projections used by the correctness proofs. -/
def directMathKernel (xReg yReg : RegionName) (blockSize : Nat) : ComputeKernel :=
  (direct_log_sum_expKernel xReg yReg blockSize).eraseDType

private theorem erase_output_cast :
    (Op.castFloat .real .bf16 (Op.ref .real [] "y")).eraseDType =
      Op.ref .real [] "y" := by
  rw [Op.eraseDType_castFloat .real .bf16 (Op.ref .real [] "y")]
  change (Op.ref .real [] "y").eraseDType = Op.ref .real [] "y"
  rw [Op.eraseDType_ref]
  rfl

theorem direct_projection (xReg yReg : RegionName) (B : Nat) :
    (direct_log_sum_expKernel xReg yReg B).eraseDType.toAlgorithm? =
      Except.ok (directMathKernel xReg yReg B).toAlgKernel := by
  simp [directMathKernel]

theorem direct_flattenOk (xReg yReg : RegionName) (B : Nat) :
    (directMathKernel xReg yReg B).toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, directMathKernel, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

set_option maxHeartbeats 1600000 in
theorem direct_traceSafe (xReg yReg : RegionName) (B : Nat) (hB : 0 < B)
    (bounds : RegionBounds) (s : BlockState)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid + 1 ≤ bounds yReg) :
    Kernel.TraceSafe bounds (directMathKernel xReg yReg B).toAlgKernel s := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  unfold Kernel.TraceSafe
  try simp only [directMathKernel, direct_log_sum_expKernel, guarded_log_sum_expKernel, ComputeKernel.seq, ComputeKernel.surfaceBody, ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel, ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType, ComputeDType.eraseDType, Except.bind, bind]
  simp only [BlockState.pid_eq] at hx hy
  simp [directMathKernel, Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt.eq_def,
    MaskOpt.SafeAt, MemAccess.SafeAt, stepStmt, evalOp.eq_def,
    MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
    MaskOpt.Active, BlockState.setReg, Tile.bop, Tile.uop, Tile.vec,
    NumericDType.add, NumericDType.mul,
    Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, hy⟩

theorem direct_region_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B) (s : BlockState) (xs : Fin B → ℝ)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ s1, exec (directMathKernel "x" "y" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin 1, s1.readMem "y" (s.pid + i.val) = Real.log (∑ i, Real.exp (xs i))) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin 1, o ≠ s.pid + i.val) →
        s1.mem r o = s.mem r o) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  replace hBlock : (n + 1).isPowerOfTwo := hBlock
  replace hBlock' : n < 1048576 := hBlock'
  simp only [BlockState.pid_eq] at hx ⊢
  simp [directMathKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
    Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hBlock, hBlock']
  refine ⟨?_, ?_⟩
  · simp [hx]
    rw [Ext.realLog_some]
    exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  · intro r o hmiss
    rw [BlockState.writeMem_mem]
    apply ite_eq_right
    rintro ⟨rfl, rfl⟩
    rcases hmiss with h | h
    · exact h rfl
    · exact h rfl

section Candidate
set_option maxHeartbeats 2400000

/-- The candidate retains its two branch selectors when precision is erased. -/
theorem candidate_projection (x y : RegionName) (B : Nat) :
    (guarded_log_sum_expKernel x y B).eraseDType.toAlgorithm? = .ok (guarded_log_sum_expKernel x y B).eraseDType.toAlgKernel := by
  simp [directMathKernel]

theorem candidate_flattenOk (x y : RegionName) (B : Nat) :
    (guarded_log_sum_expKernel x y B).eraseDType.toAlgKernel.FlattenOk := by
  simp [guarded_log_sum_expKernel, ComputeKernel.eraseDType, ComputeKernel.toAlgKernel,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeExpr.toAlgorithm?,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Kernel.FlattenOk,
    StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk.eq_def,
    Op.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def]
set_option maxRecDepth 8000 in
theorem candidate_traceSafe (xReg yReg : RegionName) (B : Nat) (hB : 0 < B)
    (bounds : RegionBounds) (s : BlockState)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid + 1 ≤ bounds yReg) :
    Kernel.TraceSafe bounds (guarded_log_sum_expKernel xReg yReg B).eraseDType.toAlgKernel s := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  unfold Kernel.TraceSafe
  try simp only [directMathKernel, direct_log_sum_expKernel, guarded_log_sum_expKernel, ComputeKernel.seq, ComputeKernel.surfaceBody, ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel, ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType, ComputeDType.eraseDType, Except.bind, bind]
  simp only [BlockState.pid_eq] at hx hy
  simp [guarded_log_sum_expKernel, ComputeKernel.eraseDType, ComputeKernel.toAlgKernel,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeExpr.toAlgorithm?,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt.eq_def,
    MaskOpt.SafeAt, MemAccess.SafeAt, stepStmt, evalOp.eq_def,
    MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
    MaskOpt.Active, BlockState.setReg, Tile.bop, Tile.uop, Tile.cop, Tile.vec,
    NumericDType.add, NumericDType.mul, NumericDType.sub,
    Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx, hy⟩

set_option maxRecDepth 8000 in
theorem candidate_region_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B) (s : BlockState) (xs : Fin B → ℝ)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ t, exec (guarded_log_sum_expKernel "x" "y" B).eraseDType.toAlgKernel s = some t ∧
      (∀ i : Fin 1, t.readMem "y" (s.pid + i.val) = Real.log (∑ j, Real.exp (xs j))) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin 1, o ≠ s.pid + i.val) →
        t.mem r o = s.mem r o) := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  replace hBlock : (n + 1).isPowerOfTwo := hBlock
  replace hBlock' : n < 1048576 := hBlock'
  simp only [BlockState.pid_eq] at hx ⊢
  simp [guarded_log_sum_expKernel, ComputeKernel.eraseDType, ComputeKernel.toAlgKernel,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeExpr.toAlgorithm?,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    exec, stepStmts, stepStmt, evalOp.eq_def,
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
    simp only [hx]
    erw [Ext.sup'_coe]
    simp [Ext.realExp]
    split
    · simp_all
      rw [Ext.realLog_some]
      swap
      · exact mul_pos (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)
          (Real.exp_pos _)
      exact congrArg Ext.fin (hp _)
    · simp_all
      rw [Ext.realLog_some]
      swap
      · exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
      rw [Ext.realAdd_coe_coe]
      exact congrArg Ext.fin (hs _)
  · intro r o hmiss
    rw [BlockState.writeMem_mem]
    apply ite_eq_right
    rintro ⟨rfl, rfl⟩
    rcases hmiss with h | h
    · exact h rfl
    · exact h rfl

end Candidate

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.StableLogSumExpCorrect
