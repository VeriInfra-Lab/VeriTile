import bench.examples.FusedSiLU.Kernels
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import VeriTile.Triton
import VeriTile.Meta.StatementAudit

/-! Real execution, arithmetic and memory lemmas for FusedSiLU.
The public IO contracts and mathematical formulas are in ../TritonCorrect.lean. -/

namespace VeriTile.Bench.Examples.FusedSiLUCorrect
open VeriTile.Bench.Examples.FusedSiLU.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₃

/- Only the current shared source is executable. Mathematical views below are
its dtype erasure; these local reductions expose that view to execution proofs. -/
attribute [local simp] ComputeKernel.seq ComputeKernel.surfaceBody
  ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType
attribute [local simp] fused_siluKernel silu_gateKernel silu_activationKernel silu_residualKernel unfusedSiLUKernel

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- Executable real counterparts, used by the mathematical interpretation. -/
def fusedMathKernel (xReg gateReg residualReg outReg : RegionName)
    (blockSize : Nat) : ComputeKernel :=
  (fused_siluKernel xReg gateReg residualReg outReg blockSize).eraseDType

def residualMathKernel (siluReg residualReg outReg : RegionName)
    (blockSize : Nat) : ComputeKernel :=
  (silu_residualKernel siluReg residualReg outReg blockSize).eraseDType

def unfusedMathKernel (xReg gateReg residualReg zReg siluReg outReg : RegionName)
    (B : Nat) : ComputeKernel :=
  (unfusedSiLUKernel xReg gateReg residualReg zReg siluReg outReg B).eraseDType

private theorem erase_output_cast (B : Nat) :
    (Op.castFloat .real .bf16 (Op.withPrecision .real .fp32 (Op.ref .real [B] "y"))).eraseDType =
      Op.ref .real [B] "y" := by
  simp only [Op.eraseDType_castFloat, Op.eraseDType.eq_def]
  rfl

theorem fused_projection (xReg gateReg residualReg outReg : RegionName) (B : Nat) :
    (fused_siluKernel xReg gateReg residualReg outReg B).eraseDType.toAlgorithm? =
      Except.ok (fusedMathKernel xReg gateReg residualReg outReg B).toAlgKernel := by
  simp [fusedMathKernel, residualMathKernel, unfusedMathKernel]

theorem unfused_projection (xReg gateReg residualReg zReg siluReg outReg : RegionName) (B : Nat) :
    (unfusedSiLUKernel xReg gateReg residualReg zReg siluReg outReg B).eraseDType.toAlgorithm? =
      Except.ok (unfusedMathKernel xReg gateReg residualReg zReg siluReg outReg B).toAlgKernel := by
  simp [fusedMathKernel, residualMathKernel, unfusedMathKernel]

theorem gate_region_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : BlockState) (xs gs : Fin B → ℝ)
    (hxs : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i)
    (hgs : ∀ i : Fin B, s.readMem "gate" (s.pid * B + i.val) = gs i) :
    ∃ s1, exec (silu_gateKernel "x" "gate" "z" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "z" (s.pid * B + i.val) = xs i * gs i) ∧
      (∀ (r : RegionName) o, (r ≠ "z" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hgs ⊢
  simp [silu_gateKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, hBlock, hBlock']
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hxs, hgs]
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "z"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

theorem silu_region_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : BlockState) (zs : Fin B → ℝ)
    (hzs : ∀ i : Fin B, s.readMem "z" (s.pid * B + i.val) = zs i) :
    ∃ s1, exec (silu_activationKernel "z" "silu" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "silu" (s.pid * B + i.val) = zs i * Real.sigmoid (zs i)) ∧
      (∀ (r : RegionName) o, (r ≠ "silu" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hzs ⊢
  simp [silu_activationKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, hBlock, hBlock']
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hzs, NumericDType.div, Ext.map, Real.sigmoid_def]
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "silu"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

theorem residual_region_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : BlockState) (ss rs : Fin B → ℝ)
    (hss : ∀ i : Fin B, s.readMem "silu" (s.pid * B + i.val) = ss i)
    (hrs : ∀ i : Fin B, s.readMem "residual" (s.pid * B + i.val) = rs i) :
    ∃ s1, exec (residualMathKernel "silu" "residual" "out" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "out" (s.pid * B + i.val) = rs i + ss i) ∧
      (∀ (r : RegionName) o, (r ≠ "out" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hss hrs ⊢
  simp [residualMathKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, NumericDType.add, NumericDType.mul, hBlock, hBlock']
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hss, hrs]
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "out"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

theorem fused_region_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : BlockState) (xs gs rs : Fin B → ℝ)
    (hxs : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i)
    (hgs : ∀ i : Fin B, s.readMem "gate" (s.pid * B + i.val) = gs i)
    (hrs : ∀ i : Fin B, s.readMem "residual" (s.pid * B + i.val) = rs i) :
    ∃ s1, exec (fusedMathKernel "x" "gate" "residual" "out" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "out" (s.pid * B + i.val) = rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i)) ∧
      (∀ (r : RegionName) o, (r ≠ "out" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hgs hrs ⊢
  simp [fusedMathKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, hBlock, hBlock']
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hxs, hgs, hrs, NumericDType.div, Ext.map, Real.sigmoid_def]
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "out"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

/-- The original concatenated pipeline executes its three stages in order. -/
theorem unfused_exec_split (B : Nat) (s : BlockState) :
    exec (unfusedMathKernel "x" "gate" "residual" "z" "silu" "out" B).toAlgKernel s =
      (exec (silu_gateKernel "x" "gate" "z" B).toAlgKernel s).bind (fun s1 =>
        (exec (silu_activationKernel "z" "silu" B).toAlgKernel s1).bind (fun s2 =>
          exec (residualMathKernel "silu" "residual" "out" B).toAlgKernel s2)) := by
  have h := execR_toAlgKernel_seq .triv ["x", "gate", "residual"] ["out"]
    [silu_gateKernel "x" "gate" "z" B, silu_activationKernel "z" "silu" B,
      residualMathKernel "silu" "residual" "out" B] s (by
        intro k hk
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
        rcases hk with rfl | rfl | rfl <;> simp [fusedMathKernel, residualMathKernel, unfusedMathKernel])
  simpa [fusedMathKernel, residualMathKernel, unfusedMathKernel, execR_triv, List.foldl_cons, List.foldl_nil, Option.bind_some,
    Option.bind_assoc] using h

theorem unfused_region_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (s : BlockState) (xs gs rs : Fin B → ℝ)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i)
    (hg : ∀ i : Fin B, s.readMem "gate" (s.pid * B + i.val) = gs i)
    (hr : ∀ i : Fin B, s.readMem "residual" (s.pid * B + i.val) = rs i) :
    ∃ s3, exec (unfusedMathKernel "x" "gate" "residual" "z" "silu" "out" B).toAlgKernel s = some s3 ∧
      (∀ i : Fin B, s3.readMem "out" (s.pid * B + i.val) =
        rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i)) ∧
      (∀ (r : RegionName) o,
        (r ≠ "out" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        (r ≠ "z" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        (r ≠ "silu" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s3.mem r o = s.mem r o) := by
  obtain ⟨s1, he1, hz, hf1⟩ := gate_region_run (hBlock := hBlock) (hBlock' := hBlock') B s xs gs hx hg
  have hp1 := exec_pid he1
  have hz' : ∀ i : Fin B, s1.readMem "z" (s1.pid * B + i.val) = xs i * gs i := by
    simpa only [hp1] using hz
  obtain ⟨s2, he2, hs, hf2⟩ := silu_region_run (hBlock := hBlock) (hBlock' := hBlock') B s1 (fun i => xs i * gs i) hz'
  have hp2 : s2.pid = s.pid := (exec_pid he2).trans hp1
  have hs' : ∀ i : Fin B, s2.readMem "silu" (s2.pid * B + i.val) =
      (xs i * gs i) * Real.sigmoid (xs i * gs i) := by
    simpa only [hp1, hp2] using! hs
  have hr' : ∀ i : Fin B, s2.readMem "residual" (s2.pid * B + i.val) = rs i := by
    intro i
    rw [hp2]
    exact (BlockState.readMem_congr (hf2 "residual" _ (Or.inl (by decide)))).trans
      ((BlockState.readMem_congr (hf1 "residual" _ (Or.inl (by decide)))).trans (hr i))
  obtain ⟨s3, he3, hv, hf3⟩ := residual_region_run (hBlock := hBlock) (hBlock' := hBlock') B s2
    (fun i => (xs i * gs i) * Real.sigmoid (xs i * gs i)) rs hs' hr'
  refine ⟨s3, ?_, ?_, ?_⟩
  · rw [unfused_exec_split, he1, Option.bind_some, he2, Option.bind_some, he3]
  · simpa only [hp2] using! hv
  · intro r o hout hz hs
    exact (hf3 r o (by simpa only [hp2] using hout)).trans
      ((hf2 r o (by simpa only [hp1] using hs)).trans (hf1 r o hz))

@[simp] private theorem foldl_writeMem_pids {α : Type}
    (reg : RegionName) (offset : α → Nat) (value : α → Ext)
    (indices : List α) (s : BlockState) :
    (indices.foldl (fun t i => t.writeMem reg (offset i) (value i)) s).pids = s.pids := by
  induction indices generalizing s with
  | nil => rfl
  | cons i rest ih => simp only [List.foldl_cons, ih, BlockState.writeMem_pids]

theorem fused_flattenOk (xReg gateReg residualReg outReg : RegionName) (B : Nat) :
    (fusedMathKernel xReg gateReg residualReg outReg B).toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, fusedMathKernel, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

set_option maxHeartbeats 1600000 in
theorem fused_traceSafe (xReg gateReg residualReg outReg : RegionName) (B : Nat)
    (bounds : RegionBounds) (s : BlockState)
    (h0 : s.pid * B + B ≤ bounds xReg)
    (h1 : s.pid * B + B ≤ bounds gateReg)
    (h2 : s.pid * B + B ≤ bounds residualReg)
    (h3 : s.pid * B + B ≤ bounds outReg) :
    Kernel.TraceSafe bounds (fusedMathKernel xReg gateReg residualReg outReg B).toAlgKernel s := by
  unfold Kernel.TraceSafe
  try simp only [fusedMathKernel, residualMathKernel, unfusedMathKernel, fused_siluKernel, silu_gateKernel, silu_activationKernel, silu_residualKernel, unfusedSiLUKernel, ComputeKernel.seq, ComputeKernel.surfaceBody, ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel, ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType, ComputeDType.eraseDType, Except.bind, bind]
  simp only [BlockState.pid_eq] at h0 h1 h2 h3
  simp [fusedMathKernel, Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt.eq_def,
    MaskOpt.SafeAt, MemAccess.SafeAt, stepStmt, evalOp.eq_def,
    MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
    MaskOpt.Active, BlockState.setReg, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul]
  refine ⟨fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_⟩ <;>
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) (by assumption)

theorem unfused_flattenOk (xReg gateReg residualReg zReg siluReg outReg : RegionName) (B : Nat) :
    (unfusedMathKernel xReg gateReg residualReg zReg siluReg outReg B).toAlgKernel.FlattenOk := by
  simp [Kernel.FlattenOk, unfusedMathKernel, silu_gateKernel, silu_activationKernel, residualMathKernel, StmtList.FlattenOk, Stmt.FlattenOk,
    Op.FlattenOk.eq_def]

set_option maxHeartbeats 1600000 in
theorem unfused_traceSafe (xReg gateReg residualReg zReg siluReg outReg : RegionName) (B : Nat)
    (bounds : RegionBounds) (s : BlockState)
    (h0 : s.pid * B + B ≤ bounds xReg)
    (h1 : s.pid * B + B ≤ bounds gateReg)
    (h2 : s.pid * B + B ≤ bounds residualReg)
    (h3 : s.pid * B + B ≤ bounds zReg)
    (h4 : s.pid * B + B ≤ bounds siluReg)
    (h5 : s.pid * B + B ≤ bounds outReg) :
    Kernel.TraceSafe bounds (unfusedMathKernel xReg gateReg residualReg zReg siluReg outReg B).toAlgKernel s := by
  unfold Kernel.TraceSafe
  try simp only [fusedMathKernel, residualMathKernel, unfusedMathKernel, fused_siluKernel, silu_gateKernel, silu_activationKernel, silu_residualKernel, unfusedSiLUKernel, ComputeKernel.seq, ComputeKernel.surfaceBody, ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel, ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType, ComputeDType.eraseDType, Except.bind, bind]
  simp only [BlockState.pid_eq] at h0 h1 h2 h3 h4 h5
  simp [unfusedMathKernel, silu_gateKernel, silu_activationKernel, residualMathKernel, Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt.eq_def,
    MaskOpt.SafeAt, MemAccess.SafeAt, stepStmt, evalOp.eq_def,
    MemAccess.ActiveAddressSafe, memAccessActiveAddressSafe,
    MaskOpt.Active, BlockState.setReg, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, BlockState.foldl_writeMem_pids]
  refine ⟨fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_⟩ <;>
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) (by assumption)

end VeriTile.Bench.Examples.FusedSiLUCorrect
