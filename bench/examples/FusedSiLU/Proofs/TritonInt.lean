import bench.examples.FusedSiLU.Proofs.Real
import bench.examples.FusedSiLU.IO

/-! FusedSiLU in Triton 3.7.1's integer semantics.

The kernel's index arithmetic `pid * blockSize + tl.arange(0, blockSize)` is
int32 in Triton. The proofs below run the kernel in the strict integer mode,
where each int32 result must lie in its type; the launch bound
`grid * B ≤ 2^31` provides that. The simulation theorem then carries the run
to Triton's default configuration (`triton R`) and to `debug=True`. -/

namespace VeriTile.Bench.Examples.FusedSiLUCorrect
open VeriTile.Bench.Examples.FusedSiLU.Kernels
open VeriTile Triton

attribute [local simp] ComputeKernel.seq ComputeKernel.surfaceBody
  ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType
attribute [local simp] fused_siluKernel

theorem fused_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs gs rs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hxs : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i)
    (hgs : ∀ i : Fin B, s.readMem "gate" (s.pid * B + i.val) = gs i)
    (hrs : ∀ i : Fin B, s.readMem "residual" (s.pid * B + i.val) = rs i) :
    ∃ s1, execR (MachineModel.strict R)
        (fusedMathKernel "x" "gate" "residual" "out" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "out" (s.pid * B + i.val) =
        rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i)) ∧
      (∀ (r : RegionName) o, (r ≠ "out" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hgs hrs hgrid ⊢
  -- The two int32 results: the block start and each lane's offset.
  have hstart : IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar (s.pids 0 * B) : Tile .nat []).data =
        some (Tile.scalar (s.pids 0 * B) : Tile .nat []).data :=
    IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
      simp only [Tile.scalar, IntCheck.i32_hi]
      rcases Nat.eq_zero_or_pos B with hB | hB
      · subst hB; simp
      · omega
  have hlanes : IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) =
        some (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) :=
    IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun i => by
      simp only [IntCheck.i32_hi]
      have := i.1.isLt
      omega
  simp [fusedMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, hBlock, hBlock', hstart, hlanes,
    BlockState.writeMemTypedR]
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp [hxs, hgs, hrs]
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "out"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

set_option maxHeartbeats 1600000 in
theorem fused_traceSafe_strict (B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (h0 : s.pid * B + B ≤ bounds "x")
    (h1 : s.pid * B + B ≤ bounds "gate")
    (h2 : s.pid * B + B ≤ bounds "residual")
    (h3 : s.pid * B + B ≤ bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (fusedMathKernel "x" "gate" "residual" "out" B).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h0 h1 h2 h3 hgrid
  have hstart : IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar (s.pids 0 * B) : Tile .nat []).data =
        some (Tile.scalar (s.pids 0 * B) : Tile .nat []).data :=
    IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
      simp only [Tile.scalar, IntCheck.i32_hi]
      rcases Nat.eq_zero_or_pos B with hB | hB
      · subst hB; simp
      · omega
  have hlanes : IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) =
        some (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) :=
    IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun i => by
      simp only [IntCheck.i32_hi]
      have := i.1.isLt
      omega
  simp [fusedMathKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, hstart, hlanes]
  refine ⟨fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_⟩ <;>
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) (by assumption)

end VeriTile.Bench.Examples.FusedSiLUCorrect
