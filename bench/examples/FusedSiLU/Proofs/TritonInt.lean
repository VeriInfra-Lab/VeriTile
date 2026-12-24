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
attribute [local simp] fused_siluKernel silu_gateKernel silu_activationKernel silu_residualKernel
  unfusedSiLUKernel

/-- The named block size is an int32 beside `pid`; Triton rejects a larger one. -/
private theorem i32_const (B : Nat) (hB : B ≤ 2147483647) :
    IntCheck.fitNatAll .strict (⟨IntType.i32, FitKind.undefined⟩ : IntCheck)
      (Tile.scalar B : Tile .nat []).data = some (Tile.scalar B : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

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
  simp [fusedMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, hBlock, hBlock', i32_const B (by omega), hstart, hlanes,
    BlockState.writeMemTypedR]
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

set_option maxHeartbeats 1600000 in
theorem fused_traceSafe_strict (B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (h0 : s.pid * B + B ≤ bounds "x")
    (h1 : s.pid * B + B ≤ bounds "gate")
    (h2 : s.pid * B + B ≤ bounds "residual")
    (h3 : s.pid * B + B ≤ bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (fusedMathKernel "x" "gate" "residual" "out" B).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h0 h1 h2 h3 hgrid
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
  simp [fusedMathKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, i32_const B hBc, hstart, hlanes]
  refine ⟨fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_⟩ <;>
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) (by assumption)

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

@[simp] private theorem foldl_writeMem_pids' {α : Type}
    (reg : RegionName) (offset : α → Nat) (value : α → Ext)
    (indices : List α) (s : BlockState) :
    (indices.foldl (fun t i => t.writeMem reg (offset i) (value i)) s).pids = s.pids := by
  induction indices generalizing s with
  | nil => rfl
  | cons i rest ih => simp only [List.foldl_cons, ih, BlockState.writeMem_pids]

theorem gate_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (R : RoundingModel) (s : BlockState) (xs gs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hxs : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i)
    (hgs : ∀ i : Fin B, s.readMem "gate" (s.pid * B + i.val) = gs i) :
    ∃ s1, execR (MachineModel.strict R) (silu_gateKernel "x" "gate" "z" B).toAlgKernel s = some s1 ∧
      s1.pid = s.pid ∧
      (∀ i : Fin B, s1.readMem "z" (s.pid * B + i.val) = xs i * gs i) ∧
      (∀ (r : RegionName) o, (r ≠ "z" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hgs hgrid ⊢
  simp [silu_gateKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, i32_const B (by omega), i32_start B _ hgrid, i32_lanes B _ hgrid,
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

theorem silu_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (R : RoundingModel) (s : BlockState) (zs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hzs : ∀ i : Fin B, s.readMem "z" (s.pid * B + i.val) = zs i) :
    ∃ s1, execR (MachineModel.strict R) (silu_activationKernel "z" "silu" B).toAlgKernel s = some s1 ∧
      s1.pid = s.pid ∧
      (∀ i : Fin B, s1.readMem "silu" (s.pid * B + i.val) = zs i * Real.sigmoid (zs i)) ∧
      (∀ (r : RegionName) o, (r ≠ "silu" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hzs hgrid ⊢
  simp [silu_activationKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, i32_const B (by omega), i32_start B _ hgrid, i32_lanes B _ hgrid,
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

theorem residual_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (R : RoundingModel) (s : BlockState) (ss rs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hss : ∀ i : Fin B, s.readMem "silu" (s.pid * B + i.val) = ss i)
    (hrs : ∀ i : Fin B, s.readMem "residual" (s.pid * B + i.val) = rs i) :
    ∃ s1, execR (MachineModel.strict R) (residualMathKernel "silu" "residual" "out" B).toAlgKernel s = some s1 ∧
      s1.pid = s.pid ∧
      (∀ i : Fin B, s1.readMem "out" (s.pid * B + i.val) = rs i + ss i) ∧
      (∀ (r : RegionName) o, (r ≠ "out" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hss hrs hgrid ⊢
  simp [residualMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, i32_const B (by omega), i32_start B _ hgrid, i32_lanes B _ hgrid,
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

theorem unfused_exec_split_strict (B : Nat) (R : RoundingModel) (s : BlockState) :
    execR (MachineModel.strict R)
        (unfusedMathKernel "x" "gate" "residual" "z" "silu" "out" B).toAlgKernel s =
      (execR (MachineModel.strict R) (silu_gateKernel "x" "gate" "z" B).toAlgKernel s).bind
        (fun s1 =>
        (execR (MachineModel.strict R) (silu_activationKernel "z" "silu" B).toAlgKernel s1).bind
          (fun s2 =>
          execR (MachineModel.strict R)
            (residualMathKernel "silu" "residual" "out" B).toAlgKernel s2)) := by
  have h := execR_toAlgKernel_seq_machine (MachineModel.strict R)
    ["x", "gate", "residual"] ["out"]
    [silu_gateKernel "x" "gate" "z" B, silu_activationKernel "z" "silu" B,
      residualMathKernel "silu" "residual" "out" B] s (by
        intro k hk
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
        rcases hk with rfl | rfl | rfl <;>
          simp [fusedMathKernel, residualMathKernel, unfusedMathKernel])
  simpa [fusedMathKernel, residualMathKernel, unfusedMathKernel, List.foldl_cons,
    List.foldl_nil, Option.bind_some, Option.bind_assoc] using h

/-- The erased unfused kernel (gate product into `z`, SiLU into `silu`, then
the residual add) in the strict integer mode. -/
theorem unfused_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs gs rs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i)
    (hg : ∀ i : Fin B, s.readMem "gate" (s.pid * B + i.val) = gs i)
    (hr : ∀ i : Fin B, s.readMem "residual" (s.pid * B + i.val) = rs i) :
    ∃ s3, execR (MachineModel.strict R)
        (unfusedMathKernel "x" "gate" "residual" "z" "silu" "out" B).toAlgKernel s = some s3 ∧
      (∀ i : Fin B, s3.readMem "out" (s.pid * B + i.val) =
        rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i)) ∧
      (∀ (r : RegionName) o,
        (r ≠ "out" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        (r ≠ "z" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        (r ≠ "silu" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s3.mem r o = s.mem r o) := by
  obtain ⟨s1, he1, hp1, hz, hf1⟩ := gate_strict_run B hBlock hBlock' R s xs gs hgrid hx hg
  have hz' : ∀ i : Fin B, s1.readMem "z" (s1.pid * B + i.val) = xs i * gs i := by
    simpa only [hp1] using hz
  obtain ⟨s2, he2, hp2', hs, hf2⟩ := silu_strict_run B hBlock hBlock' R s1
    (fun i => xs i * gs i) (by rwa [hp1]) hz'
  have hp2 : s2.pid = s.pid := hp2'.trans hp1
  have hs' : ∀ i : Fin B, s2.readMem "silu" (s2.pid * B + i.val) =
      (xs i * gs i) * Real.sigmoid (xs i * gs i) := by
    simpa only [hp1, hp2] using hs
  have hr' : ∀ i : Fin B, s2.readMem "residual" (s2.pid * B + i.val) = rs i := by
    intro i
    rw [hp2]
    exact (BlockState.readMem_congr (hf2 "residual" _ (Or.inl (by decide)))).trans
      ((BlockState.readMem_congr (hf1 "residual" _ (Or.inl (by decide)))).trans (hr i))
  obtain ⟨s3, he3, -, hv, hf3⟩ := residual_strict_run B hBlock hBlock' R s2
    (fun i => (xs i * gs i) * Real.sigmoid (xs i * gs i)) rs (by rwa [hp2]) hs' hr'
  refine ⟨s3, ?_, ?_, ?_⟩
  · rw [unfused_exec_split_strict, he1, Option.bind_some, he2, Option.bind_some, he3]
  · simpa only [hp2] using hv
  · intro r o hout hz hs
    exact (hf3 r o (by simpa only [hp2] using hout)).trans
      ((hf2 r o (by simpa only [hp1] using hs)).trans (hf1 r o hz))

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the unfused kernel. -/
theorem unfused_traceSafe_strict (B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (h0 : s.pid * B + B ≤ bounds "x")
    (h1 : s.pid * B + B ≤ bounds "gate")
    (h2 : s.pid * B + B ≤ bounds "residual")
    (h3 : s.pid * B + B ≤ bounds "z")
    (h4 : s.pid * B + B ≤ bounds "silu")
    (h5 : s.pid * B + B ≤ bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (unfusedMathKernel "x" "gate" "residual" "z" "silu" "out" B).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h0 h1 h2 h3 h4 h5 hgrid
  simp [unfusedMathKernel, silu_gateKernel, silu_activationKernel, residualMathKernel,
    Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, BlockState.writeMemTypedR,
    i32_const B hBc, i32_start B _ hgrid, i32_lanes B _ hgrid]
  refine ⟨fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_, fun a => ?_⟩ <;>
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) (by assumption)

end VeriTile.Bench.Examples.FusedSiLUCorrect
