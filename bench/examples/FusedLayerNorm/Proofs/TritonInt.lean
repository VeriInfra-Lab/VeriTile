import bench.examples.FusedLayerNorm.Proofs.Real
import bench.examples.Welford.Proofs.TritonInt

/-! Both LayerNorm kernels in Triton 3.7.1's integer semantics.

`offs = pid * rowStride + tl.arange(0, N)` and the fused kernel's loop
offsets `pid * rowStride + i` are int32 in Triton. The proofs
below run the type-erased kernel in the strict integer mode, where each int32
result must lie in its type; the bound `pid * rowStride + N ≤ 2^31` provides
that. The `tl.full((), N, tl.uint64)` count is already reduced modulo `2^64`
in the statement list. -/

namespace VeriTile.Bench.Examples.FusedLayerNormCorrect
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt onlineWelfordLoopBody)

set_option maxRecDepth 6000

private theorem i32_start (c B p : Nat) (hB : 0 < B) (hgrid : p * c + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar ((p : Int) * (c : Int)) : Tile .int []).data =
        some (Tile.scalar ((p : Int) * (c : Int)) : Tile .int []).data :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun _ => p * c) (fun _ => by simp only [Tile.scalar, Nat.cast_mul, Nat.cast_add]) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

private theorem i32_lanes (c B p : Nat) (hgrid : p * c + B ≤ 2147483648) :
    IntCheck.fitAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => (p : Int) * (c : Int) + ((i.1.val : Nat) : Int)) =
        some (fun i : TileIndex [B] => (p : Int) * (c : Int) + ((i.1.val : Nat) : Int)) :=
  IntCheck.fitAll_strict_of_natImage _ _ (by decide) (by decide)
      (fun i : TileIndex [B] => p * c + i.1.val) (fun _ => by simp) fun i => by
    simp only [IntCheck.i32_hi]
    have := i.1.isLt
    omega

/-- The erased two-pass kernel in the strict integer mode. -/
theorem twoPass_strict_run (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (hε : 0 < ε) (R : RoundingModel) (s : BlockState)
    (xs gs bs : Fin N → ℝ)
    (hgrid : s.pid * stride + N ≤ 2147483648)
    (hx : InputRowLoadedAt s "x" stride N xs)
    (hg : ∀ i : Fin N, s.readMem "gamma" i.val = gs i)
    (hb : ∀ i : Fin N, s.readMem "beta" i.val = bs i) :
    ∃ t, execR (MachineModel.strict R)
        (twoPassMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel s = some t ∧
      (∀ i : Fin N, t.readMem "y" (s.pid * stride + i.val) =
        Ext.fin ((xs i - twoPassMean xs) / Real.sqrt (twoPassS xs / N + ε) * gs i + bs i)) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin N, o ≠ s.pid * stride + i.val) →
        t.mem r o = s.mem r o) := by
  rw [twoPass_algorithm]
  have hN : 0 < N := Nat.pos_of_isPowerOfTwo hBlock
  have hmod : N % 18446744073709551616 = N := Nat.mod_eq_of_lt hWord
  have hinj : Function.Injective (fun i : TileIndex [N] => s.pids 0 * stride + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  unfold InputRowLoadedAt at hx
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [twoPassStatements, affineTail, WelfordCorrect.twoPassStatements, execR, stepStmtsR,
    stepStmtR, evalOpR.eq_def, BlockState.writeMemTypedR,
    i32_start stride N _ hN hgrid, i32_lanes stride N _ hgrid,
    hmod, Tile.bop, Tile.uop, Tile.natToReal, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hBlock, hBlock']
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    have hN0 : (N : ℝ) ≠ 0 := by
      exact_mod_cast (Nat.pos_of_isPowerOfTwo hBlock).ne'
    simp [hx, hg, hb, hN0]
    have hnn : ∀ (v : ℝ), 0 ≤ v → 0 < v / (N : ℝ) + ε := fun v hv =>
      add_pos_of_nonneg_of_pos (div_nonneg hv (Nat.cast_nonneg _)) hε
    rw [Ext.realSqrt_some]; swap
    · exact (hnn _ (Finset.sum_nonneg fun _ _ => mul_self_nonneg _)).le
    rw [Ext.realDiv_fin_pos]; swap
    · exact Real.sqrt_pos.2 (hnn _ (Finset.sum_nonneg fun _ _ => mul_self_nonneg _))
    simp [twoPassMean, twoPassS, pow_two, div_eq_mul_inv]
    exact Or.inl rfl
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "y"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the two-pass kernel. -/
theorem twoPass_traceSafe_strict (N stride : Nat) (hN : 0 < N) (ε : ℝ) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hgrid : s.pid * stride + N ≤ 2147483648)
    (hxb : s.pids 0 * stride + N ≤ bounds "x")
    (hγb : N ≤ bounds "gamma") (hβb : N ≤ bounds "beta")
    (hyb : s.pids 0 * stride + N ≤ bounds "y") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (twoPassMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  rw [twoPass_algorithm]
  simp only [BlockState.pid_eq] at hgrid
  simp [twoPassStatements, affineTail, WelfordCorrect.twoPassStatements,
    Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.setReg, Tile.bop, Tile.uop, Tile.natToReal, NumericDType.add, NumericDType.mul,
    NumericDType.sub, NumericDType.div, Tile.reduceSumDrop, TileShape.axisDim,
    TileShape.eraseAxis, TileShape.insertAxisIndex,
    i32_start stride N _ hN hgrid, i32_lanes stride N _ hgrid]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hxb,
    fun a => lt_of_lt_of_le a.isLt hγb, fun a => lt_of_lt_of_le a.isLt hβb,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hyb⟩

/-- The erased fused (Welford-loop) kernel in the strict integer mode. The
loop reads `pid * stride + i` one element at a time; the affine tail reloads
the row through `pid * stride + tl.arange(0, N)`. -/
theorem fused_strict_run (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (hε : 0 < ε) (R : RoundingModel) (s : BlockState)
    (xs gs bs : Fin N → ℝ)
    (hgrid : s.pid * stride + N ≤ 2147483648)
    (hx : InputRowLoadedAt s "x" stride N xs)
    (hg : ∀ i : Fin N, s.readMem "gamma" i.val = gs i)
    (hb : ∀ i : Fin N, s.readMem "beta" i.val = bs i) :
    ∃ t, execR (MachineModel.strict R)
        (fusedMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel s = some t ∧
      (∀ i : Fin N, t.readMem "y" (s.pid * stride + i.val) =
        Ext.fin ((xs i - twoPassMean xs) / Real.sqrt (twoPassS xs / N + ε) * gs i + bs i)) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin N, o ≠ s.pid * stride + i.val) →
        t.mem r o = s.mem r o) := by
  rw [fused_algorithm]
  have hN : 0 < N := Nat.pos_of_isPowerOfTwo hBlock
  have hmod : N % 18446744073709551616 = N := Nat.mod_eq_of_lt hWord
  obtain ⟨t, he, hM, hS, hp, _, hmem⟩ := WelfordCorrect.welford_loop_run N stride "x" s xs hx
  have heR : stepForLoopAuxR (MachineModel.strict R) "i" 0 N (onlineWelfordLoopBody "x" stride)
      (WelfordCorrect.loopInitial s) = some t := by
    rw [WelfordCorrect.welfordLoop_strict_eq R stride N (s.pids 0)
      (by simpa [BlockState.pid_eq] using hgrid) 0 (WelfordCorrect.loopInitial s)
      (by simp [WelfordCorrect.loopInitial, BlockState.setReg])]
    exact he
  have hxt : ∀ i : Fin N, t.readMem "x" (s.pid * stride + i.val) = xs i := by
    intro i
    exact (BlockState.readMem_congr (hmem _ _)).trans (hx i)
  have hgt : ∀ i : Fin N, t.readMem "gamma" i.val = gs i := by
    intro i
    exact (BlockState.readMem_congr (hmem _ _)).trans (hg i)
  have hbt : ∀ i : Fin N, t.readMem "beta" i.val = bs i := by
    intro i
    exact (BlockState.readMem_congr (hmem _ _)).trans (hb i)
  have hinj : Function.Injective (fun i : TileIndex [N] => s.pids 0 * stride + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hp hxt hgrid ⊢
  simp [fused_algorithm, fusedStatements, affineTail, WelfordCorrect.onlineStatements, execR,
    stepStmtsR, stepStmtR, evalOpR.eq_def, hmod, Tile.bop, Tile.uop, Tile.natToReal,
    hBlock, hBlock']
  have hzero : (0.0 : ℝ) = 0 := by norm_num
  simp only [hzero]
  simp only [WelfordCorrect.loopInitial] at heR
  rw [heR]
  simp [hM, hS, hp, NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    BlockState.writeMemTypedR, i32_start stride N _ hN hgrid, i32_lanes stride N _ hgrid]
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    have hN0 : (N : ℝ) ≠ 0 := by
      exact_mod_cast (Nat.pos_of_isPowerOfTwo hBlock).ne'
    have hpos : 0 < twoPassS xs / (N : ℝ) + ε :=
      add_pos_of_nonneg_of_pos
        (div_nonneg (by unfold twoPassS; positivity) (Nat.cast_nonneg _)) hε
    simp [hxt, hgt, hbt, hN0]
    rw [Ext.realSqrt_some]; swap
    · exact hpos.le
    rw [Ext.realDiv_fin_pos]; swap
    · exact Real.sqrt_pos.2 hpos
    simp [div_eq_mul_inv]
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans (hmem r o)
    · by_cases hr : r = "y"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans (hmem _ o)
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans (hmem r o)

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the erased fused kernel. -/
theorem fused_traceSafe_strict (N stride : Nat) (hN : 0 < N) (ε : ℝ) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hgrid : s.pid * stride + N ≤ 2147483648)
    (hxb : s.pids 0 * stride + N ≤ bounds "x")
    (hγb : N ≤ bounds "gamma") (hβb : N ≤ bounds "beta")
    (hyb : s.pids 0 * stride + N ≤ bounds "y") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (fusedMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  rw [fused_algorithm]
  simp only [BlockState.pid_eq] at hgrid
  obtain ⟨t, m, v, he, hM, hS, hp⟩ := WelfordCorrect.welford_loop_total N stride "x" s
  have heR : stepForLoopAuxR (MachineModel.strict R) "i" 0 N (onlineWelfordLoopBody "x" stride)
      (WelfordCorrect.loopInitial s) = some t := by
    rw [WelfordCorrect.welfordLoop_strict_eq R stride N (s.pids 0) hgrid 0
      (WelfordCorrect.loopInitial s) (by simp [WelfordCorrect.loopInitial, BlockState.setReg])]
    exact he
  have hloop := WelfordCorrect.welfordLoop_traceSafe_strict R stride N (s.pids 0) bounds hgrid hxb 0
    (WelfordCorrect.loopInitial s) (by simp [WelfordCorrect.loopInitial, BlockState.setReg])
  simp only [WelfordCorrect.loopInitial] at hloop heR
  simp only [BlockState.pid_eq] at hp
  simp [fusedStatements, affineTail, WelfordCorrect.onlineStatements,
    Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.writeMemTypedR, Tile.natToReal]
  have hz : (0.0 : ℝ) = 0 := by norm_num
  simp only [hz]
  refine ⟨hloop, ?_⟩
  rw [heR]
  simp [hp, hM, hS, BlockState.setReg, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
    NumericDType.sub, NumericDType.div, i32_start stride N _ hN hgrid, i32_lanes stride N _ hgrid]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hxb,
    fun a => lt_of_lt_of_le a.isLt hγb, fun a => lt_of_lt_of_le a.isLt hβb,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hyb⟩

end VeriTile.Bench.Examples.FusedLayerNormCorrect
