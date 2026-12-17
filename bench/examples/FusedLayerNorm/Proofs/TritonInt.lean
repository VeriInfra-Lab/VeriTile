import bench.examples.FusedLayerNorm.Proofs.Real

/-! The two-pass LayerNorm in Triton 3.7.1's integer semantics.

`offs = pid * rowStride + tl.arange(0, N)` is int32 in Triton. The proofs
below run the type-erased kernel in the strict integer mode, where each int32
result must lie in its type; the bound `pid * rowStride + N ≤ 2^31` provides
that. The `tl.full((), N, tl.uint64)` count is already reduced modulo `2^64`
in the statement list. -/

namespace VeriTile.Bench.Examples.FusedLayerNormCorrect
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt)

set_option maxRecDepth 6000

private theorem i32_start (c B p : Nat) (hB : 0 < B) (hgrid : p * c + B ≤ 2147483648) :
    IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (Tile.scalar (p * c) : Tile .nat []).data =
        some (Tile.scalar (p * c) : Tile .nat []).data :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun _ => by
    simp only [Tile.scalar, IntCheck.i32_hi]
    omega

private theorem i32_lanes (c B p : Nat) (hgrid : p * c + B ≤ 2147483648) :
    IntCheck.fitNatAll .strict (IntType.i32 : IntCheck)
      (fun i : TileIndex [B] => p * c + i.1.val) =
        some (fun i : TileIndex [B] => p * c + i.1.val) :=
  IntCheck.fitNatAll_strict_of_forall _ _ (by decide) (by decide) fun i => by
    simp only [IntCheck.i32_hi]
    have := i.1.isLt
    omega

/-- The erased two-pass kernel in the strict integer mode. -/
theorem twoPass_strict_run (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (R : RoundingModel) (s : BlockState)
    (xs gs bs : Fin N → ℝ)
    (hgrid : s.pid * stride + N ≤ 2147483648)
    (hx : InputRowLoadedAt s "x" stride N xs)
    (hg : ∀ i : Fin N, s.readMem "gamma" i.val = gs i)
    (hb : ∀ i : Fin N, s.readMem "beta" i.val = bs i) :
    ∃ t, execR (MachineModel.strict R)
        (twoPassMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel s = some t ∧
      (∀ i : Fin N, t.readMem "y" (s.pid * stride + i.val) =
        (xs i - twoPassMean xs) / Real.sqrt (twoPassS xs / N + ε) * gs i + bs i) ∧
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
    simp [hx, hg, hb, twoPassMean, twoPassS, pow_two, div_eq_mul_inv]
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

end VeriTile.Bench.Examples.FusedLayerNormCorrect
