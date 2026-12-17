import bench.examples.Welford.Proofs.Real

/-! The two-pass Welford kernel in Triton 3.7.1's integer semantics.

`offs = pid * rowStride + tl.arange(0, blockSize)` is int32 in Triton. The
proofs below run the type-erased kernel in the strict integer mode, where each
int32 result must lie in its type; the bound `pid * rowStride + N ≤ 2^31`
provides that. The `tl.full((), blockSize, tl.uint64)` count is already
reduced modulo `2^64` in the statement list. -/

set_option maxRecDepth 24000
set_option maxHeartbeats 5000000

namespace VeriTile.Bench.Examples.WelfordCorrect
open VeriTile.Bench.Examples.Welford.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open VeriTile.Examples (InputRowLoadedAt)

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
theorem twopass_strict_run (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (R : RoundingModel) (s : BlockState)
    (xs : Fin N → ℝ) (hgrid : s.pid * stride + N ≤ 2147483648)
    (hx : InputRowLoadedAt s "x" stride N xs) :
    ∃ t, execR (MachineModel.strict R)
        (twopassMathKernel "x" "mean" "var" N stride).toAlgKernel s = some t ∧
      t.readMem "mean" 0 = twoPassMean xs ∧
      t.readMem "var" 0 = twoPassS xs / N ∧
      (∀ (r : RegionName) o, (r ≠ "mean" ∨ o ≠ 0) → (r ≠ "var" ∨ o ≠ 0) →
        t.mem r o = s.mem r o) := by
  simp only [twopass_algorithm]
  have hN : 0 < N := Nat.pos_of_isPowerOfTwo hBlock
  have hmod : N % 18446744073709551616 = N :=
    Nat.mod_eq_of_lt (by simpa using hWord)
  unfold InputRowLoadedAt at hx
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [twoPassStatements, twopassMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, i32_start stride N _ hN hgrid, i32_lanes stride N _ hgrid,
    Tile.bop, Tile.natToReal, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hmod, hBlock, hBlock']
  refine ⟨?_, ?_, ?_⟩
  · simp [hx, twoPassMean]
    rfl
  · simp [hx, twoPassS, twoPassMean, pow_two]
    rfl
  · intro r o hm hv
    have hm' : ¬ (r = "mean" ∧ o = 0) := by tauto
    have hv' : ¬ (r = "var" ∧ o = 0) := by tauto
    simp [BlockState.writeMem_mem, hm', hv']

/-- The strict-mode safety walk of the erased two-pass kernel. -/
theorem twopass_traceSafe_strict (N stride : Nat) (hN : 0 < N) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hgrid : s.pid * stride + N ≤ 2147483648)
    (hxb : s.pids 0 * stride + N ≤ bounds "x")
    (hmb : 0 < bounds "mean") (hvb : 0 < bounds "var") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (twopassMathKernel "x" "mean" "var" N stride).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [twopass_algorithm]
  simp only [BlockState.pid_eq] at hgrid
  simp [twoPassStatements, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR,
    BlockState.setReg, BlockState.writeMemTypedR, Tile.bop, Tile.natToReal,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
    i32_start stride N _ hN hgrid, i32_lanes stride N _ hgrid]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hxb, hmb, hvb⟩

end VeriTile.Bench.Examples.WelfordCorrect
