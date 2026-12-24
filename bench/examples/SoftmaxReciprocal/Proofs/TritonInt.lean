import bench.examples.SoftmaxReciprocal.Proofs.Real

/-! SoftmaxReciprocal in Triton 3.7.1's integer semantics.

The offsets `pid * blockSize + tl.arange(0, blockSize)` are int32 in Triton.
The proofs below run the type-erased kernels in the strict integer mode,
where each int32 result must lie in its type; the launch bound
`grid * B ≤ 2^31` provides that. -/

namespace VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
open VeriTile.Bench.Examples.SoftmaxReciprocal.Kernels
open VeriTile Triton Triton.TiledSoftmax
open scoped VeriTile.Triton.KernelIO₁

attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType
attribute [local simp] stable_softmaxKernel reciprocal_softmaxKernel commonPrefix originalKernel reciprocalKernel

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

theorem div_traceSafe_strict (xReg yReg : RegionName) (B : Nat) (hB : 0 < B) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid * B + B ≤ bounds yReg) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds (divMathKernel xReg yReg B).toAlgKernel s := by
  have hconst := i32_const B hBc
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [divMathKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR,
    MaskOpt.ActiveR, BlockState.setReg,
    hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy⟩

theorem div_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ s1, execR (MachineModel.strict R) (divMathKernel "x" "y" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "y" (s.pid * B + i.val) = naiveSpec xs i) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hconst := i32_const B (by omega)
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [divMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hBlock, hBlock']
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp only [hx, Ext.realSub_coe_coe, Ext.realExp_coe, Ext.sup'_coe, ← Ext.coe_sum, Ext.realAdd_coe_coe, Ext.realMul_coe_coe]
    rw [Ext.realDiv_fin_pos]
    swap
    · exact Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ _⟩
    refine congrArg Ext.fin ?_
    change stableSoftmaxMath xs (tileMax hB xs) i = naiveSoftmaxMath xs i
    exact (congrFun (naive_eq_stable xs (tileMax hB xs)) i).symm
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "y"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

theorem recip_traceSafe_strict (xReg yReg : RegionName) (B : Nat) (hB : 0 < B) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : s.pid * B + B ≤ bounds xReg) (hy : s.pid * B + B ≤ bounds yReg) :
    Kernel.TraceSafeR (MachineModel.strict R) bounds (recipMathKernel xReg yReg B).toAlgKernel s := by
  have hconst := i32_const B hBc
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at hx hy hgrid
  simp [recipMathKernel, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR,
    MaskOpt.ActiveR, BlockState.setReg,
    hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hx,
    fun a => lt_of_lt_of_le (Nat.add_lt_add_left a.isLt _) hy⟩

theorem recip_strict_run (B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hB : 0 < B) (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hx : ∀ i : Fin B, s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ s1, execR (MachineModel.strict R) (recipMathKernel "x" "y" B).toAlgKernel s = some s1 ∧
      (∀ i : Fin B, s1.readMem "y" (s.pid * B + i.val) = naiveSpec xs i) ∧
      (∀ (r : RegionName) o, (r ≠ "y" ∨ ∀ i : Fin B, o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hconst := i32_const B (by omega)
  haveI : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [recipMathKernel, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    BlockState.writeMemTypedR, hconst, hB, i32_start B _ hgrid, i32_lanes B _ hgrid,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hBlock, hBlock']
  refine ⟨fun i => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_nd _ _ _ hinj (i, PUnit.unit)]
    simp only [hx, Ext.realSub_coe_coe, Ext.realExp_coe, Ext.sup'_coe, ← Ext.coe_sum, Ext.realAdd_coe_coe, Ext.realMul_coe_coe]
    rw [Ext.realDiv_fin_pos]
    swap
    · exact Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ _⟩
    simp only [Ext.realMul_coe_coe, mul_one_div]
    refine congrArg Ext.fin ?_
    change stableSoftmaxMath xs (tileMax hB xs) i = naiveSoftmaxMath xs i
    exact (congrFun (naive_eq_stable xs (tileMax hB xs)) i).symm
  · rcases hmiss with hr | ho
    · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl
    · by_cases hr : r = "y"
      · subst r
        exact (BlockState.foldl_writeMem_mem_preserve_unhit _ _ _ o
          (fun k _ => Ne.symm (ho k.1)) _).trans rfl
      · exact (BlockState.foldl_writeMem_mem_preserve_other_region _ _ _ r hr o _).trans rfl

end VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
