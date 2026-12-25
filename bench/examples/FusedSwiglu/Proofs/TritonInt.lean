import bench.examples.FusedSwiglu.Proofs.Real

/-! The fused SwiGLU kernel in Triton 3.7.1's integer semantics.

`start_col = tl.program_id(0) * BLOCK_N` and
`cols = start_col + tl.arange(0, BLOCK_N)` are int32 in Triton, computed for
every lane before the mask `cols < ncols`. The proofs below run the
type-erased kernel in the strict integer mode, where each int32 result must
lie in its type; the launch bound `grid * B ≤ 2^31` provides that. -/

namespace VeriTile.Bench.Examples.FusedSwigluCorrect
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
open VeriTile Triton

attribute [local simp] ComputeKernel.seq ComputeKernel.surfaceBody
  ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType
attribute [local simp] swiglu_fusedKernel silu_stepKernel mul_stepKernel swiglu_unfused

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α)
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

private theorem foldl_masked_store_preserve {α : Type} {region : RegionName}
    (offsetFn : α → Nat) (valueFn : α → Ext) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (o : Nat) (l : List α) (s : BlockState)
    (hnot : ∀ k ∈ l, P k → ¬(region = r ∧ offsetFn k = o)) :
    (l.foldl (fun acc k =>
        if P k then acc.writeMem region (offsetFn k) (valueFn k) else acc)
      s).mem r o = s.mem r o := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
      rw [List.foldl_cons]
      by_cases hP : P hd
      · rw [if_pos hP,
          ih _ (fun k hk => hnot k (List.mem_cons_of_mem hd hk)),
          BlockState.writeMem_mem]
        exact if_neg (fun hc =>
          hnot hd List.mem_cons_self hP ⟨hc.1.symm, hc.2.symm⟩)
      · rw [if_neg hP]
        exact ih _ (fun k hk => hnot k (List.mem_cons_of_mem hd hk))

/-- The erased fused kernel run in the strict integer mode. -/
theorem fused_strict_run (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs ys : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (hxs : ∀ i : Fin B, s.pid * B + i.val < n → s.readMem "x" (s.pid * B + i.val) = xs i)
    (hys : ∀ i : Fin B, s.pid * B + i.val < n → s.readMem "y" (s.pid * B + i.val) = ys i) :
    ∃ s1, execR (MachineModel.strict R) (swiglu_fused_math "x" "y" "out" n B).toAlgKernel s
        = some s1 ∧
      (∀ i : Fin B, s.pid * B + i.val < n →
        s1.readMem "out" (s.pid * B + i.val) = (xs i * Real.sigmoid (xs i)) * ys i) ∧
      (∀ (r : RegionName) o,
        (r ≠ "out" ∨ ∀ i : Fin B, s.pid * B + i.val < n → o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hxs hys hgrid ⊢
  simp [swiglu_fused_math, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    hBlock, hBlock', i32_const B (by omega), i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid, BlockState.writeMemTypedR]
  refine ⟨fun i hi => ?_, fun r o hmiss => ?_⟩
  · rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _ hinj (i, PUnit.unit)]
    simp [hi, hxs i hi, hys i hi, NumericDType.div, Ext.map, Real.sigmoid_def]
  · refine Eq.trans (foldl_masked_store_preserve _ _ _ r o _ _ ?_) rfl
    intro k _ hk hc
    rcases hmiss with hr | ho
    · exact hr hc.1.symm
    · exact ho k.1 hk hc.2.symm

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the fused kernel. -/
theorem fused_traceSafe_strict (n B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (h0 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "x")
    (h1 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "y")
    (h2 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (swiglu_fused_math "x" "y" "out" n B).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h0 h1 h2 hgrid
  simp [swiglu_fused_math, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    i32_const B hBc, i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid]
  exact ⟨h0, h1, h2⟩

/-- The erased `silu_step_math` stage in the strict integer mode. -/
theorem silu_strict_run (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (hx : ∀ i : Fin B, s.pid * B + i.val < n → s.readMem "x" (s.pid * B + i.val) = xs i) :
    ∃ s1, execR (MachineModel.strict R) (silu_step_math "x" "s" n B).toAlgKernel s = some s1 ∧
      s1.pid = s.pid ∧
      (∀ i : Fin B, s.pid * B + i.val < n →
        s1.readMem "s" (s.pid * B + i.val) = xs i * Real.sigmoid (xs i)) ∧
      (∀ (r : RegionName) o,
        (r ≠ "s" ∨ ∀ i : Fin B, s.pid * B + i.val < n → o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hx hgrid ⊢
  simp [silu_step_math, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    hBlock, hBlock', i32_const B (by omega), i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid, BlockState.writeMemTypedR]
  refine ⟨?_, fun i hi => ?_, fun r o hmiss => ?_⟩
  · simp [BlockState.foldl_writeMem_prop_masked_pids]
  · rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _ hinj (i, PUnit.unit)]
    simp [hi, hx i hi, NumericDType.div, Ext.map, Real.sigmoid_def]
  · refine Eq.trans (foldl_masked_store_preserve _ _ _ r o _ _ ?_) rfl
    intro k _ hk hc
    rcases hmiss with hr | ho
    · exact hr hc.1.symm
    · exact ho k.1 hk hc.2.symm

/-- The erased `mul_step_math` stage in the strict integer mode. -/
theorem mul_strict_run (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (ss ys : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (hs : ∀ i : Fin B, s.pid * B + i.val < n → s.readMem "s" (s.pid * B + i.val) = ss i)
    (hy : ∀ i : Fin B, s.pid * B + i.val < n → s.readMem "y" (s.pid * B + i.val) = ys i) :
    ∃ s1, execR (MachineModel.strict R) (mul_step_math "s" "y" "out" n B).toAlgKernel s = some s1 ∧
      s1.pid = s.pid ∧
      (∀ i : Fin B, s.pid * B + i.val < n →
        s1.readMem "out" (s.pid * B + i.val) = ss i * ys i) ∧
      (∀ (r : RegionName) o,
        (r ≠ "out" ∨ ∀ i : Fin B, s.pid * B + i.val < n → o ≠ s.pid * B + i.val) →
        s1.mem r o = s.mem r o) := by
  have hinj : Function.Injective (fun i : TileIndex [B] => s.pids 0 * B + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp only [BlockState.pid_eq] at hs hy hgrid ⊢
  simp [mul_step_math, execR, stepStmtsR, stepStmtR, evalOpR.eq_def,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    hBlock, hBlock', i32_const B (by omega), i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid, BlockState.writeMemTypedR]
  refine ⟨?_, fun i hi => ?_, fun r o hmiss => ?_⟩
  · simp [BlockState.foldl_writeMem_prop_masked_pids]
  · rw [BlockState.scatter_readback_prop_masked_nd _ _ _ _ hinj (i, PUnit.unit)]
    simp [hi, hs i hi, hy i hi]
  · refine Eq.trans (foldl_masked_store_preserve _ _ _ r o _ _ ?_) rfl
    intro k _ hk hc
    rcases hmiss with hr | ho
    · exact hr hc.1.symm
    · exact ho k.1 hk hc.2.symm

theorem unfused_exec_split_strict (n B : Nat) (R : RoundingModel) (s : BlockState) :
    execR (MachineModel.strict R) (swiglu_unfused_math "x" "y" "s" "out" n B).toAlgKernel s =
      (execR (MachineModel.strict R) (silu_step_math "x" "s" n B).toAlgKernel s).bind (fun s1 =>
        execR (MachineModel.strict R) (mul_step_math "s" "y" "out" n B).toAlgKernel s1) := by
  have h := execR_toAlgKernel_seq_machine (MachineModel.strict R) ["x", "y"] ["out"]
    [silu_step_math "x" "s" n B, mul_step_math "s" "y" "out" n B] s (by
      intro k hk
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
      rcases hk with rfl | rfl <;> simp [silu_step_math, mul_step_math])
  simpa [silu_step_math, mul_step_math, swiglu_unfused_math, List.foldl_cons,
    List.foldl_nil, Option.bind_some] using h

/-- The erased unfused kernel (SiLU into the scratch `s`, then the product)
in the strict integer mode. -/
theorem unfused_strict_run (n B : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (R : RoundingModel) (s : BlockState) (xs ys : Fin B → ℝ)
    (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (hx : ∀ i : Fin B, s.pid * B + i.val < n → s.readMem "x" (s.pid * B + i.val) = xs i)
    (hy : ∀ i : Fin B, s.pid * B + i.val < n → s.readMem "y" (s.pid * B + i.val) = ys i) :
    ∃ s2, execR (MachineModel.strict R) (swiglu_unfused_math "x" "y" "s" "out" n B).toAlgKernel s
        = some s2 ∧
      (∀ i : Fin B, s.pid * B + i.val < n → s2.readMem "out" (s.pid * B + i.val) =
        (xs i * Real.sigmoid (xs i)) * ys i) ∧
      (∀ (r : RegionName) o,
        (r ≠ "out" ∨ ∀ i : Fin B, s.pid * B + i.val < n → o ≠ s.pid * B + i.val) →
        (r ≠ "s" ∨ ∀ i : Fin B, s.pid * B + i.val < n → o ≠ s.pid * B + i.val) →
        s2.mem r o = s.mem r o) := by
  obtain ⟨s1, he1, hp1, hs, hf1⟩ := silu_strict_run n B hBlock hBlock' R s xs hgrid hn hx
  have hs' : ∀ i : Fin B, s1.pid * B + i.val < n →
      s1.readMem "s" (s1.pid * B + i.val) = xs i * Real.sigmoid (xs i) := by
    simpa only [hp1] using hs
  have hy' : ∀ i : Fin B, s1.pid * B + i.val < n →
      s1.readMem "y" (s1.pid * B + i.val) = ys i := by
    intro i hi
    rw [hp1] at hi ⊢
    exact (BlockState.readMem_congr (hf1 "y" _ (Or.inl (by decide)))).trans (hy i hi)
  obtain ⟨s2, he2, -, hv, hf2⟩ := mul_strict_run n B hBlock hBlock' R s1
    (fun i => xs i * Real.sigmoid (xs i)) ys (by rwa [hp1]) hn hs' hy'
  refine ⟨s2, ?_, ?_, ?_⟩
  · rw [unfused_exec_split_strict, he1, Option.bind_some, he2]
  · simpa only [hp1] using hv
  · intro r o ho hs
    exact (hf2 r o (by simpa only [hp1] using ho)).trans (hf1 r o hs)

set_option maxHeartbeats 1600000 in
/-- The strict-mode safety walk of the unfused kernel. -/
theorem unfused_traceSafe_strict (n B : Nat) (R : RoundingModel)
    (bounds : RegionBounds) (s : BlockState)
    (hBc : B ≤ 2147483647) (hgrid : s.pid * B + B ≤ 2147483648)
    (hn : n ≤ 2147483647)
    (h0 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "x")
    (h1 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "y")
    (h2 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "s")
    (h3 : ∀ j : Fin B, s.pid * B + j.val < n → s.pid * B + j.val < bounds "out") :
    Kernel.TraceSafeR (MachineModel.strict R) bounds
      (swiglu_unfused_math "x" "y" "s" "out" n B).toAlgKernel s := by
  unfold Kernel.TraceSafeR
  simp only [BlockState.pid_eq] at h0 h1 h2 h3 hgrid
  simp [swiglu_unfused_math, Stmt.TraceSafeListR, Stmt.TraceSafeR, Op.SafeAtR.eq_def,
    MaskOpt.SafeAtR, MemAccess.SafeAtR, stepStmtR, evalOpR.eq_def,
    MemAccess.ActiveAddressSafeR, memAccessActiveAddressSafeR, MaskOpt.ActiveR, BlockState.setReg,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    BlockState.foldl_writeMem_prop_masked_pids, BlockState.writeMemTypedR,
    i32_const B hBc, i32_const n hn, i32_start B _ hgrid, i32_lanes B _ hgrid]
  exact ⟨h0, h2, h1, h3⟩

end VeriTile.Bench.Examples.FusedSwigluCorrect
