import tests.lean.UndefinedValueRange
import tests.lean.SafetyInCorrectness

/-! Lanes that LLVM leaves without a value (poison). Triton 3.7.1 lowers a float
to integer conversion to `fptosi` or `fptoui`, and a shift to `shl`, `ashr` or
`lshr`. A float that the integer type does not hold, or a count outside the
width, makes its own lane poison; the other lanes and the run are not affected.
The evaluators give such a lane an unspecified integer of the type. An operation
on a poison lane is poison again, so the public statements exclude every run
that has one. -/

namespace VeriTile.Tests.PoisonLanes
open VeriTile VeriTile.Triton VeriTile.Tests.UndefinedLoadLanes VeriTile.Tests.UndefinedValueRange
open scoped VeriTile.Triton.KernelIO₁

/-! ## One lane -/

/-- A float the type holds is converted; the state does not matter. -/
theorem converts (s : BlockState) {width : Nat} {sh : TileShape} (i : TileIndex sh) {x : Ext}
    {n : Int} (h : x.truncSigned width = some n) : s.toSignedInt width i x = n :=
  s.toSignedInt_of_some i h

/-- The integer of a poison lane is in the range of the type. -/
theorem in_range_signed (s : BlockState) {width : Nat} {sh : TileShape}
    (i : TileIndex sh) {x : Ext} (h : x.truncSigned width = none) :
    (⟨Bool.true, width⟩ : IntType).lo ≤ s.toSignedInt width i x ∧
      s.toSignedInt width i x ≤ (⟨Bool.true, width⟩ : IntType).hi := by
  simp only [BlockState.toSignedInt, h, Option.getD_none, IntType.choose]
  split
  · assumption
  · have : (1 : Int) ≤ 2 ^ (width - 1) := one_le_pow₀ (by norm_num)
    constructor <;> (simp [IntType.lo, IntType.hi]; try omega)

/-- Every integer of the type occurs. -/
theorem every_signed (v : Int) {width : Nat} {sh : TileShape} (i : TileIndex sh) {x : Ext}
    (h : x.truncSigned width = none)
    (hv : (⟨Bool.true, width⟩ : IntType).lo ≤ v ∧ v ≤ (⟨Bool.true, width⟩ : IntType).hi)
    (s : BlockState) :
    ({ s with poison := fun _ _ _ _ => v } : BlockState).toSignedInt width i x = v := by
  simp [BlockState.toSignedInt, h, IntType.choose_of_mem _ hv]

theorem every_unsigned (v : Nat) {width : Nat} {sh : TileShape} (i : TileIndex sh) {x : Ext}
    (h : x.truncUnsigned width = none) (hv : v < 2 ^ width) (s : BlockState) :
    ({ s with poison := fun _ _ _ _ => (v : Int) } : BlockState).toUnsignedInt width i x = v := by
  have hi : (v : Int) ≤ (⟨Bool.false, width⟩ : IntType).hi := by
    have : (v : Int) < 2 ^ width := by exact_mod_cast hv
    simp [IntType.hi]; omega
  simp [BlockState.toUnsignedInt, h, IntType.choose_of_mem _ ⟨by simp [IntType.lo], hi⟩]

/-- Two lanes: the first is converted, the second is NaN. Both evaluators and
every integer mode agree. -/
def lanes : Op .int [2] := .floatToInt none .real 32 (.ref .real [2] "x")

theorem lanes_exec (s : BlockState) (x : Tile .real [2])
    (h0 : x.data (0, PUnit.unit) = .fin 7) (h1 : x.data (1, PUnit.unit) = .nan) :
    ∃ v, evalOp lanes (s.setReg "x" .real [2] x) = some v ∧ v.data (0, PUnit.unit) = (7 : Int) ∧
      v.data (1, PUnit.unit) =
        IntType.i32.choose (s.poison .i32 [2] (1, PUnit.unit) (.inl .nan)) := by
  have h : (Ext.fin 7).truncSigned 32 = some 7 := by
    simp [Ext.truncSigned, tritonTruncTowardZero]
  have run : evalOp lanes (s.setReg "x" .real [2] x) =
      some ⟨fun i => s.toSignedInt 32 i (x.data i)⟩ := by
    simp [lanes, evalOp, FloatDType.toExt, BlockState.toSignedInt]
  refine ⟨_, run, ?_, ?_⟩
  · simpa [h0] using s.toSignedInt_of_some _ h
  · simp [h1, BlockState.toSignedInt, Ext.truncSigned]

theorem lanesR (M : MachineModel) (s : BlockState) : evalOpR M lanes s = evalOp lanes s := by
  simp [lanes, evalOpR, evalOp]

/-- The structural floating-point semantics is the same, for every backend. -/
theorem lanes_structural {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) (p)
    (s : FP.Structural.State α) {convert : α → Option Int}
    (hM : M.floatToInt none .real 32 = some convert) (x : TileIndex [2] → α)
    (h : convert (x (1, PUnit.unit)) = none) :
    ∃ v, FP.Structural.evalOp M p lanes (s.setReg "x" .real [2] x) = some v ∧
      v (1, PUnit.unit) =
        IntType.i32.choose (s.poison .i32 [2] (1, PUnit.unit) (.inl (x (1, PUnit.unit)))) := by
  refine ⟨_, by simp [lanes, FP.Structural.evalOp_unfold, hM, FP.Structural.State.setReg]; rfl, ?_⟩
  simp [FP.Structural.State.toSignedInt, FP.Structural.toFloat, h]

/-! ## Kernels -/

theorem eval_withPrecision {sh : TileShape} (q) (a : Op .real sh) (s : BlockState) :
    evalOp (dtype := .real) (.withPrecision FloatDType.real q a) s = evalOp a s := by
  rw [evalOp.eq_def]; rfl

theorem eval_abs {sh : TileShape} (a : Op .real sh) (s : BlockState) :
    evalOp (dtype := .real) (.absFloat FloatDType.real a) s =
      (evalOp a s).map (Tile.uop Ext.abs) := by
  have h : evalOp (dtype := .real) (.absFloat FloatDType.real a) s =
      (evalOp a s).bind fun v => some (Tile.uop Ext.abs v) := by rw [evalOp.eq_def]; rfl
  rw [h]; cases evalOp a s <;> rfl

theorem eval_constant (c : ℝ) (s : BlockState) :
    evalOp (Op.castFloat .fp32 .real (.constFloat .fp32 c)) s =
      some (Tile.scalar (Ext.fin c)) := by
  have h : evalOp (Op.castFloat .fp32 .real (.constFloat .fp32 c)) s =
      (evalOp (.constFloat .fp32 c) s).bind fun v =>
        some ⟨fun i => FloatDType.fp32.cast .real (v.data i)⟩ := by rw [evalOp.eq_def]; rfl
  rw [h, evalOp.eq_def]; rfl

/-- Converts a masked load and stores it under the same mask: the lane that may
be poison is never used. -/
def unused (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *i32) {
  m = tl.program_id(0) < 0
  x = tl.load(X, mask=m).to(tl.int32)
  tl.store(Y, x, mask=m)
}

/-- It runs from every state, whatever the undefined lane holds, and writes
nothing. -/
theorem unused_runs (s : BlockState) :
    ∃ t, exec (unused "X" "Y").toAlgKernel s = some t ∧ t.mem = s.mem := by
  kernel_simp [unused, eval_withPrecision, evalOp_load_region_mask, Op.signedLanes]
  rfl

theorem unused_noOverflow (s : BlockState) :
    Kernel.NoOverflow (unused "X" "Y").toAlgKernel s := by
  no_overflow [unused]

/-- Stores the converted lane. -/
def used (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X, mask=tl.program_id(0) < 0).to(tl.int32)
  tl.store(Y, x.to(tl.float32))
}

theorem evalOpR_withPrecision {sh : TileShape} (M : MachineModel) (q) (a : Op .real sh)
    (s : BlockState) :
    evalOpR M (dtype := .real) (.withPrecision FloatDType.real q a) s = evalOpR M a s := by
  rw [evalOpR.eq_def]; rfl

/-- When the undefined value is NaN, the output is any integer of the type, so the
kernel satisfies no `f`. -/
theorem used_not_correct (M : TritonConfig) (f) : ¬ (io used (by rfl) ⊨[M] f) := by
  refine not_correct_of_runs (g := fun _ _ => .nan) (c := fun b _ _ _ _ => if b then 1 else 0)
    (out := fun b : Bool => if b then 1 else 0) ?_ ?_ (fun b => ?_)
    (i := Bool.true) (i' := Bool.false) ?_ f
  · refine ⟨⟨?_, ?_⟩, ?_⟩ <;> launch_simp [used]
  · launch_simp [used]
  · cases M <;> cases b <;>
      launch_simp [used, evalOpR_withPrecision, evalOpR_load_region_mask, BlockState.toSignedInt, Ext.truncSigned, IntType.choose]
  · simp

/-! ## No public statement for a run with a poison lane -/

open VeriTile.Tests.SafetyInCorrectness (safe_of_correct tight start)

/-- Every integer satisfies the condition, so the evaluators give 7. In LLVM the
condition is poison, and Triton 3.7.1 stores a register that is never written. -/
def poisonCondition (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  y = tl.program_id(0) << 40
  z = tl.where((y & 1) < 2, 7, 8)
  tl.store(Y, z.to(tl.float32))
}

theorem poisonCondition_not_correct (M : TritonConfig) (f) :
    ¬ (SafetyInCorrectness.io poisonCondition (by rfl) ⊨[M] f) := fun h => by
  have safe := safe_of_correct M (by standard [poisonCondition]) h
  revert safe
  unsafe_run [poisonCondition]

/-- The same for a conversion: a lane with NaN makes `lanes` unsafe. -/
theorem lanes_not_safe (M : MachineModel) (bounds : RegionBounds) (s : BlockState) (x : Tile .real [2])
    (h : x.data (1, PUnit.unit) = .nan) :
    ¬ lanes.SafeAtR M bounds (s.setReg "x" .real [2] x) := by
  intro safe
  rw [lanes, Op.SafeAtR.eq_def] at safe
  have := safe.2 x (by simp [evalOpR]) (1, PUnit.unit)
  simp [h, FloatDType.toExt, Ext.truncSigned] at this

/-- Conversions and shifts whose lanes all have a value are safe. -/
def defined (X N Y : RegionName) : ComputeKernel := triton (X : *fp32, N : *i32, Y : *i32) {
  x = tl.load(X).to(tl.int32)
  n = tl.load(N)
  tl.store(Y, x << n)
}

theorem defined_safe (bounds : RegionBounds) (s : BlockState) (hx : 0 < bounds "X")
    (hn : 0 < bounds "N") (hy : 0 < bounds "Y") (x : s.readMem "X" 0 = .fin 3)
    (n : s.readMemValue .int "N" 0 = (5 : Int)) : (defined "X" "N" "Y").toAlgKernel.TraceSafe bounds s := by
  have n' (v) : (s.setReg "x" .int [] v).readMemValue .int "N" 0 = (5 : Int) := n
  kernel_simp [defined, Kernel.TraceSafe, Stmt.TraceSafeList, Stmt.TraceSafe, Op.SafeAt.eq_def,
    MaskOpt.SafeAt, MemAccess.SafeAt, memAccessActiveAddressSafe, eval_withPrecision, x, n, n', hx, hn, hy,
    Ext.truncSigned, tritonTruncTowardZero]

/-! ## Shifts -/

/-- The count is an undefined lane, and the shifted value is not used. -/
def unusedShift (X N Y : RegionName) : ComputeKernel := triton (X : *i32, N : *i32, Y : *i32) {
  m = tl.program_id(0) < 0
  n = tl.load(N, mask=m)
  x = tl.load(X)
  tl.store(Y, x << n, mask=m)
  tl.store(Y, x >> n, mask=m)
}

theorem unusedShift_runs (s : BlockState) :
    ∃ t, exec (unusedShift "X" "N" "Y").toAlgKernel s = some t ∧ t.mem = s.mem := by
  kernel_simp [unusedShift, evalOp_load_region_mask, Op.signedLanes]
  rfl

/-- A count inside `[0, width)` gives the shift; every integer of the type occurs
for a count outside. -/
theorem shift_inside (s : BlockState) (t : IntType) (left : Bool) {sh : TileShape}
    (i : TileIndex sh) (x : Int) {count : Nat} (h : count < t.width) :
    s.shiftLane t left i x count = if left then t.wrap (x * 2 ^ count) else x >>> count := by
  simp [BlockState.shiftLane, IntType.shift_of_lt t left x h]

theorem shift_outside (v : Int) (t : IntType) (hv : t.lo ≤ v ∧ v ≤ t.hi) (left : Bool)
    {sh : TileShape} (i : TileIndex sh) (x count : Int) (h : count < 0 ∨ t.width ≤ count)
    (s : BlockState) :
    ({ s with poison := fun _ _ _ _ => v } : BlockState).shiftLane t left i x count = v := by
  have : t.shift left x count = none := if_neg (by omega)
  simp [BlockState.shiftLane, this, IntType.choose_of_mem t hv]

/-! ## `tl.floor` -/

/-- Triton rounds with `cvt.rmi`, which has no poison: an infinity is its own
floor. -/
def floors (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  tl.store(Y, tl.floor(tl.load(X)))
}

theorem floor_infinity (s : BlockState) (h : s.readMem "X" 0 = .posInf) :
    ∃ t, exec (floors "X" "Y").toAlgKernel s = some t ∧ t.readMem "Y" 0 = .posInf := by
  kernel_simp [floors, h, eval_abs, eval_constant, Ext.abs, Tile.cop, Tile.select, Tile.uop,
    ComparableDType.lt, Ext.lt]
  erw [eval_constant]
  simp

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Tests.PoisonLanes
