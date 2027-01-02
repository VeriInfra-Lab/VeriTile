import tests.lean.UndefinedLoadLanes
import VeriTile.Triton.Float.ProgramIO

/-! Which values an undefined lane takes. The value depends on the buffer and
the signed address, so two addresses before the buffer are not known to agree,
in every evaluator and through the flat memory of `⊨[M]`. A float lane may be
NaN or infinite. An integer lane lies in the range of its element type and
takes every value of it, on a pointer, on a block pointer and on an atomic. -/

namespace VeriTile.Tests.UndefinedValueRange
open VeriTile VeriTile.Triton VeriTile.Tests.UndefinedLoadLanes
open scoped VeriTile.Triton.KernelIO₁

/-! ## The integer types -/

theorem in_range (type : IntType) (s : BlockState) (r : RegionName) (z : Int) :
    type.lo ≤ s.unspecifiedValue .int r z (some type) ∧
      s.unspecifiedValue .int r z (some type) ≤ type.hi :=
  unspecifiedInt_mem type _

theorem every_value (type : IntType) (v : Int) (h : type.lo ≤ v ∧ v ≤ type.hi)
    (s : BlockState) (r : RegionName) (z : Int) :
    ({ s with undef := fun _ _ => .fin (v : ℝ) } : BlockState).unspecifiedValue
      .int r z (some type) = v :=
  unspecifiedInt_of_mem type v h

/-- `m` is off for program 0, so each load leaves its lane undefined. -/
def loads (A : RegionName) (B : RegionName) (C : RegionName) (D : RegionName)
    (E F G H : RegionName) : ComputeKernel :=
  triton (A : *i8, B : *i16, C : *i32, D : *i64, E : *u8, F : *u16, G : *u32, H : *u64) {
    m = tl.program_id(0) < 0
    a = tl.load(A, mask=m)
    b = tl.load(B, mask=m)
    c = tl.load(C, mask=m)
    d = tl.load(D, mask=m)
    e = tl.load(E, mask=m)
    f = tl.load(F, mask=m)
    g = tl.load(G, mask=m)
    h = tl.load(H, mask=m)
  }

/-- The integer types the loads of a kernel record, in source order. -/
def recordedOp : {d : TileDType} → {s : TileShape} → Op d s → List IntType
  | _, _, .load _ _ _ (.unspecifiedInt type) => [type]
  | _, _, .castIntToNat x => recordedOp x
  | _, _, .castNatToInt x => recordedOp x
  | _, _, .intFit _ x => recordedOp x
  | _, _, .natFit _ x => recordedOp x
  | _, _, .castFloat _ _ x => recordedOp x
  | _, _, .intToReal x => recordedOp x
  | _, _, _ => []

def recorded (k : ComputeKernel) : List IntType :=
  k.toAlgKernel.body.flatMap fun
    | .assign _ _ _ x => recordedOp x
    | .atomicRMW _ _ _ _ _ _ _ _ (some type) => [type]
    | _ => []

example : recorded (loads "A" "B" "C" "D" "E" "F" "G" "H") =
    [.i8, .i16, .i32, .i64, .u8, .u16, .u32, .u64] := by rfl

/-- A pointer variable keeps the element type, and a cast after the load does
not change it. -/
def throughVariables (A B C : RegionName) : ComputeKernel :=
  triton (A : *i8, B : *i16, C : *u16) {
    m = tl.program_id(0) < 0
    p = A + 1
    q = p + 1
    a = tl.load(q, mask=m)
    b = tl.load(q, mask=m).to(tl.int32)
    p = B + 1
    c = tl.load(p, mask=m)
    d = tl.load(p, mask=m).to(tl.int64)
    r = C + 1
    e = tl.load(r, mask=m)
  }

example : recorded (throughVariables "A" "B" "C") = [.i8, .i8, .i16, .i16, .u16] := by rfl

/-- A lane that is always defined records nothing, and neither does a float. -/
def defined (A B X : RegionName) : ComputeKernel := triton (A : *i8, B : *i32, X : *fp32) {
  m = tl.program_id(0) < 0
  a = tl.load(A)
  b = tl.load(B, mask=m, other=0)
  c = tl.load(B, mask=None)
  x = tl.load(X, mask=m)
}

example : recorded (defined "A" "B" "X") = [] := by rfl

/-- A masked atomic records the element type when its result is used. -/
def atomics (B H : RegionName) : ComputeKernel := triton (B : *i32, H : *u64) {
  m = tl.program_id(0) < 0
  a = tl.atomic_xchg(B, 1, mask=m)
  tl.atomic_xchg(B, 1, mask=m)
  b = tl.atomic_max(B, 1)
  p = B + 1
  c = tl.atomic_max(p, 1, mask=m)
  d = tl.atomic_min(H, 1, mask=m)
}

example : recorded (atomics "B" "H") = [.i32, .i32, .u64] := by rfl

theorem atomic_in_range (s : BlockState) (O : RegionName) (v : Tile .int []) (type : IntType) :
    ∃ old, (rmwDispatch .xchg (.region (Region.cast O) (.constNat 5)) v none
        (fun _ => Bool.false) s (some type)).map (fun x => x.2.data PUnit.unit) = some old ∧
      type.lo ≤ old ∧ old ≤ type.hi := by
  refine ⟨s.unspecifiedValue .int O 5 (some type), ?_, in_range type s O 5⟩
  simp [rmwDispatch, foldAtomicRMWIndices, TileShape.allIndices, Op.signedLanes, Op.signedOffset?]

/-- A block pointer without padding records the type; one with padding, and one
without a boundary check, have no undefined lane. -/
def blocks (A B : RegionName) : ComputeKernel := triton (A : *i8, B : *u16) {
  p = tl.make_block_ptr(A, shape=[3], strides=[1], offsets=[2], block_shape=[2], order=(0,))
  a = tl.load(p, boundary_check=(0,))
  b = tl.load(p, boundary_check=(0,), padding_option="zero")
  c = tl.load(p)
  q = tl.make_block_ptr(B, shape=[3], strides=[1], offsets=[2], block_shape=[2], order=(0,))
  d = tl.load(q, boundary_check=(0,))
}

example : recorded (blocks "A" "B") = [.i8, .u16] := by rfl

theorem block_outside_range (M : MachineModel) (s : BlockState) (type : IntType) :
    (evalOpR M (.load .int (.blockPtr block [0]) .none (.unspecifiedInt type)) s).map
      (fun v => v.data (1, PUnit.unit)) = some (s.unspecifiedValue .int "X" 11 (some type)) := by
  simp [evalOpR, block, Tile.blockLanesValid_iff, TileShape.indexToList, BlockState.paddingValue]

/-- error: tl.load: padding option `nan` is not supported for integer block pointers; Triton rejects this -/
#guard_msgs in
example (A : RegionName) : ComputeKernel := triton (A : *i8) {
  p = tl.make_block_ptr(A, shape=[3], strides=[1], offsets=[2], block_shape=[2], order=(0,))
  a = tl.load(p, boundary_check=(0,), padding_option="nan")
}

/-! ## An int8 lane -/

/-- Reads an int8 lane the mask turns off and compares it with 127. -/
def above (X Y : RegionName) : ComputeKernel := triton (X : *i8, Y : *i32) {
  x = tl.load(X, mask=tl.program_id(0) < 0).to(tl.int32)
  tl.store(Y, tl.where(x > 127, 1, 0))
}

theorem int8_le (s : BlockState) (r : RegionName) (z : Int) :
    s.unspecifiedValue .int r z (some .i8) ≤ (127 : Int) := by
  simpa [IntType.hi, IntType.i8] using (in_range .i8 s r z).2

theorem int8_ge (s : BlockState) (r : RegionName) (z : Int) :
    (-128 : Int) ≤ s.unspecifiedValue .int r z (some .i8) := by
  simpa [IntType.lo, IntType.i8] using (in_range .i8 s r z).1

/-- No int8 value is above 127, so the kernel always stores 0. -/
theorem above_run (s : BlockState) : ∃ t, exec (above "X" "Y").toAlgKernel s = some t ∧
    t.readMemValue .int "Y" 0 = 0 := by
  have h := not_lt.mpr (int8_le s "X" 0)
  simp only [BlockState.unspecifiedValue_int] at h
  kernel_simp [above, h]

/-- Adds 1 to an int8 lane and stores it under the mask of the load. -/
def step (X Y : RegionName) : ComputeKernel := triton (X : *i8, Y : *i32) {
  m = tl.program_id(0) < 0
  x = tl.load(X, mask=m).to(tl.int32)
  tl.store(Y, x + 1, mask=m)
}

/-- No undefined int8 value makes the int32 sum overflow, so the debug
configuration runs to the end from every state. -/
theorem step_debug (s : BlockState) :
    ∃ t, execR TritonConfig.debug.model (step "X" "Y").toAlgKernel s = some t := by
  have h1 := int8_le s "X" 0
  have h2 := int8_ge s "X" 0
  simp only [BlockState.unspecifiedValue_int] at h1 h2
  kernel_simp [step, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model, Tile.bop,
    IntCheck.fitAll, IntCheck.fit]
  rw [ite_eq_left]
  · exact ⟨_, rfl⟩
  · generalize unspecifiedInt (some .i8) (s.undef "X" 0) = v at h1 h2 ⊢
    change v ≤ (127 : Int) at h1
    change (-128 : Int) ≤ v at h2
    show (-2147483648 : Int) ≤ v + 1 ∧ v + 1 ≤ (2147483647 : Int)
    omega

/-- Nothing overflows in any run of the strict integer checks. -/
theorem step_noOverflow (s : BlockState) : Kernel.NoOverflow (step "X" "Y").toAlgKernel s := by
  have h1 := int8_le s "X" 0
  have h2 := int8_ge s "X" 0
  simp only [BlockState.unspecifiedValue_int] at h1 h2
  no_overflow [step]
  generalize unspecifiedInt (some .i8) (s.undef "X" 0) = v at h1 h2 ⊢
  have : IntCheck.fitAll IntMode.strict { ty := IntType.i32 }
      (Tile.scalar (v + 1) : Tile .int []).data = some (fun _ => v + 1) := by
    simp [IntCheck.fitAll, IntCheck.fit, IntType.lo, IntType.hi, TileShape.allIndices,
      -Tile.scalar_eta]
    change v ≤ (127 : Int) at h1
    change (-128 : Int) ≤ v at h2
    have k : (-2147483648 : Int) ≤ v + 1 ∧ v < (2147483647 : Int) := by omega
    simp [k]
  simp [this]

/-! ## Signed addresses -/

/-- `tl.load(X - k, mask=False)`. -/
def before (d : TileDType) (k : Int) : Op d [] :=
  .load d (.ptr (.ptrAddInt .nil (.ptrBase (d := d) "X") (.constInt (-k))))
    (.mask (.constBool Bool.false))

/-- Stores the undefined values at `X - 1` and `X - 2`, one minus the other. -/
def difference (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  a = tl.load(X - 1, mask=tl.program_id(0) < 0)
  b = tl.load(X - 2, mask=tl.program_id(0) < 0)
  tl.store(Y, a - b)
}

def minusOne (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X - 1, mask=tl.program_id(0) < 0)
  tl.store(Y, x)
}

def minusTwo (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X - 2, mask=tl.program_id(0) < 0)
  tl.store(Y, x)
}

/-- Times 0. -/
def timesZero (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X, mask=tl.program_id(0) < 0)
  tl.store(Y, x * 0.0)
}

/-- Program 0 on empty memory. `g` gives the undefined value of each flat address
and `c` the integers of poison lanes. -/
noncomputable def launch (g : Int → Ext)
    (c : FP.Structural.PoisonValues Ext := fun _ _ _ _ => 0) : BlockState where
  mem := fun _ _ => .real 0
  regs := fun _ _ _ => none
  pids := fun _ => 0
  undef := fun r z => g (tight.base r + z)
  poison := c

/-- A kernel whose output changes with the undefined values or the poison
integers satisfies no `f`. -/
theorem not_correct_of_runs {k : RegionName → RegionName → ComputeKernel}
    {projection : (k "X" "Y").toAlgorithm? = .ok (k "X" "Y").toAlgKernel} {M : TritonConfig}
    {ι : Type} {g : ι → Int → Ext} {c : ι → FP.Structural.PoisonValues Ext} {out : ι → Ext}
    (standard : (io k projection).StandardLaunch 0)
    (flatten : (k "X" "Y").toAlgKernel.FlattenOk)
    (run : ∀ i, ∃ t, execR M.model (k "X" "Y").toAlgKernel (launch (g i) (c i)) = some t ∧
      t.readMem "Y" 0 = out i)
    {i i' : ι} (differ : out i ≠ out i') (f) : ¬ (io k projection ⊨[M] f) := fun h => by
  have value (i : ι) : out i = Ext.fin (f (fun _ => 0) ⟨0, Nat.one_pos⟩) := by
    have hd : tight.Disjoint := by simp [FlatAlloc.Disjoint, tight]
    have hc : ∀ r, r ∉ tight.regions → tight.extent r = 0 := by intro r hr; simpa [tight] using hr
    have hu : tight.UndefShared (launch (g i) (c i)) := fun _ _ _ _ h => congrArg (g i) h
    obtain ⟨u, ran, safe, read, _⟩ := h tight hd rfl hc 0 standard
      (by simp [io, tight]) (by simp [io, tight]) (by simp [io])
      (fun _ => 0) (launch (g i) (c i)) rfl hu (fun _ => by simp [io, launch, BlockState.readMem])
    obtain ⟨t, ht, value⟩ := run i
    have flat := tight.execR_flatten hd hc M.model (k "X" "Y").toAlgKernel (launch (g i) (c i)) safe
      flatten hu (shapesValid_of_execR ht)
    rw [ht] at flat
    obtain rfl := Option.some.inj (ran.symm.trans flat)
    have cell := tight.flattenState_readMem hd t (r := "Y") (by simp [tight]) (o := 0)
      (by simp [tight])
    exact value.symm.trans (cell.symm.trans (read ⟨0, Nat.one_pos⟩))
  exact differ ((value i).trans (value i').symm)

/-- The case of the undefined values alone. -/
theorem not_correct {k : RegionName → RegionName → ComputeKernel}
    {projection : (k "X" "Y").toAlgorithm? = .ok (k "X" "Y").toAlgKernel} {M : TritonConfig}
    {out : (Int → Ext) → Ext}
    (standard : (io k projection).StandardLaunch 0)
    (flatten : (k "X" "Y").toAlgKernel.FlattenOk)
    (run : ∀ g, ∃ t, execR M.model (k "X" "Y").toAlgKernel (launch g) = some t ∧
      t.readMem "Y" 0 = out g)
    {g g' : Int → Ext} (differ : out g ≠ out g') (f) : ¬ (io k projection ⊨[M] f) :=
  not_correct_of_runs (g := id) (c := fun _ _ _ _ _ => 0) standard flatten run differ f

macro "launch_simp" "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic|
  kernel_simp [$ls,*, launch, io, tight, execR, stepStmtsR, stepStmtR, evalOpR, TritonConfig.model,
    Op.maskedAccessOffset, Op.signedLanesR, Op.signedOffset?,
    Kernel.ConstantsFit, IntType.i32, IntType.hi, IntType.lo,
    Kernel.FlattenOk, StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk.eq_def])

/-- 1 at one address and 0 elsewhere. -/
noncomputable def only (z : Int) : Int → Ext := fun a => if a = z then 1 else 0

theorem difference_not_correct (M : TritonConfig) (f) :
    ¬ (io difference (by rfl) ⊨[M] f) := by
  refine not_correct (out := fun g => g (-1) - g (-2)) ?_ ?_ (fun g => ?_)
    (g := only (-1)) (g' := fun _ => 0) ?_ f
  · refine ⟨⟨?_, ?_⟩, ?_⟩ <;> launch_simp [difference]
  · launch_simp [difference]
  · cases M <;> launch_simp [difference, Tile.bop] <;> rfl
  · simp [only]

theorem timesZero_not_correct (M : TritonConfig) (f) :
    ¬ (io timesZero (by rfl) ⊨[M] f) := by
  refine not_correct (out := fun g => g 0 * 0) ?_ ?_ (fun g => ?_)
    (g := fun _ => .nan) (g' := fun _ => 0) ?_ f
  · refine ⟨⟨?_, ?_⟩, ?_⟩ <;> launch_simp [timesZero]
  · launch_simp [timesZero]
  · cases M <;> launch_simp [timesZero, Tile.bop] <;>
      exact congrArg (fun c : ℝ => g 0 * Ext.fin c) (by norm_num)
  · show Ext.nan ≠ Ext.fin 0 * Ext.fin 0
    simp

/-- The loads before the buffer give different values in a common state. -/
theorem runs_differ (M : TritonConfig) :
    execR M.model (minusOne "X" "Y").toAlgKernel (launch (only (-1))) ≠
      execR M.model (minusTwo "X" "Y").toAlgKernel (launch (only (-1))) := fun h => by
  have := congrArg (Option.map fun t => t.readMem "Y" 0) h
  cases M <;> revert this <;> launch_simp [minusOne, minusTwo, only] <;>
    (show ¬ (if (-1 : Int) = -1 then Ext.fin 1 else Ext.fin 0) =
      if (-2 : Int) = -1 then Ext.fin 1 else Ext.fin 0; simp)

/-! The same in the structural floating-point semantics, for every backend with
two values. -/

noncomputable def structuralStart {α : Type} [Inhabited α] (a b : α) : FP.Structural.State α where
  mem := fun _ _ => .mk .real a
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ z => match d with
    | .real | .fp32 => if z = -1 then a else b
    | d => FP.Structural.defaultValue d

theorem structural_loads_differ {α : Type} [Inhabited α] {a b : α} (hab : a ≠ b)
    (M : FP.Structural.Algebra α) (p) :
    FP.Structural.evalOp M p (before .real 1) (structuralStart a b) ≠
      FP.Structural.evalOp M p (before .real 2) (structuralStart a b) := fun h => by
  have := congrFun (Option.some.inj h) PUnit.unit
  simp [FP.Structural.bop, structuralStart] at this
  exact hab this

/-- An offset inside the buffer expression keeps its sign too. -/
theorem structural_region_differ {α : Type} [Inhabited α] (M : FP.Structural.Algebra α) (p)
    (s : FP.Structural.State α) (k : Int) :
    FP.Structural.evalOp M p (.load .real (.region "X"
        (Op.maskedAccessOffset (.constBool Bool.false) (.constInt k)))
        (.mask (.constBool Bool.false))) s = some fun _ => s.undef .real "X" k := by
  simp [FP.Structural.evalOp_unfold, FP.Structural.signedLanes, Op.maskedAccessOffset]

/-- The two kernels run differently for every `load` that keeps `a` and `b`
apart. -/
theorem structural_runs_differ {α : Type} [Inhabited α] {a b : α} (M : FP.Structural.Algebra α)
    (hab : M.fp32Load a ≠ M.fp32Load b) :
    FP.Structural.exec M (minusOne "X" "Y") (structuralStart a b) ≠
      FP.Structural.exec M (minusTwo "X" "Y") (structuralStart a b) := fun h => by
  have := congrArg (Option.map fun t => t.regs .real [] "x") h
  simp [minusOne, minusTwo, FP.Structural.exec, FP.Structural.run, FP.Structural.step,
    FP.Structural.evalComputeOp, FP.Structural.evalExpr,
    FP.Structural.evalOp_unfold, FP.Structural.natLt, FP.Structural.numericLt,
    Op.maskedAccessOffset, FP.Structural.numeric, ComputeDType.eraseDType, structuralStart,
    FP.Structural.bop, FP.Structural.store, TileShape.allIndices] at this
  exact hab (congrFun this PUnit.unit)

/-! ## Pointers, block pointers and atomics before the buffer -/

theorem before_value (M : MachineModel) (d : TileDType) (k : Int) (s : BlockState) :
    evalOpR M (before d k) s = some (Tile.scalar (s.unspecifiedValue d "X" (-k))) := by
  simp [before, evalOpR, Tile.ptrLanesValid]

/-- Rows -2 and -1 of a tensor at the start of the buffer. -/
def blockBefore : Op .blockPtr [2] :=
  .advanceBlockPtr (.makeBlockPtrDyn "X" (.constNat 0) [3] [2] [1] [0]) [-2]

theorem block_before (M : MachineModel) (s : BlockState) :
    (evalOpR M (.load .real (.blockPtr blockBefore [0]) .none .unspecified) s).map
      (fun v => (v.data (0, PUnit.unit), v.data (1, PUnit.unit))) =
      some (s.undef "X" (-2), s.undef "X" (-1)) := by
  simp [evalOpR, blockBefore, Tile.blockLanesValid_iff, TileShape.indexToList,
    BlockState.paddingValue]

theorem atomic_before (s : BlockState) (O : RegionName) (v : Tile .real []) (k : Int) :
    (rmwDispatch .xchg (.region (Region.cast O)
        (Op.maskedAccessOffset (.constBool Bool.false) (.constInt k))) v none
        (fun _ => Bool.false) s).map (fun x => x.2.data PUnit.unit) = some (s.undef O k) := by
  simp [rmwDispatch, foldAtomicRMWIndices, TileShape.allIndices, Op.signedLanes,
    Op.signedOffset?, evalOp]

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Tests.UndefinedValueRange
