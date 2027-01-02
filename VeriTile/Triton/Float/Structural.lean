/-
Structural execution for FP proofs. Floating values inhabit an arbitrary type;
numerical primitives have no algebraic laws. This is separate from the Real
interpreter and does not assert IEEE equality. In particular, reassociation,
commutation and cast idempotence cannot be obtained from this evaluator.

The interpreter preserves typed cells, register shadowing, masks and compute
precision. A store copies a value already typed by its expression; casts remain
explicit numerical operations. Unsupported syntax fails. A structural proof
must establish successful executions, not equality of two failures.
-/
import VeriTile.Triton.Core.Ast
import VeriTile.Triton.Core.FirstValue
import VeriTile.Triton.Core.LoopEnds
import VeriTile.Triton.Core.Integer
import VeriTile.Triton.Semantics.ShapeValid
import VeriTile.Triton.Core.DiscreteReduction
import VeriTile.Triton.Core.Reshape

namespace VeriTile.Triton.FP.Structural

/-- Every floating channel holds an opaque value; address/control channels keep
exact discrete carriers. No Real arithmetic is available on floating values. -/
abbrev Value (α : Type) : TileDType → Type
  | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 => α
  | .nat => Nat
  | .int => Int
  | .bool => Bool
  | .ptr => RegionName × Int
  | .blockPtr => BlockPtr

abbrev Values (α : Type) (dtype : TileDType) (shape : TileShape) :=
  TileIndex shape → Value α dtype

def defaultValue {α : Type} [Inhabited α] : (dtype : TileDType) → Value α dtype
  | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 => default
  | .nat => 0
  | .int => 0
  | .bool => Bool.false
  | .ptr => ("", 0)
  | .blockPtr => ⟨"", 0, [], [], [], []⟩

def ofFloat {α : Type} : (d : FloatDType) → α → Value α d.toTileDType
  | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 => id

def toFloat {α : Type} : (d : FloatDType) → Value α d.toTileDType → α
  | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 => id

inductive Binary where
  | add | sub | mul | div | max | pow
  deriving DecidableEq, Repr

inductive Unary where
  | neg (dtype : FloatDType)
  | abs (dtype : FloatDType)
  | exp | libdeviceExp | libdeviceLog | libdeviceExpm1 | libdeviceLog1p | libdeviceTanh
  | exp2 | log | log2 | sigmoid | sqrt | rsqrt | libdeviceRsqrt | tanh
  | sin | cos | tan | atan | cosh | sinh | erf
  /-- Minimum with a positive-infinite right operand; preserves FP behavior. -/
  | minPosInf
  deriving DecidableEq, Repr

/-- Numerical operations are arbitrary functions. `none` records an ordinary
algorithm-typed operation; `some dtype` preserves a ComputeOp precision tag.
Even `.real` operations here are opaque, never mathematical ring operations. -/
structure Algebra (α : Type) where
  /-- How integer results are read (`IntMode`). The default is exact
  arithmetic; Triton 3.7.1's configurations wrap or trap. -/
  int : IntMode := .exact
  literal : Option ComputeDType → FloatDType → ℝ → α
  negInf : α
  binary : Option ComputeDType → FloatDType → Binary → α → α → α
  /-- Explicit source FMA is a separate primitive with a single result rounding.
  Missing support fails, including empty results. No identity with ordinary
  multiplication/addition, contraction law, or native-conformance premise is
  built into structural execution. -/
  fma : IndexComputePrecision → Option (α → α → α → α) := fun _ => none
  /-- Atomic addition has its own backend, selected by storage dtype. Its
  rounding and special-value behavior need not equal ordinary addition.
  Missing support fails; scalar rewrite assumptions impose no atomic laws. -/
  atomicAdd : FloatDType → Option (α → α → α) := fun _ => none
  unary : Option ComputeDType → Unary → α → α
  /-- CUDA integer-exponent power has its own precision-specific backend.
  Absence fails; neither floating power nor multiplication is a fallback. -/
  libdevicePowi : Option ComputeDType → Option (α → Int → α) := fun _ => none
  /-- Precision-specific finite classification is independent of floating
  ordering and real projection. Missing support fails, including on an empty
  tile. The callback imposes no numerical laws on an arbitrary carrier. -/
  isFinite : FinitePrecision → Option (α → Bool) := fun _ => none
  /-- Floating comparisons stay opaque and retain precision/dtype. Missing
  support still fails; no order on the floating carrier is assumed. -/
  compareLt : Option ComputeDType → FloatDType → Option (α → α → Bool) := fun _ _ => none
  compareLe : Option ComputeDType → FloatDType → Option (α → α → Bool) := fun _ _ => none
  compareEq : Option ComputeDType → FloatDType → Option (α → α → Bool) := fun _ _ => none
  /-- Toward-zero numeric conversions preserve original floating precision,
  source format and target width. Missing implementation or a value outside
  the defined finite range fails rather than becoming a register read. -/
  floatToInt : Option IndexComputePrecision → FloatDType → Nat → Option (α → Option Int) :=
    fun _ _ _ => none
  floatToNat : Option IndexComputePrecision → FloatDType → Nat → Option (α → Option Nat) :=
    fun _ _ _ => none
  cast : Option ComputeDType → FloatDType → FloatDType → α → α
  /-- Toward-zero narrowing conversion (`fp_downcast_rounding="rtz"`), kept
  apart from `cast`. Missing support fails, including on an empty tile. -/
  castTowardZero : Option ComputeDType → FloatDType → FloatDType → Option (α → α) :=
    fun _ _ _ => none
  fromNat : Option ComputeDType → Nat → α
  fromInt : Option ComputeDType → Int → α
  fp32Bits : Float32Bits → α
  /-- E5M2 byte interpretation preserves signed zero and special-value payloads.
  The dtype records source precision (or an explicit erased projection). -/
  float8E5Bits : Option (FloatDType → Float8E5Bits → α) := none
  /-- Compute loads retain their explicit load precision. -/
  fp32Load : α → α
  /-- Floating minimum retains its source precision and complete input layout.
  Missing support fails; no negated-maximum or order law is assumed. -/
  reduceMin : Option ComputeDType → {shape : TileShape} →
    (axis : Fin shape.length) → (keepDims : Bool) → Values α .real shape →
    Option (Values α .real (TileShape.reduceShape shape axis keepDims)) :=
    fun _ {_} _ _ _ => none
  /-- Preserve the complete reduction operation and layout. No max identity,
  permutation invariance, scalar fold law or reduction schedule is assumed. -/
  reduceMax : Option ComputeDType → {shape : TileShape} →
    (axis : Fin shape.length) → (keepDims : Bool) → Values α .real shape →
    Values α .real (TileShape.reduceShape shape axis keepDims)
  /-- A structural proof cannot change this opaque reduction's input order.
  The equational interpreter separately expands an explicit addition tree. -/
  reduceSum : Option ComputeDType → {shape : TileShape} →
    (axis : Fin shape.length) → (keepDims : Bool) → Values α .real shape →
    Values α .real (TileShape.reduceShape shape axis keepDims)
  /-- Typed floating sums use a distinct opaque backend, including the actual
  reduction dtype and layout. No widening, regrouping, scalar fold or final
  cast is implicit. Missing support fails, as for typed dot. -/
  reduceSumTyped : Option ComputeDType → (dtype : FloatDType) → {shape : TileShape} →
    (axis : Fin shape.length) → (keepDims : Bool) → Values α dtype.toTileDType shape →
    Option (Values α dtype.toTileDType (TileShape.reduceShape shape axis keepDims)) :=
    fun _ _ {_} _ _ _ => none
  /-- Typed maximum retains the actual floating channel and reduction layout.
  No widening, scalar fold or max law is assumed. Missing support fails. -/
  reduceMaxTyped : Option ComputeDType → (dtype : FloatDType) → {shape : TileShape} →
    (axis : Fin shape.length) → (keepDims : Bool) → Values α dtype.toTileDType shape →
    Option (Values α dtype.toTileDType (TileShape.reduceShape shape axis keepDims)) :=
    fun _ _ {_} _ _ _ => none
  /-- Paired indexed maximum with smallest-index ties, preserving actual dtype,
  layout and precision. Both AST projections invoke this same deterministic
  callback on identical inputs, retaining coupled NaN/tie behavior. No
  numerical law is assumed. Empty axes fail before this optional callback. -/
  indexedMax : Option ComputeDType → (dtype : FloatDType) → {shape : TileShape} →
    (axis : Fin shape.length) → Values α dtype.toTileDType shape →
    Option (Values α dtype.toTileDType (TileShape.eraseAxis shape axis) ×
      Values α .nat (TileShape.eraseAxis shape axis)) :=
    fun _ _ {_} _ _ => none
  /-- Preserve the complete scan kind, axis, direction and computation precision.
  The backend chooses its floating evaluation order; no real fold, associativity,
  reduction identity or scan decomposition is assumed. Missing support fails. -/
  scan : Option ComputeDType → {shape : TileShape} → ScanOp →
    (axis : Fin shape.length) → ScanDirection → Values α .real shape →
    Option (Values α .real shape) := fun _ {_} _ _ _ _ => none
  /-- Matrix multiplication remains opaque, including its backend precision.
  Missing backend support fails; no scalar expansion or transpose law is assumed. -/
  dot : Option ComputeDType → {batch : TileShape} → {m k n : Nat} →
    Values α .real (batch ++ [m, k]) → Values α .real (batch ++ [k, n]) →
    Option (Values α .real (batch ++ [m, n])) := fun _ {_} {_} {_} {_} _ _ => none
  /-- Explicit dot options select a separate opaque backend operation. They
  cannot silently fall back to the default dot or to a post-dot cast: input
  precision and accumulation/output settings can change the computation. -/
  dotWithOptions : Option ComputeDType → DotOptions →
    {batch : TileShape} → {m k n : Nat} →
    Values α .real (batch ++ [m, k]) → Values α .real (batch ++ [k, n]) →
    Option (Values α .real (batch ++ [m, n])) := fun _ _ {_} {_} {_} {_} _ _ => none
  /-- Typed dot consumes and produces values in the declared channels directly.
  These tags select the operation; no artificial operand or output casts are
  inserted by the interpreter. -/
  dotTyped : Option ComputeDType → (left right out : FloatDType) → DotOptions →
    {batch : TileShape} → {m k n : Nat} →
    Values α left.toTileDType (batch ++ [m, k]) →
    Values α right.toTileDType (batch ++ [k, n]) →
    Option (Values α out.toTileDType (batch ++ [m, n])) :=
    fun _ _ _ _ _ {_} {_} {_} {_} _ _ => none
  /-- Fused dot with an explicit accumulator remains a separate backend operation.
  Missing support fails instead of assuming a dot/add decomposition. -/
  dotAcc : Option ComputeDType → (left right out : FloatDType) → DotOptions →
    {batch : TileShape} → {m k n : Nat} →
    Values α left.toTileDType (batch ++ [m, k]) →
    Values α right.toTileDType (batch ++ [k, n]) →
    Values α out.toTileDType (batch ++ [m, n]) →
    Option (Values α out.toTileDType (batch ++ [m, n])) :=
    fun _ _ _ _ _ {_} {_} {_} {_} _ _ _ => none
  /-- Integer dot has a separate backend. The Int carrier alone does not
  establish operand widths, signedness, overflow or saturation. A concrete
  adapter must bind those to the typed source and check its input domain.
  Unsupported options and missing implementations fail explicitly. -/
  integerDot : DotOptions → {batch : TileShape} → {m k n : Nat} →
    Values α .int (batch ++ [m,k]) → Values α .int (batch ++ [k,n]) →
    Option (Values α .int (batch ++ [m,n])) := fun _ {_} {_} {_} {_} _ _ => none
  /-- A separate fused primitive for explicitly typed floating operands and
  result. No widening, cast or separately rounded mul/add fallback is implied.
  Missing support fails, including on an empty tile. -/
  fmaTyped : FloatDType → Option (α → α → α → α) := fun _ => none
  /-- Default floating minimum is an independent primitive, preserving dtype
  and local precision. Missing support fails even for an empty result tile.
  No comparison/select, negated-maximum, NaN or zero-tie law is assumed. -/
  minimum : Option ComputeDType → FloatDType → Option (α → α → α) :=
    fun _ _ => none

  /-- Source `tl.div_rn`, supplied independently from ordinary division.
  Missing support fails even when the result tile is empty. -/
  divRN : Option (α → α → α) := none
  /-- The correctly rounded square root, when the model supplies one. -/
  sqrtRN : Option (α → α) := none

/-- The same floating backend with another integer mode. -/
def Algebra.withInt {α : Type} (M : Algebra α) (m : IntMode) : Algebra α := { M with int := m }

@[simp] theorem Algebra.withInt_int {α : Type} (M : Algebra α) (m : IntMode) :
    (M.withInt m).int = m := rfl

@[simp] theorem Algebra.withInt_withInt {α : Type} (M : Algebra α) (m n : IntMode) :
    (M.withInt m).withInt n = M.withInt n := rfl

theorem Algebra.withInt_self {α : Type} (M : Algebra α) : M.withInt M.int = M := rfl

/-- The backend computes integers exactly, the default. Proofs about exact
integers take it as an instance. -/
class Algebra.ExactInt {α : Type} (M : Algebra α) : Prop where
  int_eq : M.int = .exact

@[simp] theorem Algebra.int_eq_exact {α : Type} (M : Algebra α) [h : M.ExactInt] :
    M.int = .exact := h.int_eq

instance {α : Type} (M : Algebra α) : (M.withInt .exact).ExactInt := ⟨rfl⟩

/-- Interpret explicit zero padding in the access channel.
Floating zero is interpreted by the algebra, never by the carrier's arbitrary
`Inhabited` default. This does not impose a numerical identity on that value. -/
def boundaryZero {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) : (d : TileDType) → Value α d
  | .real => M.literal p .real 0
  | .fp32 => M.literal p .fp32 0
  | .fp16 => M.literal p .fp16 0
  | .bf16 => M.literal p .bf16 0
  | .f8e4 => M.literal p .f8e4 0
  | .f8e5 => M.literal p .f8e5 0
  | d => defaultValue d

/-- NaN padding, as the algebra's own `(-inf) - (-inf)`. Triton rejects the
option on an element type with no NaN; such a lane is left undefined. -/
def boundaryNaN {α : Type} (M : Algebra α)
    (p : Option ComputeDType) : (d : TileDType) → (undefined : Value α d) → Value α d
  | .real, _ => M.binary p .real .sub M.negInf M.negInf
  | .fp32, _ => M.binary p .fp32 .sub M.negInf M.negInf
  | .fp16, _ => M.binary p .fp16 .sub M.negInf M.negInf
  | .bf16, _ => M.binary p .bf16 .sub M.negInf M.negInf
  | .f8e4, _ => M.binary p .f8e4 .sub M.negInf M.negInf
  | .f8e5, _ => M.binary p .f8e5 .sub M.negInf M.negInf
  | _, undefined => undefined

/-- A transpose only rearranges indices; it applies no numerical operation. -/
def transposeValues {α : Type} {dtype : TileDType} : (batch : TileShape) → {m n : Nat} →
    Values α dtype (batch ++ [m, n]) → Values α dtype (batch ++ [n, m])
  | [], _, _, v => fun (j, i, _) => v (i, j, PUnit.unit)
  | _ :: rest, _, _, v => fun (i, tail) => transposeValues rest (fun k => v (i, k)) tail

inductive Cell (α : Type) where
  | mk (dtype : TileDType) (value : Value α dtype)

def Cell.read {α : Type} [Inhabited α] (dtype : TileDType) : Cell α → Value α dtype
  | .mk d v => if h : d = dtype then h ▸ v else defaultValue dtype

@[simp] theorem Cell.read_same {α : Type} [Inhabited α] (d : TileDType) (v : Value α d) :
    (Cell.mk d v).read d = v := by simp [Cell.read]

/-- The integers of poison lanes, by type, lane and source: a float that is
converted to an integer type which does not hold it, or an integer and the
count, outside the width, that shifts it. -/
abbrev PoisonValues (α : Type) :=
  (type : IntType) → (shape : TileShape) → TileIndex shape → α ⊕ (Int × Int) → Int

structure State (α : Type) where
  mem : RegionName → Nat → Cell α
  regs : (dtype : TileDType) → (shape : TileShape) → RegName → Option (Values α dtype shape)
  pids : Nat → Nat
  numPids : Nat → Nat
  /-- The value of a lane that Triton leaves undefined, by region and signed
  address. -/
  undef : (dtype : TileDType) → RegionName → Int → Value α dtype
  /-- The integer of each poison lane. -/
  poison : PoisonValues α := fun _ _ _ _ => 0

namespace State

/-- The integers of the lanes of a conversion. A lane whose float has no value in
the type has an unspecified integer of the type; the other lanes keep theirs. -/
def toSignedInt {α : Type} (s : State α) (width : Nat) (convert : α → Option Int)
    {shape : TileShape} (i : TileIndex shape) (x : α) : Int :=
  (convert x).getD
    ((⟨Bool.true, width⟩ : IntType).choose (s.poison ⟨Bool.true, width⟩ shape i (.inl x)))

/-- The same for an unsigned integer. -/
def toUnsignedInt {α : Type} (s : State α) (width : Nat) (convert : α → Option Nat)
    {shape : TileShape} (i : TileIndex shape) (x : α) : Nat :=
  (convert x).getD
    ((⟨Bool.false, width⟩ : IntType).choose (s.poison ⟨Bool.false, width⟩ shape i (.inl x))).toNat

/-- An unspecified lane. An integer lane lies in its recorded element type; a
choice outside the type stands for zero. -/
def unspecified {α : Type} (s : State α) (dtype : TileDType) (region : RegionName)
    (address : Int) (type : Option IntType := none) : Value α dtype :=
  match type, dtype with
  | some type, .int =>
      let v : Int := s.undef .int region address
      if type.lo ≤ v ∧ v ≤ type.hi then v else (0 : Int)
  | some type, .nat =>
      let v : Nat := s.undef .nat region address
      if type.lo ≤ (v : Int) ∧ (v : Int) ≤ type.hi then v else (0 : Nat)
  | _, dtype => s.undef dtype region address

@[simp] theorem unspecified_none {α : Type} (s : State α) (dtype : TileDType)
    (region : RegionName) (address : Int) :
    s.unspecified dtype region address = s.undef dtype region address := by
  cases dtype <;> rfl

def setReg {α : Type} (s : State α) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (v : Values α dtype shape) : State α :=
  { s with regs := fun d sh n =>
      if n = name then
        if hd : dtype = d then
          if hs : shape = sh then some (hd ▸ hs ▸ v) else none
        else none
      else s.regs d sh n }

@[simp] theorem setReg_same {α : Type} (s : State α) (n : RegName)
    (d : TileDType) (sh : TileShape) (v : Values α d sh) :
    (s.setReg n d sh v).regs d sh n = some v := by simp [setReg]

@[simp] theorem setReg_ne_name {α : Type} (s : State α) (n n' : RegName)
    (d d' : TileDType) (sh sh' : TileShape) (v : Values α d sh) (h : n' ≠ n) :
    (s.setReg n d sh v).regs d' sh' n' = s.regs d' sh' n' := by simp [setReg, h]

@[simp] theorem setReg_mem {α : Type} (s : State α) (n : RegName)
    (d : TileDType) (sh : TileShape) (v : Values α d sh) :
    (s.setReg n d sh v).mem = s.mem := rfl

@[simp] theorem setReg_pids {α : Type} (s : State α) (n : RegName)
    (d : TileDType) (sh : TileShape) (v : Values α d sh) :
    (s.setReg n d sh v).pids = s.pids := rfl

/-- One lane of a shift at the type `t`, unspecified for a count outside
`[0, t.width)`. -/
def shiftLane {α : Type} (s : State α) (t : IntType) (left : Bool) {shape : TileShape}
    (i : TileIndex shape) (x count : Int) : Int :=
  (t.shift left x count).getD (t.choose (s.poison t shape i (.inr (x, count))))

@[simp] theorem setReg_poison {α : Type} (s : State α) (n : RegName)
    (d : TileDType) (sh : TileShape) (v : Values α d sh) :
    (s.setReg n d sh v).poison = s.poison := rfl

@[simp] theorem setReg_undef {α : Type} (s : State α) (n : RegName)
    (d : TileDType) (sh : TileShape) (v : Values α d sh) :
    (s.setReg n d sh v).undef = s.undef := rfl

def write {α : Type} (s : State α) (r : RegionName) (o : Nat) (v : Cell α) : State α :=
  { s with mem := fun r' o' => if r' = r ∧ o' = o then v else s.mem r' o' }

@[simp] theorem write_regs {α : Type} (s : State α) (r : RegionName) (o : Nat)
    (v : Cell α) : (s.write r o v).regs = s.regs := rfl

@[simp] theorem write_pids {α : Type} (s : State α) (r : RegionName) (o : Nat)
    (v : Cell α) : (s.write r o v).pids = s.pids := rfl

@[simp] theorem write_poison {α : Type} (s : State α) (r : RegionName) (o : Nat)
    (v : Cell α) : (s.write r o v).poison = s.poison := rfl

@[simp] theorem write_undef {α : Type} (s : State α) (r : RegionName) (o : Nat)
    (v : Cell α) : (s.write r o v).undef = s.undef := rfl

@[simp] theorem write_same {α : Type} (s : State α) (r : RegionName) (o : Nat) (v : Cell α) :
    (s.write r o v).mem r o = v := by simp [write]

@[simp] theorem write_other {α : Type} (s : State α) (r r' : RegionName) (o o' : Nat)
    (v : Cell α) (h : r' ≠ r ∨ o' ≠ o) :
    (s.write r o v).mem r' o' = s.mem r' o' := by
  simp only [write]
  rw [ite_eq_right (by tauto)]


/-- Storing a tile changes memory only; later stores still read the same
registers even when the tile's index list is symbolic. -/
@[simp] theorem scatter_regs {α ι : Type} (r : RegionName) (off : ι → Nat)
    (val : ι → Cell α) (l : List ι) (s : State α) :
    (l.foldl (fun acc i => acc.write r (off i) (val i)) s).regs = s.regs := by
  induction l generalizing s with
  | nil => rfl
  | cons i rest ih => exact (ih _).trans rfl

/-- Cell framing does not discard dtype tags or offsets. -/
theorem scatter_frame {α ι : Type} (r : RegionName) (off : ι → Nat)
    (val : ι → Cell α) (l : List ι) (r' : RegionName) (o : Nat)
    (hmiss : r' ≠ r ∨ ∀ i ∈ l, o ≠ off i) (s : State α) :
    (l.foldl (fun t i => t.write r (off i) (val i)) s).mem r' o = s.mem r' o := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih]
    · apply write_other
      rcases hmiss with h | h
      · exact Or.inl h
      · exact Or.inr (h a (by simp))
    · rcases hmiss with h | h
      · exact Or.inl h
      · exact Or.inr fun i hi => h i (List.mem_cons_of_mem _ hi)

theorem scatter_readback_list {α ι : Type} (r : RegionName) (off : ι → Nat)
    (val : ι → Cell α) (l : List ι) (s : State α)
    (i : ι) (hnd : l.Nodup) (hi : i ∈ l) (hinj : Function.Injective off) :
    (l.foldl (fun t k => t.write r (off k) (val k)) s).mem r (off i) = val i := by
  obtain ⟨before, after, hl⟩ := List.append_of_mem hi
  rw [hl, List.nodup_append, List.nodup_cons] at hnd
  obtain ⟨_, ⟨hnot, _⟩, _⟩ := hnd
  rw [hl, List.foldl_append, List.foldl_cons, scatter_frame]
  · exact write_same _ _ _ _
  · right
    intro k hk heq
    exact hnot ((hinj heq) ▸ hk)

theorem scatter_readback {α : Type} (r : RegionName) (off : TileIndex shape → Nat)
    (val : TileIndex shape → Cell α) (s : State α)
    (i : TileIndex shape) (hinj : Function.Injective off) :
    ((TileShape.allIndices shape).foldl (fun t k => t.write r (off k) (val k)) s).mem r (off i) = val i :=
  scatter_readback_list r off val _ s i (TileShape.allIndices_nodup shape)
    (TileShape.mem_allIndices shape i) hinj

@[simp] theorem scatter_pids {α ι : Type} (r : RegionName) (off : ι → Nat)
    (val : ι → Cell α) (l : List ι) (s : State α) :
    (l.foldl (fun t i => t.write r (off i) (val i)) s).pids = s.pids := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih => exact ih _

/-- Masked stores are exactly the scatter over active lanes. Inactive lanes
neither overwrite existing cells nor provide a value for load forwarding. -/
theorem masked_scatter_eq_filter {α ι : Type} (r : RegionName) (off : ι → Nat)
    (val : ι → Cell α) (active : ι → Prop) [DecidablePred active]
    (l : List ι) (s : State α) :
    l.foldl (fun t i => if active i then t.write r (off i) (val i) else t) s =
      (l.filter (fun i => decide (active i))).foldl (fun t i => t.write r (off i) (val i)) s := by
  induction l generalizing s with
  | nil => rfl
  | cons a rest ih =>
    by_cases ha : active a <;> simp [ha, ih]

theorem masked_scatter_frame {α ι : Type} (r : RegionName) (off : ι → Nat)
    (val : ι → Cell α) (active : ι → Prop) [DecidablePred active]
    (l : List ι) (r' : RegionName) (o : Nat)
    (hmiss : r' ≠ r ∨ ∀ i ∈ l, active i → o ≠ off i) (s : State α) :
    (l.foldl (fun t i => if active i then t.write r (off i) (val i) else t) s).mem r' o =
      s.mem r' o := by
  rw [masked_scatter_eq_filter]
  apply scatter_frame
  rcases hmiss with hr | ho
  · exact Or.inl hr
  · right
    intro i hi
    simp only [List.mem_filter, decide_eq_true_eq] at hi
    exact ho i hi.1 hi.2

theorem masked_scatter_readback {α : Type} (r : RegionName)
    (off : TileIndex shape → Nat) (val : TileIndex shape → Cell α)
    (active : TileIndex shape → Prop) [DecidablePred active] (s : State α)
    (i : TileIndex shape) (hi : active i) (hinj : Function.Injective off) :
    ((TileShape.allIndices shape).foldl
      (fun t k => if active k then t.write r (off k) (val k) else t) s).mem r (off i) = val i := by
  rw [masked_scatter_eq_filter]
  exact scatter_readback_list r off val _ s i
    ((TileShape.allIndices_nodup shape).filter _)
    (by simp [TileShape.mem_allIndices, hi]) hinj

@[simp] theorem masked_scatter_pids {α ι : Type} (r : RegionName) (off : ι → Nat)
    (val : ι → Cell α) (active : ι → Prop) [DecidablePred active]
    (l : List ι) (s : State α) :
    (l.foldl (fun t i => if active i then t.write r (off i) (val i) else t) s).pids = s.pids := by
  rw [masked_scatter_eq_filter, scatter_pids]

end State

/-- `a.to(tl.float32)` for a value of the 16-bit type `d`. -/
def widenNarrow {α : Type} (M : Algebra α) (p : Option ComputeDType) (d : FloatDType) (a : α) : α :=
  M.cast p d .real a

/-- `a op b` on two values of the 16-bit type `d` (bf16 or fp16): both operands
are widened to fp32, the operation is the fp32 one, and its result is narrowed
to `d`. This is the code Triton emits: the operation on the narrow type and its
spelling with explicit `.to(tl.float32)` and `.to(d)` compile to the same PTX
for addition, subtraction, multiplication, maximum and minimum. The comparison
is recorded in `experiments/floating_point/narrow_float_lowering/`.

Division is included for completeness only. Triton gives `a / b` on two narrow
values the type fp32, and the source language does the same, so a division at a
narrow type does not arise from source.

The widening casts and the operation run in the ambient context `p`. bf16 and
fp16 addition, subtraction and multiplication use `narrowFP32Binary` instead,
which runs them at the explicit fp32 precision. -/
def narrowBinary {α : Type} (M : Algebra α) (p : Option ComputeDType) (d : FloatDType)
    (op : Binary) (a b : α) : α :=
  M.cast p .real d (M.binary p .real op (widenNarrow M p d a) (widenNarrow M p d b))

/-- The precision an operation runs at when its source names `defaultPrecision`
but no explicit ComputeOp tag is in effect. An explicit tag is kept. -/
def resolvePrecision (defaultPrecision : ComputeDType) (explicit : Option ComputeDType) :
    Option ComputeDType := some (explicit.getD defaultPrecision)

/-- `a op b` on two values of the 16-bit type `d` (bf16 or fp16), for addition,
subtraction and multiplication. Triton widens both operands to fp32, applies
the fp32 operation and narrows the result: the code is the same as for
`(a.to(tl.float32) op b.to(tl.float32)).to(d)`. That spelling
evaluates the widening casts and the operation at the explicit fp32 precision
and the final narrowing in the ambient context, so this definition does too.
An explicit ambient ComputeOp tag is kept (`resolvePrecision`).

Unlike `narrowBinary` with `p = none`, the operation is therefore the fp32 one
of the backend, not its untagged `.real` operation. The result is narrowed
after each operation: a chain of narrow operations rounds at every step. -/
def narrowFP32Binary {α : Type} (M : Algebra α) (p : Option ComputeDType) (d : FloatDType)
    (op : Binary) (a b : α) : α :=
  let q := resolvePrecision .fp32 p
  M.cast p .real d (M.binary q .real op (widenNarrow M q d a) (widenNarrow M q d b))

/-- A comparison of two values of the 16-bit type `d` is the fp32 comparison
of the widened values. -/
def narrowCompare {α : Type} (M : Algebra α) (p : Option ComputeDType) (d : FloatDType)
    (compare : Option (α → α → Bool)) : Option (α → α → Bool) :=
  compare.map fun test a b => test (widenNarrow M p d a) (widenNarrow M p d b)

/-- Binary address arithmetic stays exact; floating arithmetic is opaque,
except that bf16 and fp16 arithmetic is fp32 arithmetic between two casts.
bf16 and fp16 addition, subtraction and multiplication run at the fp32
precision (`narrowFP32Binary`); the other narrow operations still use
`narrowBinary`. -/
def numeric {α : Type} (M : Algebra α) (p : Option ComputeDType) (op : Binary) :
    {dtype : TileDType} → NumericDType dtype → Value α dtype → Value α dtype → Value α dtype
  | _, .real => M.binary p .real op
  | _, .fp32 => M.binary p .fp32 op
  | _, .fp16 => match op with
      | .add => narrowFP32Binary M p .fp16 .add
      | .sub => narrowFP32Binary M p .fp16 .sub
      | .mul => narrowFP32Binary M p .fp16 .mul
      | op => narrowBinary M p .fp16 op
  | _, .bf16 => match op with
      | .add => narrowFP32Binary M p .bf16 .add
      | .sub => narrowFP32Binary M p .bf16 .sub
      | .mul => narrowFP32Binary M p .bf16 .mul
      | op => narrowBinary M p .bf16 op
  | _, .f8e4 => M.binary p .f8e4 op
  | _, .f8e5 => M.binary p .f8e5 op
  | _, .nat => match op with
      | .add => (· + ·) | .sub => (· - ·) | .mul => (· * ·)
      | .div => (· / ·) | .max => max | .pow => (· ^ ·)
  | _, .int => match op with
      | .add => (· + ·) | .sub => (· - ·) | .mul => (· * ·)
      | .div => (· / ·) | .max => max | .pow => fun a b => a ^ b.toNat

/-- `-a` at a floating type. Triton emits `0 - a`: a subtraction from the
positive zero of that type, so the negation of `+0` is `+0`. At bf16 and fp16
the subtraction is the fp32 one between two casts, like every subtraction. -/
def floatNegate {α : Type} (M : Algebra α) (p : Option ComputeDType) (d : FloatDType) (a : α) : α :=
  match d with
  | .bf16 => narrowBinary M p .bf16 .sub (M.literal p .bf16 0) a
  | .fp16 => narrowBinary M p .fp16 .sub (M.literal p .fp16 0) a
  | d => M.binary p d .sub (M.literal p d 0) a

/-- `tl.maximum` at a floating type. At bf16 and fp16 it is the fp32 maximum
between two casts. Triton gives the maximum of two bf16 values the type fp32,
and the source language does the same, so the bf16 case does not arise from
source; it is defined for completeness. -/
def floatMaximum {α : Type} (M : Algebra α) (p : Option ComputeDType) : FloatDType → α → α → α
  | .bf16 => narrowBinary M p .bf16 .max
  | .fp16 => narrowBinary M p .fp16 .max
  | d => M.binary p d .max

/-- `tl.minimum` at a floating type. At bf16 and fp16 it is the fp32 minimum
between two casts. As for `floatMaximum`, the bf16 case does not arise from
source. -/
def floatMinimum {α : Type} (M : Algebra α) (p : Option ComputeDType) :
    FloatDType → Option (α → α → α)
  | .bf16 => (M.minimum p .real).map fun least a b =>
      M.cast p .real .bf16 (least (widenNarrow M p .bf16 a) (widenNarrow M p .bf16 b))
  | .fp16 => (M.minimum p .real).map fun least a b =>
      M.cast p .real .fp16 (least (widenNarrow M p .fp16 a) (widenNarrow M p .fp16 b))
  | d => M.minimum p d

def bop {A B C : Type} (f : A → B → C)
    (bc : Broadcast a b out) (va : TileIndex a → A) (vb : TileIndex b → B) : TileIndex out → C :=
  fun i => f (va (bc.leftIndex i)) (vb (bc.rightIndex i))

/-- Exact address/control arithmetic, following the algorithm interpreter's
`Nat.div` / `Int.div` convention (also for zero divisors). These operations do
not use the opaque floating backend or require a numerical assumption. -/
def integralFloorDiv {α : Type} : {dtype : TileDType} → IntegralDType dtype →
    Value α dtype → Value α dtype → Value α dtype
  | _, .nat => (· / ·)
  | _, .int => (· / ·)

/-- Remainder uses the same discrete convention as the algorithm interpreter. -/
def integralMod {α : Type} : {dtype : TileDType} → IntegralDType dtype →
    Value α dtype → Value α dtype → Value α dtype
  | _, .nat => (· % ·)
  | _, .int => (· % ·)

def natLt {α : Type} : {dtype : TileDType} → ComparableDType dtype →
    Option (Value α dtype → Value α dtype → Bool)
  | _, .nat => some (fun a b => decide (a < b))
  | _, _ => none

def natLe {α : Type} : {dtype : TileDType} → ComparableDType dtype →
    Option (Value α dtype → Value α dtype → Bool)
  | _, .nat => some (fun a b => decide (a ≤ b))
  | _, _ => none

def numericLt {α : Type} (M : Algebra α) (p : Option ComputeDType) :
    {dtype : TileDType} → ComparableDType dtype → Option (Value α dtype → Value α dtype → Bool)
  | _, .real => M.compareLt p .real
  | _, .fp32 => M.compareLt p .fp32
  | _, .fp16 => narrowCompare M p .fp16 (M.compareLt p .real)
  | _, .bf16 => narrowCompare M p .bf16 (M.compareLt p .real)
  | _, .f8e4 => M.compareLt p .f8e4
  | _, .f8e5 => M.compareLt p .f8e5
  | _, .int => some (fun a b => decide (a < b))
  | _, h => natLt h

def numericLe {α : Type} (M : Algebra α) (p : Option ComputeDType) :
    {dtype : TileDType} → ComparableDType dtype → Option (Value α dtype → Value α dtype → Bool)
  | _, .real => M.compareLe p .real
  | _, .fp32 => M.compareLe p .fp32
  | _, .fp16 => narrowCompare M p .fp16 (M.compareLe p .real)
  | _, .bf16 => narrowCompare M p .bf16 (M.compareLe p .real)
  | _, .f8e4 => M.compareLe p .f8e4
  | _, .f8e5 => M.compareLe p .f8e5
  | _, .int => some (fun a b => decide (a ≤ b))
  | _, h => natLe h

/-- Equality stays an explicit backend operation. In particular, it is not
inferred from two ordered comparisons, which would mishandle NaN. -/
def numericEq {α : Type} (M : Algebra α) (p : Option ComputeDType) :
    {dtype : TileDType} → ComparableDType dtype → Option (Value α dtype → Value α dtype → Bool)
  | _, .real => M.compareEq p .real
  | _, .fp32 => M.compareEq p .fp32
  | _, .fp16 => narrowCompare M p .fp16 (M.compareEq p .real)
  | _, .bf16 => narrowCompare M p .bf16 (M.compareEq p .real)
  | _, .f8e4 => M.compareEq p .f8e4
  | _, .f8e5 => M.compareEq p .f8e5
  | _, .nat => some (fun a b => decide (a = b))
  | _, .int => some (fun a b => decide (a = b))

@[simp] theorem numericLt_nat {α : Type} (M : Algebra α) (p : Option ComputeDType) :
    numericLt M p .nat = natLt (α := α) .nat := rfl

@[simp] theorem numericLe_nat {α : Type} (M : Algebra α) (p : Option ComputeDType) :
    numericLe M p .nat = natLe (α := α) .nat := rfl

/-- A partial scalar primitive succeeds on a tile exactly when every lane is
in its defined domain. This retains all failure cases, including empty optional
backend support checked before calling it. -/
noncomputable def collectValues? {ι β : Type} (values : ι → Option β) : Option (ι → β) := by
  classical
  exact if h : ∀ i, (values i).isSome then some (fun i => (values i).get (h i)) else none

@[simp] theorem collectValues?_some {ι β : Type} (values : ι → β) :
    collectValues? (fun i => some (values i)) = some values := by
  simp [collectValues?]

set_option maxHeartbeats 1600000 in
mutual
/-- Evaluate the supported expression fragment without any floating laws.
The final failure branch is deliberate: never fall back to the Real evaluator. -/
noncomputable def evalOp {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType) :
    Op dtype shape → State α → Option (Values α dtype shape)
  | .const c, _ => some (fun _ => M.literal p .real c)
  | .constFloat d c, _ => some (fun _ => ofFloat d (M.literal p d c))
  | .constNat n, _ => some (fun _ => n)
  | .constInt n, _ => some (fun _ => n)
  | .constBool b, _ => some (fun _ => b)
  | .negInf, _ => some (fun _ => M.negInf)
  | .programId a, s => some (fun _ => s.pids a)
  | .numPrograms a, s => some (fun _ => s.numPids a)
  | .ref d sh n, s => s.regs d sh n
  | .arange _, _ => some (fun i => i.1.val)
  | .philox4x32 cfg plan field seed c0 c1 c2 c3, s => do
      let vs ← evalOp M p seed s
      let v0 ← evalOp M p c0 s
      let v1 ← evalOp M p c1 s
      let v2 ← evalOp M p c2 s
      let v3 ← evalOp M p c3 s
      let result ← Random.Direct.evalField cfg plan field (vs PUnit.unit)
        ⟨v0, v1, v2, v3⟩
      return result
  | .uniform32 word, s => do
      let v ← evalOp M p word s
      if Random.Direct.uniformInputsValid v then
        some (fun i => M.fp32Bits ⟨(Random.uniform (BitVec.ofNat 32 (v i))).bits⟩)
      else none
  | .rand cfg seed offsets, s => do
      let vs ← evalOp M p seed s
      let vo ← evalOp M p offsets s
      let seedValue := vs PUnit.unit
      if cfg.inputsValid seedValue vo then
        some (fun i => M.fp32Bits
          ⟨(Random.rand seedValue (vo i) cfg.offsetType.offsetWidth cfg.nRounds).bits⟩)
      else none
  | .randTensor cfg seed offsets, s => do
      let vs ← evalOp M p seed s
      let vo ← evalOp M p offsets s
      if cfg.tensorInputsValid vs vo then
        some (fun i => M.fp32Bits
          ⟨(Random.rand (vs i) (vo i) cfg.offsetType.offsetWidth cfg.nRounds).bits⟩)
      else none
  | .broadcast e _, s | .full _ e, s => do
      let v ← evalOp M p e s
      return fun _ => v PUnit.unit
  | .withPrecision _ precision e, s =>
      evalOp M (some (match precision with | .fp32 => .fp32 | .fp64 => .fp64)) e s
  | .castFloat src dst e, s => do
      let v ← evalOp M p e s
      return fun i => ofFloat dst (M.cast p src dst (toFloat src (v i)))
  | .castFloatTowardZero src dst e, s => do
      let convert ← M.castTowardZero p src dst
      let v ← evalOp M p e s
      return fun i => ofFloat dst (convert (toFloat src (v i)))
  | .decodeFloat8E5 dst e, s => do
      let decode ← M.float8E5Bits
      let v ← evalOp M p e s
      if (TileShape.allIndices shape).all (fun i => Float8E5Bits.isInt8 (v i)) then
        some (fun i => ofFloat dst (decode dst (Float8E5Bits.ofInt (v i))))
      else none
  | .negFloat dtype e, s => do
      let v ← evalOp M p e s
      return fun i => ofFloat dtype (floatNegate M p dtype (toFloat dtype (v i)))
  | .absFloat dtype e, s => do
      let v ← evalOp M p e s
      return fun i => ofFloat dtype (M.unary p (.abs dtype) (toFloat dtype (v i)))
  | .floatToInt precision src width e, s => do
      let convert ← M.floatToInt precision src width
      let sourceContext := match precision with
        | none => p
        | some .fp32 => some ComputeDType.fp32
        | some .fp64 => some ComputeDType.fp64
      let v ← evalOp M sourceContext e s
      return fun i => s.toSignedInt width convert i (toFloat src (v i))
  | .floatToNat precision src width e, s => do
      let convert ← M.floatToNat precision src width
      let sourceContext := match precision with
        | none => p
        | some .fp32 => some ComputeDType.fp32
        | some .fp64 => some ComputeDType.fp64
      let v ← evalOp M sourceContext e s
      return fun i => s.toUnsignedInt width convert i (toFloat src (v i))
  | .castNatToInt e, s => do
      let v ← evalOp M p e s
      return fun i => Int.ofNat (v i)
  | .castIntToNat e, s => do
      let v ← evalOp M p e s
      return fun i => (v i).toNat
  | .add d bc a b, s => return bop (numeric M p .add d) bc (← evalOp M p a s) (← evalOp M p b s)
  | .sub d bc a b, s => return bop (numeric M p .sub d) bc (← evalOp M p a s) (← evalOp M p b s)
  | .mul d bc a b, s => return bop (numeric M p .mul d) bc (← evalOp M p a s) (← evalOp M p b s)
  | .div d bc a b, s => return bop (numeric M p .div d) bc (← evalOp M p a s) (← evalOp M p b s)
  | .exp a, s => return (M.unary p .exp) ∘ (← evalOp M p a s)
  | .libdeviceExp a, s => return (M.unary p .libdeviceExp) ∘ (← evalOp M p a s)
  | .libdeviceLog a, s => return (M.unary p .libdeviceLog) ∘ (← evalOp M p a s)
  | .libdeviceExpm1 a, s => return (M.unary p .libdeviceExpm1) ∘ (← evalOp M p a s)
  | .libdeviceTanh a, s => return (M.unary p .libdeviceTanh) ∘ (← evalOp M p a s)
  | .libdeviceLog1p a, s => return (M.unary p .libdeviceLog1p) ∘ (← evalOp M p a s)
  | .exp2 a, s => return (M.unary p .exp2) ∘ (← evalOp M p a s)
  | .log a, s => return (M.unary p .log) ∘ (← evalOp M p a s)
  | .log2 a, s => return (M.unary p .log2) ∘ (← evalOp M p a s)
  | .sigmoid a, s => return (M.unary p .sigmoid) ∘ (← evalOp M p a s)
  | .sqrt a, s => return (M.unary p .sqrt) ∘ (← evalOp M p a s)
  | .sqrtRN a, s => do
      let f ← M.sqrtRN
      return f ∘ (← evalOp M p a s)
  | .rsqrt a, s => return (M.unary p .rsqrt) ∘ (← evalOp M p a s)
  | .libdeviceRsqrt a, s => return (M.unary p .libdeviceRsqrt) ∘ (← evalOp M p a s)
  | .tanh a, s => return (M.unary p .tanh) ∘ (← evalOp M p a s)
  | .sin a, s => return (M.unary p .sin) ∘ (← evalOp M p a s)
  | .cos a, s => return (M.unary p .cos) ∘ (← evalOp M p a s)
  | .tan a, s => return (M.unary p .tan) ∘ (← evalOp M p a s)
  | .atan a, s => return (M.unary p .atan) ∘ (← evalOp M p a s)
  | .cosh a, s => return (M.unary p .cosh) ∘ (← evalOp M p a s)
  | .sinh a, s => return (M.unary p .sinh) ∘ (← evalOp M p a s)
  | .erf a, s => return (M.unary p .erf) ∘ (← evalOp M p a s)
  | .minPosInf a, s => return (M.unary p .minPosInf) ∘ (← evalOp M p a s)
  | .max2 bc a b, s => return bop (M.binary p .real .max) bc (← evalOp M p a s) (← evalOp M p b s)
  | .maximumFloat dtype bc a b, s =>
      return bop (fun x y => ofFloat dtype (floatMaximum M p dtype
        (toFloat dtype x) (toFloat dtype y))) bc (← evalOp M p a s) (← evalOp M p b s)
  | .minimumFloat dtype bc a b, s => do
      let minimum ← floatMinimum M p dtype
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return bop (fun x y => ofFloat dtype
        (minimum (toFloat dtype x) (toFloat dtype y))) bc va vb
  | .pow bc a b, s => return bop (M.binary p .real .pow) bc (← evalOp M p a s) (← evalOp M p b s)
  | .libdevicePowi bc a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      let powi ← M.libdevicePowi p
      if Int32Bits.valuesValid vb then some (bop powi bc va vb) else none
  | .natToReal e, s => do
      let v ← evalOp M p e s
      return fun i => M.fromNat p (v i)
  | .intToReal e, s => do
      let v ← evalOp M p e s
      return fun i => M.fromInt p (v i)
  | .boolAnd bc a b, s => return bop (· && ·) bc (← evalOp M p a s) (← evalOp M p b s)
  | .boolOr bc a b, s => return bop (· || ·) bc (← evalOp M p a s) (← evalOp M p b s)
  | .boolNot a, s => do
      let v ← evalOp M p a s
      return fun i => !(v i)
  | .lt h bc a b, s => do
      let f ← numericLt M p h
      return bop f bc (← evalOp M p a s) (← evalOp M p b s)
  | .gt h bc a b, s => do
      let f ← numericLt M p h
      return bop (fun a b => f b a) bc (← evalOp M p a s) (← evalOp M p b s)
  | .eq h bc a b, s => do
      let f ← numericEq M p h
      return bop f bc (← evalOp M p a s) (← evalOp M p b s)
  | .ne h bc a b, s => do
      let f ← numericEq M p h
      return bop (fun a b => !(f a b)) bc (← evalOp M p a s) (← evalOp M p b s)
  | .le h bc a b, s => do
      let f ← numericLe M p h
      return bop f bc (← evalOp M p a s) (← evalOp M p b s)
  | .ge h bc a b, s => do
      let f ← numericLe M p h
      return bop (fun a b => f b a) bc (← evalOp M p a s) (← evalOp M p b s)
  | .ptrBase r, _ => some (fun _ => (Region.cast r, 0))
  | .ptrAdd bc a b, s => return bop (fun (a : RegionName × Int) (b : Nat) => (a.1, a.2 + (b : Int))) bc (← evalOp M p a s) (← evalOp M p b s)
  | .ptrAddInt bc a b, s => return bop (fun (a : RegionName × Int) (b : Int) => (a.1, a.2 + b)) bc (← evalOp M p a s) (← evalOp M p b s)
  | .where c a b, s => do
      let vc ← evalOp M p c s
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return fun i => if vc i then va i else vb i
  | .ite c a b, s => do
      let vc ← evalOp M p c s
      if vc PUnit.unit then evalOp M p a s else evalOp M p b s
  | .natRequire (shape := shape) c a, s => do
      let vc ← evalOp M p c s
      let va ← evalOp M p a s
      if (TileShape.allIndices shape).all (fun i => vc i) then some va else none
  | .intRequire (shape := shape) c a, s => do
      let vc ← evalOp M p c s
      let va ← evalOp M p a s
      if (TileShape.allIndices shape).all (fun i => vc i) then some va else none
  | .natFit c a, s =>
      match M.int with
      | .exact =>
          if c.ty.signed || c.kind == .undefined then evalOp M p a s
          else do
            let va ← evalOp M p a s
            return fun i => va i % 2 ^ c.ty.width
      | m => do
          let va ← evalOp M p a s
          c.fitNatAll m va
  | .intFit c a, s =>
      match M.int with
      | .exact =>
          if c.ty.signed || c.kind == .undefined then evalOp M p a s
          else do
            let va ← evalOp M p a s
            return fun i => va i % 2 ^ c.ty.width
      | m => do
          let va ← evalOp M p a s
          c.fitAll m va
  | .load d (.blockPtr ptr checkedAxes) mask padding, s => do
      let ptrs ← evalOp M p ptr s
      let lanesResult : Option (TileIndex _ → Bool) := match mask with
        | .none => some (fun _ => Bool.true)
        | .mask m | .maskOther m _ => evalOp M p m s
      let lanes ← lanesResult
      let _ ← (if (TileShape.allIndices _).all (fun i =>
          !(lanes i && (ptrs i).inBounds (TileShape.indexToList _ i) checkedAxes) ||
            decide (0 ≤ (ptrs i).address (TileShape.indexToList _ i))) then some ()
        else none : Option Unit)
      let read := fun i =>
        let bp := ptrs i
        let ix := TileShape.indexToList _ i
        if bp.inBounds ix checkedAxes then
          (s.mem bp.region (bp.address ix).toNat).read d
        else match padding with
          | .zero => boundaryZero M p d
          | .unspecified => s.undef d bp.region (bp.address ix)
          | .unspecifiedInt type => s.unspecified d bp.region (bp.address ix) (some type)
          | .nan => boundaryNaN M p d (s.undef d bp.region (bp.address ix))
      match mask with
      | .none => return read
      | .mask cond => do
          let active ← evalOp M p cond s
          return fun i =>
            let bp := ptrs i
            let ix := TileShape.indexToList _ i
            if active i then read i
            else if bp.inBounds ix checkedAxes then
              s.unspecified d bp.region (bp.address ix) padding.intType?
            else match padding with
              | .zero => boundaryZero M p d
              | .unspecified => s.undef d bp.region (bp.address ix)
              | .unspecifiedInt type => s.unspecified d bp.region (bp.address ix) (some type)
              | .nan => boundaryNaN M p d (s.undef d bp.region (bp.address ix))
      | .maskOther cond other => do
          let active ← evalOp M p cond s
          let fallback ← evalOp M p other s
          return fun i => if active i then read i else fallback i
  | .load d mem mask padding, s => do
      let addressResult : Option (TileIndex _ → RegionName × Nat) := match mem with
        | .region r off => (evalOp M p off s).map (fun offsets i => (Region.cast r, offsets i))
        | .ptr e => (evalOp M p e s).bind fun ptrs =>
            (match mask with
              | .none => some (fun _ => Bool.true)
              | .mask m | .maskOther m _ => evalOp M p m s : Option (TileIndex _ → Bool)).bind fun lanes =>
            if (TileShape.allIndices _).all (fun i => !lanes i || decide (0 ≤ (ptrs i).2)) then
              some (fun i => ((ptrs i).1, (ptrs i).2.toNat))
            else none
        | .blockPtr .. => none
      let addresses ← addressResult
      let activeResult : Option (TileIndex _ → Bool) := match mask with
        | .none => some (fun _ => Bool.true)
        | .mask e | .maskOther e _ => evalOp M p e s
      let active ← activeResult
      let otherResult : Option (Values α d _) := match mask with
        | .maskOther _ e => evalOp M p e s
        | .none => some (fun i => s.undef d (addresses i).1 (addresses i).2)
        | .mask _ => match mem with
            | .region r off => (signedLanes M p off s).map fun signed i =>
                s.unspecified d (Region.cast r)
                  (match signed with | some z => z i | none => ((addresses i).2 : Int))
                  padding.intType?
            | .ptr e => (evalOp M p e s).map fun ptrs i =>
                s.unspecified d (ptrs i).1 (ptrs i).2 padding.intType?
            | .blockPtr .. => none
      let other ← otherResult
      return fun i => if active i then (s.mem (addresses i).1 (addresses i).2).read d else other i
  | .reduceMin axis keepDims e, s => do
      let v ← evalOp M p e s
      if 0 < TileShape.axisDim _ axis then
        M.reduceMin p axis keepDims v
      else none
  | .reduceMax axis keepDims e, s => do
      let v ← evalOp M p e s
      if 0 < TileShape.axisDim _ axis then
        return M.reduceMax p axis keepDims v
      else none
  | .reduceSum axis keepDims e, s => do
      let v ← evalOp M p e s
      return M.reduceSum p axis keepDims v
  | .reduceSumBool axis keepDims e, s => do
      let v ← evalOp M p e s
      return TileShape.discreteBoolSum axis keepDims v
  | .reduceBitNat bitOp axis keepDims e, s => do
      let v ← evalOp M p e s
      return TileShape.discreteBitFold bitOp.eval axis keepDims v
  | .reduceSumTyped dtype axis keepDims e, s => do
      M.reduceSumTyped p dtype axis keepDims (← evalOp M p e s)
  | .reduceMaxTyped dtype axis keepDims e, s => do
      let v ← evalOp M p e s
      if 0 < TileShape.axisDim _ axis then
        M.reduceMaxTyped p dtype axis keepDims v
      else none
  | .castRealToInt8 .., _ => none
  | .divRN bc a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      let f ← M.divRN
      pure (bop f bc va vb)
  | .floorDiv h bc a b, s =>
      return bop (integralFloorDiv h) bc (← evalOp M p a s) (← evalOp M p b s)
  | .mod h bc a b, s =>
      return bop (integralMod h) bc (← evalOp M p a s) (← evalOp M p b s)
  | .bitAnd bc a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return bop (· &&& ·) bc va vb
  | .bitOr bc a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return bop (· ||| ·) bc va vb
  | .bitXor bc a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return bop (· ^^^ ·) bc va vb
  | .shiftLeft bc a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return bop (· <<< ·) bc va vb
  | .shiftIn t left bc a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return fun i => s.shiftLane t left i (va (bc.leftIndex i)) (vb (bc.rightIndex i))
  | .shiftRight bc a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return bop (· >>> ·) bc va vb
  | .reduceMaxNat axis keepDims e, s => do
      let v ← evalOp M p e s
      TileShape.discreteMaximum axis keepDims v
  | .reduceMaxInt axis keepDims e, s => do
      let v ← evalOp M p e s
      TileShape.discreteMaximum axis keepDims v
  | .reduceSumInt axis keepDims e, s => do
      let v ← evalOp M p e s
      TileShape.discreteSum axis keepDims v
  | .scan op axis direction e, s => do
      M.scan p op axis direction (← evalOp M p e s)
  | .argMax axis e, s => do
      let v ← evalOp M p e s
      if TileShape.axisDim _ axis = 0 then none else (M.indexedMax p .real axis v).map Prod.snd
  | .argMaxInt axis e, s => do
      let v ← evalOp M p e s
      return TileShape.discreteIntArgMax axis v
  | .argMaxTyped dtype axis e precision, s => do
      let actual := match precision with
        | some .fp32 => some ComputeDType.fp32
        | some .fp64 => some ComputeDType.fp64
        | none => p
      let v ← evalOp M actual e s
      if TileShape.axisDim _ axis = 0 then none else (M.indexedMax actual dtype axis v).map Prod.snd
  | .indexedMaxValue dtype axis e, s => do
      let v ← evalOp M p e s
      if TileShape.axisDim _ axis = 0 then none else (M.indexedMax p dtype axis v).map Prod.fst
  | .argMin .., _ => none
  | .sort .., _ => none
  | .bitonicMerge .., _ => none
  | .scanInt op axis direction e, s => do
      let v ← evalOp M p e s
      return (Tile.scanInt op axis direction ⟨v⟩).data
  | .sortInt axis e, s => do
      let v ← evalOp M p e s
      return (Tile.sortAxisInt axis ⟨v⟩).data
  | .bitonicMergeInt descending axis e, s => do
      let v ← evalOp M p e s
      return (Tile.bitonicMergeAxisInt descending axis ⟨v⟩).data
  | .dot (options := options) a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      if options = {} then M.dot p va vb else M.dotWithOptions p options va vb
  | .dotTyped left right out a b options, s => do
      M.dotTyped p left right out options (← evalOp M p a s) (← evalOp M p b s)
  | .dotAcc left right out a b acc options, s => do
      M.dotAcc p left right out options
        (← evalOp M p a s) (← evalOp M p b s) (← evalOp M p acc s)
  | .dotInt a b options, s => do
      let v ← M.integerDot options (← evalOp M p a s) (← evalOp M p b s)
      -- An int32 result that wraps, unchecked even with `debug=True`.
      match M.int with
      | .exact => some v
      | m => (⟨IntType.i32, FitKind.wraps⟩ : IntCheck).fitAll m v
  | .transpose (batch := batch) a, s => do
      return transposeValues batch (← evalOp M p a s)
  | .reshape (shape := input) output e, s => do
      let v ← evalOp M p e s
      if h : TileShape.product input = TileShape.product output then
        some (fun i => v (TileShape.reshapeIndex h i))
      else none
  | .remap _ map a, s => do
      let v ← evalOp M p a s
      return fun i => v (map i)
  | .join (shape := shape) a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      return fun i =>
        let parts := TileShape.splitLastIndex shape i
        if parts.2.val = 0 then va parts.1 else vb parts.1
  | .gather (dtype := dtype) outSh f a b, s => do
      let va ← evalOp M p a s
      let vb ← evalOp M p b s
      if (TileShape.allIndices outSh).all (fun i => (f i (vb i)).isSome) then
        some (fun i =>
          match f i (vb i) with
          | some j => va j
          | none => defaultValue dtype)
      else none
  | .split (shape := shape) side a, s => do
      let v ← evalOp M p a s
      return fun i => v (TileShape.appendAxisIndex shape i side)
  | .expandDim (shape := shape) axis a, s => do
      let v ← evalOp M p a s
      return fun i => v (TileShape.dropInsertedIndex shape axis 1 i)
  | .ptrSub bc a b, s =>
      return bop (fun (a : RegionName × Int) (b : Nat) => (a.1, a.2 - (b : Int))) bc
        (← evalOp M p a s) (← evalOp M p b s)
  | .makeBlockPtr region base parent block strides offsets, _ =>
      some (fun _ => ⟨Region.cast region, (base : Int), parent, block,
        strides.map (Nat.cast : Nat → Int), offsets.map (Nat.cast : Nat → Int)⟩)
  | .makeBlockPtrDyn region base parent block strides offsets, s => do
      let base ← evalOp M p base s
      return fun _ => ⟨region, (base PUnit.unit : Int), parent, block,
        strides.map (Nat.cast : Nat → Int), offsets.map (Nat.cast : Nat → Int)⟩
  | .makeBlockPtrDynOffsets region base parent block strides offsets, s => do
      let base ← evalOp M p base s
      let offsets ← evalOffsets M p offsets s
      return fun _ => ⟨region, (base PUnit.unit : Int), parent, block,
        strides.map (Nat.cast : Nat → Int), offsets.map (Nat.cast : Nat → Int)⟩
  | .makeBlockPtrDynMetadata region base parent block strides offsets, s => do
      let base ← evalOp M p base s
      let strides ← evalDeltas M p strides s
      let offsets ← evalDeltas M p offsets s
      return fun _ => ⟨region,base PUnit.unit,parent,block,strides,offsets⟩
  | .makeBlockPtrDynShape region base parent block strides offsets, s => do
      let base ← evalOp M p base s
      let parent ← evalDeltas M p parent s
      let strides ← evalDeltas M p strides s
      let offsets ← evalDeltas M p offsets s
      return fun _ => ⟨region,base PUnit.unit,parent.map Int.toNat,block,strides,offsets⟩
  | .advanceBlockPtr ptr deltas, s => do
      let ptrs ← evalOp M p ptr s
      return fun i => (ptrs i).advance deltas
  | .advanceBlockPtrDyn ptr deltas, s => do
      let ptrs ← evalOp M p ptr s
      let ds ← evalDeltas M p deltas s
      return fun i => (ptrs i).advance ds
termination_by structural e _ => e

/-- The signed lanes of a natural offset made from an integer, as
`Op.signedOffset?` finds it; `none` inside for any other offset. -/
noncomputable def signedLanes {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType) :
    Op dtype shape → State α → Option (Option (TileIndex shape → Int))
  | .natRequire _ offset, s => signedLanes M p offset s
  | .castIntToNat offset, s => (evalOp M p offset s).map some
  | .add .nat bc (.constNat base) offset, s => (signedLanes M p offset s).map fun z =>
      z.map fun z i => (base : Int) + z (bc.rightIndex i)
  | _, _ => some none
termination_by structural e _ => e

/-- Evaluate dynamic coordinate expressions, failing if any is unavailable. -/
noncomputable def evalOffsets {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) : List (Op .nat []) → State α → Option (List Nat)
  | [], _ => some []
  | e :: rest, s => do
      let v ← evalOp M p e s
      let vs ← evalOffsets M p rest s
      return v PUnit.unit :: vs
termination_by structural es _ => es

/-- Signed dynamic advance coordinates, preserving missing-register failure. -/
noncomputable def evalDeltas {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) : List (Op .int []) → State α → Option (List Int)
  | [], _ => some []
  | e :: rest, s => do
      let v ← evalOp M p e s
      let vs ← evalDeltas M p rest s
      return v PUnit.unit :: vs
termination_by structural es _ => es
end

attribute [simp] signedLanes

/-- `signedLanes` reads the integer that `Op.signedOffset?` finds. -/
theorem signedLanes_eq {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    {dtype : TileDType} {shape : TileShape} (offset : Op dtype shape) (s : State α) :
    signedLanes M p offset s = match offset.signedOffset? with
      | some z => (evalOp M p z.op s).map fun v => some fun i => (z.base : Int) + v (z.lane i)
      | none => some none := by
  fun_induction Op.signedOffset? offset with
  | case1 _ c offset ih =>
      rw [signedLanes, ih]
      cases offset.signedOffset? <;> rfl
  | case2 _ offset => simp [signedLanes]
  | case3 _ _ bc base offset ih =>
      rw [signedLanes, ih]
      cases offset.signedOffset? <;> simp [Function.comp_def, add_assoc]
  | case4 _ _ offset h1 h2 h3 =>
      exact signedLanes.eq_4 M p offset s h1 h2 fun b bc base offset => h3 b base offset bc

-- Materialize the dependent unfold theorem in its defining module. Imported
-- lazy equation generation uses Lean's default heartbeat limit instead of the
-- evaluator's declaration options.
set_option maxHeartbeats 1600000 in
abbrev evalOp_unfold := @evalOp.eq_def

noncomputable def evalComputeOp {α : Type} [Inhabited α] (M : Algebra α) :
    ComputeOp dtype shape → State α → Option (Values α dtype.eraseDType shape)
  | .alg d e, s => evalOp M (some d) e s
  | .const (dtype := .fp64) _, _ => none
  | .const (dtype := .fp32) c, _ => some (fun _ => M.fp32Bits c)
  | .const (dtype := .int32) c, _ => some (fun _ => c.toInt)
  | .const (dtype := .uint32) c, _ => some (fun _ => c.toNat)
  | .full _ e, s => do
      let v ← evalComputeOp M e s
      return fun _ => v PUnit.unit
  | .load .fp64 .., _ => none
  | .load .fp32 mem mask padding, s => do
      let v ← evalOp M (some .fp32) (.load .real mem mask padding) s
      return fun i => M.fp32Load (v i)
  | .load .int32 mem mask padding, s => evalOp M (some .int32) (.load .int mem mask padding) s
  | .load .uint32 mem mask padding, s => evalOp M (some .uint32) (.load .nat mem mask padding) s
  | .bitcast .int32 .fp32 _ e, s => do
      let v ← evalComputeOp M e s
      return fun i => M.fp32Bits ⟨BitVec.ofInt 32 (v i)⟩
  | .bitcast .uint32 .fp32 _ e, s => do
      let v ← evalComputeOp M e s
      return fun i => M.fp32Bits ⟨BitVec.ofNat 32 (v i)⟩
  | .bitcast .., _ => none

noncomputable def evalExpr {α : Type} [Inhabited α] (M : Algebra α) :
    ComputeExpr dtype shape → State α → Option (Values α dtype shape)
  | .alg e, s => evalOp M none e s
  | .compute e, s => evalComputeOp M e s
  | .isFinite precision e, s => do
      let values ← evalExpr M e s
      let classify ← M.isFinite precision
      return fun i => classify (values i)
  | .fma precision bcAB bcC a b c, s => do
      let fused ← M.fma precision
      let av ← evalExpr M a s
      let bv ← evalExpr M b s
      let cv ← evalExpr M c s
      return fun i => fused
        (av (bcAB.leftIndex (bcC.leftIndex i)))
        (bv (bcAB.rightIndex (bcC.leftIndex i)))
        (cv (bcC.rightIndex i))
  | .fmaTyped dtype bcAB bcC a b c, s => do
      let fused ← M.fmaTyped dtype
      let av ← evalExpr M a s
      let bv ← evalExpr M b s
      let cv ← evalExpr M c s
      return fun i => ofFloat dtype (fused
        (toFloat dtype (av (bcAB.leftIndex (bcC.leftIndex i))))
        (toFloat dtype (bv (bcAB.rightIndex (bcC.leftIndex i))))
        (toFloat dtype (cv (bcC.rightIndex i))))
  | .opaque _, _ => none
  | .llrint _, _ => none
termination_by structural e _ => e

/-- The address and mask are evaluated before writes, as in the operational
semantics. Each active lane copies its already typed value into memory. -/
noncomputable def store {α : Type} [Inhabited α] (M : Algebra α)
    (mem : MemAccess dtype shape) (mask : MaskOpt dtype shape)
    (values : Values α dtype shape) (s : State α) : Option (State α) :=
  match mem with
  | .blockPtr ptr checkedAxes => do
      let ptrs ← evalOp M none ptr s
      let activeResult : Option (TileIndex shape → Bool) := match mask with
        | .none => some (fun _ => Bool.true)
        | .mask e | .maskOther e _ => evalOp M none e s
      let active ← activeResult
      let _ ← (if (TileShape.allIndices _).all (fun i =>
          !(active i && (ptrs i).inBounds (TileShape.indexToList _ i) checkedAxes) ||
            decide (0 ≤ (ptrs i).address (TileShape.indexToList _ i))) then some ()
        else none : Option Unit)
      return (TileShape.allIndices shape).foldl (fun t i =>
        let bp := ptrs i
        let ix := TileShape.indexToList shape i
        if active i && bp.inBounds ix checkedAxes then
          t.write bp.region (bp.address ix).toNat (.mk dtype (values i))
        else t) s
  | _ => do
  let addressResult : Option (TileIndex shape → RegionName × Nat) := match mem with
    | .region r off => (evalOp M none off s).map (fun offsets i => (Region.cast r, offsets i))
    | .ptr e => (evalOp M none e s).bind fun ptrs =>
        (match mask with
          | .none => some (fun _ => Bool.true)
          | .mask m | .maskOther m _ => evalOp M none m s : Option (TileIndex _ → Bool)).bind fun lanes =>
        if (TileShape.allIndices _).all (fun i => !lanes i || decide (0 ≤ (ptrs i).2)) then
          some (fun i => ((ptrs i).1, (ptrs i).2.toNat))
        else none
    | .blockPtr .. => none
  let addresses ← addressResult
  let activeResult : Option (TileIndex shape → Bool) := match mask with
    | .none => some (fun _ => Bool.true)
    | .mask e | .maskOther e _ => evalOp M none e s
  let active ← activeResult
  return (TileShape.allIndices shape).foldl (fun t i =>
    if active i then t.write (addresses i).1 (addresses i).2 (.mk dtype (values i)) else t) s

def atomicAddition {α : Type} (M : Algebra α) :
    {dtype : TileDType} → NumericDType dtype → Option (Value α dtype → Value α dtype → Value α dtype)
  | _, .real => M.atomicAdd .real
  | _, .fp32 => M.atomicAdd .fp32
  | _, .fp16 => M.atomicAdd .fp16
  | _, .bf16 => M.atomicAdd .bf16
  | _, .f8e4 => M.atomicAdd .f8e4
  | _, .f8e5 => M.atomicAdd .f8e5
  | _, .nat => some (· + ·)
  | _, .int => some (· + ·)

/-- The address each lane of an atomic writes, and `none` for a lane it leaves
alone. -/
noncomputable def atomicLanes {α : Type} [Inhabited α] (M : Algebra α)
    (mem : MemAccess dtype shape) (mask : MaskOpt dtype shape) (s : State α) :
    Option (TileIndex shape → Option (RegionName × Nat)) :=
  match mem with
  | .blockPtr ptr checkedAxes => do
      let ptrs ← evalOp M none ptr s
      let activeResult : Option (TileIndex shape → Bool) := match mask with
        | .none => some (fun _ => Bool.true)
        | .mask e | .maskOther e _ => evalOp M none e s
      let active ← activeResult
      let _ ← (if (TileShape.allIndices _).all (fun i =>
          !(active i && (ptrs i).inBounds (TileShape.indexToList _ i) checkedAxes) ||
            decide (0 ≤ (ptrs i).address (TileShape.indexToList _ i))) then some ()
        else none : Option Unit)
      return fun i =>
        let bp := ptrs i
        let ix := TileShape.indexToList shape i
        if active i && bp.inBounds ix checkedAxes then some (bp.region, (bp.address ix).toNat)
        else none
  | _ => do
      let addressResult : Option (TileIndex shape → RegionName × Nat) := match mem with
        | .region r off => (evalOp M none off s).map (fun offsets i => (Region.cast r, offsets i))
        | .ptr e => (evalOp M none e s).bind fun ptrs =>
            (match mask with
              | .none => some (fun _ => Bool.true)
              | .mask m | .maskOther m _ => evalOp M none m s : Option (TileIndex _ → Bool)).bind fun lanes =>
            if (TileShape.allIndices _).all (fun i => !lanes i || decide (0 ≤ (ptrs i).2)) then
              some (fun i => ((ptrs i).1, (ptrs i).2.toNat))
            else none
        | .blockPtr .. => none
      let addresses ← addressResult
      let activeResult : Option (TileIndex shape → Bool) := match mask with
        | .none => some (fun _ => Bool.true)
        | .mask e | .maskOther e _ => evalOp M none e s
      let active ← activeResult
      return fun i => if active i then some (addresses i) else none

/-- How a machine mode reads an atomic sum of integers, as
`IntMode.atomicFit?` does in `execR`: the hardware add keeps the low bits,
unchecked even with `debug=True`. `none` where the sum is read exactly. -/
def atomicFit? {α : Type} (m : IntMode) (w : Option IntCheck) :
    (dtype : TileDType) → Option (Value α dtype → Option (Value α dtype))
  | .int => match m, w with
      | .exact, _ | _, none => none
      | m, some c => some fun v => IntCheck.fit m { c with kind := .wraps } v
  | .nat => match m, w with
      | .exact, _ | _, none => none
      | m, some c => some fun v => IntCheck.fitNat m { c with kind := .wraps } v
  | _ => none

/-- One program's masked read-modify-write fold. Each lane reads the state
left by the preceding lane, including repeated addresses. Floating atomic
addition is its own opaque backend, selected by storage dtype. There is no
commutation, reassociation or connection to ordinary floating addition. `width` is the Triton type of an integer
element, which a machine mode needs. -/
noncomputable def atomicAdd {α : Type} [Inhabited α] (M : Algebra α)
    (nd : NumericDType dtype) (mem : MemAccess dtype shape) (mask : MaskOpt dtype shape)
    (values : Values α dtype shape) (s : State α) (width : Option IntCheck := none) :
    Option (State α) := do
  let combine ← atomicAddition M nd
  let lanes ← atomicLanes M mem mask s
  match atomicFit? (α := α) M.int width dtype with
  | none =>
      return (TileShape.allIndices shape).foldl (fun t i =>
        match lanes i with
        | some p => t.write p.1 p.2 (.mk dtype (combine ((t.mem p.1 p.2).read dtype) (values i)))
        | none => t) s
  | some fit =>
      (TileShape.allIndices shape).foldlM (fun t i =>
        match lanes i with
        | some p => (fit (combine ((t.mem p.1 p.2).read dtype) (values i))).map fun v =>
            t.write p.1 p.2 (.mk dtype v)
        | none => some t) s

noncomputable def stepAlg {α : Type} [Inhabited α] (M : Algebra α) :
    Stmt → State α → Option (State α)
  | .assign d sh n e, s => do
      let v ← evalOp M none e s
      return s.setReg n d sh v
  | .store _ _ mem e mask, s => do
      store M mem mask (← evalOp M none e s) s
  | .atomicAdd nd _ mem e mask width, s => do
      atomicAdd M nd mem mask (← evalOp M none e s) s width
  | _, _ => none

mutual

noncomputable def step {α : Type} [Inhabited α] (M : Algebra α) :
    ComputeStmt → State α → Option (State α)
  | .alg st, s => stepAlg M st s
  | .assign d sh n e, s => do
      let v ← evalExpr M e s
      return s.setReg n d sh v
  | .store _ _ mem e mask, s => do
      store M mem mask (← evalExpr M e s) s
  | .atomicAdd nd _ mem e mask width, s => do
      atomicAdd M nd mem mask (← evalExpr M e s) s width
  | .forLoop idx n body, s => loop M idx 0 n body s
  -- In a machine mode a `range` loop has a value only when it ends at its
  -- bound (`IntMode.LoopEnds`); `range(n)` (`forLoop`) always does.
  | .forRange idx start stop stride body, s =>
      if M.int.LoopEnds start stop stride then range M idx start stop stride body s else none
  | .forRangeDyn idx start stop stride body, s => do
      let a ← evalOp M none start s
      let b ← evalOp M none stop s
      let d ← evalOp M none stride s
      if M.int.LoopEnds (a PUnit.unit) (b PUnit.unit) (d PUnit.unit) then
        range M idx (a PUnit.unit) (b PUnit.unit) (d PUnit.unit) body s
      else none
  | .forRangeInt idx start stop stride body, s => do
      let a ← evalOp M none start s
      let b ← evalOp M none stop s
      let d ← evalOp M none stride s
      if M.int.LoopEnds (a PUnit.unit) (b PUnit.unit) (d PUnit.unit) then
        rangeInt M idx (a PUnit.unit) (b PUnit.unit) (d PUnit.unit) body s
      else none
  | .whileLoop cond body, s => firstValue fun n => whileAux M cond body n s
  | .ifThen cond body, s => do
      let c ← evalOp M none cond s
      if c PUnit.unit then run M body s else some s
  | .ifThenElse cond yes no, s => do
      let c ← evalOp M none cond s
      if c PUnit.unit then run M yes s else run M no s
  -- One program executes synchronously in statement order. This precise
  -- intra-program barrier therefore preserves the whole abstract state,
  -- consistently with ComputeStmt.toAlgorithm?. It does not discharge
  -- native convergence or inter-program synchronization obligations.
  -- All async and unknown markers still use the failure fallback below.
  | .effectMarker "tl.debug_barrier", s => some s
  | _, _ => none
termination_by st _ => (sizeOf st, 0)
decreasing_by
  all_goals simp_wf
  all_goals (try omega)
  all_goals (have : 0 < sizeOf idx := by cases idx; simp)
  all_goals omega

noncomputable def run {α : Type} [Inhabited α] (M : Algebra α) :
    List ComputeStmt → State α → Option (State α)
  | [], s => some s
  | st :: rest, s => do run M rest (← step M st s)
termination_by code _ => (sizeOf code, 0)
decreasing_by all_goals (simp_wf; omega)

/-- Counted loops bind the exact natural index before every iteration. The
floating operations inside the body still use the same opaque algebra. -/
noncomputable def loop {α : Type} [Inhabited α] (M : Algebra α)
    (idx : RegName) (start stop : Nat) (body : List ComputeStmt) :
    State α → Option (State α)
  | s => if start < stop then do
      let t ← run M body (s.setReg idx .nat [] (fun _ => start))
      loop M idx (start + 1) stop body t
    else some s
termination_by _ => (sizeOf body + 1, stop - start)
decreasing_by all_goals omega

/-- Range bounds are evaluated once on entry. As in the existing operational
semantics, an empty interval executes no iterations, whatever the stride. A zero
stride has no value otherwise: Triton compiles such a loop and it does not terminate. -/
noncomputable def range {α : Type} [Inhabited α] (M : Algebra α)
    (idx : RegName) (cur stop stride : Nat) (body : List ComputeStmt) :
    State α → Option (State α)
  | s => if cur < stop ∧ stride = 0 then none
    else if cur < stop then do
      let t ← run M body (s.setReg idx .nat [] (fun _ => cur))
      range M idx (cur + stride) stop stride body t
    else some s
termination_by _ => (sizeOf body + 1, stop - cur)
decreasing_by all_goals omega


/-- Signed range indices are never clipped to zero. Bounds and stride remain
fixed throughout execution; only the body changes the program state. -/
noncomputable def rangeInt {α : Type} [Inhabited α] (M : Algebra α)
    (idx : RegName) (cur stop : Int) (stride : Nat) (body : List ComputeStmt) :
    State α → Option (State α)
  | s => if cur < stop ∧ stride = 0 then none
    else if cur < stop then do
      let t ← run M body (s.setReg idx .int [] (fun _ => cur))
      rangeInt M idx (cur + stride) stop stride body t
    else some s
termination_by _ => (sizeOf body + 1, (stop - cur).toNat)
decreasing_by all_goals omega

/-- A `while` loop with at most `fuel` tests of its condition (`stepWhileAux`). -/
noncomputable def whileAux {α : Type} [Inhabited α] (M : Algebra α)
    (cond : Op .bool []) (body : List ComputeStmt) (fuel : Nat) :
    State α → Option (State α)
  | s => match fuel with
    | 0 => none
    | fuel + 1 => do
        let c ← evalOp M none cond s
        if c PUnit.unit then do
          let t ← run M body s
          whileAux M cond body fuel t
        else some s
termination_by _ => (sizeOf body, fuel)
decreasing_by all_goals (first | omega | (simp_wf; omega))

end

/-- One more test allowed does not change a loop that has ended. -/
theorem whileAux_succ {α : Type} [Inhabited α] (M : Algebra α) (cond : Op .bool [])
    (body : List ComputeStmt) : ∀ (n : Nat) (s t : State α),
      whileAux M cond body n s = some t → whileAux M cond body (n + 1) s = some t
  | 0, s, t, h => by simp [whileAux] at h
  | n + 1, s, t, h => by
      rw [whileAux] at h ⊢
      obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp h
      refine Option.bind_eq_some_iff.mpr ⟨c, hc, ?_⟩
      split at h
      · rename_i hb
        rw [ite_eq_left hb]
        obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
        exact Option.bind_eq_some_iff.mpr ⟨u, hu, whileAux_succ M cond body n u t h⟩
      · rename_i hb
        rw [ite_eq_right hb]
        exact h

/-- A `while` loop ends in `t` exactly when it does so within some number of
tests. -/
theorem step_whileLoop {α : Type} [Inhabited α] {M : Algebra α} {cond : Op .bool []}
    {body : List ComputeStmt} {s t : State α} :
    step M (.whileLoop cond body) s = some t ↔ ∃ n, whileAux M cond body n s = some t := by
  unfold step
  exact firstValue_eq_some fun n v h => whileAux_succ M cond body n s v h

/-- A kernel with an invalid tensor shape has no execution, as Triton does
not compile it (`ComputeKernel.ShapesValid`). -/
noncomputable def exec {α : Type} [Inhabited α] (M : Algebra α)
    (k : ComputeKernel) (s : State α) : Option (State α) :=
  shapeGuard k.ShapesValid (run M k.surfaceBody s)

/-- Two programs with the same shape validity and the same statement-level
run have the same execution. Rewrites that keep every tensor shape use this. -/
theorem exec_congr_of_run {α : Type} [Inhabited α] {M : Algebra α} {k k' : ComputeKernel}
    {s : State α} (hv : k.ShapesValid ↔ k'.ShapesValid)
    (hr : run M k.surfaceBody s = run M k'.surfaceBody s) : exec M k s = exec M k' s := by
  unfold exec
  by_cases h : k.ShapesValid
  · rw [shapeGuard_pos h, shapeGuard_pos (hv.mp h), hr]
  · rw [shapeGuard_neg h, shapeGuard_neg (fun h' => h (hv.mpr h'))]

theorem exec_of_shapesValid {α : Type} [Inhabited α] (M : Algebra α) {k : ComputeKernel}
    (h : k.ShapesValid) (s : State α) : exec M k s = run M k.surfaceBody s := by
  unfold exec
  exact shapeGuard_pos h _

theorem run_append {α : Type} [Inhabited α] (M : Algebra α)
    (before after : List ComputeStmt) (s : State α) :
    run M (before ++ after) s = (run M before s).bind (run M after) := by
  induction before generalizing s with
  | nil => simp [run]
  | cons st rest ih =>
    simp only [List.cons_append, run]
    cases step M st s with
    | none => rfl
    | some t => exact ih t

theorem exec_seq_cons {α : Type} [Inhabited α] (M : Algebra α)
    (ins outs : List RegionName) (k : ComputeKernel) (ks : List ComputeKernel) (s : State α) :
    exec M (ComputeKernel.seq ins outs (k :: ks)) s =
      (exec M k s).bind (exec M (ComputeKernel.seq ins outs ks)) := by
  classical
  have hb : (ComputeKernel.seq ins outs (k :: ks)).surfaceBody =
      k.surfaceBody ++ (ComputeKernel.seq ins outs ks).surfaceBody := by
    simp [ComputeKernel.seq, ComputeKernel.surfaceBody]
  unfold exec
  rw [hb, run_append]
  by_cases h1 : k.ShapesValid <;>
    by_cases h2 : (ComputeKernel.seq ins outs ks).ShapesValid <;>
    simp only [ComputeKernel.shapesValid_seq_cons, h1, h2, and_self, and_true, and_false,
      true_and, false_and, shapeGuard_true, shapeGuard_false, Option.bind_none]
  cases run M k.surfaceBody s <;> rfl

theorem exec_seq_nil {α : Type} [Inhabited α] (M : Algebra α)
    (ins outs : List RegionName) (s : State α) :
    exec M (ComputeKernel.seq ins outs []) s = some s := by
  classical
  rw [exec_of_shapesValid M (ComputeKernel.shapesValid_seq_nil ins outs)]
  simp [ComputeKernel.seq, ComputeKernel.surfaceBody, run]

/-- Empty typed maxima fail before invoking the opaque backend. -/
@[simp] theorem evalOp_reduceMaxTyped_empty {α : Type} [Inhabited α]
    (M : Algebra α) (p : Option ComputeDType) (dtype : FloatDType)
    {shape : TileShape} (axis : Fin shape.length) (keepDims : Bool)
    (e : Op dtype.toTileDType shape) (s : State α)
    (h : TileShape.axisDim shape axis = 0) :
    evalOp M p (.reduceMaxTyped dtype axis keepDims e) s = none := by
  cases he : evalOp M p e s <;> simp [evalOp, he, h]

/-- Empty argmax fails before invoking the backend, even if it supplies a value. -/
@[simp] theorem evalOp_argMax_empty {α : Type} [Inhabited α]
    (M : Algebra α) (p : Option ComputeDType) {shape : TileShape}
    (axis : Fin shape.length) (e : Op .real shape) (s : State α)
    (h : TileShape.axisDim shape axis = 0) :
    evalOp M p (.argMax axis e) s = none := by
  cases he : evalOp M p e s <;> simp [evalOp, he, h]

@[simp] theorem evalOp_argMaxTyped_empty {α : Type} [Inhabited α]
    (M : Algebra α) (p : Option ComputeDType) (dtype : FloatDType)
    {shape : TileShape} (axis : Fin shape.length)
    (e : Op dtype.toTileDType shape) (s : State α)
    (h : TileShape.axisDim shape axis = 0) :
    evalOp M p (.argMaxTyped dtype axis e) s = none := by
  cases he : evalOp M p e s <;> simp [evalOp, he, h]

/-! An access at a signed offset has a value only where the offset is not
below zero; under a mask, only on the lanes the mask keeps. -/

open Classical in
@[simp high] theorem evalOp_accessOffset {α : Type} [Inhabited α]
    (M : Algebra α) (p : Option ComputeDType) {shape : TileShape}
    (off : Op .int shape) (s : State α) :
    evalOp M p (Op.accessOffset off) s =
      (evalOp M p off s).bind fun v =>
        if ∀ i, 0 ≤ v i then some (fun i => (v i).toNat) else none := by
  cases h : evalOp M p off s with
  | none => simp [Op.accessOffset, evalOp, h]
  | some v =>
      simp only [Op.accessOffset, evalOp, h, numericLe, bop, IntegerExpr.same_left,
        IntegerExpr.same_right, Option.bind_eq_bind, Option.bind_some, Option.pure_def]
      congr 1
      apply propext
      simp only [List.all_eq_true, decide_eq_true_eq]
      exact ⟨fun hall i => hall i (TileShape.mem_allIndices _ i), fun hv i _ => hv i⟩

open Classical in
@[simp high] theorem evalOp_maskedAccessOffset {α : Type} [Inhabited α]
    (M : Algebra α) (p : Option ComputeDType) {shape : TileShape}
    (mask : Op .bool shape) (off : Op .int shape) (s : State α) :
    evalOp M p (Op.maskedAccessOffset mask off) s =
      (evalOp M p mask s).bind fun m => (evalOp M p off s).bind fun v =>
        if ∀ i, m i = true → 0 ≤ v i then some (fun i => (v i).toNat) else none := by
  cases hm : evalOp M p mask s with
  | none => simp [Op.maskedAccessOffset, evalOp, hm]
  | some m =>
      cases h : evalOp M p off s with
      | none => simp [Op.maskedAccessOffset, evalOp, hm, h]
      | some v =>
          simp only [Op.maskedAccessOffset, evalOp, hm, h, numericLe, bop, IntegerExpr.same_left,
            IntegerExpr.same_right, Option.bind_eq_bind, Option.bind_some, Option.pure_def]
          congr 1
          apply propext
          simp only [List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq]
          constructor
          · intro hall i hi
            rcases hall i (TileShape.mem_allIndices _ i) with hf | hv
            · rw [hi] at hf; cases hf
            · exact hv
          · intro hv i _
            cases hmi : m i with
            | false => exact Or.inl rfl
            | true => exact Or.inr (hv i hmi)

/-! The equations of the evaluator are generated here, so that two modules that
unfold it can be imported together. -/
run_meta
  for f in [``evalOp, ``evalComputeOp, ``evalExpr, ``stepAlg, ``step, ``run, ``loop, ``range,
      ``rangeInt] do
    discard <| Lean.Meta.getEqnsFor? f

end VeriTile.Triton.FP.Structural
