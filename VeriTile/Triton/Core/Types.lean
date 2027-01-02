/-
VeriTile.Triton.Core.Types

Basic names, dtype tags, carriers, and dtype witnesses for the Triton core AST.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Order.WithBot
import VeriTile.Triton.Core.FloatValue

namespace VeriTile.Triton

/-- Symbolic name for a register (scalar or tile variable). -/
abbrev RegName := String

/-- A Triton integer type: its signedness and bit width (8, 16, 32 or 64). -/
structure IntType where
  signed : Bool
  width : Nat
  deriving DecidableEq, Repr

namespace IntType

abbrev i8 : IntType := ⟨Bool.true, 8⟩
abbrev i16 : IntType := ⟨Bool.true, 16⟩
abbrev i32 : IntType := ⟨Bool.true, 32⟩
abbrev i64 : IntType := ⟨Bool.true, 64⟩
abbrev u8 : IntType := ⟨Bool.false, 8⟩
abbrev u16 : IntType := ⟨Bool.false, 16⟩
abbrev u32 : IntType := ⟨Bool.false, 32⟩
abbrev u64 : IntType := ⟨Bool.false, 64⟩

/-- The least value of the type. -/
def lo (t : IntType) : Int := if t.signed then -(2 ^ (t.width - 1) : Int) else 0

/-- The greatest value of the type. -/
def hi (t : IntType) : Int := if t.signed then 2 ^ (t.width - 1) - 1 else 2 ^ t.width - 1

/-- An unspecified value of the type: `v` when the type has it, zero otherwise. -/
def choose (t : IntType) (v : Int) : Int := if t.lo ≤ v ∧ v ≤ t.hi then v else 0

theorem choose_of_mem (t : IntType) {v : Int} (h : t.lo ≤ v ∧ v ≤ t.hi) : t.choose v = v :=
  ite_eq_left h

/-- The value `v` keeps in this type: its low `width` bits, read as signed or
unsigned. Opaque, so that the kernel never unfolds the modular formula on a
symbolic value (that adds a literal such as 2^31 one successor at a time);
`wrap_def` states it. -/
opaque wrapImpl : { f : IntType → Int → Int // f = fun t v =>
    if t.signed then (v + 2 ^ (t.width - 1)) % 2 ^ t.width - 2 ^ (t.width - 1)
    else v % 2 ^ t.width } := ⟨_, rfl⟩

@[inherit_doc wrapImpl] def wrap (t : IntType) (v : Int) : Int := wrapImpl.1 t v

theorem wrap_def (t : IntType) (v : Int) : t.wrap v =
    if t.signed then (v + 2 ^ (t.width - 1)) % 2 ^ t.width - 2 ^ (t.width - 1)
    else v % 2 ^ t.width := by
  rw [wrap, wrapImpl.2]

/-- The shift of `x` by `count` at this type. The left shift keeps the low bits;
the right shift is the floor division by `2 ^ count`. There is no value for a
count outside `[0, t.width)`. -/
def shift (t : IntType) (left : Bool) (x count : Int) : Option Int :=
  if 0 ≤ count ∧ count < t.width then
    some (if left then t.wrap (x * 2 ^ count.toNat) else x >>> count.toNat)
  else none

theorem shift_of_lt (t : IntType) (left : Bool) (x : Int) {count : Nat} (h : count < t.width) :
    t.shift left x count = some (if left then t.wrap (x * 2 ^ count) else x >>> count) := by
  simp [shift, h]

end IntType

/-- What a load gives on a lane that reads no memory: a lane of a block pointer
outside its tensor, and a lane the mask turns off when the load has no `other`.
On the second kind `zero` and `nan` say nothing, and the lane is unspecified. -/
inductive PaddingOption where
  | zero
  /-- An omitted or empty Triton padding option uses unspecified values. -/
  | unspecified
  /-- An unspecified value of an integer element type. -/
  | unspecifiedInt (type : IntType)
  /-- `padding_option="nan"`: a floating lane reads NaN. Triton rejects the
  option on an integer element type; such a lane is unspecified. -/
  | nan
  deriving DecidableEq, Repr

/-- The integer element type the option records. -/
def PaddingOption.intType? : PaddingOption → Option IntType
  | .unspecifiedInt type => some type
  | _ => none

@[simp] theorem PaddingOption.intType?_zero : PaddingOption.zero.intType? = none := rfl
@[simp] theorem PaddingOption.intType?_unspecified :
    PaddingOption.unspecified.intType? = none := rfl
@[simp] theorem PaddingOption.intType?_unspecifiedInt (type : IntType) :
    (PaddingOption.unspecifiedInt type).intType? = some type := rfl
@[simp] theorem PaddingOption.intType?_nan : PaddingOption.nan.intType? = none := rfl

/--
Triton block-local value type.

VeriTile uses "tile" rather than "tensor" for Triton program values: a scalar
is a rank-0 tile, `tl.arange` produces a 1D tile, and future block-pointer /
FlashAttention work will introduce 2D tiles. This avoids conflating Triton
block-local values with framework-level tensors.
-/
inductive TileDType where
  | real
  | fp32
  | fp16
  | bf16
  | f8e4
  | f8e5
  | int
  | nat
  | bool
  | ptr
  | blockPtr
  deriving DecidableEq, Repr

/-- Symbolic name for a memory region (input/output buffer), indexed by the
buffer's element dtype.

The phantom `d` lets the DSL recover `tl.load` / `tl.store` return dtypes
from the region argument instead of needing a separate macro-side `dtype=`
kwarg. Backwards compatibility: `RegionName := Region .real` keeps every
real-typed kernel signature unchanged. Non-real kernels (e.g.
`triton_argmax`'s `mid_index : torch.int64`) declare `Region .nat` directly.
-/
structure Region (d : TileDType) where
  name : String
  deriving DecidableEq, Repr, Hashable

/-- String literals at Region call sites elaborate as `Region .real` by
default, matching the legacy `RegionName := String` behaviour for kernels
that don't opt into typed regions. Non-real callers construct the region
explicitly: `(⟨"R"⟩ : Region .nat)`. -/
instance : Coe String (Region .real) where
  coe s := ⟨s⟩

namespace Region

/-- Cast a region's phantom dtype tag without changing its underlying name.
Useful when bridging between layers that drop or restore element-dtype
tracking (e.g., dynamic pointer arithmetic that erases the source region's
dtype). -/
@[inline] def cast {d d' : TileDType} (r : Region d) : Region d' :=
  ⟨r.name⟩

@[simp] theorem cast_name {d d' : TileDType} (r : Region d) :
    (Region.cast (d := d) (d' := d') r).name = r.name := rfl

@[simp] theorem cast_id {d : TileDType} (r : Region d) :
    Region.cast (d := d) (d' := d) r = r := rfl

@[simp] theorem cast_cast {d d' d'' : TileDType} (r : Region d) :
    Region.cast (d := d') (d' := d'') (Region.cast (d := d) (d' := d') r) =
      Region.cast (d := d) (d' := d'') r := rfl

end Region

/-- Legacy alias. Equals `Region .real` so every existing
`(X : RegionName)` parameter remains a real-typed region. New non-real
kernels write `(X : Region .nat)` etc. directly. -/
abbrev RegionName := Region .real

instance {d : TileDType} : Coe RegionName (Region d) where
  coe r := Region.cast r

instance {d : TileDType} : CoeOut (Region d) RegionName where
  coe r := Region.cast r

/--
Runtime value carried by Triton block pointers.

The model is intentionally layout-explicit rather than hardware-specific:
`parentShape`, `blockShape`, `strides`, and `offsets` are outermost-first lists.
For a block-local index `idx`, the parent tensor coordinate is
`offsets + idx`; the flat memory address is
`baseOffset + Σ axis, (offsets[axis] + idx[axis]) * strides[axis]`.

`region` carries `Region .real` for now; typed block pointers (real / nat /
int element channels) are deferred to a later migration.
-/
structure BlockPtr where
  region : RegionName
  baseOffset : Int
  parentShape : List Nat
  blockShape : List Nat
  strides : List Int
  offsets : List Int
  deriving DecidableEq, Repr

namespace BlockPtr

private def nthD (xs : List Nat) (i : Nat) : Nat :=
  xs.getD i 0

private def nthDInt (xs : List Int) (i : Nat) : Int :=
  xs.getD i 0

def metadataRanksValid
    (parentRank strideRank offsetRank blockRank : Nat) : Bool :=
  decide (parentRank = strideRank ∧
    parentRank = offsetRank ∧
    parentRank = blockRank)

def metadataValid
    (parentShape blockShape : List Nat) (strides offsets : List Int) : Bool :=
  metadataRanksValid parentShape.length strides.length offsets.length blockShape.length

def MetadataWellFormed
    (parentShape blockShape : List Nat) (strides offsets : List Int) : Prop :=
  metadataValid parentShape blockShape strides offsets = true

def WellFormed (ptr : BlockPtr) : Prop :=
  MetadataWellFormed ptr.parentShape ptr.blockShape ptr.strides ptr.offsets

def axisInRank (rank axis : Nat) : Bool :=
  decide (axis < rank)

def checkedAxesValid (rank : Nat) (axes : List Nat) : Bool :=
  axes.all (axisInRank rank)

def CheckedAxesValid (ptr : BlockPtr) (axes : List Nat) : Prop :=
  checkedAxesValid ptr.parentShape.length axes = true

/-- Triton's `boundary_check` on one axis: the coordinate `offset + index` is
compared with both ends, `0 ≤ coordinate < extent`. -/
private def checkedInBounds (parentShape : List Nat) (offsets : List Int) (idx : List Nat)
    (axis : Nat) : Bool :=
  decide (0 ≤ nthDInt offsets axis + (nthD idx axis : Int) ∧
    nthDInt offsets axis + (nthD idx axis : Int) < (nthD parentShape axis : Int))

def inBounds (ptr : BlockPtr) (idx checkedAxes : List Nat) : Bool :=
  checkedAxes.all (checkedInBounds ptr.parentShape ptr.offsets idx)

/-- The signed element position of a block-local index:
`baseOffset + Σ axis, (offsets[axis] + idx[axis]) * strides[axis]`. It is a
position, not yet an access; a position below zero is before the tensor. -/
def address (ptr : BlockPtr) (idx : List Nat) : Int :=
  let axisOffsets :=
    (List.range ptr.strides.length).map fun axis =>
      (nthDInt ptr.offsets axis + (nthD idx axis : Int)) * nthDInt ptr.strides axis
  ptr.baseOffset + axisOffsets.sum

@[simp] theorem address_1d
    (region : RegionName) (base : Int) (len BT : Nat) (stride off : Int) (i : Nat) :
    BlockPtr.address
      { region := region, baseOffset := base, parentShape := [len],
        blockShape := [BT], strides := [stride], offsets := [off] }
      [i] =
        base + (off + i) * stride := by
  simp [BlockPtr.address, nthD, nthDInt, List.range, List.range.loop]

@[simp] theorem inBounds_1d
    (region : RegionName) (base : Int) (len BT : Nat) (stride off : Int) (i : Nat) :
    BlockPtr.inBounds
      { region := region, baseOffset := base, parentShape := [len],
        blockShape := [BT], strides := [stride], offsets := [off] }
      [i] [0] =
        decide (0 ≤ off + i ∧ off + i < len) := by
  simp [BlockPtr.inBounds, checkedInBounds, nthD, nthDInt]

/-- General 2D address with per-axis offsets `[rowOff, colOff]`:
each axis contributes `(offset + index) · stride`. -/
@[simp] theorem address_2d_offsets
    (region : RegionName) (base : Int) (rows cols BT BS : Nat)
    (strideT strideS rowOff colOff : Int) (i j : Nat) :
    BlockPtr.address
      { region := region, baseOffset := base, parentShape := [rows, cols],
        blockShape := [BT, BS], strides := [strideT, strideS],
        offsets := [rowOff, colOff] }
      [i, j] =
        base + (rowOff + i) * strideT + (colOff + j) * strideS := by
  simp [BlockPtr.address, nthD, nthDInt, List.range, List.range.loop]
  omega

/-- General 2D `inBounds` with offsets `[rowOff, colOff]`. -/
@[simp] theorem inBounds_2d_offsets
    (region : RegionName) (base : Int) (rows cols BT BS : Nat)
    (strideT strideS rowOff colOff : Int) (i j : Nat) :
    BlockPtr.inBounds
      { region := region, baseOffset := base, parentShape := [rows, cols],
        blockShape := [BT, BS], strides := [strideT, strideS],
        offsets := [rowOff, colOff] }
      [i, j] [0, 1] =
        decide ((0 ≤ rowOff + i ∧ rowOff + i < rows) ∧
          (0 ≤ colOff + j ∧ colOff + j < cols)) := by
  simp [BlockPtr.inBounds, checkedInBounds, nthD, nthDInt]

/-- An empty boundary-check list checks no axes, so `inBounds` is unconditionally
`true` (the all-`[]` quantifier). This is the block-ptr load's "no boundary
check" case (`tl.load` without `boundary_check`). -/
@[simp] theorem inBounds_nil_checkedAxes (ptr : BlockPtr) (idx : List Nat) :
    BlockPtr.inBounds ptr idx [] = true := by
  simp [BlockPtr.inBounds]

def advanceOffsets (offsets : List Int) (deltas : List Int) : List Int :=
  (List.range (max offsets.length deltas.length)).map
    (fun axis => nthDInt offsets axis + nthDInt deltas axis)

/-- Advance a block pointer by per-axis signed deltas (Triton's `tl.advance`).
The offsets are signed, so a pointer may move before its tensor and come back;
only an access reads memory. -/
def advance (ptr : BlockPtr) (deltas : List Int) : BlockPtr :=
  { ptr with offsets := advanceOffsets ptr.offsets deltas }

/-- `advance` on a 2D block pointer adds the deltas to the offsets. The
`region`, `baseOffset`, `parentShape`, `blockShape` and `strides` are unchanged. -/
@[simp] theorem advance_2d_offsets
    (region : RegionName) (base : Int) (rows cols BT BS : Nat)
    (strideT strideS rowOff colOff dRow dCol : Int) :
    BlockPtr.advance
      { region := region, baseOffset := base, parentShape := [rows, cols],
        blockShape := [BT, BS], strides := [strideT, strideS],
        offsets := [rowOff, colOff] }
      [dRow, dCol] =
        { region := region, baseOffset := base, parentShape := [rows, cols],
          blockShape := [BT, BS], strides := [strideT, strideS],
          offsets := [rowOff + dRow, colOff + dCol] } := by
  simp only [BlockPtr.advance, advanceOffsets, nthDInt, List.range, List.range.loop,
    List.map_cons, List.map_nil, List.getD_cons_zero, List.getD_cons_succ,
    List.length_cons, List.length_nil, Nat.max_self]

@[simp] theorem advance_1d_offsets
    (region : RegionName) (base : Int) (len BT : Nat) (stride off d : Int) :
    BlockPtr.advance
      { region := region, baseOffset := base, parentShape := [len],
        blockShape := [BT], strides := [stride], offsets := [off] }
      [d] =
        { region := region, baseOffset := base, parentShape := [len],
          blockShape := [BT], strides := [stride], offsets := [off + d] } := by
  simp only [BlockPtr.advance, advanceOffsets, nthDInt, List.range, List.range.loop,
    List.map_cons, List.map_nil, List.getD_cons_zero,
    List.length_cons, List.length_nil, Nat.max_self]

/-- `Int.toNat` of a sum of two `Nat`-casts collapses to `Nat` addition. -/
@[simp] theorem toNat_natCast_add_natCast (a b : Nat) :
    (((a : Int)) + (b : Int)).toNat = a + b := by omega

@[simp] theorem toNat_zero_add_natCast (a : Nat) :
    (((0 : Int)) + (a : Int)).toNat = a := by omega

@[simp] theorem toNat_natCast_add_zero (a : Nat) :
    (((a : Int)) + (0 : Int)).toNat = a := by omega

@[simp] theorem inBounds_empty_parent_axis0 (ptr : BlockPtr) (idx : List Nat) :
    BlockPtr.inBounds { ptr with parentShape := [0], offsets := [0] } idx [0] = false := by
  simp [BlockPtr.inBounds, checkedInBounds, nthD, nthDInt]

@[simp] theorem inBounds_mk_empty_parent_axis0
    (region : RegionName) (baseOffset : Int) (blockShape : List Nat)
    (strides : List Int) (idx : List Nat) :
    BlockPtr.inBounds
      { region := region, baseOffset := baseOffset, parentShape := [0],
        blockShape := blockShape, strides := strides, offsets := [0] }
      idx [0] = false := by
  simp [BlockPtr.inBounds, checkedInBounds, nthD, nthDInt]

end BlockPtr

/-- Lean carrier for each VeriTile tile dtype.

A floating channel holds an `Ext`: a real number, `+∞`, `-∞` or NaN.

* `Op.negInf` evaluates to `Ext.negInf`; it seeds a running maximum.
* Arithmetic follows IEEE-754 on the special values: `∞ - ∞`, `0 * ∞` and
  `∞ / ∞` are NaN, and NaN propagates. A finite operand at a singularity
  gives the IEEE-754 value too: `x / 0` is `±∞`, `0 / 0` is NaN, `log` and
  `sqrt` of a negative number are NaN.
* `max` ignores a NaN operand beside a number, so `max nan x = x` for a number `x`
  (`⊥` of the order on `Ext` is NaN).
* The ordered comparisons are false on a NaN operand.
* `tl.load` reads typed `MemCell`s through the operational `readMemValue`
  view, and `tl.store` writes the value it is given, special values included.

The hardware-shaped floating channels (`.fp32`, `.fp16`, `.bf16`, `.f8e4`,
`.f8e5`) share the carrier of `.real`. Signed zeros and NaN payloads are not
distinguished, and rounding is the business of the rounded semantics. -/
abbrev TileCarrier : TileDType → Type
  | .real => Ext
  | .fp32 => Ext
  | .fp16 => Ext
  | .bf16 => Ext
  | .f8e4 => Ext
  | .f8e5 => Ext
  | .int => Int
  | .nat  => Nat
  | .bool => Bool
  | .ptr  => RegionName × Int
  | .blockPtr => BlockPtr

/-- Floating data channels currently backed by the mathematical real model. -/
inductive FloatDType where
  | real
  | fp32
  | fp16
  | bf16
  | f8e4
  | f8e5
  deriving DecidableEq, Repr

namespace FloatDType

/-- The concrete AST dtype represented by a floating dtype tag. -/
@[implicit_reducible] def toTileDType : FloatDType → TileDType
  | .real => .real
  | .fp32 => .fp32
  | .fp16 => .fp16
  | .bf16 => .bf16
  | .f8e4 => .f8e4
  | .f8e5 => .f8e5

@[simp] theorem toTileDType_real : FloatDType.real.toTileDType = .real := rfl
@[simp] theorem toTileDType_fp32 : FloatDType.fp32.toTileDType = .fp32 := rfl
@[simp] theorem toTileDType_fp16 : FloatDType.fp16.toTileDType = .fp16 := rfl
@[simp] theorem toTileDType_bf16 : FloatDType.bf16.toTileDType = .bf16 := rfl
@[simp] theorem toTileDType_f8e4 : FloatDType.f8e4.toTileDType = .f8e4 := rfl
@[simp] theorem toTileDType_f8e5 : FloatDType.f8e5.toTileDType = .f8e5 := rfl

end FloatDType


/-- DTypes that support Triton's arithmetic operators in the current model. -/
inductive NumericDType : TileDType → Type where
  | real : NumericDType .real
  | fp32 : NumericDType .fp32
  | fp16 : NumericDType .fp16
  | bf16 : NumericDType .bf16
  | f8e4 : NumericDType .f8e4
  | f8e5 : NumericDType .f8e5
  | int : NumericDType .int
  | nat  : NumericDType .nat

/-- Integer-like dtypes that support floor division and remainder. -/
inductive IntegralDType : TileDType → Type where
  | int : IntegralDType .int
  | nat  : IntegralDType .nat

/-- DTypes that support Triton's comparison operators in the current model. -/
inductive ComparableDType : TileDType → Type where
  | real : ComparableDType .real
  | fp32 : ComparableDType .fp32
  | fp16 : ComparableDType .fp16
  | bf16 : ComparableDType .bf16
  | f8e4 : ComparableDType .f8e4
  | f8e5 : ComparableDType .f8e5
  | int : ComparableDType .int
  | nat  : ComparableDType .nat

namespace FloatDType

def numericDType : (f : FloatDType) → NumericDType f.toTileDType
  | .real => NumericDType.real
  | .fp32 => NumericDType.fp32
  | .fp16 => NumericDType.fp16
  | .bf16 => NumericDType.bf16
  | .f8e4 => NumericDType.f8e4
  | .f8e5 => NumericDType.f8e5

def comparableDType : (f : FloatDType) → ComparableDType f.toTileDType
  | .real => ComparableDType.real
  | .fp32 => ComparableDType.fp32
  | .fp16 => ComparableDType.fp16
  | .bf16 => ComparableDType.bf16
  | .f8e4 => ComparableDType.f8e4
  | .f8e5 => ComparableDType.f8e5

end FloatDType

end VeriTile.Triton
