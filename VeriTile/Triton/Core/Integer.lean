import VeriTile.Triton.Core.Ast

/-! Runtime signed integer division and remainder. These are expression
constructors made from exact integer primitives; floating algebra laws are
neither used nor assumed. Raw `Op.floorDiv` and `Op.mod` keep their existing
Euclidean convention. Python constexpr calculations belong in Lean
antiquotations (using `Int.fdiv`/`Int.fmod` when signs can differ).
The integer carrier is mathematical Int; these definitions do not model
fixed-width overflow or make division by zero a valid GPU operation.
The constructors are transparent abbreviations so existing evaluator proofs
can still inspect the AST directly, including the unchanged Nat cases. -/
namespace VeriTile.Triton

namespace IntegerExpr
def sameShape : (sh : TileShape) → Broadcast sh sh sh
  | [] => .nil
  | _ :: sh => .consSame (sameShape sh)

@[simp] theorem same_left (sh : TileShape) (i : TileIndex sh) :
    (sameShape sh).leftIndex i = i := by
  induction sh with
  | nil => cases i; rfl
  | cons n sh ih =>
      cases i with
      | mk i is => simp [sameShape, ih]

@[simp] theorem same_right (sh : TileShape) (i : TileIndex sh) :
    (sameShape sh).rightIndex i = i := by
  induction sh with
  | nil => cases i; rfl
  | cons n sh ih =>
      cases i with
      | mk i is => simp [sameShape, ih]

end IntegerExpr
open IntegerExpr

/-- An unsigned machine cast keeps the low `width` bits. Euclidean remainder
is essential here: a negative signed input must wrap, not truncate to zero.
The source's width/range remains a separate input-domain obligation. -/
abbrev Op.intToUnsigned (width : Nat) (value : Op .int shape) : Op .nat shape :=
  .castIntToNat (.mod .int (sameShape shape) value (.full shape (.constInt (2^width))))

/-- The natural offset of an access at a signed offset. An offset below zero
is before the first element of the tensor, and such an access has no value. -/
abbrev Op.accessOffset (offset : Op .int shape) : Op .nat shape :=
  .natRequire (.ge .int (sameShape shape) offset (.full shape (.constInt 0)))
    (.castIntToNat offset)

/-- The same under a mask. A lane the mask turns off is not an access, so its
offset may be below zero. -/
abbrev Op.maskedAccessOffset (mask : Op .bool shape) (offset : Op .int shape) : Op .nat shape :=
  .natRequire (.boolOr (sameShape shape) (.boolNot mask)
      (.ge .int (sameShape shape) offset (.full shape (.constInt 0))))
    (.castIntToNat offset)

/-- The integer inside a natural offset. Lane `i` of the offset is
`base + op (lane i)`, before a negative value is refused. `op` is a part of the
offset, so its size stays below `bound`. -/
structure SignedOffset (shape : TileShape) (bound : Nat) where
  inner : TileShape
  op : Op .int inner
  lane : TileIndex shape → TileIndex inner
  base : Nat
  small : sizeOf op < bound

/-- The signed form of a natural offset that is made from an integer. Any other
offset is a natural number and is its own signed form. The base is the start of
a buffer in flat memory. -/
@[simp] def Op.signedOffset? : {dtype : TileDType} → {shape : TileShape} → (offset : Op dtype shape) →
    Option (SignedOffset shape (sizeOf offset))
  | _, _, .natRequire _ offset => offset.signedOffset?.map fun z =>
      ⟨z.inner, z.op, z.lane, z.base, by have := z.small; simp; omega⟩
  | _, _, .castIntToNat offset => some ⟨_, offset, id, 0, by simp⟩
  | _, _, .add .nat bc (.constNat base) offset => offset.signedOffset?.map fun z =>
      ⟨z.inner, z.op, z.lane ∘ bc.rightIndex, base + z.base, by have := z.small; simp; omega⟩
  | _, _, _ => none
termination_by structural _ _ op => op

/-- A property of expressions that passes to these parts of an offset holds of
the integer inside it. -/
theorem Op.signedOffset?_induct {P : ∀ {dtype shape}, Op dtype shape → Prop}
    (require : ∀ {shape} (c : Op .bool shape) (offset : Op .nat shape),
      P (.natRequire c offset) → P offset)
    (cast : ∀ {shape} (offset : Op .int shape), P (.castIntToNat offset) → P offset)
    (add : ∀ {b out} (bc : Broadcast [] b out) (base : Nat) (offset : Op .nat b),
      P (.add .nat bc (.constNat base) offset : Op .nat out) → P offset) :
    ∀ {dtype shape} (offset : Op dtype shape) z, offset.signedOffset? = some z → P offset → P z.op := by
  intro dtype shape offset
  fun_induction Op.signedOffset? offset with
  | case1 _ c offset ih =>
      intro z hz hp
      simp only [Option.map_eq_some_iff] at hz
      obtain ⟨w, hw, rfl⟩ := hz
      exact ih w hw (require _ _ hp)
  | case2 _ offset =>
      intro z hz hp
      cases hz
      exact cast _ hp
  | case3 _ _ bc base offset ih =>
      intro z hz hp
      simp only [Option.map_eq_some_iff] at hz
      obtain ⟨w, hw, rfl⟩ := hz
      exact ih w hw (add _ _ _ hp)
  | case4 => intro z hz; cases hz

/-- Unsigned narrowing, also valid for a mathematical Nat carrier. -/
abbrev Op.natToUnsigned (width : Nat) (value : Op .nat shape) : Op .nat shape :=
  .mod .nat (sameShape shape) value (.full shape (.constNat (2^width)))

/-- Runtime signed division truncates toward zero. The existing Euclidean
primitive is reused only after making the dividend nonnegative. -/
abbrev Op.truncDiv {a b out : TileShape} (bc : Broadcast a b out)
    (lhs : Op .int a) (rhs : Op .int b) : Op .int out :=
  let x := Op.add .int bc lhs (Op.full b (.constInt 0))
  let y := Op.add .int bc (Op.full a (.constInt 0)) rhs
  let z := Op.full out (.constInt 0)
  let same := sameShape out
  .where (.lt .int same x z)
    (.sub .int same z (.floorDiv .int same (.sub .int same z x) y))
    (.floorDiv .int same x y)

/-- Runtime remainder has the dividend's sign, corresponding to C division. -/
abbrev Op.truncMod {a b out : TileShape} (bc : Broadcast a b out)
    (lhs : Op .int a) (rhs : Op .int b) : Op .int out :=
  let x := Op.add .int bc lhs (Op.full b (.constInt 0))
  let y := Op.add .int bc (Op.full a (.constInt 0)) rhs
  .sub .int (sameShape out) x
    (.mul .int (sameShape out) y (Op.truncDiv bc lhs rhs))

/-- Runtime integer `//`; the Nat branch retains the original AST. -/
abbrev Op.tritonDiv {dtype : TileDType} (h : IntegralDType dtype)
    (bc : Broadcast a b out) (lhs : Op dtype a) (rhs : Op dtype b) : Op dtype out :=
  match h with
  | .nat => .floorDiv .nat bc lhs rhs
  | .int => .truncDiv bc lhs rhs

/-- Runtime integer `%`, paired with `tritonDiv`. -/
abbrev Op.tritonMod {dtype : TileDType} (h : IntegralDType dtype)
    (bc : Broadcast a b out) (lhs : Op dtype a) (rhs : Op dtype b) : Op dtype out :=
  match h with
  | .nat => .mod .nat bc lhs rhs
  | .int => .truncMod bc lhs rhs

end VeriTile.Triton
