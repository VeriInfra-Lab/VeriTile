/-
VeriTile.Triton.DSL.Typing

Macro-time dtype, shape, and environment helpers for Triton DSL expansion.
-/

import VeriTile.Triton.Core
import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.ErrorText
import Mathlib.Tactic.Ring

open Lean

namespace VeriTile.Triton.DSL

inductive DInfo where
  | real
  | fp32
  | fp16
  | bf16
  | f8e4
  | f8e5
  | int
  /-- Known signed-byte storage width. Arithmetic uses the existing Int channel
  and deliberately drops this provenance before any later bitcast. -/
  | int8
  /-- Known native signed int32 storage, retained through reads and copies.
  Mathematical integer arithmetic drops this provenance. -/
  | int32
  | nat
  | bool
  | ptr
  | blockPtr
  | floatVar : String → DInfo
  deriving BEq, Inhabited

inductive SInfo where
  | dims : List (TSyntax `term) → SInfo
  deriving Inhabited

abbrev Env := List (String × DInfo × SInfo × Option DInfo)

/-- `term` without the parentheses and `: Nat` ascriptions around it, which do
not change the number that a length stands for. -/
private partial def outerNat (term : Syntax) : Syntax :=
  if term.isOfKind ``Lean.Parser.Term.paren then outerNat term[1]
  else if term.isOfKind ``Lean.Parser.Term.typeAscription &&
      term[3][0].getId.eraseMacroScopes == ``Nat then outerNat term[1]
  else term

/-- `outerNat` at every place inside `term`. -/
private partial def bareNat (term : Syntax) : Syntax :=
  match outerNat term with
    | .node info kind args => .node info kind (args.map bareNat)
    | other => other

def termKey (t : TSyntax `term) : String :=
  toString (bareNat t.raw)

/-- A length as a sum of products of names, each product with its coefficient.
A part that is no sum, product or number counts as a name. No product is listed
twice and no coefficient is zero, so equal sums have the same entries. -/
abbrev LengthSum := List (List (String × TSyntax `term) × Int)

/-- Proves that two lengths with one `LengthSum` are equal. -/
macro "triton_length" : tactic => `(tactic| first
  | ring1
  | omega
  | exact Nat.min_comm _ _
  | exact Nat.max_comm _ _
  | (simp only [Nat.min_comm, Nat.max_comm]; done)
  | (simp only [Nat.min_comm, Nat.max_comm]; ring1)
  | (apply Nat.div_eq_of_eq_mul_left (by decide); ring1)
  | (symm; apply Nat.div_eq_of_eq_mul_left (by decide); ring1))

namespace LengthSum

private def key (product : List (String × TSyntax `term)) : List String := product.map (·.1)

private def insert (product : List (String × TSyntax `term)) (coefficient : Int) (sum : LengthSum) :
    LengthSum :=
  let old := (sum.find? (key ·.1 == key product)).elim 0 (·.2)
  let rest := sum.filter (key ·.1 != key product)
  if old + coefficient == 0 then rest else rest ++ [(product, old + coefficient)]

private def constant (n : Nat) : LengthSum := insert [] n []

/-- The number, when no name is left. -/
def value? : LengthSum → Option Nat
  | [] => some 0
  | [([], n)] => if n ≥ 0 then some n.toNat else none
  | _ => none

private def combine (a b : LengthSum) (scale : Int) : LengthSum :=
  b.foldl (fun sum (product, n) => insert product (scale * n) sum) a

private def times (a b : LengthSum) : LengthSum :=
  a.foldl (fun sum (x, n) => b.foldl (fun sum (y, m) =>
    insert ((x ++ y).toArray.qsort (·.1 < ·.1)).toList (n * m) sum) sum) []

/-- The sum that `length` stands for. -/
partial def ofTerm (length : TSyntax `term) : LengthSum :=
  let name : LengthSum := [([(termKey length, length)], 1)]
  let known (a b : TSyntax `term) (op : Nat → Nat → Nat) : LengthSum :=
    match (ofTerm a).value?, (ofTerm b).value? with
    | some x, some y => constant (op x y)
    | _, _ => name
  -- The order of the operands of `min` and `max` does not matter.
  let extremum (function : String) (a b : TSyntax `term) : LengthSum :=
    let keys := #[termKey a, termKey b].qsort (· < ·)
    [([(function ++ toString keys, length)], 1)]
  -- A sum with a coefficient that `b` does not divide stays a name.
  let divided (a b : TSyntax `term) (each : Int → Int → Int) : Option LengthSum := do
    let divisor ← (ofTerm b).value?
    let sum := ofTerm a
    if divisor == 0 || sum.any (·.2 % divisor != 0) then none
    else some (sum.filterMap fun (product, n) =>
      let n := each n divisor
      if n == 0 then none else some (product, n))
  match (⟨outerNat length.raw⟩ : TSyntax `term) with
  | `($n:num) => constant n.getNat
  | `($a + $b) => combine (ofTerm a) (ofTerm b) 1
  | `($a * $b) => times (ofTerm a) (ofTerm b)
  | `($a - $b) => known a b (· - ·)
  | `($a / $b) => (divided a b (· / ·)).getD (known a b (· / ·))
  | `($a % $b) => (divided a b fun _ _ => 0).getD (known a b (· % ·))
  | `($a ^ $b) =>
      if ((ofTerm b).value?.getD 65) ≤ 64 then known a b (· ^ ·) else name
  | `(min $a $b) => if (ofTerm a).value?.isSome && (ofTerm b).value?.isSome then known a b min else extremum "min" a b
  | `(max $a $b) => if (ofTerm a).value?.isSome && (ofTerm b).value?.isSome then known a b max else extremum "max" a b
  | _ => name

/-- `last - first` where that is the same natural number for every value of
their names: no negative coefficient is left. -/
def difference? (last first : TSyntax `term) : Option LengthSum :=
  let difference := combine (ofTerm last) (ofTerm first) (-1)
  if difference.all (·.2 ≥ 0) then some difference else none

/-- Whether `last` is at most `first` for every value of their names. -/
def notAfter (last first : TSyntax `term) : Bool :=
  (combine (ofTerm last) (ofTerm first) (-1)).all (·.2 ≤ 0)

/-- Whether one of `names` is a factor of the sum. -/
def mentions (sum : LengthSum) (names : String → Bool) : Bool :=
  sum.any fun (product, _) => product.any fun (_, factor) =>
    (factor.raw.find? fun node => node.isIdent && names node.getId.eraseMacroScopes.toString).isSome

private def same (a b : LengthSum) : Bool :=
  a.length == b.length && a.all fun (product, n) =>
    b.any fun (other, m) => key product == key other && n == m

/-- The sum written as a term. -/
def term (sum : LengthSum) : MacroM (TSyntax `term) := do
  let mut out : Option (TSyntax `term) := none
  for (product, n) in sum do
    let number : TSyntax `term := ⟨(Syntax.mkNumLit (toString n.toNat)).raw⟩
    let factors := (if n == 1 && !product.isEmpty then [] else [number]) ++ product.map (·.2)
    let some first := factors.head? | continue
    let written ← factors.tail.foldlM (fun acc factor => `($acc * $factor)) first
    out := some (← match out with
      | none => pure written
      | some acc => `($acc + $written))
  match out with
  | none => `((0 : Nat))
  | some t => `(($t : Nat))

end LengthSum

/-- The value of a length made of numbers only. -/
def lengthValue? (length : TSyntax `term) : Option Nat := (LengthSum.ofTerm length).value?

/-- A number, or a sum or product of numbers: Lean evaluates it while it
compares two types. -/
private partial def unifies (length : TSyntax `term) : Bool :=
  match (⟨outerNat length.raw⟩ : TSyntax `term) with
  | `($_:num) => Bool.true
  | `($a + $b) | `($a * $b) => unifies a && unifies b
  | _ => Bool.false

/-- Two lengths that Lean takes for the same term: written alike, or numbers of
one value. -/
def lengthEq (a b : TSyntax `term) : Bool :=
  termKey a == termKey b || (unifies a && unifies b && lengthValue? a == lengthValue? b)

/-- Two lengths that are the same number for every value of their names. -/
def sameLength (a b : TSyntax `term) : Bool :=
  termKey a == termKey b || (LengthSum.ofTerm a).same (LengthSum.ofTerm b)

/-- A length as it is shown in a message: without the `: Nat` ascriptions. -/
partial def lengthText (length : Syntax) : String :=
  let inner := outerNat length
  match inner with
  | .atom _ text => text.trimAscii.toString
  | .ident _ _ name _ => let text := name.eraseMacroScopes.toString; (ErrorText.reusedIndex? text).getD text
  | .node _ _ args =>
      let part (arg : Syntax) : String :=
        if arg.isOfKind ``Lean.Parser.Term.paren || arg.isOfKind ``Lean.Parser.Term.typeAscription then
          if (outerNat arg).getNumArgs > 1 then "(" ++ lengthText arg ++ ")" else lengthText arg
        else lengthText arg
      " ".intercalate (args.toList.map part)
  | .missing => ""

namespace SInfo

def scalar : SInfo := .dims []

def vec (n : TSyntax `term) : SInfo := .dims [n]

end SInfo

private def allLengths (eq : TSyntax `term → TSyntax `term → Bool) : SInfo → SInfo → Bool
  | .dims a, .dims b => a.length == b.length && (a.zip b).all fun (x, y) => eq x y

/-- Shapes that Lean takes for the same term (`lengthEq`). -/
def SInfo.eq : SInfo → SInfo → Bool := allLengths lengthEq

/-- Shapes of the same lengths (`sameLength`). A value of one is written as a
value of the other with `coerceShape`. -/
def SInfo.sameLengths : SInfo → SInfo → Bool := allLengths sameLength

def eraseNth {α : Type} : List α → Nat → MacroM (List α)
  | [], _ => Macro.throwError "internal error: eraseNth index out of bounds"
  | _ :: xs, 0 => pure xs
  | x :: xs, n + 1 => return x :: (← eraseNth xs n)

def setNthOne : List (TSyntax `term) → Nat → MacroM (List (TSyntax `term))
  | [], _ => Macro.throwError "internal error: setNthOne index out of bounds"
  | _ :: xs, 0 => do
      let oneLit : TSyntax `term ← `((1 : Nat))
      pure (oneLit :: xs)
  | x :: xs, n + 1 => return x :: (← setNthOne xs n)

def DInfo.term : DInfo → MacroM (TSyntax `term)
  | .real => `(TileDType.real)
  | .fp32 => `(TileDType.fp32)
  | .fp16 => `(TileDType.fp16)
  | .bf16 => `(TileDType.bf16)
  | .f8e4 => `(TileDType.f8e4)
  | .f8e5 => `(TileDType.f8e5)
  | .int | .int8 | .int32 => `(TileDType.int)
  | .nat => `(TileDType.nat)
  | .bool => `(TileDType.bool)
  | .ptr => `(TileDType.ptr)
  | .blockPtr => `(TileDType.blockPtr)
  | .floatVar name => do
      let t : TSyntax `term := ⟨mkIdent (Name.mkSimple name)⟩
      `(($t).toTileDType)

def DInfo.floatProof : DInfo → MacroM (TSyntax `term)
  | .real => `(FloatDType.real)
  | .fp32 => `(FloatDType.fp32)
  | .fp16 => `(FloatDType.fp16)
  | .bf16 => `(FloatDType.bf16)
  | .f8e4 => `(FloatDType.f8e4)
  | .f8e5 => `(FloatDType.f8e5)
  | .int | .int8 | .int32 => Macro.throwError "a floating-point type is needed here, got a signed integer"
  | .nat => Macro.throwError "a floating-point type is needed here, got a nonnegative integer"
  | .bool => Macro.throwError "a floating-point type is needed here, got a Bool"
  | .ptr => Macro.throwError "a floating-point type is needed here, got a pointer"
  | .blockPtr => Macro.throwError "a floating-point type is needed here, got a block pointer"
  | .floatVar name => pure ⟨mkIdent (Name.mkSimple name)⟩

def SInfo.term : SInfo → MacroM (TSyntax `term)
  | SInfo.dims ds => do
      let rec go : List (TSyntax `term) → MacroM (TSyntax `term)
        | [] => `(([] : TileShape))
        | d :: rest => do
            let tail ← go rest
            `($d :: $tail)
      go ds

/-- An axis of a tensor of rank `rank`. The proof names the rank, so it does
not depend on how the shape of the operand is written. -/
def axisTerm (position rank : Nat) : MacroM (TSyntax `term) := do
  let position : TSyntax `term := ⟨(Syntax.mkNumLit (toString position)).raw⟩
  let rank : TSyntax `term := ⟨(Syntax.mkNumLit (toString rank)).raw⟩
  `((⟨$position, by exact (by decide : ($position : Nat) < $rank)⟩))

def DInfo.numericProof : DInfo → MacroM (TSyntax `term)
  | .real => `(NumericDType.real)
  | .fp32 => `(NumericDType.fp32)
  | .fp16 => `(NumericDType.fp16)
  | .bf16 => `(NumericDType.bf16)
  | .f8e4 => `(NumericDType.f8e4)
  | .f8e5 => `(NumericDType.f8e5)
  | .int => `(NumericDType.int)
  | .int8 => Macro.throwError "arithmetic: int8 storage width must be erased before integer arithmetic"
  | .int32 => Macro.throwError "arithmetic: int32 storage width must be erased before integer arithmetic"
  | .nat => `(NumericDType.nat)
  | .bool => Macro.throwError "arithmetic on Bool values is not supported"
  | .ptr => Macro.throwError "arithmetic on pointer values is not supported; write pointer + integer offset"
  | .blockPtr => Macro.throwError "arithmetic on block pointers is not supported; use tl.advance"
  | .floatVar name => do
      let t : TSyntax `term := ⟨mkIdent (Name.mkSimple name)⟩
      `(FloatDType.numericDType $t)

def DInfo.integralProof : DInfo → MacroM (TSyntax `term)
  | .int => `(IntegralDType.int)
  | .int8 => Macro.throwError "integer arithmetic: int8 storage width must be erased first"
  | .int32 => Macro.throwError "integer arithmetic: int32 storage width must be erased first"
  | .nat => `(IntegralDType.nat)
  | .real => Macro.throwError "integer division/remainder on floating values is not supported"
  | .fp32 => Macro.throwError "integer division/remainder on floating values is not supported"
  | .fp16 => Macro.throwError "integer division/remainder on floating values is not supported"
  | .bf16 => Macro.throwError "integer division/remainder on floating values is not supported"
  | .f8e4 => Macro.throwError "integer division/remainder on floating values is not supported"
  | .f8e5 => Macro.throwError "integer division/remainder on floating values is not supported"
  | .bool => Macro.throwError "integer division/remainder on Bool values is not supported"
  | .ptr => Macro.throwError "integer division/remainder on pointer values is not supported"
  | .blockPtr => Macro.throwError "integer division/remainder on block pointers is not supported"
  | .floatVar _ => Macro.throwError "integer division/remainder on floating values is not supported"

def DInfo.comparableProof : DInfo → MacroM (TSyntax `term)
  | .real => `(ComparableDType.real)
  | .fp32 => `(ComparableDType.fp32)
  | .fp16 => `(ComparableDType.fp16)
  | .bf16 => `(ComparableDType.bf16)
  | .f8e4 => `(ComparableDType.f8e4)
  | .f8e5 => `(ComparableDType.f8e5)
  | .int | .int8 | .int32 => `(ComparableDType.int)
  | .nat => `(ComparableDType.nat)
  | .bool => Macro.throwError "comparison on Bool values is not supported"
  | .ptr => Macro.throwError "comparison on pointer values is not supported"
  | .blockPtr => Macro.throwError "comparison on block pointers is not supported"
  | .floatVar name => do
      let t : TSyntax `term := ⟨mkIdent (Name.mkSimple name)⟩
      `(FloatDType.comparableDType $t)

def expandDType : TSyntax `tritonDType → MacroM DInfo
  | `(tritonDType| tl.float64) => pure .real
  | `(tritonDType| tl.float32) => pure .fp32
  | `(tritonDType| tl.float16) => pure .fp16
  | `(tritonDType| tl.bfloat16) => pure .bf16
  | `(tritonDType| tl.float8e4nv) => pure .f8e4
  | `(tritonDType| tl.float8e5) => pure .f8e5
  | `(tritonDType| tl.int1) => pure .bool
  | `(tritonDType| tl.int8) => pure .int
  | `(tritonDType| tl.int16) => pure .int
  | `(tritonDType| tl.int32) => pure .int
  | `(tritonDType| tl.int64) => pure .int
  | `(tritonDType| tl.uint8) => pure .nat
  | `(tritonDType| tl.uint16) => pure .nat
  | `(tritonDType| tl.uint32) => pure .nat
  | `(tritonDType| tl.uint64) => pure .nat
  | `(tritonDType| tl.natural_view) => pure .nat
  | `(tritonDType| storage_dtype($name:ident)) => pure (.floatVar name.getId.eraseMacroScopes.toString)
  | `(tritonDType| OUT_DTYPE) => pure (.floatVar "out_dtype")
  | `(tritonDType| DTYPE) => pure (.floatVar "dtype")
  | dt => ErrorText.unsupported dt.raw "type"

def expandDTypeIdent (name : Ident) : MacroM DInfo :=
  match name.getId.toString with
  | "tl.float64" => pure .real
  | "tl.float32" => pure .fp32
  | "tl.float16" => pure .fp16
  | "tl.bfloat16" => pure .bf16
  | "tl.float8e4nv" => pure .f8e4
  | "tl.float8e5" => pure .f8e5
  | "tl.int1" => pure .bool
  | "tl.int8" => pure .int
  | "tl.int16" => pure .int
  | "tl.int32" => pure .int
  | "tl.int64" => pure .int
  | "tl.uint8" => pure .nat
  | "tl.uint16" => pure .nat
  | "tl.uint32" => pure .nat
  | "tl.uint64" => pure .nat
  | _ => ErrorText.unsupported name.raw "type"

def expandDTypeExpr : TSyntax `tritonExpr → MacroM DInfo
  | `(tritonExpr| tl.float64) => pure .real
  | `(tritonExpr| tl.float32) => pure .fp32
  | `(tritonExpr| tl.float16) => pure .fp16
  | `(tritonExpr| tl.bfloat16) => pure .bf16
  | `(tritonExpr| $name:ident) => expandDTypeIdent name
  | e => ErrorText.unsupported e.raw "type"

/-- Numerical casts retain the existing mathematical integer model. Only a
storage declaration/load supplies native integer-width provenance. -/
def expandStorageDType (dt : TSyntax `tritonDType) : MacroM DInfo :=
  match dt with
  | `(tritonDType| tl.int8) => pure .int8
  | `(tritonDType| tl.int32) => pure .int32
  | _ => expandDType dt

def expandStorageDTypeExpr (dt : TSyntax `tritonExpr) : MacroM DInfo :=
  match dt with
  | `(tritonExpr| $name:ident) =>
      if name.getId.toString == "tl.int8" then pure .int8
      else if name.getId.toString == "tl.int32" then pure .int32
      else expandDTypeExpr dt
  | _ => expandDTypeExpr dt

/-- The key of the entry placed in front of the environment after a `range`
loop whose index name was already bound. In Triton 3.7.1 that name is
`ub.poison` after the loop, whatever it held before; a later assignment to the
name is pushed in front of this entry and makes it readable again. -/
def finishedLoopIndexKey (name : String) : String := "index of a finished loop: " ++ name

/-- Whether the newest record of `name` is that it indexed a finished loop. -/
def envIsFinishedLoopIndex : Env → String → Bool
  | entry :: rest, name =>
      if entry.1 == name then Bool.false
      else if entry.1 == finishedLoopIndexKey name then Bool.true
      else envIsFinishedLoopIndex rest name
  | [], _ => Bool.false

def markFinishedLoopIndex (env : Env) (name : String) : Env :=
  if env.any (fun entry => entry.1 == name) then
    (finishedLoopIndexKey name, .nat, .dims [], none) :: env
  else env

/-- The key of the entry where the register of the index of a `tl.static_range` loop does
not hold the number that the name has in Triton: a loop over it may have run no iteration
and the number from before has a register of the other sign, or a loop over it stood in a
`range` or `while` loop or under a runtime `if`, after which Triton goes back to the number
from before. -/
def unknownIndexKey (name : String) : String := "index of a static loop with no register: " ++ name

def envIsUnknownIndex (env : Env) (name : String) : Bool :=
  (env.find? fun entry => entry.1 == name || entry.1 == unknownIndexKey name).any (·.1 != name)

/-- The key of the entry at the start of the body of a kept `tl.static_range` loop where an
iteration cannot read what the one before left in `name`, the index of a loop in the body. -/
def restartedIndexKey (name : String) : String := "index without a value from the last iteration: " ++ name

/-- The key of the entry where the number of the index `name` is known and its register
holds another one. -/
def staleIndexKey (name : String) : String := "stale register of a loop index: " ++ name

def envIsStaleIndex (env : Env) (name : String) : Bool :=
  (env.find? fun entry => entry.1 == name || entry.1 == staleIndexKey name).any (·.1 != name)

/-- The key of the entry placed in front of the environment where a block
pointer variable can no longer be read (`BlockPointers`). As for a finished loop
index, a later assignment makes the name readable again. -/
def lostBlockPointerKey (name : String) : String := "block pointer lost in control flow: " ++ name

/-- Whether the newest record of `name` is that its block pointer was lost. -/
def envIsLostBlockPointer (env : Env) (name : String) : Bool :=
  (env.find? fun entry => entry.1 == name || entry.1 == lostBlockPointerKey name).any (·.1 != name)

def markLostBlockPointer (env : Env) (name : String) : Env :=
  (lostBlockPointerKey name, .nat, .dims [], none) :: env

def lookupEnv (env : Env) (name : String) : MacroM (DInfo × SInfo) := do
  if envIsFinishedLoopIndex env name then
    Macro.throwError ("`" ++ name ++ "` was the index of a `range` loop that has ended; Triton leaves it undefined after the loop. Assign it before reading it")
  if envIsUnknownIndex env name then
    Macro.throwError ("`" ++ name ++ "`, the index of a `tl.static_range` loop, also gets a value from another loop or an assignment, \
      and the DSL has no register for the one that Triton takes here. Use another name there")
  if envIsLostBlockPointer env name then
    Macro.throwError ("`" ++ name ++ "` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch")
  match env.find? (fun entry => entry.1 == name) with
  | some (_, dtype, shape, _) => pure (dtype, shape)
  | none => Macro.throwError ("`" ++ name ++ "` is not defined")

/-- The key of the fact entry placed directly in front of a variable's entry
when the variable was read from `tl.uint32` storage. No identifier has this
name. The fact holds for the variable's newest binding only: a later binding
is pushed in front of the pair and is no longer preceded by the fact. -/
def unsignedValueKey (width : Nat) (name : String) : String :=
  "tl.uint" ++ toString width ++ " value: " ++ name

/-- The width of an unsigned Triton type. -/
def unsignedDTypeWidth? : TSyntax `tritonDType → Option Nat
  | `(tritonDType| tl.uint8) => some 8
  | `(tritonDType| tl.uint16) => some 16
  | `(tritonDType| tl.uint32) => some 32
  | `(tritonDType| tl.uint64) => some 64
  | _ => none

/-- The unsigned widths Triton has. -/
def unsignedWidths : List Nat := [8, 16, 32, 64]

/-- The unsigned width recorded for the newest binding of `name`: 8, 16, 32
or 64 when the value has Triton type uint8, uint16, uint32 or uint64. -/
def envUnsignedWidth? : Env → String → Option Nat
  | fact :: entry :: rest, name =>
      if fact.1 == name then none
      else if entry.1 == name then
        unsignedWidths.find? fun width => fact.1 == unsignedValueKey width name
      else envUnsignedWidth? (entry :: rest) name
  | _, _ => none

/-- The key of the fact entry placed directly in front of a variable's entry
when the variable has a known signed Triton type. The integer carrier does not
record the width; this entry does, for the variable's newest binding only. -/
def signedValueKey (width : Nat) (name : String) : String :=
  "tl.int" ++ toString width ++ " value: " ++ name

/-- The width of a signed Triton integer type. -/
def signedDTypeWidth? : TSyntax `tritonDType → Option Nat
  | `(tritonDType| tl.int8) => some 8
  | `(tritonDType| tl.int16) => some 16
  | `(tritonDType| tl.int32) => some 32
  | `(tritonDType| tl.int64) => some 64
  | _ => none

/-- The Triton type carrier of a value: the storage tags `.int8` and `.int32`
are the signed integer carrier. -/
def storageCarrier : DInfo → DInfo
  | .int8 | .int32 => .int
  | other => other

/-- The signed width recorded for the newest binding of `name`. -/
def envSignedWidth? : Env → String → Option Nat
  | fact :: entry :: rest, name =>
      if fact.1 == name then none
      else if entry.1 == name then
        unsignedWidths.find? fun width => fact.1 == signedValueKey width name
      else envSignedWidth? (entry :: rest) name
  | _, _ => none

def markSigned (width : Nat) (env : Env) : Env :=
  match env with
  | entry :: rest =>
      if entry.2.1 == .int || entry.2.1 == .int8 || entry.2.1 == .int32 || entry.2.1 == .nat then
        (signedValueKey width entry.1, .int, .dims [], none) :: entry :: rest
      else env
  | [] => env

/-- The key of the fact entry placed in front of the index of a `range` loop.
Triton keeps such a loop as a loop, and its index is an int32 tensor, so
arithmetic with a Python float is fp32 tensor arithmetic. A `tl.static_range`
loop is unrolled and its index is a Python integer. -/
def tensorIndexKey (name : String) : String := "int32 tensor index: " ++ name

/-- Whether the newest binding of `name` is the index of a `range` loop. -/
def envIsTensorIndex : Env → String → Bool
  | fact :: entry :: rest, name =>
      if fact.1 == name then Bool.false
      else if entry.1 == name then fact.1 == tensorIndexKey name
      else envIsTensorIndex (entry :: rest) name
  | _, _ => Bool.false

def markTensorIndex (env : Env) : Env :=
  match env with
  | entry :: rest => (tensorIndexKey entry.1, .nat, .dims [], none) :: entry :: rest
  | [] => env

/-- The key of the fact entry placed in front of the `tensorIndexKey` entry of a
`range` loop whose bounds make the index int64. Triton gives the index the
promoted type of the bounds; it is int32 otherwise. -/
def wideIndexKey (name : String) : String := "int64 tensor index: " ++ name

/-- Whether the newest binding of `name` is an int64 `range` index. -/
def envIsWideIndex : Env → String → Bool
  | wide :: fact :: entry :: rest, name =>
      if wide.1 == name || fact.1 == name then Bool.false
      else if entry.1 == name then wide.1 == wideIndexKey name && fact.1 == tensorIndexKey name
      else envIsWideIndex (fact :: entry :: rest) name
  | _, _ => Bool.false

def markWideIndex (wide : Bool) (env : Env) : Env :=
  match wide, env with
  | Bool.true, fact :: entry :: rest =>
      (wideIndexKey entry.1, .nat, .dims [], none) :: fact :: entry :: rest
  | _, _ => env

/-- The key of the fact entry placed in front of the index of a
`tl.static_range` loop. Triton unrolls such a loop and its index is a Python
integer: arithmetic with a Python float is Python double arithmetic. -/
def pythonIndexKey (name : String) : String := "python integer index: " ++ name

/-- Whether the newest binding of `name` is the index of a `tl.static_range` loop. -/
def envIsPythonIndex : Env → String → Bool
  | fact :: entry :: rest, name =>
      if fact.1 == name then Bool.false
      else if entry.1 == name then fact.1 == pythonIndexKey name
      else envIsPythonIndex (entry :: rest) name
  | _, _ => Bool.false

/-- The key of the entry after a loop for its index: `.nat` where Triton holds the
name as a constexpr, the last index of a `tl.static_range` loop, and `.int` where
it holds a tensor. A loop that stays a loop leaves no binding of the name. -/
def loopIndexKindKey (name : String) : String := "kind of a loop index: " ++ name

def markLoopIndexKind (env : Env) (name : String) (constexpr : Bool) : Env :=
  (loopIndexKindKey name, if constexpr then .nat else .int, .dims [], none) :: env

/-- What the newest `loopIndexKindKey` entry of `name` says, unless the name was
assigned after it. -/
def envLoopIndexKind? : Env → String → Option Bool
  | [], _ => none
  | entry :: rest, name =>
      if entry.1 == name then none
      else if entry.1 == loopIndexKindKey name then some (entry.2.1 == .nat)
      else envLoopIndexKind? rest name

/-- The type the source adapters ascribe to a loop bound that came from
`tl.static_range`: the loop keeps its `range` spelling through the source
passes and becomes a `tl.static_range` loop again at the end. -/
abbrev StaticRangeBound : Type := Nat

/-- The key of the fact entry placed in front of a variable assigned an
integer literal. In Triton such a variable is a Python integer: each use is
the literal itself, typed by the tensor beside it. The fact holds for the
variable's newest binding only. -/
def pythonIntegerKey (name : String) : String := "python integer: " ++ name

/-- The same fact once a loop statement has been reached. A loop body may
reassign the variable, so its uses are no longer the literal; the entry still
records that the variable was a Python integer before the loop. -/
def suspendedPythonIntegerKey (name : String) : String := "python integer before a loop: " ++ name

/-- The key of the fact entry in front of a variable assigned a float literal. -/
def floatLiteralKey (name : String) : String := "float literal: " ++ name

/-- The literal value of the newest binding of `name`, when that binding is
an integer literal whose uses may be replaced by it. -/
def envPythonInteger? : Env → String → Option Int
  | fact :: entry :: rest, name =>
      if fact.1 == name || fact.1 == finishedLoopIndexKey name || fact.1 == unknownIndexKey name then none
      else if entry.1 == name then
        if fact.1 == pythonIntegerKey name then
          match fact.2.2.1 with
          | .dims [n] => n.raw.isNatLit?.map fun v => if fact.2.1 == .int then -(v : Int) else (v : Int)
          | _ => none
        else none
      else envPythonInteger? (entry :: rest) name
  | _, _ => none

/-- The literal value of the newest binding of `name`, when that binding is
an integer literal, in or before a loop, whether its uses are the literal or
the register Triton makes of it. -/
def envIntegerLiteralValue? : Env → String → Option Int
  | fact :: entry :: rest, name =>
      if fact.1 == name then none
      else if entry.1 == name then
        if fact.1 == pythonIntegerKey name || fact.1 == suspendedPythonIntegerKey name then
          match fact.2.2.1 with
          | .dims [n] => n.raw.isNatLit?.map fun v => if fact.2.1 == .int then -(v : Int) else (v : Int)
          | _ => none
        else none
      else envIntegerLiteralValue? (entry :: rest) name
  | _, _ => none

/-- Whether the newest binding of `name` is an integer literal, in or before
a loop. -/
def envIsPythonInteger : Env → String → Bool
  | fact :: entry :: rest, name =>
      if fact.1 == name then Bool.false
      else if entry.1 == name then
        fact.1 == pythonIntegerKey name || fact.1 == suspendedPythonIntegerKey name
      else envIsPythonInteger (entry :: rest) name
  | _, _ => Bool.false

/-- Whether the newest binding of `name` is a floating value: a floating
storage type, a value computed in a floating format, or a float literal. An
exact real register that holds integer arithmetic is not one. -/
def entryIsFloating (entry : String × DInfo × SInfo × Option DInfo) : Bool :=
  match entry.2.1 with
  | .int | .int8 | .int32 | .nat | .bool | .ptr | .blockPtr => Bool.false
  | .real => entry.2.2.2.isSome
  | _ => Bool.true

/-- Whether two bindings can have one Triton type: the same dtype and shape,
and for a `.real` register no conflicting floating precision. fp32 and fp64 values share the `.real`
register and differ in their recorded precision, so two recorded precisions
must be equal. A `.real` value with no recorded precision agrees with either:
it is the default floating type beside an fp32 value. -/
def bindingTypesAgree (a b : String × DInfo × SInfo × Option DInfo) : Bool :=
  let (_, ad, ash, ac) := a
  let (_, bd, bsh, bc) := b
  -- Only a `.real` register has more than one Triton type; the compute tag
  -- of any other dtype is not part of it.
  ash.sameLengths bsh && ad == bd && (ad != .real || ac == bc || ac.isNone || bc.isNone)

def envIsFloatingValue : Env → String → Bool
  | [], _ => Bool.false
  | [entry], name => entry.1 == name && entryIsFloating entry
  | fact :: entry :: rest, name =>
      if fact.1 == name then entryIsFloating fact
      else if entry.1 == name then fact.1 == floatLiteralKey name || entryIsFloating entry
      else envIsFloatingValue (entry :: rest) name

def markPythonInteger (value : Int) (env : Env) : Env :=
  match env with
  | entry :: rest =>
      (pythonIntegerKey entry.1, if value < 0 then .int else .nat,
        .dims [⟨(Syntax.mkNumLit (toString value.natAbs)).raw⟩], none) :: entry :: rest
  | [] => env

def markFloatLiteral (env : Env) : Env :=
  match env with
  | entry :: rest => (floatLiteralKey entry.1, .real, .dims [], none) :: entry :: rest
  | [] => env

/-- The record for a variable assigned an integer literal in the source. In
Triton 3.7.1 the assignment makes an int32 tensor, so a use reads the
register and is typed as an int32 tensor is. The record still says the value
came from a literal, which is what the checks at an `if` or a loop need. -/
def markIntegerLiteralTensor (value : Int) (env : Env) : Env :=
  match markPythonInteger value env with
  | fact :: rest => (suspendedPythonIntegerKey ((fact.1.splitOn "python integer: ").getLastD ""), fact.2) :: rest
  | [] => env

/-- The source position given to the literal that an unrolled
`tl.static_range` loop assigns to its index. -/
def pythonIndexLiteralInfo : SourceInfo := .synthetic ⟨0⟩ ⟨0⟩ Bool.true

partial def isPythonIndexLiteral (raw : Syntax) : Bool :=
  match raw with
  | .atom info _ => (match info with
      | .synthetic pos endPos canonical => pos.byteIdx == 0 && endPos.byteIdx == 0 && canonical
      | _ => Bool.false)
  | .node _ _ args => args.any isPythonIndexLiteral
  | _ => Bool.false

/-- The key of the entry placed at the head of the environment for the
assignment of an integer literal whose register is a floating one: the next
statement that assigns the variable is a `tl.static_range` loop whose first
iteration gives it a floating type. Triton unrolls that loop, so the literal
is a Python integer beside a float there and the variable is a float from
then on; a floating register holding the literal exactly lets the loop stay
a loop. -/
def floatingLiteralRegisterKey (name : String) : String :=
  "floating register for an integer literal: " ++ name

/-- Stop replacing uses by literals, keeping the record that the variables
were Python integers. The environment keeps its length. -/
def suspendPythonIntegers (env : Env) : Env :=
  env.map fun entry =>
    if entry.1.startsWith "python integer: " then
      (suspendedPythonIntegerKey ((entry.1.splitOn "python integer: ").getLastD ""), entry.2)
    else entry

/-- Mark the newest binding as the index of a `tl.static_range` loop that stays
a loop. The fact records the count of a loop from zero by one, when it is a
number. -/
def markPythonIndex (env : Env) (fromZero : Bool := Bool.false) (count : Option Nat := none) : Env :=
  match env with
  | entry :: rest =>
      (pythonIndexKey entry.1, if fromZero then .nat else .int,
        .dims (count.toList.map fun n => ⟨(Syntax.mkNumLit (toString n)).raw⟩), none) :: entry :: rest
  | [] => env

private def pythonIndexFact? (env : Env) (name : String) : Option (Bool × Option Nat) :=
  match env with
  | fact :: entry :: rest =>
      if fact.1 == name then none
      else if entry.1 == name then
        if fact.1 == pythonIndexKey name then
          match fact.2.2.1 with
          | .dims [n] => some (fact.2.1 == .nat, n.raw.isNatLit?)
          | _ => some (fact.2.1 == .nat, none)
        else none
      else pythonIndexFact? (entry :: rest) name
  | _ => none

/-- Whether `name` is the index of a kept `tl.static_range` loop that counts
from zero by one. -/
def envPythonIndexFromZero (env : Env) (name : String) : Bool := (pythonIndexFact? env name).any (·.1)

/-- The count of the kept loop that `name` is the index of, when it is a number. -/
def envPythonIndexCount? (env : Env) (name : String) : Option Nat := (pythonIndexFact? env name).bind (·.2)

/-- The Triton element type a pointer points to. The register carrier does not
say the signedness and width of an integer type, nor that real storage is
declared `tl.float64`. -/
structure ElementType where
  carrier : DInfo
  integer? : Option (Bool × Nat) := none
  float64 : Bool := Bool.false
  deriving BEq, Inhabited

namespace ElementType

/-- What the carrier leaves out, as a word. -/
def tag (type : ElementType) : String :=
  match type.integer? with
  | some (signed, width) => (if signed then "tl.int" else "tl.uint") ++ toString width
  | none => if type.float64 then "tl.float64" else "storage"

/-- The type with the carrier and the word that `tag` gives. -/
def ofTag (carrier : DInfo) (tag : String) : ElementType :=
  let integer? := [Bool.true, Bool.false].findSome? fun signed =>
    [8, 16, 32, 64].findSome? fun width =>
      if tag == (if signed then "tl.int" else "tl.uint") ++ toString width then some (signed, width) else none
  { carrier, integer?, float64 := tag == "tl.float64" }

/-- The name Triton prints in a pointer type. -/
def shown (type : ElementType) : String :=
  match type.integer? with
  | some (signed, width) => (if signed then "int" else "uint") ++ toString width
  | none => match type.carrier with
    | .real => "fp64"
    | .fp32 => "fp32" | .fp16 => "fp16" | .bf16 => "bf16"
    | .f8e4 => "fp8e4nv" | .f8e5 => "fp8e5"
    | .bool => "int1"
    | .floatVar name => name
    | .int => "a signed integer" | .int8 => "int8" | .int32 => "int32" | .nat => "a natural number"
    | .ptr | .blockPtr => "a pointer"

end ElementType

/-- What the environment records about the element type of a pointer binding. -/
inductive PointerType where
  | known (type : ElementType)
  /-- A compile-time condition decides it: each of its values is a program of
  its own, and the pointer has another element type in each. -/
  | perProgram
  /-- The pointer comes from a kernel argument without a declared type. -/
  | undeclared
  deriving BEq, Inhabited

/-- The record that gives the pointer binding right behind it, or a pointer
argument of the kernel, its element type. -/
def pointerTypeRecord (name : String) (type : PointerType) :
    String × DInfo × SInfo × Option DInfo :=
  let (tag, carrier) : String × DInfo := match type with
    | .known type => (type.tag, type.carrier)
    | .perProgram => ("a type per program", .ptr)
    | .undeclared => ("an undeclared type", .ptr)
  ("pointer to " ++ tag ++ ": " ++ name, carrier, .dims [], none)

/-- The name and the element type a record gives. -/
def readPointerTypeRecord? (entry : String × DInfo × SInfo × Option DInfo) :
    Option (String × PointerType) :=
  if !entry.1.startsWith "pointer to " then none
  else match (entry.1.drop "pointer to ".length).toString.splitOn ": " with
    | [tag, name] =>
        some (name,
          if tag == "a type per program" then .perProgram
          else if tag == "an undeclared type" then .undeclared
          else .known (ElementType.ofTag entry.2.1 tag))
    | _ => none

/-- The element type of the pointer that `name` is where the environment is in
force: the newest binding of the name decides, and an argument of the kernel
counts until the name is assigned. `none` when the name is no pointer there. -/
def pointerType? (env : Env) (name : String) : Option PointerType :=
  let suffix := ": " ++ name
  match env.find? fun entry =>
      entry.1 == name || (entry.1.startsWith "pointer to " && entry.1.endsWith suffix) with
  | some entry => (readPointerTypeRecord? entry).map (·.2)
  | none => none

def markUnsigned (width : Nat) (env : Env) : Env :=
  match env with
  | entry :: rest =>
      if entry.2.1 == .nat then (unsignedValueKey width entry.1, .nat, .dims [], none) :: entry :: rest
      else env
  | [] => env

def lookupComputeDType? (env : Env) (name : String) : Option DInfo :=
  match env.find? (fun entry => entry.1 == name) with
  | some (_, _, _, computeDType?) => computeDType?
  | none => none

/-- A floating element type. -/
def DInfo.isFloating : DInfo → Bool
  | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => Bool.true
  | _ => Bool.false

/-- The type of a value as an error message names it. -/
def DInfo.shown : DInfo → String
  | .real => "a float"
  | .fp32 => "a tl.float32 value"
  | .fp16 => "a tl.float16 value"
  | .bf16 => "a tl.bfloat16 value"
  | .f8e4 => "a tl.float8e4nv value"
  | .f8e5 => "a tl.float8e5 value"
  | .int => "a signed integer"
  | .int8 => "a tl.int8 value"
  | .int32 => "a tl.int32 value"
  | .nat => "a nonnegative integer"
  | .bool => "a Bool"
  | .ptr => "a pointer"
  | .blockPtr => "a block pointer"
  | .floatVar _ => "a value of the kernel's own float type"

/-- A shape as an author writes it. -/
def SInfo.shown : SInfo → String
  | .dims [] => "a scalar"
  | .dims ds => "[" ++ ", ".intercalate (ds.map fun d => lengthText d.raw) ++ "]"

def ensureDType (expected actual : DInfo) (ctx : String) : MacroM Unit := do
  unless expected == actual do
    Macro.throwError s!"{ctx}: {expected.shown} is needed here, got {actual.shown}"

/-- Two operands that must have one type. -/
def ensureSameDType (a b : DInfo) (ctx : String) : MacroM Unit := do
  unless a == b do
    if a == .ptr || b == .ptr then
      Macro.throwError s!"{ctx}: a pointer takes an integer offset, `p + k` or `p - k`, and nothing else"
    Macro.throwError s!"{ctx}: {a.shown} does not combine with {b.shown}"

def ensureShape (expected actual : SInfo) (ctx : String) : MacroM Unit := do
  unless expected.sameLengths actual do
    let text := match expected with
      | .dims [] => s!"a scalar is needed here, got a tensor of shape {actual.shown}"
      | _ => s!"the shape is {actual.shown}, and {expected.shown} is needed here"
    Macro.throwError s!"{ctx}: {text}"

/-- A length whose value is one. -/
def termIsOne (t : TSyntax `term) : Bool := lengthValue? t == some 1

/-- Triton 3.7.1 rejects a tensor of more than 2^20 elements
(`TRITON_MAX_TENSOR_NUMEL`). The check applies when every dimension has a
known value. -/
def checkTensorNumel (ctx : String) (shape : SInfo) : MacroM Unit := do
  match shape with
  | .dims ds =>
      let numel? := ds.foldl (fun acc d => do let p ← acc; let n ← lengthValue? d; some (p * n)) (some 1)
      if let some numel := numel? then
        if numel > 1048576 then
          Macro.throwError (ctx ++ ": a tensor of " ++ toString numel ++
            " elements exceeds Triton's maximum of 1048576; Triton rejects this")

def broadcastTerm (a b : SInfo) (ctx : String) :
    MacroM (TSyntax `term × SInfo) := do
  let out ← broadcastTermCore a b
  checkTensorNumel ctx out.2
  return out
where
  broadcastTermCore (left right : SInfo) :
    MacroM (TSyntax `term × SInfo) := do
  match left, right with
  | SInfo.dims [], SInfo.dims [] => pure (← `(Broadcast.nil), SInfo.dims [])
  | SInfo.dims [], SInfo.dims (_ :: _) => pure (← `(Broadcast.scalarL), right)
  | SInfo.dims (_ :: _), SInfo.dims [] => pure (← `(Broadcast.scalarR), left)
  | SInfo.dims (ad :: ads), SInfo.dims (bd :: bds) =>
      if (ad :: ads).length < (bd :: bds).length then
        let (subBc, subShape) ← broadcastTermCore (SInfo.dims (ad :: ads)) (SInfo.dims bds)
        match subShape with
        | SInfo.dims outRest => pure (← `(Broadcast.leadL $subBc), SInfo.dims (bd :: outRest))
      else if (ad :: ads).length > (bd :: bds).length then
        let (subBc, subShape) ← broadcastTermCore (SInfo.dims ads) (SInfo.dims (bd :: bds))
        match subShape with
        | SInfo.dims outRest => pure (← `(Broadcast.leadR $subBc), SInfo.dims (ad :: outRest))
      else
      let (subBc, subShape) ← broadcastTermCore (SInfo.dims ads) (SInfo.dims bds)
      if lengthEq ad bd then
        match subShape with
        | SInfo.dims outRest => pure (← `(Broadcast.consSame $subBc), SInfo.dims (ad :: outRest))
      else if termIsOne ad then
        match subShape with
        | SInfo.dims outRest => pure (← `(Broadcast.consL $subBc), SInfo.dims (bd :: outRest))
      else if termIsOne bd then
        match subShape with
        | SInfo.dims outRest => pure (← `(Broadcast.consR $subBc), SInfo.dims (ad :: outRest))
      else if sameLength ad bd then
        match subShape with
        | SInfo.dims outRest =>
            pure (← `(Broadcast.consEq (by triton_length) $subBc), SInfo.dims (bd :: outRest))
      else
        Macro.throwError s!"{ctx}: the shapes {a.shown} and {b.shown} do not broadcast"

def coerceShape (e : TSyntax `term) (src target : SInfo) (ctx : String) :
    MacroM (TSyntax `term) := do
  if src.eq target then
    pure e
  else
    let (bc, outShape) ← broadcastTerm src target ctx
    ensureShape target outShape ctx
    match src with
    | SInfo.dims [] =>
        let st ← target.term
        `(Op.broadcast $e $st)
    | _ =>
        let st ← target.term
        `(Op.remap $st (Broadcast.leftIndex $bc) $e)

/-- `coerceShape` for the value and the mask of an atomic at a pointer of shape
`target`. Triton 3.7.1 (`broadcast_impl_shape`) broadcasts a scalar and a
tensor of the pointer's rank there. -/
def coerceAtomicOperand (e : TSyntax `term) (src target : SInfo) (ctx : String) :
    MacroM (TSyntax `term) := do
  let .dims source := src
  let .dims lanes := target
  unless source.isEmpty || source.length == lanes.length do
    Macro.throwError (ctx ++ ": a tensor of shape " ++ src.shown ++ " for a pointer of shape " ++ target.shown ++
      "; Triton broadcasts only a tensor of the same rank here and rejects this")
  coerceShape e src target ctx

/-- Whether a Lean term is a runtime argument of the call, which is a tensor. -/
partial def mentionsCallValue (raw : Syntax) : Bool :=
  (raw.isIdent && (raw.getId.eraseMacroScopes.toString.splitOn "CallValue.").length > 1) ||
    raw.getArgs.any mentionsCallValue

/-- Why a runtime argument is no length, count or axis. -/
def runtimeCountMessage : String :=
  ": Triton needs this number when it compiles the kernel, and a runtime argument is known only at the launch"

/-- A length, a count or an axis: numbers and constexpr names of the kernel. A
runtime argument is a tensor in Triton, and no part of one. -/
partial def natDimTerm (ctx : String) (d : TSyntax `tritonExpr) :
    MacroM (TSyntax `term) := do
  if mentionsCallValue d then
    Macro.throwErrorAt d (ctx ++ runtimeCountMessage)
  let unsupported : MacroM (TSyntax `term) :=
    Macro.throwErrorAt d (ctx ++ ": a length is made of numbers and constexpr names of type `Nat` with `+`, `*`, `//`, `%`, `min`, `max` and tl.cdiv")
  let notNatural : MacroM (TSyntax `term) :=
    Macro.throwErrorAt d (ctx ++ ": a length needs a constexpr of type `Nat`, and this number is an `Int` or a real")
  match d with
  | `(tritonExpr| $($t:term)) => do
      if let `(term| ($_:term : $type:term)) := t then
        if ["Int", "Real", "ℝ"].contains (type.raw.reprint.getD "").trimAscii.toString then return ← notNatural
      `(($t : Nat))
  | `(tritonExpr| $n:num) => `(($n : Nat))
  | `(tritonExpr| $i:ident) =>
      let t : TSyntax `term := ⟨i.raw⟩
      `(($t : Nat))
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => do
      let aTerm ← natDimTerm ctx a
      let bTerm ← natDimTerm ctx b
      `(($aTerm / $bTerm : Nat))
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => do
      let aTerm ← natDimTerm ctx a
      let bTerm ← natDimTerm ctx b
      `(($aTerm * $bTerm : Nat))
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => do
      let aTerm ← natDimTerm ctx a
      let bTerm ← natDimTerm ctx b
      `(($aTerm + $bTerm : Nat))
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => do
      let aTerm ← natDimTerm ctx a
      let bTerm ← natDimTerm ctx b
      `(($aTerm % $bTerm : Nat))
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => do
      let aTerm ← natDimTerm ctx a
      let bTerm ← natDimTerm ctx b
      `((min $aTerm $bTerm : Nat))
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr)) => do
      let aTerm ← natDimTerm ctx a
      let bTerm ← natDimTerm ctx b
      `((max $aTerm $bTerm : Nat))
  | `(tritonExpr| triton.cdiv($a:tritonExpr, $b:tritonExpr)) => do
      let aTerm ← natDimTerm ctx a
      let bTerm ← natDimTerm ctx b
      `((($aTerm + $bTerm - 1) / $bTerm : Nat))
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) => do
      let aTerm ← natDimTerm ctx a
      let bTerm ← natDimTerm ctx b
      `((($aTerm + $bTerm - 1) / $bTerm : Nat))
  | `(tritonExpr| ($inner:tritonExpr)) => natDimTerm ctx inner
  | _ => unsupported

end VeriTile.Triton.DSL
