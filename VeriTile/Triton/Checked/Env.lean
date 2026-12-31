import VeriTile.Triton.DSL.Types
import VeriTile.Triton.Core.PythonInteger
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.Field.Rat

/-
The values of the named constants of a kernel, and what a question of the typing rules
(`Condition`) means for them.

The numbers of Python are computed exactly here: a float is an element of an ordered
field `R`. `R = ℝ` is the meaning for real constants, and `R = ℚ` runs. Python rounds every
result to a double. So `check` has no answer to a question about such a result (`answered`), and
it does not accept the kernel then.
-/

namespace VeriTile.Triton.DSL.Checked
open Types

/-- The value of a named constant. -/
inductive Const (R : Type) where
  | int (value : Int)
  | bool (value : Bool)
  | real (value : R)
  | string (value : String)

/-- A kernel has numbers for its constants: `constant i` is the constant `i` of the kernel. -/
def constant (i : Nat) (kind : ConstantKind) : PyExpr := .name (.num .anonymous i) kind

/-- The name of the constant that stands for the index of the loop `j`. -/
def indexName (j : Nat) : Lean.Name := .num (.num .anonymous 0) j

structure Env (R : Type) where
  const : Lean.Name → Const R
  dtype : Lean.Name → FloatDType

/-- The constants `0, 1, …` of a kernel, and its dtype parameters. -/
def Env.of {R} (constants : List (Const R)) (dtypes : List FloatDType := []) : Env R where
  const
    | .num .anonymous i => constants.getD i (.int 0)
    | _ => .int 0
  dtype
    | .num .anonymous i => dtypes.getD i .fp32
    | _ => .fp32

def Env.bind {R} (v : Env R) (name : Lean.Name) (n : Int) : Env R :=
  { v with const := fun m => if m = name then .int n else v.const m }

/-- A finite double as a fraction without a common factor. -/
def fraction (bits : UInt64) : Int × Nat :=
  let b := bits.toNat
  let field := b / 2 ^ 52 % 2048
  let low := b % 2 ^ 52
  let m : Nat := if field = 0 then low else low + 2 ^ 52
  let sign : Int := if b / 2 ^ 63 = 1 then -1 else 1
  if field ≥ 1075 then (sign * (m * 2 ^ (field - 1075) : Nat), 1)
  else
    let den := 2 ^ (1075 - max field 1)
    let common := Nat.gcd m den
    (sign * (m / common : Nat), den / common)

def finite (bits : UInt64) : Bool := bits.toNat / 2 ^ 52 % 2048 ≠ 2047

section
variable {R : Type} [Field R] [LinearOrder R]

def ofBits (bits : UInt64) : R := ((fraction bits).1 : R) / ((fraction bits).2 : R)

namespace Eval

def string (v : Env R) : PyExpr → String
  | .name n .string => match v.const n with | .string s => s | _ => ""
  | .string s => s
  | _ => ""

def holds {α} [LT α] [LE α] [DecidableEq α] [DecidableLT α] [DecidableLE α] (op : CompareOp) (x y : α) : Prop :=
  match op with
  | .lt => x < y | .le => x ≤ y | .gt => y < x | .ge => y ≤ x | .eq => x = y | .ne => x ≠ y

instance {α} [LT α] [LE α] [DecidableEq α] [DecidableLT α] [DecidableLE α] (op : CompareOp) (x y : α) :
    Decidable (holds op x y) := match op with
  | .lt => inferInstanceAs (Decidable (x < y)) | .le => inferInstanceAs (Decidable (x ≤ y))
  | .gt => inferInstanceAs (Decidable (y < x)) | .ge => inferInstanceAs (Decidable (y ≤ x))
  | .eq => inferInstanceAs (Decidable (x = y)) | .ne => inferInstanceAs (Decidable (x ≠ y))

/-- A constant as an integer, and as a float. -/
def constInt : Const R → Int
  | .int n => n
  | .bool b => if b then 1 else 0
  | _ => 0
def constReal (kind : ConstantKind) (c : Const R) : R := match kind, c with
  | .float, .real r => r
  | .string, _ => 0
  | _, c => (constInt c : R)

def intOp (op : BinaryOp) (x y : Int) : Int := match op with
  | .add => x + y | .sub => x - y | .mul => x * y | .floordiv => x.fdiv y | .mod => x.fmod y
  | .and => pythonAnd x y | .or => pythonOr x y | .xor => pythonXor x y
  | .shl => x * 2 ^ y.toNat | .shr => x.fdiv (2 ^ y.toNat) | .pow => x ^ y.toNat
  | .truediv => 0
def realOp (op : BinaryOp) (x y : R) : R := match op with
  | .add => x + y | .sub => x - y | .mul => x * y | .truediv => x / y
  | _ => 0

/-- `not a`, by the values of `a` as an integer, a float and a string. -/
def notOf (kind : ConstantKind) (n : Int) (r : R) (s : String) : Int :=
  if kind = .float then (if r = 0 then 1 else 0) else if kind = .string then (if s = "" then 1 else 0) else if n = 0 then 1 else 0

def compareOf (op : CompareOp) (kind kind' : ConstantKind) (n m : Int) (r q : R) (s t : String) : Int :=
  if kind = .string then (if holds op s t then 1 else 0)
  else if kind = .float ∨ kind' = .float then (if holds op r q then 1 else 0)
  else if holds op n m then 1 else 0

mutual
/-- The value of an integer or a bool, where `True` is 1. -/
def int (v : Env R) : PyExpr → Int
  | .name n k => if k = .string then 0 else constInt (v.const n)
  | .int n => n
  | .bool b => if b then 1 else 0
  | .neg a => - int v a
  | .invert a => - int v a - 1
  | .not a => notOf a.kind (int v a) (real v a) (string v a)
  | .extremum largest a b => if largest then max (int v a) (int v b) else min (int v a) (int v b)
  | .compare op a b => compareOf op a.kind b.kind (int v a) (int v b) (real v a) (real v b) (string v a) (string v b)
  | .binary op a b => intOp op (int v a) (int v b)
  | .toFloat a => int v a
  | .float _ | .string _ | .index .. => 0
/-- The value of any number as a float. -/
def real (v : Env R) : PyExpr → R
  | .name n k => constReal k (v.const n)
  | .float bits => ofBits bits
  | .toFloat a => (int v a : R)
  | .int n => (n : R)
  | .bool b => ((if b then 1 else 0 : Int) : R)
  | .invert a => ((- int v a - 1 : Int) : R)
  | .neg a => if a.kind = .float then - real v a else ((- int v a : Int) : R)
  | .extremum largest a b =>
      if a.kind = .float then (if largest then max (real v a) (real v b) else min (real v a) (real v b))
      else ((if largest then max (int v a) (int v b) else min (int v a) (int v b) : Int) : R)
  | .binary op a b =>
      if op = .truediv ∨ a.kind = .float ∨ b.kind = .float then realOp op (real v a) (real v b)
      else (intOp op (int v a) (int v b) : R)
  | .not a => (notOf a.kind (int v a) (real v a) (string v a) : R)
  | .compare op a b => (compareOf op a.kind b.kind (int v a) (int v b) (real v a) (real v b) (string v a) (string v b) : R)
  | .string _ | .index .. => 0
end

end Eval

/-- `Eval` has Python's value of the expression: Python rounds nothing in it. The kinds are asked first, since
Lean's kernel does not compute the bits of a number that a rule made of others. -/
def exact : PyExpr → Bool
  | .index .. | .toFloat _ => false
  | .name .. | .bool _ | .int _ | .string _ => true
  | .float bits => finite bits
  | .neg a | .invert a | .not a => exact a
  | .extremum _ a b => (a.kind == .float) == (b.kind == .float) && a.kind != .string && exact a && exact b
  | .compare _ a b => (a.kind == .string) == (b.kind == .string) && exact a && exact b
  | .binary op a b => op != .pow && op != .truediv && a.kind != .string && b.kind != .string && a.kind != .float && b.kind != .float &&
      exact a && exact b

/-- The number is certainly not `-0.0`: a real constant has no such value. -/
def signless : PyExpr → Bool
  | .neg _ => false
  | .extremum _ a b => signless a && signless b
  | _ => true

/-- The double that has the value of the nearest fp32, for a finite one. Where fp32 is infinite, it is a double from
`2 ^ 128` on. The spacing of the smallest numbers of fp32 is left out: no 8-bit float lies there. -/
def nearestFloat32 (bits : UInt64) : UInt64 :=
  let (sign, size) := (bits.toNat / 2 ^ 63 * 2 ^ 63, bits.toNat % 2 ^ 63)
  let (kept, lost) := (size / 2 ^ 29, size % 2 ^ 29)
  let up := decide (lost > 2 ^ 28) || decide (lost = 2 ^ 28) && kept % 2 == 1
  -- Up to `2 ^ -150` the nearest fp32 is zero.
  .ofNat (sign + if size ≤ 873 * 2 ^ 52 then 0 else (if up then kept + 1 else kept) * 2 ^ 29)

/-- A finite float of the text, or its negative. -/
def signedLiteral : PyExpr → Bool
  | .float bits => finite bits
  | .neg a => signedLiteral a
  | _ => false

/-- The question as `check` asks it. Triton writes a float in fp32 before it cuts it to 8 bits. -/
def asked : Condition → Condition
  | .inFp8 e5 e => .inFp8 e5 (rounded e)
  | c => c
where
  rounded : PyExpr → PyExpr
    | .float bits => .float (nearestFloat32 bits)
    | .neg a => .neg (rounded a)
    | e => e

/-- `Condition.Is` gives Python's answer to the question. What says otherwise is a number that Python rounds, or one
that is infinite. An integer as a float is rounded too, and `Condition.Is` has that. -/
def answered : Condition → Bool
  | .normalFloat32 (.toFloat a) | .inFp8 _ (.toFloat a) => exact a
  | .ordered (.toFloat _) | .normalFloat32 (.float _) => true
  | .ordered e => signless e && exact e
  | .inFp8 _ e => signedLiteral e
  | .computes _ => false
  | c => exact c.expr

-- `Nat.beq` is one step for Lean's kernel, `x = y` is many.
/-- `x` is in the list. -/
def member (x : Nat) : List Nat → Bool
  | [] => false
  | y :: ys => match Nat.beq x y with
      | true => true
      | false => member x ys

/-- The numbers of an 8-bit float type that are not negative, in parts of `2 ^ 16`, without infinity. -/
def fp8Sizes (e5 : Bool) : List Nat :=
  let (digits, unit, count) : Nat × Nat × Nat := if e5 then (4, 1, 124) else (8, 2 ^ 7, 127)
  (List.range count).map fun n =>
    let (e, m) := (n / digits, n % digits)
    (if e = 0 then m else (m + digits) * 2 ^ (e - 1)) * unit

/-- The numbers of an 8-bit float type, without infinities. -/
def fp8Numbers (e5 : Bool) : List ℚ :=
  (fp8Sizes e5).map (fun n : Nat => (n : ℚ) / 2 ^ 16) ++ (fp8Sizes e5).map fun n : Nat => - ((n : ℚ) / 2 ^ 16)

/-- `Condition.Is` of `inFp8` for a fraction, without a search in the fractions. -/
def isFp8 (e5 : Bool) (x : ℚ) : Bool :=
  let parts := x.num.natAbs * 2 ^ 16
  (parts % x.den == 0 && member (parts / x.den) (fp8Sizes e5)) || (e5 && decide ((2 ^ 128 - 2 ^ 103 - 2 ^ 74) * x.den ≤ x.num.natAbs))

/-- A float of the text that is infinite or nan. -/
def isInfinite : PyExpr → Bool
  | .float bits => !finite bits
  | _ => false

/-- What a question says of the constants. -/
def _root_.VeriTile.Triton.DSL.Condition.Is (v : Env R) : Condition → Prop
  | .between e low high =>
      (match low with | some n => n ≤ Eval.int v e | none => True) ∧ (match high with | some n => Eval.int v e ≤ n | none => True)
  | .truth e =>
      if e.kind = .float then Eval.real v e ≠ 0 else if e.kind = .string then Eval.string v e ≠ "" else Eval.int v e ≠ 0
  | .normalFloat32 e =>
      let x : R := Eval.real v e
      -- The largest number of fp32, and half the way to the next double: an integer up to there becomes this double.
      let largest : R := ((2 ^ 128 - 2 ^ 104 + 2 ^ 74 : Nat) : R)
      isInfinite e = true ∨ x = 0 ∨ (x ≤ largest ∧ -x ≤ largest ∧ (1 ≤ ((2 ^ 126 : Nat) : R) * x ∨ 1 ≤ -(((2 ^ 126 : Nat) : R) * x)))
  | .ordered e => match e with
      | .float bits => bits.toNat ≠ 2 ^ 63
      | _ => True
  | .inFp8 e5 e =>
      -- fp8e5 has an infinity, and fp32 has one for the integers from here on.
      let infinite : R := ((2 ^ 128 - 2 ^ 103 - 2 ^ 74 : Nat) : R)
      (∃ q ∈ fp8Numbers e5, Eval.real v e = (q.num : R) / (q.den : R)) ∨
        (e5 = true ∧ (infinite ≤ Eval.real v e ∨ infinite ≤ - Eval.real v e))
  | .powerOfTwo e => Eval.int v e = (2 ^ (Eval.int v e).toNat.log2 : Nat)
  | .computes e =>
      let largest : R := ((2 ^ 1024 - 2 ^ 970 : Nat) : R)
      Eval.real v e < largest ∧ - Eval.real v e < largest

instance (v : Env R) (c : Condition) : Decidable (c.Is v) := match c with
  | .between e low high =>
      have : Decidable (match low with | some n => n ≤ Eval.int v e | none => True) := match low with
        | some n => inferInstanceAs (Decidable (n ≤ Eval.int v e))
        | none => isTrue trivial
      have : Decidable (match high with | some n => Eval.int v e ≤ n | none => True) := match high with
        | some n => inferInstanceAs (Decidable (Eval.int v e ≤ n))
        | none => isTrue trivial
      inferInstanceAs (Decidable (_ ∧ _))
  | .ordered e => match e with
      | .float bits => inferInstanceAs (Decidable (bits.toNat ≠ 2 ^ 63))
      | .name .. | .index .. | .bool _ | .int _ | .string _ | .binary .. | .compare .. | .neg _ | .invert _ | .not _ | .toFloat _
      | .extremum .. => isTrue trivial
  | .truth e | .normalFloat32 e | .inFp8 _ e | .powerOfTwo e | .computes e => by unfold Condition.Is; infer_instance

/-- An expression without a named constant. -/
def closed : PyExpr → Bool
  | .name .. | .index .. => false
  | .bool _ | .int _ | .float _ | .string _ => true
  | .neg a | .invert a | .not a | .toFloat a => closed a
  | .binary _ a b | .compare _ a b | .extremum _ a b => closed a && closed b

/-- The answer to a question about numbers of the text, which are fractions. -/
def literalAnswer (c : Condition) : Option Bool :=
  if closed c.expr then some (match c with
    | .inFp8 e5 e => isFp8 e5 (Eval.real (Env.of []) e)
    | c => decide (c.Is (Env.of (R := ℚ) []))) else none

/-- The answer to a question. -/
def Env.answer (v : Env R) (c : Condition) : Bool := decide (c.Is v)

end

end VeriTile.Triton.DSL.Checked
