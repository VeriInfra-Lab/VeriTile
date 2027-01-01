import VeriTile.Triton.Core.Types
import VeriTile.Triton.DSL.PythonFloat
import Lean.Data.Name

/-
Named constants of a kernel, and answers that depend on them.

A kernel is written once for all values of a `constexpr` parameter, but Triton
compiles it for one value at a time, and the value may decide the type of an
expression, the code that Triton visits, or whether it compiles the kernel at all.
The same holds of a dtype parameter.

So a rule does not assume anything of such a value. It asks a `Condition`, and
its result (`Cases`) has an answer for each case. Whoever wants an answer has to
say what holds of the constants.
-/

namespace VeriTile.Triton.DSL

deriving instance Hashable for FloatDType

/-! ## Expressions over named constants -/

/-- The binary operators that give a number, without the comparisons. -/
inductive BinaryOp where
  | add | sub | mul | truediv | floordiv | mod | pow | and | or | xor | shl | shr
  deriving DecidableEq, Ord, Hashable, Repr

inductive CompareOp where
  | lt | le | gt | ge | eq | ne
  deriving DecidableEq, Ord, Hashable, Repr

def BinaryOp.symbol : BinaryOp → String
  | .add => "+" | .sub => "-" | .mul => "*" | .truediv => "/" | .floordiv => "//" | .mod => "%"
  | .pow => "**" | .and => "&" | .or => "|" | .xor => "^" | .shl => "<<" | .shr => ">>"

def CompareOp.symbol : CompareOp → String
  | .lt => "<" | .le => "<=" | .gt => ">" | .ge => ">=" | .eq => "==" | .ne => "!="

/-- What the operator says of two values in this order, `none` for a nan. -/
def CompareOp.holds (op : CompareOp) (found : Option Ordering) : Bool :=
  match op, found with
  | .ne, none => true
  | _, none => false
  | .lt, some o => o == .lt
  | .le, some o => o != .gt
  | .gt, some o => o == .gt
  | .ge, some o => o != .lt
  | .eq, some o => o == .eq
  | .ne, some o => o != .eq

/-- `b op a` for `a op b`. -/
def CompareOp.swap : CompareOp → CompareOp
  | .lt => .gt | .le => .ge | .gt => .lt | .ge => .le | .eq => .eq | .ne => .ne

/-- What kind of value a named constant has. -/
inductive ConstantKind where
  | bool
  /-- A Lean `Nat`, which is not negative. -/
  | natural
  | integer | float | string
  deriving DecidableEq, Ord, Hashable, Repr

local instance : Ord Lean.Name := ⟨Lean.Name.cmp⟩

/-- A Python expression over named constants. Triton knows its value when it
compiles the kernel, and the DSL does not. -/
inductive PyExpr where
  | name (name : Lean.Name) (kind : ConstantKind)
  /-- The index of a `tl.static_range` whose indices are not known. It stands for
  each of them. A number at the end of the name tells two loops apart. -/
  | index (name : Lean.Name) (start stop step : PyExpr)
  | bool (value : Bool)
  | int (value : Int)
  | float (bits : UInt64)
  | string (value : String)
  | binary (op : BinaryOp) (a b : PyExpr)
  | compare (op : CompareOp) (a b : PyExpr)
  | neg (a : PyExpr)
  | invert (a : PyExpr)
  | not (a : PyExpr)
  | toFloat (a : PyExpr)
  | extremum (largest : Bool) (a b : PyExpr)
  deriving DecidableEq, Hashable, Repr

/-- The order of the constructors, then that of their parts. Lean's kernel evaluates it, as
a proof about a rule needs (`Checked/`); a derived order of a recursive type is opaque there. -/
def PyExpr.order : PyExpr → PyExpr → Ordering
  | .name n k, .name m l => (Ord.compare n m).then (Ord.compare k l)
  | .index n a b c, .index m d e f => (Ord.compare n m).then ((a.order d).then ((b.order e).then (c.order f)))
  | .bool a, .bool b => Ord.compare a b
  | .int a, .int b => Ord.compare a b
  | .float a, .float b => Ord.compare a.toNat b.toNat
  | .string a, .string b => Ord.compare a b
  | .binary o a b, .binary p c d => (Ord.compare o p).then ((a.order c).then (b.order d))
  | .compare o a b, .compare p c d => (Ord.compare o p).then ((a.order c).then (b.order d))
  | .neg a, .neg b | .invert a, .invert b | .not a, .not b | .toFloat a, .toFloat b => a.order b
  | .extremum l a b, .extremum m c d => (Ord.compare l m).then ((a.order c).then (b.order d))
  | a, b => Ord.compare (rank a) (rank b)
where
  rank : PyExpr → Nat
    | .name .. => 0 | .index .. => 1 | .bool _ => 2 | .int _ => 3 | .float _ => 4 | .string _ => 5 | .binary .. => 6
    | .compare .. => 7 | .neg _ => 8 | .invert _ => 9 | .not _ => 10 | .toFloat _ => 11 | .extremum .. => 12

instance : Ord PyExpr := ⟨PyExpr.order⟩

namespace PyExpr

def kind : PyExpr → ConstantKind
  | .name _ kind => kind
  | .index .. | .int _ | .invert _ => .integer
  | .bool _ | .compare .. | .not _ => .bool
  | .float _ | .toFloat _ => .float
  | .string _ => .string
  | .neg a => if a.kind == .float then .float else .integer
  | .extremum _ a _ => a.kind
  | .binary op a b =>
      if a.kind == .string || b.kind == .string then .string
      else if op == .truediv || a.kind == .float || b.kind == .float then .float
      else if (op matches .and | .or | .xor) && a.kind == .bool && b.kind == .bool then .bool
      else .integer

/-- The integer is certainly not negative, whatever the constants are. -/
def nonneg : PyExpr → Bool
  | .name _ kind => (kind matches .natural | .bool)
  | .index _ start stop step => match step with
      | .int s => if s ≥ 0 then start.nonneg else stop.nonneg
      | _ => start.nonneg && stop.nonneg
  | .int n => n ≥ 0
  | .bool _ | .compare .. | .not _ => true
  | .extremum largest a b => if largest then a.nonneg || b.nonneg else a.nonneg && b.nonneg
  | .binary op a b => match op with
      | .add | .mul | .floordiv | .or | .xor => a.nonneg && b.nonneg
      | .and => a.nonneg || b.nonneg
      | .shl | .shr => a.nonneg
      | .mod => b.nonneg
      | .pow => a.nonneg || (match b with | .int n => n % 2 == 0 | _ => false)
      | .sub | .truediv => false
  | .float _ | .string _ | .neg _ | .invert _ | .toFloat _ => false

end PyExpr

/-! ### Integers in a range, and sums

`n + 1` is positive, `n - n` is zero and `n + 1 > 5` asks the same as `n > 4`. So
a question about an integer is put to a sum of products without a constant term. -/

/-- Integers from the first to the second. A missing end is no bound. -/
structure Interval where
  low : Option Int := none
  high : Option Int := none
  deriving DecidableEq, Repr

namespace Interval

def isEmpty : Interval → Bool
  | ⟨some low, some high⟩ => low > high
  | _ => false

private def join (f : Int → Int → Int) : Option Int → Option Int → Option Int
  | some x, some y => some (f x y)
  | x, y => x.or y

private def both (f : Int → Int → Int) : Option Int → Option Int → Option Int
  | some x, some y => some (f x y)
  | _, _ => none

/-- The integers of both. -/
def meet (a b : Interval) : Interval := ⟨join max a.low b.low, join min a.high b.high⟩

/-- The integers of `a` that are not in `b`. -/
def without (a b : Interval) : List Interval :=
  (b.low.toList.map fun low => a.meet { high := some (low - 1) }) ++
    (b.high.toList.map fun high => a.meet { low := some (high + 1) })

/-- The sums of an integer of `a` and one of `b`; the other operations likewise. -/
def add (a b : Interval) : Interval := ⟨both (· + ·) a.low b.low, both (· + ·) a.high b.high⟩

def neg (a : Interval) : Interval := ⟨a.high.map (- ·), a.low.map (- ·)⟩

def scale (n : Int) (a : Interval) : Interval :=
  if n == 0 then ⟨some 0, some 0⟩
  else if n > 0 then ⟨a.low.map (n * ·), a.high.map (n * ·)⟩ else ⟨a.high.map (n * ·), a.low.map (n * ·)⟩

def mul (a b : Interval) : Interval := match a, b with
  | ⟨some n, some m⟩, b => if n == m then b.scale n else general a b
  | a, ⟨some n, some m⟩ => if n == m then a.scale n else general a b
  | a, b => general a b
where
  general (a b : Interval) : Interval := match a, b with
    | ⟨some p, some q⟩, ⟨some r, some s⟩ =>
        ⟨some (min (min (p * r) (p * s)) (min (q * r) (q * s))), some (max (max (p * r) (p * s)) (max (q * r) (q * s)))⟩
    | ⟨some p, _⟩, ⟨some r, _⟩ => if p ≥ 0 && r ≥ 0 then ⟨some (p * r), none⟩ else {}
    | _, _ => {}

/-- Intervals in their order that do not meet, for a set of integers. -/
abbrev Set := List Interval

/-- The integers of `s` that are in `a`. -/
def Set.meet (s : Set) (a : Interval) : Set := (s.map (·.meet a)).filter (!·.isEmpty)

/-- The integers of `s` that are not in `a`. -/
def Set.without (s : Set) (a : Interval) : Set := (s.flatMap (·.without a)).filter (!·.isEmpty)

/-- The integers of both sets together. -/
def Set.union (s t : Set) : Set :=
  let before (a b : Interval) : Bool := match a.low, b.low with
    | none, _ => true
    | _, none => false
    | some x, some y => x ≤ y
  -- The last interval stands first.
  ((s ++ t).mergeSort before).foldl (init := []) (fun all a => match all with
    | [] => [a]
    | last :: rest =>
        let touches : Bool := match last.high, a.low with
          | some x, some y => y ≤ x + 1
          | _, _ => true
        if touches then ⟨last.low, both max last.high a.high⟩ :: rest else a :: all) |>.reverse

/-- What is left of a division by `period`, unless it takes all values. An interval that
no multiple of the period cuts has the remainders of its ends. -/
def Set.remainders (s : Set) (period : Int) : Option Set := do
  let parts ← s.mapM fun
    | ⟨some low, some high⟩ =>
        if period > 0 && low.fdiv period == high.fdiv period then some (⟨some (low.fmod period), some (high.fmod period)⟩ : Interval) else none
    | _ => none
  return parts.foldl (fun all a => Set.union all [a]) []

end Interval

namespace PyExpr

/-- The integers that the expression may be, as far as its form says. An index lies
between the ends of its loop. -/
def interval : PyExpr → Interval
  | .int n => ⟨some n, some n⟩
  | .bool b => let n : Int := if b then 1 else 0; ⟨some n, some n⟩
  | .index _ start stop (.int step) =>
      if step > 0 then ⟨start.interval.low, stop.interval.high.map (· - 1)⟩
      else ⟨stop.interval.low.map (· + 1), start.interval.high⟩
  | .neg a => a.interval.neg
  | .invert a => a.interval.neg.add ⟨some (-1), some (-1)⟩
  | .extremum largest a b =>
      let (a, b) := (a.interval, b.interval)
      if largest then ⟨Interval.join max a.low b.low, Interval.both max a.high b.high⟩
      else ⟨Interval.both min a.low b.low, Interval.join min a.high b.high⟩
  | .binary op a b =>
      let (x, y) := (a.interval, b.interval)
      let found : Interval := match op, b with
        | .add, _ => x.add y
        | .sub, _ => x.add y.neg
        | .mul, _ => x.mul y
        | .and, .int n => if n ≥ 0 then ⟨some 0, some n⟩ else {}
        | .floordiv, .int n => if n > 0 then ⟨x.low.map (·.fdiv n), x.high.map (·.fdiv n)⟩ else {}
        | .mod, .int n => if n > 0 then ⟨some 0, some (n - 1)⟩ else if n < 0 then ⟨some (n + 1), some 0⟩ else {}
        | _, _ => {}
      found.meet (usual (.binary op a b))
  | e => usual e
where
  usual (e : PyExpr) : Interval :=
    if e.kind == .bool then ⟨some 0, some 1⟩ else if e.nonneg then { low := some 0 } else {}

/-- A sum of products of expressions, each with its factor, without zeros, in
order. The number without an expression comes first. -/
abbrev Sum := List (List PyExpr × Int)

namespace Sum

private def order (a b : List PyExpr) : Ordering := match a, b with
  | [], [] => .eq
  | [], _ => .lt
  | _, [] => .gt
  | x :: a, y :: b => (Ord.compare x y).then (order a b)

def insert (part : List PyExpr) (factor : Int) : Sum → Sum
  | [] => if factor == 0 then [] else [(part, factor)]
  | (other, n) :: rest => match order part other with
      | .lt => if factor == 0 then (other, n) :: rest else (part, factor) :: (other, n) :: rest
      | .eq => if factor + n == 0 then rest else (other, factor + n) :: rest
      | .gt => (other, n) :: insert part factor rest

def add (a b : Sum) : Sum := a.foldl (fun all (part, n) => insert part n all) b
def scale (n : Int) (a : Sum) : Sum := if n == 0 then [] else a.map fun (part, m) => (part, n * m)

/-- The factors of a product in order. The sort of the library does not reduce in Lean's kernel. -/
private def sorted (factors : List PyExpr) : List PyExpr := factors.foldr put []
where
  put (x : PyExpr) : List PyExpr → List PyExpr
    | [] => [x]
    | y :: rest => if Ord.compare x y != .gt then x :: y :: rest else y :: put x rest

def mul (a b : Sum) : Sum :=
  a.foldl (init := []) fun all (x, n) => b.foldl (init := all) fun all (y, m) =>
    insert (sorted (x ++ y)) (n * m) all

/-- The number, and the rest. -/
def split : Sum → Int × Sum
  | ([], n) :: rest => (n, rest)
  | all => (0, all)

/-- The integers that the sum may be. -/
def interval (a : Sum) : Interval :=
  a.foldl (init := ⟨some 0, some 0⟩) fun all (part, n) =>
    let square : Bool := match part with | [x, y] => x == y | _ => false
    let product := part.foldl (fun (all : Interval) x => all.mul x.interval) ⟨some 1, some 1⟩
    all.add ((if square then product.meet { low := some 0 } else product).scale n)

/-- The sum as Python writes it. -/
def expr (a : Sum) : PyExpr :=
  let product : List PyExpr → Option PyExpr
    | [] => none
    | x :: rest => some (rest.foldl (.binary .mul) x)
  let positive := a.filter (·.2 > 0) ++ a.filter (·.2 < 0)
  (positive.foldl (init := (none : Option PyExpr)) fun all (part, n) =>
    let size := PyExpr.int n.natAbs
    let part := match product part with
      | none => size
      | some x => if n.natAbs == 1 then x else .binary .mul size x
    match all with
    | none => some (if n < 0 then .neg part else part)
    | some all => some (.binary (if n < 0 then .sub else .add) all part)).getD (.int 0)

end Sum

/-- So many products are multiplied out at most. -/
private def largestProduct : Nat := 16

/-- An integer as a sum. What is no sum or product is one expression of it. -/
def sum (e : PyExpr) : Sum := match e with
  | .int n => if n == 0 then [] else [([], n)]
  | .bool b => if b then [([], 1)] else []
  | .neg a => if isInteger a then a.sum.scale (-1) else [([e], 1)]
  | .invert a => (a.sum.scale (-1)).add [([], -1)]
  | .binary op a b =>
      if !isInteger a || !isInteger b then [([e], 1)] else match op with
      | .add => a.sum.add b.sum
      | .sub => a.sum.add (b.sum.scale (-1))
      | .mul => let (x, y) := (a.sum, b.sum); if x.length * y.length ≤ largestProduct then x.mul y else [([e], 1)]
      | _ => [([e], 1)]
  | e => [([e], 1)]
where
  isInteger (e : PyExpr) : Bool := e.kind matches .integer | .natural | .bool

/-- The integers that the expression may be. -/
def possible (e : PyExpr) : Interval := e.interval.meet e.sum.interval

/-- What a remainder is taken of, and any other expression itself. Two expressions with
one base know something of each other: `n` below 2 and at least 1 makes `n % 2` one. -/
def base : PyExpr → PyExpr
  | .binary .mod a (.int _) => a
  | e => e

/-- It stands for more than one value for given constants. -/
def hasIndex : PyExpr → Bool
  | .index .. => true
  | .name .. | .bool _ | .int _ | .float _ | .string _ => false
  | .neg a | .invert a | .not a | .toFloat a => a.hasIndex
  | .binary _ a b | .compare _ a b | .extremum _ a b => a.hasIndex || b.hasIndex

/-- The integer, or its size if it is too long to read. -/
def showInt (n : Int) : String :=
  if n.natAbs.log2 < 256 then toString n
  else s!"<{if n < 0 then "a negative" else "an"} integer of {n.natAbs.log2 + 1} bits>"

/-- The name without the numbers that tell it from others with the same text, and
without the word after such a number: `y.7.last` is the last index `y`. -/
private def written : Lean.Name → Lean.Name
  | .num n _ | .str (.num n _) _ => written n
  | n => n

/-- The expression in Python. -/
def describe : PyExpr → String
  | .name n _ | .index n .. => (written n).toString (escape := false)
  | .bool b => if b then "True" else "False"
  | .int n => showInt n
  | .float bits => PyFloat.repr (Float.ofBits bits)
  | .string s => s.quote
  | .binary op a b => s!"{part a a.describe} {op.symbol} {part b b.describe}"
  | .compare op a b => s!"{part a a.describe} {op.symbol} {part b b.describe}"
  | .neg a => s!"-{part a a.describe}"
  | .invert a => s!"~{part a a.describe}"
  | .not a => s!"not {part a a.describe}"
  | .toFloat a => s!"float({a.describe})"
  | .extremum largest a b => s!"{if largest then "max" else "min"}({a.describe}, {b.describe})"
where
  /-- An operand in parentheses, unless it is a single thing. The name of a constant may be a whole
  expression, such as `q + 3`. -/
  part (e : PyExpr) (text : String) : String :=
    let isLong := e matches .name .. && text.contains ' '
    if isLong || e matches .binary .. | .compare .. | .neg _ | .invert _ | .not _ then s!"({text})" else text

instance : ToString PyExpr := ⟨describe⟩

end PyExpr

/-- A value that Triton knows while it compiles. The DSL knows it as well, unless
it depends on a named constant. -/
inductive PyValue (α : Type) where
  | known (value : α)
  | unknown (expr : PyExpr)
  deriving DecidableEq, Repr

def PyValue.value? {α} : PyValue α → Option α
  | .known a => some a
  | .unknown _ => none

/-! ## Conditions -/

/-- A question about an expression over named constants. -/
inductive Condition where
  /-- The integer lies in the range. A missing end is no bound. -/
  | between (e : PyExpr) (low high : Option Int)
  /-- Python's `bool(e)`. -/
  | truth (e : PyExpr)
  /-- The float is zero, infinite, nan, or of a size that fp32 holds as a normal number. -/
  | normalFloat32 (e : PyExpr)
  /-- The number is neither nan nor `-0.0`. -/
  | ordered (e : PyExpr)
  /-- fp8e5 or fp8e4nv has the number exactly, after it was rounded to fp32. -/
  | inFp8 (e5 : Bool) (e : PyExpr)
  | powerOfTwo (e : PyExpr)
  /-- Python computes the expression without an error, and the result is no
  complex number. -/
  | computes (e : PyExpr)
  deriving DecidableEq, Ord, Hashable, Repr

namespace Condition

def expr : Condition → PyExpr
  | .between e _ _ | .truth e | .normalFloat32 e | .ordered e | .inFp8 _ e | .powerOfTwo e | .computes e => e

/-- The same condition about `e`. -/
def about (e : PyExpr) : Condition → Condition
  | .between _ low high => .between e low high
  | .truth _ => .truth e
  | .normalFloat32 _ => .normalFloat32 e
  | .ordered _ => .ordered e
  | .inFp8 e5 _ => .inFp8 e5 e
  | .powerOfTwo _ => .powerOfTwo e
  | .computes _ => .computes e

/-- The condition as a statement, or its opposite. -/
def describe (c : Condition) (holds : Bool := true) : String :=
  let is := if holds then "is" else "is not"
  match c with
  | .between e (some low) (some high) =>
      if low == high then s!"`{e}` {is} {PyExpr.showInt low}"
      else s!"`{e}` {if holds then "lies" else "does not lie"} between {PyExpr.showInt low} and {PyExpr.showInt high}"
  | .between e (some low) none => s!"`{e}` is {if holds then "at least" else "less than"} {PyExpr.showInt low}"
  | .between e none (some high) => s!"`{e}` is {if holds then "at most" else "greater than"} {PyExpr.showInt high}"
  | .between e none none => s!"`{e}` {is} an integer"
  | .truth e => s!"`{e}` is {if holds then "true" else "false"}"
  | .normalFloat32 e => s!"`{e}` {is} zero, infinite, nan or a normal number of fp32"
  | .ordered e => s!"`{e}` is {if holds then "neither nan nor" else "nan or"} -0.0"
  | .inFp8 e5 e => s!"`{e}` {is} exactly a number of {if e5 then "fp8e5" else "fp8e4nv"}"
  | .powerOfTwo e => s!"`{e}` {is} a power of two"
  | .computes e => s!"Python {if holds then "computes" else "has no real result for"} `{e}`"

end Condition

/-! ## Results that depend on the constants -/

/-- What follows if a condition does not decide the same way for all constants. -/
inductive Role where
  /-- The rule has a result for both answers, and a kernel is one term for both.
  Example: the condition of an `if`. -/
  | both
  /-- The result has another type for the other answer, or is an error. The usual
  answer is `answer`. Example: an integer fits int32. With `Fact.allAnswers` both
  answers count, as for `both`. -/
  | expect (answer : Bool)
  deriving DecidableEq, Repr

/-- A result for each case of the named constants and dtype parameters. -/
inductive Cases (ε α : Type) where
  | ok (value : α)
  | error (reason : ε)
  /-- `next b` is the result if the condition is `b`. A condition about an index
  is `b` if it is `b` for every index. If it is not the same for every index, the
  DSL has no result. -/
  | ask (condition : Condition) (role : Role) (next : Bool → Cases ε α)
  /-- `next d` is the result if the dtype parameter is `d`. -/
  | askDType (parameter : Lean.Name) (next : FloatDType → Cases ε α)

namespace Cases
variable {ε : Type}

protected def bind {α β} (x : Cases ε α) (f : α → Cases ε β) : Cases ε β :=
  match x with
  | .ok a => f a
  | .error e => .error e
  | .ask c role next => .ask c role fun b => (next b).bind f
  | .askDType p next => .askDType p fun d => (next d).bind f

instance : Monad (Cases ε) where
  pure := .ok
  bind := Cases.bind

protected def map {α β} (f : α → β) (x : Cases ε α) : Cases ε β := f <$> x

def mapError {ε' α} (f : ε → ε') : Cases ε α → Cases ε' α
  | .ok a => .ok a
  | .error e => .error (f e)
  | .ask c role next => .ask c role fun b => (next b).mapError f
  | .askDType p next => .askDType p fun d => (next d).mapError f

instance : MonadLift (Except ε) (Cases ε) where
  monadLift
    | .ok a => .ok a
    | .error e => .error e

/-- The result where every condition and dtype parameter has the given value. -/
def resolve {α} (holds : Condition → Bool) (dtype : Lean.Name → FloatDType) : Cases ε α → Except ε α
  | .ok a => .ok a
  | .error e => .error e
  | .ask c _ next => (next (holds c)).resolve holds dtype
  | .askDType p next => (next (dtype p)).resolve holds dtype

/-- The laws of a monad: a rule may be split into steps in any way. -/
instance : LawfulMonad (Cases ε) := LawfulMonad.mk'
  (id_map := fun x => by
    induction x with
    | ok | error => rfl
    | ask c role next ih => exact congrArg (Cases.ask c role) (funext ih)
    | askDType p next ih => exact congrArg (Cases.askDType p) (funext ih))
  (pure_bind := fun _ _ => rfl)
  (bind_assoc := fun x f g => by
    induction x with
    | ok | error => rfl
    | ask c role next ih => exact congrArg (Cases.ask c role) (funext ih)
    | askDType p next ih => exact congrArg (Cases.askDType p) (funext ih))

/-- For given values, the steps of a rule are taken one after the other. So a
condition that a step asks is not lost in the whole. -/
theorem resolve_bind {α β} (holds : Condition → Bool) (dtype : Lean.Name → FloatDType)
    (x : Cases ε α) (f : α → Cases ε β) :
    (x >>= f).resolve holds dtype = x.resolve holds dtype >>= fun a => (f a).resolve holds dtype := by
  induction x with
  | ok | error => rfl
  | ask c _ next ih => exact ih (holds c)
  | askDType p next ih => exact ih (dtype p)

/-- Whether the integer lies in the range. The question is about the sum without
its number and its common factor, so two ways to write it are one question. That
of a quotient is about the dividend: `n // 2 == 3` holds for `n` from 6 to 7. At most
`quotients` quotients are opened that stand in each other. -/
def between (e : PyExpr) (low high : Option Int) (role : Role) (quotients : Nat := 8) : Cases ε Bool :=
  let (e, low, high) := shifted e low high
  let (number, rest) := e.sum.split
  let factor : Int := (rest.foldl (fun all (_, n) => Nat.gcd all n.natAbs) 0 : Nat)
  -- The first expression of the question has a positive factor.
  let factor := if rest.head?.any (·.2 < 0) then -factor else factor
  if factor == 0 then .ok (low.all (· ≤ number) && high.all (number ≤ ·)) else
  let asked := PyExpr.Sum.expr (rest.map fun (part, n) => (part, n / factor))
  let least (n : Int) (by_ : Int) := -((-n).fdiv by_)
  let (low, high) := (low.map (· - number), high.map (· - number))
  let wanted : Interval := if factor > 0 then ⟨low.map (least · factor), high.map (·.fdiv factor)⟩
    else ⟨high.map fun n => least (-n) (-factor), low.map fun n => (-n).fdiv (-factor)⟩
  let possible := if number == 0 && factor == 1 then asked.possible.meet e.possible else asked.possible
  let wanted := wanted.meet possible
  if wanted.isEmpty then .ok false
  else if wanted == possible then .ok true
  else if asked.kind == .bool then .ask (.truth asked) role fun b => .ok (b == (wanted.low == some 1))
  else match asked, quotients with
    | .binary .floordiv a (.int by_), quotients + 1 =>
        if by_ > 0 then between a (wanted.low.map (· * by_)) (wanted.high.map fun n => (n + 1) * by_ - 1) role quotients
        else if by_ < 0 then between a (wanted.high.map fun n => (n + 1) * by_ + 1) (wanted.low.map (· * by_)) role quotients
        else .ask (.between asked wanted.low wanted.high) role .ok
    | _, _ => .ask (.between asked wanted.low wanted.high) role .ok
where
  /-- `(n - 1) % 2 == 0` is `n % 2 == 1`. -/
  shifted (e : PyExpr) (low high : Option Int) : PyExpr × Option Int × Option Int := match e, low, high with
    | .binary .mod a (.int period), some value, some other =>
        let (number, rest) := a.sum.split
        if number == 0 || value != other || !(0 ≤ value && value < period) then (e, low, high) else
          let value := (value - number) % period
          (.binary .mod (PyExpr.Sum.expr rest) (.int period), some value, some value)
    | _, _, _ => (e, low, high)

/-- Python's `bool(e)`. A comparison of two integers is a question about a range. -/
def truth (e : PyExpr) (role : Role) : Cases ε Bool :=
  let flip : Role := match role with | .both => .both | .expect b => .expect (!b)
  let range (op : CompareOp) (a : PyExpr) (n : Int) : Cases ε Bool := match op with
    | .lt => between a none (some (n - 1)) role
    | .le => between a none (some n) role
    | .gt => between a (some (n + 1)) none role
    | .ge => between a (some n) none role
    | .eq => between a (some n) (some n) role
    | .ne => (! ·) <$> between a (some n) (some n) flip
  let isInteger (a : PyExpr) := a.kind matches .integer | .natural | .bool
  match e with
  | .bool b => .ok b
  | .not a => (! ·) <$> truth a flip
  | .compare op a b =>
      if !isInteger a || !isInteger b then .ask (.truth e) role .ok
      else match a, b with
        | a, .int n => range op a n
        | .int n, b => range op.swap b n
        | a, b => range op (.binary .sub a b) 0
  | e => .ask (.truth e) role .ok

end Cases

/-! ## Facts -/

/-- What one case says of the constants. -/
inductive Fact where
  /-- For a condition about an index: at every index. -/
  | condition (condition : Condition) (holds : Bool)
  /-- The condition holds at some indices only. -/
  | mixed (condition : Condition)
  | dtype (parameter : Lean.Name) (value : FloatDType)
  /-- This says nothing of the constants: an answer that is not the usual one counts too, such
  as an integer that does not fit its type (`Role.expect`). -/
  | allAnswers
  deriving DecidableEq, Hashable, Repr

/-- The facts of one case, in the order in which a rule asked for them. -/
abbrev Facts := List Fact

namespace Facts

/-- The integers that `facts` leave for `e` where they speak of `e` itself. -/
private def leave (facts : Facts) (e : PyExpr) : Interval.Set :=
  facts.foldl (init := [e.possible]) fun all fact => match fact with
    | .condition (.between d low high) holds =>
        if d != e then all else if holds then Interval.Set.meet all ⟨low, high⟩ else Interval.Set.without all ⟨low, high⟩
    | _ => all

/-- The integers that `e` may be where the facts hold. -/
def integers (facts : Facts) (e : PyExpr) : Interval.Set :=
  let own := facts.leave e
  match e with
  | .binary .mod a (.int period) => match (facts.leave a).remainders period with
      | some known => known.flatMap (Interval.Set.meet own)
      | none => own
  | _ => own

/-- What the facts say of a condition, `none` if they do not decide it. -/
def answer (facts : Facts) (c : Condition) : Option Bool :=
  let same := facts.findSome? fun
    | .condition d holds => if d == c then some holds else none
    | _ => none
  match same, c with
  | some holds, _ => some holds
  | none, .between e low high =>
      let possible := facts.integers e
      if (Interval.Set.meet possible ⟨low, high⟩).isEmpty then some false
      else if (Interval.Set.without possible ⟨low, high⟩).isEmpty then some true
      else none
  | none, _ => none

/-- The facts that say that `e` is one of `integers`: its range, and the gaps in it. -/
def ofIntegers (e : PyExpr) (integers : Interval.Set) : Facts :=
  let (first, last) := (integers.head?.bind (·.low), integers.getLast?.bind (·.high))
  let range := if (⟨first, last⟩ : Interval) == e.possible then [] else [Fact.condition (.between e first last) true]
  range ++ (integers.zip (integers.drop 1)).map fun (a, b) => .condition (.between e (a.high.map (· + 1)) (b.low.map (· - 1))) false

/-- Both. What is known of one integer is put together, so the facts do not grow with
each question about it. -/
def and (facts more : Facts) : Facts :=
  let all := facts ++ more
  let integer? : Fact → Option PyExpr
    | .condition (.between e ..) _ => some e
    | _ => none
  let asked := (more.filterMap integer?).eraseDups.map fun e => (e, all.leave e)
  -- No integer is left if the facts exclude each other.
  let asked := asked.filter (!·.2.isEmpty)
  let isAsked (fact : Fact) : Bool := (integer? fact).any fun e => asked.any (·.1 == e)
  facts.filter (!isAsked ·) ++ asked.flatMap (fun (e, integers) => ofIntegers e integers) ++
    more.filter fun fact => !isAsked fact && !facts.contains fact

def dtype (facts : Facts) (parameter : Lean.Name) : Option FloatDType :=
  facts.findSome? fun
    | .dtype p value => if p == parameter then some value else none
    | _ => none

end Facts

end VeriTile.Triton.DSL
