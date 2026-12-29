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

/-! ## Expressions over named constants -/

/-- The binary operators that give a number, without the comparisons. -/
inductive BinaryOp where
  | add | sub | mul | truediv | floordiv | mod | pow | and | or | xor | shl | shr
  deriving DecidableEq, Repr

inductive CompareOp where
  | lt | le | gt | ge | eq | ne
  deriving DecidableEq, Repr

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
  deriving DecidableEq, Repr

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
  deriving DecidableEq, Repr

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

/-- The smallest value that the integer can have, if it is known. An index lies
between the ends of its loop. -/
def least? : PyExpr → Option Int
  | .int n => some n
  | .index _ start stop (.int step) => if step > 0 then start.least? else stop.least?.map (· + 1)
  | e => if e.nonneg then some 0 else none

/-- The largest value that the integer can have, if it is known. -/
def greatest? : PyExpr → Option Int
  | .int n => some n
  | .index _ start stop (.int step) => if step > 0 then stop.greatest?.map (· - 1) else start.greatest?
  | e => if e.kind == .bool then some 1 else none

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

/-- The expression in Python. -/
def describe : PyExpr → String
  | .name n _ | .index (.num n _) .. | .index n .. => n.toString (escape := false)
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
  /-- An operand in parentheses, unless it is a single thing. -/
  part (e : PyExpr) (text : String) : String :=
    if e matches .binary .. | .compare .. | .neg _ | .invert _ | .not _ then s!"({text})" else text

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
  deriving DecidableEq, Repr

namespace Condition

def expr : Condition → PyExpr
  | .between e _ _ | .truth e | .normalFloat32 e | .ordered e | .inFp8 _ e | .powerOfTwo e | .computes e => e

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
  answer is `answer`. Example: an integer fits int32. -/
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

/-- Whether the integer lies in the range. -/
def between (e : PyExpr) (low high : Option Int) (role : Role) : Cases ε Bool :=
  let low := match e.least?, low with | some a, some b => some (max a b) | a, b => a.or b
  let high := match high, e.greatest? with | some a, some b => some (min a b) | a, _ => a
  let empty : Bool := match low, high with | some l, some h => l > h | _, _ => false
  if empty then .ok false
  else if low == e.least? && (high.isNone || high == e.greatest?) then .ok true
  else .ask (.between e low high) role .ok

/-- Python's `bool(e)`. A comparison of an integer with a number is a question
about a range. -/
def truth (e : PyExpr) (role : Role) : Cases ε Bool :=
  let flip : Role := match role with | .both => .both | .expect b => .expect (!b)
  let range (op : CompareOp) (a : PyExpr) (n : Int) : Cases ε Bool := match op with
    | .lt => between a none (some (n - 1)) role
    | .le => between a none (some n) role
    | .gt => between a (some (n + 1)) none role
    | .ge => between a (some n) none role
    | .eq => between a (some n) (some n) role
    | .ne => (! ·) <$> between a (some n) (some n) flip
  let isInteger (a : PyExpr) := a.kind matches .integer | .natural
  match e with
  | .not a => (! ·) <$> truth a flip
  | .compare op a (.int n) => if isInteger a then range op a n else .ask (.truth e) role .ok
  | .compare op (.int n) a => if isInteger a then range op.swap a n else .ask (.truth e) role .ok
  | _ => .ask (.truth e) role .ok

end Cases

/-! ## Facts -/

/-- What one case says of the constants. -/
inductive Fact where
  /-- For a condition about an index: at every index. -/
  | condition (condition : Condition) (holds : Bool)
  /-- The condition holds at some indices only. -/
  | mixed (condition : Condition)
  | dtype (parameter : Lean.Name) (value : FloatDType)
  deriving DecidableEq, Repr

/-- The facts of one case, in the order in which a rule asked for them. -/
abbrev Facts := List Fact

namespace Facts

/-- Integers from the first to the second. A missing end is no bound. -/
private structure Interval where
  low : Option Int := none
  high : Option Int := none

private def Interval.isEmpty : Interval → Bool
  | ⟨some low, some high⟩ => low > high
  | _ => false

private def Interval.meet (a b : Interval) : Interval :=
  let join (f : Int → Int → Int) : Option Int → Option Int → Option Int
    | some x, some y => some (f x y)
    | x, y => x.or y
  ⟨join max a.low b.low, join min a.high b.high⟩

/-- The integers of `a` that are not in `b`. -/
private def Interval.without (a b : Interval) : List Interval :=
  (b.low.toList.map fun low => a.meet { high := some (low - 1) }) ++
    (b.high.toList.map fun high => a.meet { low := some (high + 1) })

/-- What the facts say of a condition, `none` if they do not decide it. -/
def answer (facts : Facts) (c : Condition) : Option Bool :=
  let same := facts.findSome? fun
    | .condition d holds => if d == c then some holds else none
    | _ => none
  match same, c with
  | some holds, _ => some holds
  | none, .between e low high =>
      let possible := facts.foldl (init := [{ low := e.least?, high := e.greatest? : Interval }]) fun possible fact => match fact with
        | .condition (.between d low high) holds =>
            if d != e then possible
            else (possible.flatMap fun a => if holds then [a.meet ⟨low, high⟩] else a.without ⟨low, high⟩).filter
              (!Interval.isEmpty ·)
        | _ => possible
      if possible.all fun a => (a.meet ⟨low, high⟩).isEmpty then some false
      else if possible.all fun a => (a.without ⟨low, high⟩).all Interval.isEmpty then some true
      else none
  | none, _ => none

def dtype (facts : Facts) (parameter : Lean.Name) : Option FloatDType :=
  facts.findSome? fun
    | .dtype p value => if p == parameter then some value else none
    | _ => none

end Facts

end VeriTile.Triton.DSL
