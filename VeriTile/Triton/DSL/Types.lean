import VeriTile.Triton.Core.Types
import VeriTile.Triton.DSL.PythonNumber
import Lean.Data.Name

/-
The types of Triton 3.7.1 and its typing rules, as pure functions.

Each rule names the Triton source that it follows: `S` is `language/semantic.py`,
`C` is `language/core.py`, `M` is `language/math.py`, `L` is
`language/standard.py` and `G` is `compiler/code_generator.py`. The backend is
every pass after the frontend when Triton compiles for an sm90 GPU.
`tests/lean/TypingRules.lean` compares every rule with Triton itself.

Where Triton may skip an operand, the rule takes a function that types an
operand, and calls it only where Triton looks.

The value of a named constant and the dtype of a dtype parameter are not known.
Where one of them decides, a rule asks, and its result has a case for each answer
(`Cases`). `Rule.cases` lists the cases with what they need.

Shapes are not part of these rules, except that the mask of an atomic asks whether
the pointer is a scalar.
-/

namespace VeriTile.Triton.DSL.Types

/-! ## Types -/

inductive Width where
  | w8 | w16 | w32 | w64
  deriving DecidableEq, Repr

def Width.bits : Width → Nat
  | .w8 => 8 | .w16 => 16 | .w32 => 32 | .w64 => 64

/-- The type of a tensor element. -/
inductive Elem where
  | int1
  | int (signed : Bool) (width : Width)
  | fp8e4nv | fp8e5 | fp16 | bf16 | fp32 | fp64
  deriving DecidableEq, Repr

namespace Elem

abbrev int32 : Elem := .int true .w32
abbrev int64 : Elem := .int true .w64
abbrev int8 : Elem := .int true .w8
abbrev uint32 : Elem := .int false .w32
abbrev uint64 : Elem := .int false .w64

/-- The name that Triton prints (C 615). -/
def name : Elem → String
  | .int1 => "int1"
  | .int signed width => (if signed then "int" else "uint") ++ toString width.bits
  | .fp8e4nv => "fp8e4nv" | .fp8e5 => "fp8e5" | .fp16 => "fp16" | .bf16 => "bf16"
  | .fp32 => "fp32" | .fp64 => "fp64"

instance : ToString Elem := ⟨name⟩

def bits : Elem → Nat
  | .int1 => 1
  | .int _ width => width.bits
  | .fp8e4nv | .fp8e5 => 8
  | .fp16 | .bf16 => 16
  | .fp32 => 32
  | .fp64 => 64

def isInt : Elem → Bool
  | .int1 | .int .. => true
  | _ => false

def isFloat (e : Elem) : Bool := !e.isInt

/-- int1 counts as unsigned (C 405-410). -/
def isSigned : Elem → Bool
  | .int signed _ => signed
  | _ => false

def isFp8 : Elem → Bool
  | .fp8e4nv | .fp8e5 => true
  | _ => false

def isFp16OrBf16 : Elem → Bool
  | .fp16 | .bf16 => true
  | _ => false

/-- bool, integer, float: the order in which a Python number may adapt (C 394-397, 517-525). -/
def kind : Elem → Nat
  | .int1 => 0
  | .int .. => 1
  | _ => 2

/-- The numbers of an integer type; Triton allows 0 and 1 in int1. -/
def range : Elem → Option (Int × Int)
  | .int1 => some (0, 1)
  | .int true width => some (-2 ^ (width.bits - 1), 2 ^ (width.bits - 1) - 1)
  | .int false width => some (0, 2 ^ width.bits - 1)
  | _ => none

/-- The compiled program has one type for int32 and uint32. -/
def sameBits (a b : Elem) : Bool := a == b || (a.isInt && b.isInt && a.bits == b.bits)

/-- The element type of a dtype parameter's value. The library writes fp64 as `real`. -/
def ofFloatDType : FloatDType → Elem
  | .real => .fp64 | .fp32 => .fp32 | .fp16 => .fp16 | .bf16 => .bf16
  | .f8e4 => .fp8e4nv | .f8e5 => .fp8e5

end Elem

/-- What Triton holds for an expression or a name. -/
inductive TTy where
  | tensor (elem : Elem)
  | ptr (elem : Elem)
  | blockPtr (elem : Elem)
  /-- What `tl.make_tensor_descriptor` gives. -/
  | descriptor (elem : Elem)
  /-- A `constexpr` number, which has no element type yet. -/
  | py (number : PyNum)
  | none
  | dtype (elem : Elem)
  | string (value : PyValue String)
  | tuple (parts : List TTy)
  deriving Repr

/-- The type as an error message shows it. -/
def TTy.describe : TTy → String
  | .tensor e => e.name
  | .ptr e => s!"a pointer to {e}"
  | .blockPtr e => s!"a block pointer to {e}"
  | .descriptor e => s!"a tensor descriptor of {e}"
  | .py n => n.describe
  | .none => "None"
  | .dtype e => s!"the dtype {e}"
  | .string (.known text) => s!"the Python string {text.quote}"
  | .string (.unknown e) => s!"the Python string `{e}`"
  | .tuple parts => "(" ++ ", ".intercalate (parts.attach.map fun ⟨t, _⟩ => t.describe) ++ ")"

instance : ToString TTy := ⟨TTy.describe⟩

/-! ## Errors -/

inductive RejectKind where
  /-- Triton does not compile the kernel. -/
  | tritonRejects
  /-- The backend has no such operation. Triton compiles the kernel only where its
  optimizer removes the operation, because nothing uses the result. -/
  | rejectedUnlessRemoved
  /-- A limit of the DSL: Triton may compile the kernel. -/
  | unsupported
  deriving DecidableEq, Repr

structure Reject where
  /-- For several cases, what is true of all of them. -/
  kind : RejectKind
  /-- The operation with the types of its operands. It is empty if the reason is a
  whole sentence, such as "`x` is not defined". -/
  subject : String
  reason : String
  /-- The case in which this error arises. -/
  when : Facts := []
  /-- The kind in that case, if the other cases have errors too. -/
  one : Option RejectKind := none
  deriving Repr

def _root_.VeriTile.Triton.DSL.Fact.describe : Fact → String
  | .condition c holds => c.describe holds ++ if c.expr.hasIndex then " for every index" else ""
  | .mixed c => c.describe ++ " for some indices only"
  | .dtype p d => s!"`{p}` is {Elem.ofFloatDType d}"
  | .allAnswers => ""

def Reject.message (r : Reject) : String :=
  let removed := "Triton compiles this only where its optimizer removes the operation"
  let error := if r.subject.isEmpty then r.reason else match r.one.getD r.kind with
    | .tritonRejects => s!"Triton rejects {r.subject}: {r.reason}"
    | .rejectedUnlessRemoved => s!"{r.subject} is not supported: {r.reason}. {removed}"
    | .unsupported => s!"{r.subject} is not supported: {r.reason}"
  let more := if r.when.length > 6 then [s!"{r.when.length - 6} more conditions hold"] else []
  let facts := " and ".intercalate ((r.when.take 6).map Fact.describe ++ more)
  let error := if r.when.isEmpty then error else s!"{error}. This is so if {facts}"
  if r.one.isNone then error else match r.kind with
    | .tritonRejects => s!"{error}; Triton rejects the kernel in every other case too"
    | .rejectedUnlessRemoved => s!"{error}; no other case is supported either"
    | .unsupported => s!"{error}; the DSL supports no other case either, but Triton may compile one"

/-- The error of a rule that fails in two cases. The first is the usual one and
gives the text. The kind claims only what is true of both. -/
def Reject.or (r s : Reject) : Reject :=
  if (r.one.getD r.kind, r.kind, r.subject, r.reason) == (s.one.getD s.kind, s.kind, s.subject, s.reason) then
    { r with when := (r.when.zip s.when).takeWhile (fun (a, b) => a == b) |>.map (·.1) }
  else
    let weaker := match r.kind, s.kind with
      | .unsupported, _ | _, .unsupported => .unsupported
      | .rejectedUnlessRemoved, _ | _, .rejectedUnlessRemoved => .rejectedUnlessRemoved
      | _, _ => .tritonRejects
    { r with kind := weaker, one := some (r.one.getD r.kind) }

/-- The answer of a rule, for each case of the named constants and dtype
parameters on which it depends. A result may come with a limit of the backend:
Triton compiles the operation only if nothing uses the result. The state is the
first limit, and the caller decides what uses a result (`Typing/State.lean`). -/
abbrev Rule := StateT (Option Reject) (Cases Reject)

namespace Rule
variable {α : Type}

def ok (value : α) : Rule α := pure value
def error (reason : Reject) : Rule α := fun _ => .error reason

/-- The result for a program that uses it: a limit is an error. -/
def used (rule : Rule α) : Cases Reject α := do
  match ← rule.run none with
  | (_, some limit) => .error limit
  | (x, none) => .ok x

/-- The used result where every condition and dtype parameter has the given value. -/
def resolve (holds : Condition → Bool) (dtype : Lean.Name → FloatDType) (rule : Rule α) : Except Reject α :=
  rule.used.resolve holds dtype

protected def map {β : Type} (f : α → β) (rule : Rule α) : Rule β := f <$> rule

end Rule

private def reject {α} (reason : String) : Rule α := .error { kind := .tritonRejects, subject := "", reason }

/-- A later pass of Triton does not know the operation. It runs only if the
frontend accepts the whole kernel, so the result has a type. -/
private def backendRejects (reason : String) : Rule Unit :=
  modify (·.or (some { kind := .rejectedUnlessRemoved, subject := "", reason }))

private def unsupported {α} (reason : String) : Rule α := .error { kind := .unsupported, subject := "", reason }

/-- The result of a rule. An error or a limit names the operation. -/
private def within {α} (subject : String) (check : Rule α) : Rule α := fun before =>
  let named (r : Reject) := if r.subject.isEmpty then { r with subject } else r
  ((check.run none).mapError named).bind fun (x, limit) => .ok (x, before.or (limit.map named))

private def between {α} (operation : String) (a b : TTy) : Rule α → Rule α :=
  within s!"{operation} between {a} and {b}"

private def ofPython {α} (x : Python α) : Rule α :=
  let error : PyError → Reject
    | .raises reason => { kind := .tritonRejects, subject := "", reason }
    | .unsupported reason => { kind := .unsupported, subject := "", reason }
  liftM (x.mapError error)

/-! ## Cases -/

/-- A case with its facts, and what the rule says there. -/
structure Case (α : Type) where
  facts : Facts
  result : Except Reject α
  deriving Repr

/-- So many cases of one rule are listed at most. -/
def largestCases : Nat := 4096

/-- The cases of one rule whose result is used, from `facts`. Each result comes with the facts that it
needs. An error means that no case has a result, or that a dtype has none: a rule on
a dtype parameter must give a result for all six.
- `Role.both`: the cases of both answers, also where one of them is an error.
- `Role.expect`: the cases of the usual answer. Only if it has no result, the
cases of the other answer follow; else Triton may compile the kernel for other
constants too, and the facts of a case say which ones it covers.

This is for one rule. The types of a kernel are families (`Typing/Family.lean`),
which do not list the cases. -/
def Rule.cases {α} (rule : Rule α) (facts : Facts := []) : Except Reject (List (Case α)) :=
  ((go rule.used facts).run largestCases).run.1
where
  tooMany (facts : Facts) : Reject :=
    { kind := .unsupported, subject := "an operation in which so many named constants decide",
      reason := "the DSL does not try all cases", when := facts }
  list : Except Reject (List (Case α)) → List (Case α)
    | .ok cases => cases
    | .error r => [⟨r.when, .error r⟩]
  go : Cases Reject α → Facts → StateT Nat Id (Except Reject (List (Case α)))
    | .ok x, facts => return .ok [⟨facts, .ok x⟩]
    | .error r, facts => return .error { r with when := facts }
    | .askDType p next, facts => match facts.dtype p with
        | some d => go (next d) facts
        | none => do
          let mut cases := []
          for d in [FloatDType.real, .fp32, .fp16, .bf16, .f8e4, .f8e5] do
            match ← go (next d) (facts ++ [.dtype p d]) with
            | .ok found => cases := cases ++ found
            | .error r => return .error r
          return .ok cases
    | .ask c role next, facts => match facts.answer c with
        | some b => go (next b) facts
        | none => do
          let left ← get
          if left == 0 then return .error (tooMany facts)
          set (left - 1)
          let side (holds : Bool) := go (next holds) (facts ++ [.condition c holds])
          let usual := match role with | .both => true | .expect b => b
          let first ← side usual
          if role != .both && first matches .ok _ then return first
          let second ← side !usual
          -- The answer may differ between the indices of a loop.
          let mixed : Option Reject := if !c.expr.hasIndex then none else some {
            kind := .unsupported, subject := "a loop over tl.static_range"
            reason := "what Triton does must not depend on the index", when := facts ++ [.mixed c] }
          match first, second with
          | .error r, .error s => return .error (mixed.toList.foldl Reject.or (r.or s))
          | _, _ => return .ok (list first ++ list second ++ mixed.toList.map fun r => ⟨r.when, .error r⟩)

/-- The integer lies in the range. A missing end is no bound. -/
private def lies (n : PyInt) (low high : Option Int) (role : Role := .expect true) : Rule Bool :=
  liftM (n.within low high role : Cases Reject Bool)

/-- Constant information for a tensor, separate from its type. A tuple keeps
the information for each position (a cons list ending in `runtime`). A constant
that went through a float has no integer value that we can compute exactly. -/
inductive TensorConst where
  | runtime
  | integer (value : PyInt) (agreements : List PyExpr := [])
  | throughFloat
  | cons (head tail : TensorConst)
  /-- Only on a local. One pair of alternatives, never a tree of paths. -/
  | guarded (test : Nat) (yes no : TensorConst)
  deriving DecidableEq, Repr

namespace TensorConst

/-- Python numbers carry their own value until an operation makes a tensor. -/
def ofValue (type : TTy) (saved : TensorConst) : TensorConst :=
  match type with
  | .py n => match n.toInt? with
    | some i => .integer i
    | none => .throughFloat
  | .tensor _ | .tuple _ => saved
  | _ => .runtime

def tuple (parts : List TensorConst) : TensorConst := parts.foldr .cons .runtime

def part : TensorConst → Nat → TensorConst
  | .cons x _, 0 => x
  | .cons _ xs, i + 1 => xs.part i
  | _, _ => .runtime

private def combine (xs ys : List PyExpr) : List PyExpr :=
  if xs == ys then xs else (xs ++ ys).eraseDups

/-- A runtime choice retains just the values common to both arms. Two
expressions may agree only after specialization. Defer testing equality
until a division actually needs the constant. -/
def join : TensorConst → TensorConst → TensorConst
  | .cons x xs, .cons y ys => .cons (join x y) (join xs ys)
  | .integer x xs, .integer y ys =>
    if x == y then .integer x (combine xs ys)
    else if (x, y) matches (.known _, .known _) then .runtime
    else .integer x (.compare .eq x.expr y.expr :: combine xs ys)
  | .throughFloat, .throughFloat => .throughFloat
  | _, _ => .runtime

/-- Keep the last pair of values only for a test that occurs again.
The ordinary join still applies everywhere outside the matching arms. -/
def joinAt (test : Option Nat) (yes no : TensorConst) : TensorConst :=
  match test with
  | some i => if yes == no then yes else .guarded i yes no
  | none => yes.join no

def common : TensorConst → TensorConst
  | .guarded _ yes no => yes.join no
  | x => x

def inArm (test : Nat) (truth : Bool) (x : TensorConst) : TensorConst :=
  match x with
  | .guarded i yes no => if i == test then (if truth then yes else no) else x
  | _ => x

def mapExpr (f : PyExpr → PyExpr) : TensorConst → TensorConst
  | .integer (.unknown e) tests => .integer (.unknown (f e)) (tests.map f)
  | .integer n tests => .integer n (tests.map f)
  | .cons x xs => .cons (mapExpr f x) (mapExpr f xs)
  | .guarded i a b => .guarded i (mapExpr f a) (mapExpr f b)
  | x => x

def allExpr (f : PyExpr → Bool) : TensorConst → Bool
  | .integer (.unknown e) tests => f e && tests.all f
  | .integer _ tests => tests.all f
  | .cons x xs | .guarded _ x xs => allExpr f x && allExpr f xs
  | _ => true

/-- Apply the result width after *each* operation. The signed residue is
IntType.wrap_def, also for a symbolic integer in a launch condition. -/
private def wrap (target : Elem) (n : PyInt) (tests : List PyExpr) : TensorConst :=
  match target.range with
  | none => .throughFloat
  | some (low, high) =>
    let modulus := high - low + 1
    match n with
    | .known x => .integer (.known ((x - low) % modulus + low)) tests
    | .unknown e =>
      if low == 0 then .integer (.unknown (.binary .mod e (.int modulus))) tests
      else
        let bias := PyExpr.int (-low)
        .integer (.unknown (.binary .sub (.binary .mod (.binary .add e bias) (.int modulus)) bias)) tests

/-- Conversion to int1 tests the value before conversion (S 864-873).
Widening preserves the value left by an earlier narrowing. -/
def cast (source : TTy) (target : Elem) (saved : TensorConst) : TensorConst := Id.run do
  let x := ofValue source saved
  let .integer n tests := x | return x
  if let .tensor e := source then
    if let some (a, b) := e.range then
      if let some (low, high) := target.range then
        if low ≤ a && b ≤ high then return x
  if target == .int1 then
    match (PyNum.int n).truth with
    | .known b => return .integer (.known (if b then 1 else 0)) tests
    | .unknown e => return .integer (.unknown e) tests
  return wrap target n tests

private def agreed : TensorConst → Rule Bool
  | .integer _ tests => tests.allM fun p => liftM (Cases.truth p .both : Cases Reject Bool)
  | _ => pure true

/-- Triton 3.7.1 can fail during coalescing, before a runtime branch
can skip a used constant division. Runtime operands still use the check at
the operation. Do not guess the result of rounding a constant float. -/
private def checkDivisor (a b : TensorConst) : Rule Unit := do
  if a == .runtime then return
  match b with
  | .integer d _ =>
    if ← lies d (some 0) (some 0) .both then
      if (← agreed a) && (← agreed b) then backendRejects "integer tensor division or remainder by a constant zero"
  | .throughFloat =>
    unsupported "the DSL does not support a constant integer tensor division or remainder whose divisor was converted from a float"
  | _ => pure ()

/-- Tensor quotient rounds toward zero. Python floor division needs a
correction precisely for a negative, non-integral quotient. -/
private def divMod (op : BinaryOp) (x y : PyInt) : PyInt :=
  match x, y with
  | .known a, .known b => .known (if op == .floordiv then a.tdiv b else a.tmod b)
  | _, _ =>
    let a := x.expr
    let b := y.expr
    let r := PyExpr.binary .mod a b
    let diff := PyExpr.compare .ne (.compare .lt a (.int 0)) (.compare .lt b (.int 0))
    let fix := PyExpr.binary .mul diff (.compare .ne r (.int 0))
    if a.nonneg && b.nonneg then .unknown (.binary op a b)
    else if op == .floordiv then .unknown (.binary .add (.binary .floordiv a b) fix)
    else .unknown (.binary .sub r (.binary .mul b fix))

/-- Integer tensor operations on two constants. A shift is defined only
for counts in the width, so a symbolic exponent need never grow past it. -/
def binary (op : BinaryOp) (t : TTy) (a b : TensorConst) : Rule TensorConst := do
  let .tensor e := t | return .runtime
  if a == .runtime || b == .runtime then return .runtime
  if e.isFloat then return .throughFloat
  if op matches .floordiv | .mod then checkDivisor a b
  let (.integer x xs, .integer y ys) := (a, b) | return .throughFloat
  let tests := combine xs ys
  if op matches .floordiv | .mod then return wrap e (divMod op x y) tests
  let y := if op matches .shl | .shr then
      match y with
      | .known k => PyValue.known (k % e.bits)
      | .unknown k => .unknown (.binary .mod k (.int e.bits))
    else y
  match x, y with
  | .known _, .known _ => return wrap e (← ofPython (PyInt.arith op x y)) tests
  | _, _ => return wrap e (.unknown (.binary op x.expr y.expr)) tests

/-- Unary minus and bitwise complement in the operand's type. -/
def unary (invert : Bool) (t : TTy) (a : TensorConst) : TensorConst :=
  match t, a with
  | .tensor e, .integer (.known x) tests => wrap e (.known (if invert then -x - 1 else -x)) tests
  | .tensor e, .integer (.unknown x) tests => wrap e (.unknown (if invert then .invert x else .neg x)) tests
  | .tensor _, _ => a
  | _, _ => .runtime

end TensorConst

private def holds (value : PyValue Bool) (role : Role) : Rule Bool :=
  liftM (value.isTrue role : Cases Reject Bool)

private def asks (condition : Condition) : Rule Bool :=
  liftM (.ask condition (.expect true) .ok : Cases Reject Bool)

/-- The element type of a dtype parameter. -/
def dtypeParameter (parameter : Lean.Name) : Rule Elem :=
  liftM (.askDType parameter fun d => .ok (Elem.ofFloatDType d) : Cases Reject Elem)

/-! ## Constants -/

private def largestFloat32 : Float := PyFloat.ofRatio (2 ^ 128 - 2 ^ 104) 1
private def smallestNormalFloat32 : Float := PyFloat.ofRatio 1 (2 ^ 126)

/-- The type of a Python number where no tensor decides (S 129-158). A named
constant has the usual type if it is of a usual size. -/
def toTensor : PyNum → Rule Elem
  | .bool _ => return .int1
  | .int n => do
      if ← lies n (some (-2 ^ 31)) (some (2 ^ 31 - 1)) then return .int32
      if ← lies n (some (2 ^ 31)) (some (2 ^ 32 - 1)) then return .uint32
      if ← lies n (some (-2 ^ 63)) (some (2 ^ 63 - 1)) then return .int64
      if ← lies n (some (2 ^ 63)) (some (2 ^ 64 - 1)) then return .uint64
      reject "the integer does not fit 64 bits"
  | .float (.unknown e) => return if ← asks (.normalFloat32 e) then .fp32 else .fp64
  | .float (.known x) =>
      let size := x.abs
      return if x.isNaN || x.isInf || x == 0 || (smallestNormalFloat32 ≤ size && size ≤ largestFloat32)
        then .fp32 else .fp64

/-- fp8 has this number exactly: `digits` significant bits, the last one at
`2 ^ low` or higher, up to `largest`. -/
private def representable (x : Float) (digits : Nat) (low : Int) (largest : Float) : Bool :=
  let (m, e) := PyFloat.parts x
  let zeros := (List.range 53).find? (fun k => m.natAbs / 2 ^ k % 2 == 1) |>.getD 0
  m.natAbs.log2 + 1 - zeros ≤ digits && e + zeros ≥ low && x.abs ≤ largest

/-- A Python number written directly in a type (S 596-608). It is not converted:
an integer type takes no float but zero, and wraps an integer that fits 64 bits. -/
def writeConstant (number : PyNum) (elem : Elem) : Rule Unit := do
  match elem, number with
  | .int1, _ => return
  | .int signed _, .float _ =>
      if ← holds number.truth (.expect false) then
        reject s!"a float cannot be written as {if signed then "a signed" else "an unsigned"} integer"
  | .int signed _, _ =>
      let (low, high) : Int × Int := if signed then (-2 ^ 63, 2 ^ 63 - 1) else (0, 2 ^ 64 - 1)
      if let some n := number.toInt? then
        unless ← lies n (some low) (some high) do reject s!"the number must lie between {low} and {high}"
  | _, _ =>
      let value ← ofPython number.toFloat
      unless elem.isFp8 do return
      -- The number is written in fp32 and cut to fp8 (S 602-604). The backend
      -- folds the cut only if it loses nothing.
      let exact ← match value with
        | .known x => pure (inFp8 (elem == .fp8e5) x)
        | .unknown e => asks (.inFp8 (elem == .fp8e5) e)
      unless exact do backendRejects s!"{elem} does not have this number exactly"
where
  inFp8 (e5 : Bool) (x : Float) : Bool :=
    let x := x.toFloat32.toFloat
    x == 0 || if e5 then x.isNaN || x.isInf || representable x 3 (-16) 57344.0
      else !x.isNaN && !x.isInf && representable x 4 (-9) 448.0

/-! ## Conversions -/

/-- How an operand reaches the type in which the operation needs it. -/
structure Use where
  /-- For a Python number, the type in which it is written. -/
  constant : Option Elem := none
  /-- The conversions that follow, by their target types. -/
  route : List Elem := []
  deriving DecidableEq, Repr

/-- The conversions of a cast between element types (S 804-909). -/
def castRoute (source target : Elem) : Rule (List Elem) := do
  if source == target then return []
  if source.isFp8 || target.isFp8 then
    if source.isInt || target.isInt then
      reject s!"there is no conversion from {source} to {target}"
    if source == .fp64 || target == .fp64 || (source.isFp8 && target.isFp8) then
      backendRejects s!"the backend has no conversion from {source} to {target}"
    return [target]
  -- fp16 and bf16 reach every other type through fp32 (S 839-842).
  if source.isFp16OrBf16 && target != .fp32 then return [.fp32, target]
  return [target]

/-- An operand as a tensor of its own type: `to_tensor` (S 118-127). -/
def ownType : TTy → Rule (Elem × Use)
  | .tensor e => .ok (e, {})
  | .py n => do
      let e ← toTensor n
      return (e, { constant := some e })
  | t => reject s!"{t} is not a tensor or a number"

/-- `tl.to_tensor(x)` (S 118-127): a pointer stays as it is. -/
def toTensorCall (x : TTy) : Rule TTy :=
  within s!"tl.to_tensor of {x}" do
    if x matches .ptr _ | .blockPtr _ then return x
    return .tensor (← ownType x).1

/-- `to_tensor` and then a cast, as store, `other=`, atomics and `tl.cast` do. -/
def castUse (source : TTy) (target : Elem) : Rule Use := do
  match source with
  | .ptr _ =>
      -- S 893-899
      if target == .int64 || target == .uint64 then return { route := [target] }
      if target == .int1 then return { route := [.int64, .int1] }
      reject s!"a pointer converts only to a 64-bit integer or int1, not to {target}"
  | _ =>
      let (own, use) ← ownType source
      return { use with route := ← castRoute own target }

/-- The operand is a Python number of this value. -/
private def isNumber (t : TTy) (n : Int) : Rule Bool :=
  match t with
  | .py number => holds (number.compare .eq (.int (.known n))) (.expect true)
  | _ => return false

inductive Rounding where
  | nearestEven | towardZero
  deriving DecidableEq, Repr

structure Cast where
  use : Use
  /-- The last conversion rounds toward zero. -/
  towardZero : Bool := false
  deriving DecidableEq, Repr

/-- `tl.cast(x, target)` and `x.to(target)`, with `fp_downcast_rounding` (S 804-909). -/
def cast (source : TTy) (target : Elem) (rounding : Option Rounding := none) : Rule Cast :=
  within s!"the cast of {source} to {target}" do
    let use ← castUse source target
    let some rounding := rounding | return { use }
    if use.route.isEmpty then return { use }
    if source matches .ptr _ then reject "a rounding mode needs a cast to a narrower float"
    let (own, _) ← ownType source
    unless own.isFloat && target.isFloat && target.bits < own.bits do
      reject "a rounding mode needs a cast to a narrower float"
    if rounding == .nearestEven then return { use }
    -- The other casts have no version that rounds toward zero, which
    -- does not matter for a zero that the backend converts itself.
    let exists_ ← if own != .fp32 then pure false else if target != .fp8e4nv then pure true else isNumber source 0
    unless exists_ do backendRejects "the backend cannot round this cast toward zero"
    return { use, towardZero := true }

/-- The methods of a tensor exist on a tensor only: `x.to(...)` on a Python
number is an error (G 1507-1515). -/
def castMethod (source : TTy) (target : Elem) (rounding : Option Rounding := none) : Rule Cast :=
  match source with
  | .py _ => within s!"`.to` on {source}" (reject "a Python number has no methods; use tl.cast")
  | _ => cast source target rounding

inductive Bitcast where
  | convert (use : Use)
  /-- The bits are kept and read in the new type. -/
  | reinterpret (constant : Option Elem)
  deriving DecidableEq, Repr

/-- `tl.cast(x, target, bitcast=True)` (S 786-802). -/
def bitcast (source : TTy) (target : Elem) : Rule Bitcast :=
  within s!"the bitcast of {source} to {target}" do
    if source matches .ptr _ then return .convert (← castUse source target)
    let (own, use) ← ownType source
    if own == target then return .convert use
    unless own.bits == target.bits do
      reject s!"{own} has {own.bits} bits and {target} has {target.bits}"
    return .reinterpret use.constant

/-- `tl.full(shape, value, elem)` (S 610-622). -/
def full (value : TTy) (elem : Elem) : Rule Use :=
  within s!"tl.full with {value} as {elem}" do
    match value with
    | .py n =>
        writeConstant n elem
        return { constant := some elem }
    -- None is written as False.
    | .none => if elem == .int1 then return { constant := some elem } else reject "None is not a number"
    | _ => castUse value elem

/-! ## Promotion -/

/-- The common type of two integer types (S 53-66). -/
def integerPromote (a b : Elem) : Elem :=
  if a.isSigned == b.isSigned then (if a.bits > b.bits then a else b)
  else if !a.isSigned then (if a.bits ≥ b.bits then a else b)
  else if b.bits ≥ a.bits then b else a

/-- `/`, `//` and `%` have no fp16 or bf16 version and do not mix signs. -/
abbrev DivOrMod := Bool

/-- Rules 1 to 6 of `computation_type_impl` (S 81-116). -/
def tensorPromote (a b : Elem) (divOrMod : DivOrMod := false) : Rule Elem := do
  let either (e : Elem) := a == e || b == e
  if either .fp64 then return .fp64
  if either .fp32 then return .fp32
  if either .fp16 then return if divOrMod then .fp32 else .fp16
  if a == .bf16 && b == .bf16 then return if divOrMod then .fp32 else .bf16
  if either .bf16 then return .fp32
  if a.isFp8 && b.isFp8 then return if a == b then a else .fp16
  unless a.isInt && b.isInt do
    reject s!"{a} and {b} have no common type"
  if divOrMod && a.isSigned != b.isSigned then
    reject s!"{a} and {b} differ in signedness; cast one of them"
  return integerPromote a b

/-- Rule 0 (S 72-80): the type of a tensor beside a Python number whose kind is the
same or lower. `none` if the number has a higher kind. -/
def weakPromote (tensor : Elem) (numberKind : Nat) (divOrMod : DivOrMod := false) : Option Elem :=
  if numberKind ≤ tensor.kind then
    some (if divOrMod && tensor.isFp16OrBf16 then .fp32 else tensor)
  else none

/-- A Python number written in the common type of a binary operation (S 194-205). -/
private def numberInCommon (n : PyNum) (common : Elem) : Rule Use := do
  let some (low, high) := common.range |
    writeConstant n common
    return { constant := some common }
  match n, n.toInt? with
  | _, some (.known i) =>
      if i < 0 && !common.isSigned then
        reject s!"a negative number cannot become {common}; cast one of them"
      unless low ≤ i && i ≤ high do
        reject s!"{common} holds only {low} to {high}"
  | .bool _, _ => pure ()
  | _, some i =>
      unless ← lies i (some low) (some high) do reject s!"{common} holds only {low} to {high}"
  -- A float beside integers has a float as common type.
  | _, none => reject s!"a float cannot become {common}"
  return { constant := some common }

/-- bool, integer, float: see `Elem.kind`. -/
private def numberKind : PyNum → Nat
  | .bool _ => 0 | .int _ => 1 | .float _ => 2

/-- The common type of two operands and how each reaches it. -/
structure Common where
  elem : Elem
  left : Use
  right : Use
  deriving DecidableEq, Repr

/-- `binary_op_type_checking_impl` without pointers (S 175-210). A Python number
adapts to the tensor beside it. -/
def weakCommon (a b : TTy) (divOrMod : DivOrMod := false) : Rule Common := do
  match a, b with
  | .tensor a, .tensor b =>
      let elem ← tensorPromote a b divOrMod
      return ⟨elem, { route := ← castRoute a elem }, { route := ← castRoute b elem }⟩
  | .tensor a, .py n =>
      let (elem, use) ← beside a n
      return ⟨elem, { route := ← castRoute a elem }, use⟩
  | .py n, .tensor b =>
      let (elem, use) ← beside b n
      return ⟨elem, use, { route := ← castRoute b elem }⟩
  | .py m, .py n =>
      let (own, other) := (← toTensor m, ← toTensor n)
      let elem ← tensorPromote own other divOrMod
      return ⟨elem, ← numberInCommon m elem, ← numberInCommon n elem⟩
  | _, _ =>
      let bad := if a matches .tensor _ | .py _ then b else a
      reject s!"{bad} is not a tensor or a number"
where
  beside (tensor : Elem) (n : PyNum) : Rule (Elem × Use) := do
    match weakPromote tensor (numberKind n) divOrMod with
    | some elem =>
        -- Triton gives the number a type of its own first, which matters beside a float.
        if let (.int i, true) := (n, elem.isFloat) then
          unless ← lies i (some (-2 ^ 63)) (some (2 ^ 64 - 1)) do reject "the integer does not fit 64 bits"
        return (elem, ← numberInCommon n elem)
    | none =>
        let elem ← tensorPromote tensor (← toTensor n) divOrMod
        return (elem, ← numberInCommon n elem)

/-- The same after `to_tensor` on both operands, which fixes the type of a Python
number first (C 1016-1079, 2543-2610). -/
def strongCommon (a b : TTy) (divOrMod : DivOrMod := false) : Rule Common := do
  let ((x, left), (y, right)) := (← ownType a, ← ownType b)
  let elem ← tensorPromote x y divOrMod
  return ⟨elem, { left with route := ← castRoute x elem }, { right with route := ← castRoute y elem }⟩

/-! ## Binary operators -/

/-- Triton allows no larger block (`_utils.py` 69-72). -/
def largestBlock : Nat := 1048576

/-- An operation on two operands of one type. -/
structure Elementwise where
  left : Use
  right : Use
  /-- The type that both operands reach first. -/
  common : Elem
  /-- The type in which the operation runs: `common`, or fp32 for `/` on
  integers, which are converted once more. -/
  compute : Elem
  result : Elem
  /-- Whether the operation reads its integers as signed. -/
  signed : Bool
  deriving DecidableEq, Repr

private def Elementwise.of (c : Common) (result : Elem := c.elem) : Elementwise :=
  ⟨c.left, c.right, c.elem, c.elem, result, c.elem.isSigned⟩

/-- `pointer + offset` (S 230-275). The offset keeps its own type. -/
structure Offset where
  pointer : Elem
  offset : Elem
  use : Use
  /-- `p - k` is `p + (0 - k)`, computed in the type of `k` first. -/
  negate : Bool
  /-- An unsigned offset below 64 bits is extended with zeros; any other offset
  counts as signed. -/
  zeroExtend : Bool
  deriving DecidableEq, Repr

inductive Plan where
  /-- Triton computes the result while it compiles. -/
  | constant (value : PyNum)
  /-- The result is a string or a tuple, which Triton builds while it compiles. -/
  | value (type : TTy)
  | elementwise (operation : Elementwise)
  | offset (operation : Offset)
  /-- A choice between two pointers of this type. -/
  | pointers (type : TTy)
  deriving Repr

def Plan.type : Plan → TTy
  | .constant n => .py n
  | .value t => t
  | .elementwise e => .tensor e.result
  | .offset o => .ptr o.pointer
  | .pointers t => t

private def pointerOffset (pointer : Elem) (offset : TTy) (negate : Bool) : Rule Plan := do
  let (own, use) ← match offset with
    | .ptr _ | .blockPtr _ => reject "two pointers cannot be combined"
    | _ => ownType offset
  if own.isFloat then reject "the offset of a pointer must be an integer"
  return .offset ⟨pointer, own, use, negate, !own.isSigned && own.bits < 64⟩

/-- The backend has no arithmetic on fp8. It still compiles an operation that it
can remove, such as `x * 1`. -/
private def fp8Arithmetic (op : BinaryOp) (a b : TTy) (compute : Elem) : Rule Unit := do
  unless compute.isFp8 do return
  let removed ← match op with
    | .sub => isNumber b 0
    | .mul => if ← isNumber a 1 then pure true else isNumber b 1
    | .truediv => isNumber b 1
    | _ => pure false
  unless removed do backendRejects s!"the backend has no arithmetic on {compute}; cast to a wider type"

private def onBlockPointer (a b : TTy) : Rule Unit := do
  if a matches .blockPtr _ || b matches .blockPtr _ then
    reject "a block pointer is moved by tl.advance only"

/-- A string or tuple of `size` parts, `count` times. -/
private def repeated {α} (size : Nat) (parts : α) (repeatParts : Nat → α → α) (count : Int) : Rule α :=
  if size == 0 then return parts
  else if size * count.toNat > largestBlock then unsupported "the result is too long"
  else return repeatParts count.toNat parts

private def stringExpr : PyValue String → PyExpr
  | .known s => .string s
  | .unknown e => e

/-- The operators that Python and Triton have on strings and tuples (C 1301-1308). -/
private def onSequences (op : BinaryOp) (a b : TTy) : Rule (Option TTy) := do
  let strings (n : Nat) (s : String) := String.join (List.replicate n s)
  let tuples (n : Nat) (parts : List TTy) := (List.replicate n parts).flatten
  match op, a, b with
  | .add, .string (.known s), .string (.known t) => return some (.string (.known (s ++ t)))
  | .add, .string s, .string t => return some (.string (.unknown (.binary .add (stringExpr s) (stringExpr t))))
  | .add, .tuple s, .tuple t => return some (.tuple (s ++ t))
  | .mul, .string s, .py n | .mul, .py n, .string s =>
      let some n := n.toInt? | reject "a string cannot be repeated by a float"
      match s, n with
      | .known text, .known n => return some (.string (.known (← repeated text.length text strings n)))
      | _, _ => return some (.string (.unknown (.binary .mul (stringExpr s) n.expr)))
  | .mul, .tuple parts, .py n =>
      match n.toInt? with
      | none => reject "a tuple cannot be repeated by a float"
      | some (.known n) => return some (.tuple (← repeated parts.length parts tuples n))
      | some (.unknown e) =>
          if parts.isEmpty then return some (.tuple parts)
          unsupported s!"the length of the result must be known, and it depends on `{e}`"
  | .mod, .string _, .tensor _ | .mod, .string _, .ptr _ | .mod, .string _, .blockPtr _ =>
      reject "a tensor cannot be written into a string"
  | .mod, .string _, _ => unsupported "the DSL does not format strings"
  | _, .string _, _ | _, _, .string _ => reject "a string takes only `+` with a string and `*` with an integer"
  | _, .tuple _, _ | _, _, .tuple _ => reject "a tuple takes only `+` with a tuple and `*` with an integer after it"
  | _, _, _ => return none

private def binaryPlan (op : BinaryOp) (a b : TTy) : Rule Plan := do
  if let (.py m, .py n) := (a, b) then return .constant (← ofPython (PyNum.arith op m n))
  if let some t ← onSequences op a b then return .value t
  onBlockPointer a b
  match op, a, b with
  | .pow, _, _ => reject "`**` needs two Python numbers"
  | .add, .ptr p, k | .add, k, .ptr p => pointerOffset p k false
  | .sub, .ptr p, k => pointerOffset p k true
  | _, .ptr _, _ | _, _, .ptr _ => reject "a pointer takes only `p + n`, `n + p` and `p - n`"
  | _, _, _ =>
  let c ← weakCommon a b (op matches .truediv | .floordiv | .mod)
  fp8Arithmetic op a b c.elem
  match op with
  | .add | .sub | .mul | .mod => return .elementwise (.of c)
  | .truediv =>
      -- S 300-303: integers are divided in fp32.
      let compute := if c.elem.isInt then .fp32 else c.elem
      if compute == .fp16 then backendRejects "the backend cannot divide in fp16; cast to fp32"
      return .elementwise { Elementwise.of c with compute, result := compute, signed := false }
  | _ =>
      unless c.elem.isInt do reject s!"it needs integers, and the common type is {c.elem}"
      let signed := match op, a, b with
        -- C 998-1014: the original type of the left tensor decides, or that of
        -- the count beside a Python number.
        | .shr, .tensor x, _ | .shr, .py _, .tensor x => x.isSigned
        | _, _, _ => c.elem.isSigned
      return .elementwise { Elementwise.of c with signed }

/-- `+ - * / // % ** & | ^ << >>` (S 230-361, 412-466; C 230-345, 892-1014). -/
def binary (op : BinaryOp) (a b : TTy) : Rule Plan := between s!"`{op.symbol}`" a b (binaryPlan op a b)

private def compareStrings (op : CompareOp) : PyValue String → PyValue String → PyValue Bool
  | .known s, .known t => .known (op.holds (some (Ord.compare s t)))
  | s, t => .unknown (.compare op (stringExpr s) (stringExpr t))

/-- `==` of two values that are not tensors or tuples: a Python value differs from
every value of another kind. -/
private def samePython (a b : TTy) : Option (PyValue Bool) :=
  match a, b with
  | .py m, .py n => some (PyNum.compare .eq m n)
  | .none, .none => some (.known true)
  | .dtype x, .dtype y => some (.known (x == y))
  | .string s, .string t => some (compareStrings .eq s t)
  | .none, .py _ | .none, .dtype _ | .none, .string _ | .py _, .none | .py _, .dtype _ | .py _, .string _
  | .dtype _, .none | .dtype _, .py _ | .dtype _, .string _ | .dtype _, .tuple _
  | .string _, .none | .string _, .py _ | .string _, .dtype _ => some (.known false)
  | _, _ => none

/-- Python compares the parts of two tuples of one length up to the first difference. -/
private def sameTuple : List TTy → List TTy → Rule Bool
  | a :: as, b :: bs => do
      match samePython a b with
      | some same => if ← holds same .both then sameTuple as bs else return false
      | none => unsupported "the DSL compares only numbers, strings, dtypes and None inside a tuple"
  | _, _ => return true

/-- `< <= > >= == !=` (S 496-572; C 92-96, 266-300, 1016-1080, 1310-1312). A
comparison of two Python values is a Python bool. -/
def compare (op : CompareOp) (a b : TTy) : Rule Plan :=
  between s!"`{op.symbol}`" a b do
    let equality (same : PyValue Bool) : Rule Plan := match op with
      | .eq => return .constant (.bool same)
      | .ne => return .constant (.bool same.not)
      | _ => reject "the values have no order"
    match a, b with
    | .py m, .py n => return .constant (.bool (PyNum.compare op m n))
    | .string s, .string t => return .constant (.bool (compareStrings op s t))
    | .tuple as, .tuple bs =>
        unless op matches .eq | .ne do reject "tuples have no order"
        if as.length == bs.length then equality (.known (← sameTuple as bs)) else equality (.known false)
    | _, _ =>
    if let some same := samePython a b then return ← equality same
    match a, b with
    | .ptr _, _ | _, .ptr _ | .blockPtr _, _ | _, .blockPtr _ => reject "pointers cannot be compared"
    | _, _ =>
      let c ← strongCommon a b
      if c.elem.isFp8 then backendRejects s!"the backend cannot compare {c.elem}; cast to a wider type"
      return .elementwise (.of c .int1)

/-- `tl.where(condition, x, y)` (S 1678-1692, C 2494-2514): the use of the
condition, and the choice. The result is a tensor also for two Python numbers. -/
def where_ (condition a b : TTy) : Rule (Use × Plan) := do
  let test ← within s!"tl.where with the condition {condition}" (castUse condition .int1)
  between "tl.where" a b do
    match a, b with
    | .ptr x, .ptr y | .blockPtr x, .blockPtr y =>
        unless x == y do reject "the two pointers have different types"
        return (test, .pointers a)
    | _, _ => return (test, .elementwise (.of (← weakCommon a b)))

/-- bf16 has no minimum, maximum or clamp and becomes fp32 (C 2712-2718). -/
private def widenBf16 (t : TTy) : TTy := if t matches .tensor .bf16 then .tensor .fp32 else t

private def usedFrom (t : TTy) (use : Use) : Use :=
  if t matches .tensor .bf16 then { use with route := .fp32 :: use.route } else use

/-- `tl.minimum` and `tl.maximum` (C 2543-2583, S 363-395). -/
def extremum (largest : Bool) (a b : TTy) : Rule Elementwise :=
  between (if largest then "tl.maximum" else "tl.minimum") a b do
    let c ← strongCommon (widenBf16 a) (widenBf16 b)
    return .of { c with left := usedFrom a c.left, right := usedFrom b c.right }

/-- Python's `min` and `max` (C 3482-3527): Python's own on numbers. -/
def pythonExtremum (largest : Bool) (a b : TTy) : Rule Plan := do
  match a, b with
  | .py m, .py n =>
      between (if largest then "`max`" else "`min`") a b do
        return .constant (← ofPython (PyNum.extremum largest m n))
  | _, _ => return .elementwise (← extremum largest a b)

/-- `tl.fdiv` (M 194-200, S 331-338) converts nothing. -/
def fdiv (a b : TTy) : Rule Elementwise :=
  between "tl.fdiv" a b do
    let ((x, left), (y, right)) := (← ownType a, ← ownType b)
    unless x.isFloat && y.isFloat do reject "both operands must be floats"
    unless x == y do reject s!"{x} and {y} are not the same type; cast one of them"
    unless x == .fp32 || x == .fp64 do backendRejects s!"the backend divides fp32 and fp64 only"
    return .of ⟨x, left, right⟩

private def onlyTypes (allowed : List Elem) (ts : List TTy) : Rule Unit :=
  ts.forM fun
    | .tensor e =>
        unless allowed.contains e do
          reject s!"a tensor operand must be {" or ".intercalate (allowed.map Elem.name)}"
    | _ => .ok ()

/-- `tl.math.div_rn` (M 203-210). The frontend checks the type of a tensor only. -/
def divRn (a b : TTy) : Rule Elementwise :=
  between "tl.math.div_rn" a b do
    onlyTypes [.fp32] [a, b]
    let c ← strongCommon a b
    unless c.elem.isFloat do reject s!"it computes in fp32, and the common type is {c.elem}"
    unless c.elem == .fp32 do backendRejects s!"the backend computes it in fp32, and the common type is {c.elem}"
    return .of c

/-- `tl.math.umulhi` (M 84-91). The frontend checks the type of a tensor only. It reads its operands as unsigned. -/
def umulhi (a b : TTy) : Rule Elementwise :=
  between "tl.math.umulhi" a b do
    onlyTypes [.int32, .int64, .uint32, .uint64] [a, b]
    let c ← strongCommon a b
    unless c.elem.isInt do reject s!"it cannot compute in {c.elem}"
    if c.elem == .int1 then backendRejects "the backend cannot compute it in int1"
    return .of { c with }

structure Ternary where
  first : Use
  second : Use
  third : Use
  compute : Elem
  deriving DecidableEq, Repr

private def Use.next (use : Use) (own target : Elem) : Rule Use :=
  return { use with route := use.route ++ (← castRoute own target) }

/-- `tl.clamp(x, low, high)` (C 2587-2607, S 397-407): the bounds are joined
first, then each with `x`. -/
def clamp (x low high : TTy) : Rule Ternary :=
  within s!"tl.clamp of {x} to {low} and {high}" do
    let bounds ← strongCommon (widenBf16 low) (widenBf16 high)
    let (own, use) ← ownType (widenBf16 x)
    let compute ← tensorPromote own bounds.elem
    unless compute.isFloat do reject s!"it computes in a float type, and the common type is {compute}"
    if compute.isFp8 then backendRejects s!"the backend has no tl.clamp on {compute}"
    return ⟨usedFrom x (← use.next own compute), usedFrom low (← bounds.left.next bounds.elem compute),
      usedFrom high (← bounds.right.next bounds.elem compute), compute⟩

/-- `tl.fma(x, y, z)` (M 240-249): `x` and `y` are joined, then `z` with them. -/
def fma (x y z : TTy) : Rule Ternary :=
  within s!"tl.fma of {x}, {y} and {z}" do
    let factors ← strongCommon x y
    let (own, use) ← ownType z
    let compute ← tensorPromote own factors.elem
    unless compute.isFloat do reject s!"it computes in a float type, and the common type is {compute}"
    if compute.isFp8 then backendRejects s!"the backend has no tl.fma on {compute}"
    return ⟨← factors.left.next factors.elem compute, ← factors.right.next factors.elem compute,
      ← use.next own compute, compute⟩

/-- The three operations of `tl.cdiv(x, d)`, which is `(x + (d - 1)) // d` (L 34-43). -/
structure Cdiv where
  less : Plan
  sum : Plan
  quotient : Plan
  deriving Repr

def cdiv (x d : TTy) : Rule Cdiv :=
  between "tl.cdiv" x d do
    let less ← binaryPlan .sub d (.py (.int (.known 1)))
    let sum ← binaryPlan .add x less.type
    return ⟨less, sum, ← binaryPlan .floordiv sum.type d⟩

/-- Use each intermediate type in the body of tl.cdiv, including the
narrowing of d - 1 before the addition. -/
def TensorConst.cdiv (plan : Cdiv) (x d : TensorConst) : Rule TensorConst := do
  let less ← TensorConst.binary .sub plan.less.type d (.integer (.known 1))
  let less := TensorConst.ofValue plan.less.type less
  let sum ← TensorConst.binary .add plan.sum.type x less
  TensorConst.binary .floordiv plan.quotient.type (TensorConst.ofValue plan.sum.type sum) d

/-! ## Operators and functions with one operand -/

/-- `-x` is `0 - x` in the type of `x` (S 475-480). -/
def neg (x : TTy) : Rule TTy :=
  within s!"`-` on {x}" do
    match x with
    | .py n => return .py n.neg
    | .tensor e =>
        if e.isFp8 then backendRejects s!"the backend has no arithmetic on {e}; cast to a wider type"
        return x
    | _ => reject "it needs a number"

/-- `+x` exists for Python numbers only (C 317). -/
def pos (x : TTy) : Rule TTy :=
  within s!"`+` on {x}" do
    match x with
    | .py n => return .py n.pos
    | _ => reject "it needs a Python number"

/-- `~x` (S 482-487). -/
def invert (x : TTy) : Rule TTy :=
  within s!"`~` on {x}" do
    match x with
    | .py n => return .py (← ofPython n.invert)
    | .tensor e =>
        unless e.isInt do reject "it needs an integer"
        return x
    | _ => reject "it needs an integer"

/-- `tl.abs` (M 175-191). An unsigned integer or int1 stays as it is. -/
def abs (x : TTy) : Rule Elem :=
  within s!"tl.abs on {x}" (return (← ownType x).1)

inductive MathFunction where
  | exp | exp2 | log | log2 | sin | cos | sqrt | rsqrt | erf | floor | ceil | sqrtRn
  deriving DecidableEq, Repr

def MathFunction.name : MathFunction → String
  | .exp => "exp" | .exp2 => "exp2" | .log => "log" | .log2 => "log2" | .sin => "sin" | .cos => "cos"
  | .sqrt => "sqrt" | .rsqrt => "rsqrt" | .erf => "erf" | .floor => "floor" | .ceil => "ceil"
  | .sqrtRn => "sqrt_rn"

/-- `tl.math.exp` and the like (M 8-30, 94-237): fp32 and fp64. `sqrt_rn`
takes an fp32 tensor, and the backend has it for fp32 only. The result has the type of the operand. -/
def math (function : MathFunction) (x : TTy) : Rule Elem :=
  within s!"tl.math.{function.name} on {x}" do
    let (own, _) ← ownType x
    if function == .sqrtRn then onlyTypes [.fp32] [x]
    unless own == .fp32 || own == .fp64 do reject "it needs fp32 or fp64"
    if function == .sqrtRn && own != .fp32 then backendRejects "the backend computes it in fp32"
    return own

/-- The results of the functions of `triton.language.extra.libdevice` that take
one operand, by the type of that operand. -/
def libdeviceTable : List (String × List (Elem × Elem)) :=
  let both := [(.fp32, .fp32), (.fp64, .fp64)]
  (["exp", "log", "expm1", "log1p", "rsqrt", "tanh", "tan", "atan", "cosh", "sinh", "erf"].map (·, both)) ++
  [("llrint", [(.fp32, .int64), (.fp64, .int64)]), ("finitef", [(.fp32, .int1)]), ("isfinited", [(.fp64, .int1)])]

/-- A libdevice function takes only the types in its table (C 3418-3457). -/
def libdevice (function : String) (x : TTy) : Rule Elem :=
  within s!"libdevice.{function} on {x}" do
    let some table := libdeviceTable.lookup function | unsupported "there is no rule for this function"
    let (own, _) ← ownType x
    let some result := table.lookup own |
      reject s!"it needs {" or ".intercalate (table.map (·.1.name))}"
    return result

/-- `libdevice.pow`: the exponent has the type of the base, or is int32. -/
def libdevicePow (base exponent : TTy) : Rule Elem :=
  between "libdevice.pow" base exponent do
    let ((x, _), (y, _)) := (← ownType base, ← ownType exponent)
    unless (x == .fp32 || x == .fp64) && (y == x || y == .int32) do
      reject "it needs two operands of fp32 or of fp64, or an int32 exponent"
    return x

/-- `tl.sigmoid(x)` is `1 / (1 + exp(-x))` (L 46-52). -/
def sigmoid (x : TTy) : Rule Elem :=
  within s!"tl.sigmoid on {x}" do
    let negated ← match x with
      | .py n => pure (TTy.py n.neg)
      | _ => pure x
    let (own, _) ← ownType negated
    unless own == .fp32 || own == .fp64 do reject "it needs fp32 or fp64"
    return own

/-! ## Memory -/

/-- An int1 in memory is a byte (S 1050-1054, 1282-1286, 1899-1900). -/
def memoryElem (e : Elem) : Elem := if e == .int1 then .int8 else e

private def boolMask (mask : TTy) : Rule Unit :=
  match mask with
  | .none | .tensor .int1 | .py (.bool _) => .ok ()
  | _ => reject s!"the mask is {mask}, and it must be int1"

structure Load where
  /-- The type in which memory is read. -/
  memory : Elem
  other : Option Use
  result : Elem
  deriving DecidableEq, Repr

/-- `tl.load(pointer, mask, other)` (S 1005-1085). `other` is cast to the element
type; there is no range check. -/
def load (pointer : TTy) (mask other : TTy := .none) : Rule Load :=
  let options := (if mask matches .none then "" else s!" with mask={mask}") ++
    (if other matches .none then "" else s!" with other={other}")
  within s!"tl.load from {pointer}{options}" do
    match pointer with
    | .blockPtr e =>
        unless mask matches .none && other matches .none do
          reject "a block pointer takes no mask and no other value"
        return ⟨memoryElem e, none, memoryElem e⟩
    | .ptr e =>
        boolMask mask
        if other matches .none then return ⟨memoryElem e, none, e⟩
        if mask matches .none then reject "`other` needs a mask"
        return ⟨memoryElem e, some (← castUse other (memoryElem e)), e⟩
    | _ => reject "it needs a pointer"

structure Store where
  memory : Elem
  value : Use
  deriving DecidableEq, Repr

/-- `tl.store(pointer, value, mask)` (S 1221-1315). Through a pointer the value
is cast to the element type. Through a block pointer it must have that type. -/
def store (pointer value : TTy) (mask : TTy := .none) : Rule Store :=
  within s!"tl.store of {value} to {pointer}" do
    match pointer with
    | .blockPtr e =>
        unless mask matches .none do reject "a block pointer takes no mask"
        let (own, use) ← ownType value
        unless own == memoryElem e do
          reject s!"the value is {own} and memory holds {memoryElem e}; cast the value"
        return ⟨memoryElem e, use⟩
    | .ptr e =>
        boolMask mask
        return ⟨memoryElem e, ← castUse value (memoryElem e)⟩
    | _ => reject "it needs a pointer"

inductive AtomicOp where
  | add | max | min | and | or | xor | xchg
  deriving DecidableEq, Repr

def AtomicOp.name : AtomicOp → String
  | .add => "add" | .max => "max" | .min => "min" | .and => "and" | .or => "or" | .xor => "xor" | .xchg => "xchg"

/-- The mask of an atomic at a pointer to `elem`. It must be an int1 tensor, because
the frontend makes no tensor of a Python value (C 2436-2441, S 1338-1351). Only
`atomic_max` and `atomic_min` of floats take a Python bool: they join the mask with
the sign of the value by `&` (S 1391-1394, 1429-1432), which makes a tensor of it.
That needs a `scalar` pointer, since a mask at a tensor of pointers is broadcast
before (S 1338-1340). -/
def atomicMask (op : AtomicOp) (elem : Elem) (scalar : Bool) (mask : TTy) : Rule Unit :=
  within s!"tl.atomic_{op.name} at a pointer to {elem} with mask={mask}" do
    let joined := (op matches .max | .min) && elem.isFloat
    match mask with
    | .none | .tensor .int1 => return
    | .py (.bool _) =>
        if joined && !scalar then reject "at a tensor of pointers the mask must be an int1 tensor"
        unless joined do reject "the mask must be an int1 tensor"
    | _ => reject "the mask must be an int1 tensor"

/-- `tl.atomic_add` and the like (S 1325-1488). The value is cast to the element
type, which is also the type of the result. `scalar` says that the pointer is no
tensor of pointers; only the mask depends on it. -/
def atomic (op : AtomicOp) (scalar : Bool) (pointer value : TTy) (mask : TTy := .none) : Rule (Elem × Use) :=
  let option := if mask matches .none then "" else s!" with mask={mask}"
  within s!"tl.atomic_{op.name} of {value} at {pointer}{option}" do
    let .ptr e := pointer | reject "it needs a pointer"
    if e.bits < 16 || (e.isInt && e.bits == 16) then reject s!"it has no version for {e}"
    if e.isFp16OrBf16 && op != .add then reject s!"it has no version for {e}"
    let use ← castUse value e
    atomicMask op e scalar mask
    return (e, use)

/-- `tl.atomic_cas(pointer, cmp, value)` (S 1317-1323) converts nothing. The
result has the type of `value`. -/
def atomicCas (pointer cmp value : TTy) : Rule (Elem × Use × Use) :=
  within s!"tl.atomic_cas of {cmp} and {value} at {pointer}" do
    let .ptr e := pointer | reject "it needs a pointer"
    unless e.bits ≥ 16 do reject "it needs elements of 16, 32 or 64 bits"
    let ((x, first), (y, second)) := (← ownType cmp, ← ownType value)
    unless x.sameBits e && y.sameBits e do
      reject s!"the values are {x} and {y}, and memory holds {e}"
    return (y, first, second)

/-- A Python number as an index of a block pointer or tensor descriptor. -/
private def pythonIndex (n : PyNum) (elem : Elem) : Rule Use := do
  let some (low, high) := elem.range | reject "it needs an integer"
  match n with
  -- A Python bool is written as int1, which the pointer does not take (S 1864-1865).
  | .bool _ => reject "it needs an integer, not a bool"
  | .float _ => reject "it needs an integer, not a float"
  | .int i =>
      unless ← lies i (some low) (some high) do reject s!"the value must lie between {low} and {high}"
      return { constant := some elem }

/-- `shape` and `strides` of `tl.make_block_ptr`: 64 bits (S 1860-1889). -/
def blockExtent (x : TTy) : Rule Use :=
  within s!"{x} as a shape or stride of tl.make_block_ptr" do
    match x with
    | .py n => pythonIndex n .int64
    | .tensor e =>
        unless e.isInt do reject "it needs an integer"
        return { route := if e.bits == 64 then [] else [.int64] }
    | _ => reject "it needs an integer"

/-- `offsets` of `tl.make_block_ptr`, `tl.advance` and the methods of a tensor
descriptor: 32 bits, without a conversion (S 1860-1889). -/
def blockOffset (x : TTy) : Rule Use :=
  within s!"{x} as an offset of a block" do
    match x with
    | .py n => pythonIndex n .int32
    | .tensor e =>
        unless e == .int32 || e == .uint32 do reject "it needs a 32-bit integer; cast it with .to(tl.int32)"
        return {}
    | _ => reject "it needs a 32-bit integer"

/-- The element type of a block pointer made from `base` (S 1891-1926). -/
def blockBase (base : TTy) : Rule Elem :=
  within s!"tl.make_block_ptr from {base}" do
    let .ptr e := base | reject "it needs a pointer"
    return memoryElem e

/-- `shape` (int32) and `strides` (int64) of `tl.make_tensor_descriptor`: a tensor
is cast, a Python number is written in the type (S 1958-1959). -/
def descriptorExtent (stride : Bool) (x : TTy) : Rule Use :=
  let target := if stride then Elem.int64 else .int32
  within s!"{x} as a {if stride then "stride" else "shape"} of tl.make_tensor_descriptor" do
    match x with
    | .py n =>
        writeConstant n target
        return { constant := some target }
    | .tensor _ | .ptr _ => castUse x target
    | _ => reject "it needs an integer"

/-- The type that a load through a tensor descriptor gives (S 1101-1111). -/
def descriptorLoad (memory : Elem) : Rule Elem :=
  within s!"a tensor descriptor of {memory}" do
    if memory == .int1 then reject "it cannot hold int1"
    return memory

/-- A store through a tensor descriptor casts the value (S 1118-1123). -/
def descriptorStore (memory value : Elem) : Rule Use :=
  within s!"a store of {value} through a tensor descriptor of {memory}" do
    if memory == .int1 then reject "it cannot hold int1"
    return { route := ← castRoute value memory }

/-- The atomic operations of a tensor descriptor cast nothing (S 1125-1174). -/
def descriptorAtomic (op : AtomicOp) (memory value : Elem) : Rule Unit :=
  within s!"an atomic_{op.name} of {value} through a tensor descriptor of {memory}" do
    let types : List Elem := match op with
      | .add => [.uint32, .int32, .uint64, .fp32, .fp16, .bf16]
      | .max | .min => [.uint32, .int32, .uint64, .int64, .fp16, .bf16]
      | .and | .or | .xor => [.uint32, .int32, .uint64, .int64]
      | .xchg => []
    unless types.contains memory do
      reject s!"it has no version for {memory}"
    unless value.sameBits memory do reject "the value must have the type of memory; cast it"

/-! ## Reductions, scans and dot -/

inductive Reduction where
  | sum | max | min | maxWithIndices | minWithIndices | argmax | argmin
  | cumsum | cumprod | xorSum | reduceOr | softmax | sort | topk | histogram
  deriving DecidableEq, Repr

def Reduction.name : Reduction → String
  | .sum => "tl.sum" | .max => "tl.max" | .min => "tl.min"
  | .maxWithIndices => "tl.max with indices" | .minWithIndices => "tl.min with indices"
  | .argmax => "tl.argmax" | .argmin => "tl.argmin" | .cumsum => "tl.cumsum" | .cumprod => "tl.cumprod"
  | .xorSum => "tl.xor_sum" | .reduceOr => "tl.reduce_or" | .softmax => "tl.softmax"
  | .sort => "tl.sort" | .topk => "tl.topk" | .histogram => "tl.histogram"

/-- The type in which `tl.sum` and `tl.cumsum` add (L 268-284). -/
private def sumType (e : Elem) (dtype : Option Elem) : Elem :=
  match dtype with
  | some d => d
  | none => if e.isInt && e.bits < 32 then (if e.isSigned then .int32 else .uint32) else e

/-- `tl.max` and `tl.min` compute in 32 bits at least; an integer becomes int32
also if it is unsigned (L 185-191). -/
private def extremumType (e : Elem) : Elem :=
  if e.bits ≥ 32 then e else if e.isFloat then .fp32 else .int32

private def bf16AsFp32 (e : Elem) : Elem := if e == .bf16 then .fp32 else e

/-- How a reduction or scan uses its operand. -/
structure Reduce where
  /-- The conversions of the operand before the reduction. -/
  route : List Elem
  /-- The type in which elements are combined. -/
  compute : Elem
  result : Elem
  deriving DecidableEq, Repr

/-- A reduction or scan of a block of `e` (L 56-68, 177-375, 423-480; S 1804-1815).
`dtype` is the argument of that name of `tl.sum` and `tl.cumsum`. `partialTopk`:
`tl.topk` keeps fewer elements than there are, which takes a `tl.max` in between. -/
def reduce (kind : Reduction) (e : Elem) (dtype : Option Elem := none) (partialTopk : Bool := false) : Rule Reduce :=
  within s!"{kind.name} on {e}{(dtype.map (s!" with dtype={·}")).getD ""}" do
    if dtype.isSome && !(kind matches .sum | .cumsum) then reject "it takes no dtype"
    let first := match kind with
      | .cumsum | .cumprod | .max | .min | .maxWithIndices | .minWithIndices | .argmax | .argmin | .softmax =>
          bf16AsFp32 e
      | _ => e
    let compute := match kind with
      | .sum | .cumsum => sumType first dtype
      | .max | .min | .softmax => extremumType first
      | .topk => if partialTopk then extremumType e else e
      | _ => first
    if kind matches .xorSum | .reduceOr | .histogram | .softmax then
      if (kind matches .softmax) != e.isFloat then
        reject s!"it needs {if kind matches .softmax then "a float" else "an integer"}"
    let sorted := kind matches .sort | .topk
    if (if sorted then e else compute).isFp8 then
      backendRejects "the backend cannot combine fp8; cast to a wider type"
    if kind matches .histogram && e.bits != 32 then backendRejects "the backend needs a 32-bit integer"
    let result := match kind with
      | .argmax | .argmin | .histogram => .int32
      | _ => compute
    return ⟨(← castRoute e first) ++ (← castRoute first compute), compute, result⟩

/-- `tl.gather(x, index, axis)` has the type of `x` and takes any integer index (S 1751-1752). -/
def gatherIndex (index : Elem) : Rule Unit :=
  within s!"tl.gather with an index of {index}" do
    unless index.isInt do reject "the index must be an integer"

/-- `tl.dot(a, b, acc, out_dtype=...)` (S 1490-1581). -/
def dot (a b : Elem) (outDType : Elem := .fp32) (acc : Option Elem := none) : Rule Elem :=
  within s!"tl.dot of {a} and {b} with out_dtype={outDType}" do
    unless a.isFp8 && b.isFp8 do
      for e in [a, b] do
        unless e == .int8 || (e.isFloat && !e.isFp8) do reject s!"it cannot multiply {e}"
      unless a == b do reject "both operands must have the same type"
    let result ←
      if a == .int8 then pure .int32
      else if outDType == .bf16 then reject "use out_dtype=tl.float32 and cast the result"
      else match a with
        | .fp32 | .bf16 => pure .fp32
        | .fp64 => pure .fp64
        | _ => pure outDType
    if let some acc := acc then
      unless acc == outDType do reject s!"acc is {acc}, and it must be {outDType}"
      -- Only a use of the result shows that its type is wrong.
      unless acc.sameBits result do backendRejects s!"acc is {acc}, and the product is {result}"
    else if result == outDType && a.isFloat && a.bits ≤ 16 && result != .fp16 && result != .fp32 then
      -- S 1553-1564: the sum starts at a zero of fp16 or fp32.
      reject s!"without acc, out_dtype must be fp16 or fp32"
    if a.isFloat && a.bits ≤ 16 && result != .fp16 && result != .fp32 then
      backendRejects s!"the backend has no product of {a} in {result}"
    return result

/-- `tl.join` and `tl.cat` convert nothing (S 653-681). The result has the type
of the first operand. -/
def joinBlocks (function : String) (a b : TTy) : Rule Elem :=
  between s!"tl.{function}" a b do
    if let (.ptr x, .ptr y) := (a, b) then
      if x == y then unsupported "the DSL makes no block of pointers"
    let (.tensor x, .tensor y) := (a, b) | reject "it needs two tensors"
    unless x.sameBits y do reject "the types differ; cast one of them"
    return x

/-! ## Ranges -/

/-- `tl.arange(start, stop)` (S 578-594): int32, and the length. -/
def arange (start stop : TTy) : Rule PyInt :=
  within s!"tl.arange from {start} to {stop}" do
    let integer (t : TTy) : Rule PyInt := do
      let .py n := t | reject "both ends must be Python integers"
      let some i := n.toInt? | reject "both ends must be Python integers"
      unless ← lies i (some 0) (some (2 ^ 32 - 1)) do
        reject s!"both ends must lie between 0 and {(2 : Int) ^ 32 - 1}"
      return i
    let (low, high) := (← integer start, ← integer stop)
    let length ← ofPython (PyInt.arith .sub high low)
    unless ← lies length (some 1) none do reject "the end must be greater than the start"
    let isPower ← match length with
      | .known n => pure (2 ^ n.toNat.log2 == n.toNat)
      | .unknown e => asks (.powerOfTwo e)
    unless isPower do reject "the length is not a power of two"
    unless ← lies length none (some largestBlock) do reject s!"a block has at most {largestBlock} elements"
    return length

/-- One end or the step of a range. It is extended to the index type by the sign
of the *index type*: a uint8 of 200 beside an int32 becomes -56 (G 1229-1232). -/
structure Bound where
  own : Elem
  constant : Option Elem
  deriving DecidableEq, Repr

structure Range where
  index : Elem
  start : Bound
  stop : Bound
  step : Bound
  /-- The step is a negative Python number: Triton counts up from `stop` to
  `start` and gives `start - i + stop` (G 1203-1208). The loop compares its index
  as a signed number for every index type. -/
  descending : Bool
  deriving DecidableEq, Repr

/-- `range(start, stop, step)` and `tl.range` (G 1161-1232). Triton visits the
body also if the range is empty. -/
def range (start stop : TTy) (step : TTy := .py (.int (.known 1))) : Rule Range :=
  within s!"range from {start} to {stop} with step {step}" do
    let descending ← match step with
      | .py n => match n.toInt? with
          | none => reject "it needs integers"
          | some n => lies n none (some (-1)) .both
      | _ => pure false
    let step := match step, descending with
      | .py n, true => TTy.py n.neg
      | _, _ => step
    let bound (t : TTy) : Rule Bound := do
      let (own, use) ← ownType t
      unless own.isInt do reject s!"it needs integers, and one of them is {own}"
      return ⟨own, use.constant⟩
    let (start, stop, step) := (← bound start, ← bound stop, ← bound step)
    let ends := if descending then integerPromote stop.own start.own else integerPromote start.own stop.own
    return ⟨integerPromote ends step.own, start, stop, step, descending⟩

/-! ## What Triton visits

Triton visits a kernel in order and does not look at every part of it: an operand
after a deciding constant, the other arm of an `if` with a known condition, the
body of an empty `tl.static_range` or a statement after `return` may hold any
error. The rules of this section therefore take actions, and run only those that
Triton visits. `m` is the monad of the caller, and `visit` types one expression.

`σ` is what the names of the kernel hold. A rule passes it to every action, so
the second arm of an `if` starts where the first one did.

With `Rule` as the monad, all that follows a question exists once for each answer.
For a kernel, `m` is `Typing` (`Typing/State.lean`), whose results are families.
There the caller visits each part once and gives the rule the results. -/

/-- A result of a visit that has a type, such as the type alone. -/
class HasType (α : Type) where
  type : α → TTy

instance : HasType TTy := ⟨id⟩

section Visits
variable {m : Type → Type} [Monad m] [MonadLiftT Rule m]

/-- The truth of a value that decides what Triton visits. -/
def decides (value : PyValue Bool) : m Bool :=
  liftM (holds value .both)

/-- Python's `bool(x)`, and `none` for a tensor. -/
def pythonTruth : TTy → Option (PyValue Bool)
  | .tensor _ | .ptr _ | .blockPtr _ => none
  | .descriptor _ => some (.known true)
  | .none => some (.known false)
  | .py n => some n.truth
  | .string (.known s) => some (.known !s.isEmpty)
  | .string (.unknown e) => some (.unknown (.compare .ne e (.string "")))
  | .tuple parts => some (.known (!parts.isEmpty))
  | .dtype _ => some (.known true)

/-- What an `and` or `or` gives, with the operands that Triton visits. -/
inductive BoolPlan (α : Type) where
  /-- This operand, with its own type. -/
  | operand (value : α)
  /-- `&` or `|` of the int1 values of these operands, at least two: Triton
  combines the last two first. -/
  | combine (values : List α)
  deriving Repr

/-- What is known of an `and` or `or` before one of its operands. -/
structure BoolState (α : Type) where
  /-- An operand has decided the result, and Triton visits no other. -/
  decided : Bool := false
  /-- The operand before. -/
  last : Option α := none
  /-- The operands that are no Python values. -/
  tensors : List α := []
  deriving BEq

/-- The next operand of `and` or `or` (G 1442-1492). Triton visits the operands from
left to right. A Python value that decides the result is the result, and the operands
after it are not visited. Any other Python value is dropped. -/
def boolStep {ε α} [HasType α] (visit : ε → m α) (isAnd : Bool) (state : BoolState α) (operand : ε) : m (BoolState α) := do
  if state.decided then return state
  let value ← visit operand
  match pythonTruth (HasType.type value) with
  | none => return { last := some value, tensors := state.tensors ++ [value] }
  | some truth =>
      if (← decides truth) == isAnd then return { state with last := some value }
      return { decided := true, last := some value }

/-- The result after the last operand. -/
def boolEnd {α} [HasType α] (isAnd : Bool) (state : BoolState α) : Rule (BoolPlan α) :=
  match state.decided, state.tensors, state.last with
  | true, _, some value | false, [], some value | false, [value], _ => return .operand value
  | _, tensors, _ => do
      let types := tensors.map HasType.type
      within s!"`{if isAnd then "and" else "or"}` of {" and ".intercalate (types.map TTy.describe)}" do
        for t in types do
          -- S 437-449: the value is read as int1 without a conversion.
          unless t matches .tensor .int1 | .ptr _ do
            reject s!"{t} is not int1; compare it with 0 first"
        return .combine tensors

/-- `and` and `or` of these operands. -/
def boolOp {ε α} [HasType α] (visit : ε → m α) (isAnd : Bool) (first : ε) (rest : List ε) : m (BoolPlan α) := do
  let state ← (first :: rest).foldlM (boolStep visit isAnd) {}
  liftM (boolEnd isAnd state)

inductive Decided where
  /-- Decided while Triton compiles. -/
  | constant (value : PyValue Bool)
  /-- Decided when the kernel runs, after these conversions to int1. -/
  | runtime (use : Use)
  deriving DecidableEq, Repr

/-- The condition of `if` (G 928-957) and of `a if c else b` (G 961-1010). -/
def condition (t : TTy) : Rule Decided :=
  within s!"{t} as a condition" do
    match t with
    | .none => return .constant (.known false)
    | .py (.float _) => reject "a Python float cannot decide a branch"
    | .py n => return .constant n.truth
    | .tensor _ | .ptr _ => return .runtime (← castUse t .int1)
    | _ => reject "it is not a number"

/-- What Triton visits of an `if`. -/
inductive Arms (α β : Type) where
  /-- Triton decides the condition while it compiles, and visits this arm. -/
  | one (truth : Bool) (arm : α)
  /-- The condition is decided when the kernel runs. Triton visits both arms. -/
  | both (test : Use) (joined : β)
  deriving Repr

/-- An `if` (G 928-957). `arm true` visits the body and `arm false` the `else`
part, each from the state `before`; `join` is the rule for two arms that are both
in the kernel. -/
def branch {τ σ α β} [HasType τ] (test : m τ) (arm : Bool → σ → m α) (join : α → α → Rule β) (before : σ) :
    m (Arms α β) := do
  match ← liftM (condition (HasType.type (← test))) with
  | .constant truth =>
      let truth ← decides truth
      return .one truth (← arm truth before)
  | .runtime use =>
      let ifTrue ← arm true before
      let ifFalse ← arm false before
      return .both use (← liftM (join ifTrue ifFalse))

/-- `while c:` takes an int1 tensor only (G 1106-1113). -/
def whileCondition (t : TTy) : Rule Unit :=
  within s!"{t} as the condition of `while`" do
    unless t matches .tensor .int1 do reject "it must be an int1 tensor, such as a comparison"

/-- The arms of `a if c else b` where the condition is decided when the kernel
runs (G 969-977). Both become tensors and must have one type. -/
def conditionalArms (a b : TTy) : Rule (TTy × Use × Use) :=
  between "`... if ... else ...`" a b do
    match a, b with
    | .ptr x, .ptr y | .blockPtr x, .blockPtr y =>
        unless x == y do reject "the arms must have the same type"
        return (a, {}, {})
    | _, _ =>
      let ((x, first), (y, second)) := (← ownType a, ← ownType b)
      unless x == y do reject s!"the arms are {x} and {y}; cast one of them"
      return (.tensor x, first, second)

/-- `a if c else b` (G 961-1010). A known condition gives the arm as it is. For
two arms, the type and how each arm reaches it. -/
def conditional {ε α} [HasType α] (visit : ε → m α) (test ifTrue ifFalse : ε) :
    m (Arms α ((α × Use) × (α × Use) × TTy)) :=
  let join (a b : α) : Rule ((α × Use) × (α × Use) × TTy) := do
    let (type, first, second) ← conditionalArms (HasType.type a) (HasType.type b)
    return ((a, first), (b, second), type)
  branch (visit test) (fun truth () => visit (if truth then ifTrue else ifFalse)) join ()

/-- The indices of a `tl.static_range`. -/
structure StaticRange where
  start : PyInt := .known 0
  stop : PyInt
  /-- Not zero. -/
  step : PyInt := .known 1
  deriving DecidableEq, Repr

/-- `tl.static_range` of one, two or three arguments (C 3239-3270, G 1165-1173). -/
def staticRange (first : TTy) (second third : Option TTy := none) : Rule StaticRange :=
  within s!"tl.static_range({", ".intercalate ((first :: second.toList ++ third.toList).map TTy.describe)})" do
    let integer (t : TTy) : Rule PyInt := do
      let .py n := t | reject s!"{t} is not a Python integer"
      let some n := n.toInt? | reject s!"{t} is not a Python integer"
      return n
    let first ← integer first
    let second ← second.mapM integer
    let step ← (third.mapM integer).map (·.getD (.known 1))
    if ← lies step (some 0) (some 0) (.expect false) then reject "the step is zero"
    return match second with
      | none => { stop := first, step }
      | some stop => { start := first, stop, step }

/-- The number of indices, or a number below 1 if there is none: the quotient
`(stop - start) / step` rounded up. -/
def StaticRange.count (r : StaticRange) : PyInt :=
  match r.start, r.stop, r.step with
  | .known start, .known stop, .known step => .known (-(start - stop).fdiv step)
  | .known 0, stop, .known 1 => stop
  | start, stop, .known 1 => .unknown (.binary .sub stop.expr start.expr)
  | start, .known 0, .known (-1) => start
  | start, stop, .known (-1) => .unknown (.binary .sub start.expr stop.expr)
  -- What is known of a number answers questions about its quotient by a positive one.
  | start, stop, .known (.negSucc k) =>
      .unknown (.neg (.binary .floordiv (.binary .sub stop.expr start.expr) (.int (k + 1))))
  | start, stop, step => .unknown (.neg (.binary .floordiv (.binary .sub start.expr stop.expr) step.expr))

/-- So often is a loop visited at most to find that its states repeat. -/
def largestStaticVisits : Nat := 64

/-- `for i in tl.static_range(...)` (G 1165-1173): Triton visits the body once for
each index, which is a Python integer there, and not at all in an empty range.
`body` takes the index and the state that the visit before left.

The number of indices may be unknown, or very large. So a visit with an index that
stands for all later ones is repeated until it leaves a state that was there before;
`same` compares two states. From there the states go round in a circle, and the
number of indices says where the loop ends: `x, y = y, x` has two states, for an even
and an odd number. The first visit has its own index, and so do some after it if the start
is known. So `if i == 0:` is decided.

`forget before after` is what the visit that stands for several indices left,
without its index (`TypeState.forget`). A caller for which a result holds for
every index does not need it. If the body does not read the index, `reads` is false,
and one visit that changes nothing is the last one.

`rests before after` says that a visit for several indices left the state as it was, apart
from errors that count at every one of them, and that the indices need no visits of their own to
write these errors down. It is the last visit then, if the number of indices is not known.

`adopt state later` is `state` with what is recorded of all visits up to `later`, which `same`
does not compare. `charge state later` is `state` with the work of the visits up to `later`, of which
nothing else is used. -/
def staticFor {σ} (index : Lean.Name) (indices : StaticRange) (body : PyInt → σ → m σ) (same : σ → σ → Bool)
    (before : σ) (forget : σ → σ → σ := fun _ after => after) (reads : Bool := true)
    (rests : σ → σ → Bool := fun _ _ => false) (adopt charge : σ → σ → σ := fun state _ => state) : m σ := do
  let ⟨start, stop, step⟩ := indices
  let count := indices.count
  -- The index of the visit `n`, counted from 0, and one that stands for this and all later ones.
  let own (n : Nat) : Option PyInt := match start, step with
    | .known start, .known step => some (.known (start + n * step))
    | start, _ => if n == 0 then some start else none
  let later (n : Nat) (state : σ) : m σ :=
    return forget state (← body (.unknown (.index index ((own n).getD start).expr stop.expr step.expr)) state)
  /- The states of the visits from `n` on, which begin with `state`, and the place of the first one in the
  circle. If there is no circle, `state` with the work of these visits. -/
  let circle (rests : σ → σ → Bool) (n limit : Nat) (state : σ) : m (Except σ (Array σ × Nat)) :=
    let rec go (state : σ) (states : Array σ) : Nat → m (Except σ (Array σ × Nat))
      | 0 => return .error (charge (states[0]?.getD state) state)
      | left + 1 => do
          let next ← later n state
          match states.findIdx? (same · next) with
          | some place => return .ok (states.map (adopt · next), place)
          | none =>
              if states.size == 1 && rests state next then return .ok (#[next], 0)
              go next (states.push next) left
    go state #[state] limit
  match count, start, step with
  | .known count, .known _, .known _ =>
      let count := count.toNat
      let rec exact (left n : Nat) (state : σ) : m σ := match left with
        | 0 => return state
        | left + 1 => do
            -- Few indices are visited one by one, which decides every question about them.
            let mut state := state
            if n ≥ 2 && 2 ^ n.log2 == n && left ≥ 2 then
              match ← circle (fun _ _ => false) n (if n < largestStaticVisits then 2 else largestStaticVisits) state with
              | .error visited => state := visited
              | .ok (states, place) => if place == 0 || n ≥ largestStaticVisits then
                  let k := if left + 1 < states.size then left + 1 else place + (left + 1 - place) % (states.size - place)
                  if let some found := states[k]? then return found
            match own n with
            | some i => do
                let next ← body i state
                -- All later visits do the same.
                if !reads && same next state then return next
                exact left (n + 1) next
            | none => return state
      exact count 0 before
  | _, _, _ =>
      let atLeast (n : Nat) : m Bool := liftM (lies count (some n) none .both)
      -- The state after the loop, which had at least `n` visits; `states` begins after `n` visits.
      let rec onCircle (n place period k : Nat) : List σ → σ → m σ
        | [], last => return last
        | state :: rest, _ => do
            if rest.isEmpty then return state
            let here : Int := ((n + k) % period : Nat)
            let ends ← if k < place then (! ·) <$> atLeast (n + k + 1)
              else liftM (lies (.unknown (.binary .mod count.expr (.int period))) (some here) (some here) .both)
            if ends then return state
            onCircle n place period (k + 1) rest state
      let rec visits (left n : Nat) (state : σ) : m σ := do
        unless ← atLeast (n + 1) do return state
        let first := left > 0 && (own n).isSome
        let mut state := state
        match ← circle rests n (if first then 2 else largestStaticVisits) state with
        | .ok (states, place) =>
            if !first || place == 0 then return ← onCircle n place (states.size - place) 0 states.toList state
            state := (states.back?.map (charge state)).getD state
        | .error visited => state := visited
        match left, own n with
        | left + 1, some i => visits left (n + 1) (← body i state)
        | _, _ =>
            liftM (m := Rule) <| within "this loop over tl.static_range" <|
              unsupported s!"the types after it depend on the number of indices, `{count.expr}`"
      unless ← atLeast 1 do return before
      visits 3 1 (← body start before)

end Visits

/-- The statements of a list (G 497-507). Triton stops after a `return` of the
list itself. After an `if` with a known condition it goes on, even if the chosen
arm returns. -/
def statements {m : Type → Type} [Monad m] {ε : Type} {σ : Type} (isReturn : ε → Bool)
    (visit : σ → ε → m σ) (state : σ) : List ε → m σ
  | [] => pure state
  | s :: rest => do
      let state ← visit state s
      if isReturn s then return state
      statements isReturn visit state rest

/-- `tl.static_assert(test, message)` (G 1575-1595). Triton visits the message only
after the test failed and ignores an error in it, so this rule does not take it. -/
def staticAssert (test : TTy) : Rule Unit :=
  within s!"tl.static_assert of {test}" do
    let .py (.bool test) := test | reject "the test must be a Python bool"
    unless ← holds test .both do reject "the test is false"

/-- `assert test, message` and `tl.device_assert(test, message, mask)`
(G 1310-1313, C 3079-3101, S 1850-1855). Triton visits all operands. Only `debug`
keeps the test, which must be int1 then. -/
def deviceAssert (debug : Bool) (test : TTy) (message : TTy := .string (.known "")) (mask : TTy := .none) : Rule Unit :=
  within s!"the assertion of {test}{if mask matches .none then "" else s!" with mask={mask}"}" do
    let test ← toTensorCall test
    let mask ← match mask with
      | .none => pure (.tensor .int1)
      | _ => toTensorCall mask
    unless debug do return
    unless message matches .string _ do reject s!"the message is {message}, and it must be a string"
    unless test matches .tensor .int1 do reject "the test must be int1"
    unless mask matches .tensor .int1 do reject "the mask must be int1"

/-- `tl.assume(test)` (C 2987-2991, S 1857-1858). -/
def assume (test : TTy) : Rule Unit :=
  within s!"tl.assume of {test}" do
    unless (← ownType test).1 == .int1 do reject "the test must be int1"

/-- `not x` (S 451-454, C 335). A tensor is read as int1 without a conversion. -/
def not_ (x : TTy) : Rule Plan :=
  within s!"`not` on {x}" do
    if let some truth := pythonTruth x then return .constant (.bool truth.not)
    match x with
    | .tensor .int1 | .ptr _ =>
        let use ← castUse x .int1
        return .elementwise ⟨use, use, .int1, .int1, .int1, false⟩
    | _ => reject "it needs int1; compare the value with 0"

/-! ## Names -/

/-- What a name holds after `name = value` (G 707-728): a Python number becomes a
tensor. -/
def assigned (value : TTy) : Rule TTy :=
  within s!"the assignment of {value}" do
    match value with
    | .py n => return .tensor (← toTensor n)
    | .string _ => reject "a string cannot be assigned to a name"
    | .tuple parts => return .tuple (← parts.attach.mapM fun ⟨t, _⟩ => assigned t)
    | t => return t
termination_by sizeOf value

/-- What a name holds before a branch or a loop. -/
structure Held where
  type : TTy
  /-- The name is a `tl.constexpr` parameter or a `tl.static_range` index, and
  nothing was assigned to it since. A Python number in a name always is. -/
  constexpr : Bool := type matches .py _
  /-- Tensor constants, including those in a tuple. -/
  folded : TensorConst := .runtime
  deriving Repr

/-- Triton holds the value as one of its own objects. After an assignment None
and a dtype are plain Python values. -/
private def isTritonValue : TTy → Bool
  | .none | .dtype _ | .string _ => false
  | _ => true

mutual
private def sameType : TTy → TTy → Bool
  | .tensor a, .tensor b | .ptr a, .ptr b | .blockPtr a, .blockPtr b | .descriptor a, .descriptor b => a == b
  | .py _, .py _ => true
  | .tuple as, .tuple bs => sameTypes as bs
  | _, _ => false
private def sameTypes : List TTy → List TTy → Bool
  | [], [] => true
  | a :: as, b :: bs => sameType a b && sameTypes as bs
  | _, _ => false
end

/-- It is a constant of Python, of which the compiled program knows nothing. -/
private def TTy.isPython : TTy → Bool
  | .py _ | .string _ => true
  | _ => false

mutual
/-- The compiled program has the same types for both. -/
private def sameLowered : TTy → TTy → Bool
  | .tensor a, .tensor b => a.sameBits b
  | .ptr a, .ptr b | .blockPtr a, .blockPtr b | .descriptor a, .descriptor b => (memoryElem a).sameBits (memoryElem b)
  | .tuple as, .tuple bs => sameLoweredAll as bs
  | _, _ => false
private def sameLoweredAll : List TTy → List TTy → Bool
  | [], [] => true
  | a :: as, b :: bs => sameLowered a b && sameLoweredAll as bs
  | _, _ => false
end

/-- A name after an `if` that is decided when the kernel runs (G 797-852).
`before` is its type before the `if`, `then_` and `else_` the types that the arms
assign, `none` where it is not assigned. `identical` says that both arms leave the
very same value. The result is `none` if the name has no value afterwards. -/
def joinBranches (name : String) (before : Option Held) (then_ else_ : Option TTy) (identical : Bool := false) :
    Rule (Option Held) :=
  within s!"the values of {name} after this `if`" do
    let agree (a b : TTy) : Rule (Option Held) := do
      unless isTritonValue a && isTritonValue b do reject "both arms must assign a tensor or a pointer"
      unless sameType a b do reject s!"it is {a} in one arm and {b} in the other"
      return some { type := a }
    match then_, else_ with
    | none, none => return before
    | _, _ =>
      match before with
      | some ⟨old, constexpr, _⟩ =>
          -- Python numbers give the program no value, so two of them count as one.
          if ((then_.getD old).isPython && (else_.getD old).isPython) then return before
          if constexpr && !identical then reject s!"it is {old}, a compile-time constant, and cannot change here"
          if isTritonValue old && !identical then
            for new in [then_.getD old, else_.getD old] do
              unless sameType old new do reject s!"it was {old} before and becomes {new}"
            return before
          match then_, else_ with
          | some a, some b => agree a b
          | _, _ => return before
      | none => match then_, else_ with
          | some a, some b => agree a b
          | _, _ => return none

/-- A name after a `for` or `while` whose body assigns `after` (G 453-491,
1077-1085). It keeps its type. The parts of a tuple may change their sign,
because Triton compares only the compiled types; they keep the type before the
loop. -/
def loopCarried (name : String) (before : Option Held) (after : Option TTy) : Rule (Option Held) :=
  within s!"the change of {name} in this loop" do
    match before, after with
    | none, _ => return none
    | some _, none => return before
    | some ⟨old, constexpr, _⟩, some new =>
        if old.isPython && new.isPython then return before
        unless isTritonValue old && !constexpr && isTritonValue new do
          reject s!"it is {old} before the loop and cannot change in it"
        let kept := match old, new with
          | .tuple _, .tuple _ => sameLowered old new
          | _, _ => sameType old new
        unless kept do reject s!"it is {old} before the loop and becomes {new}"
        return before

end VeriTile.Triton.DSL.Types
