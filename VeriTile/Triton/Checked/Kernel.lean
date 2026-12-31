import VeriTile.Triton.Checked.Program

/-
A kernel as data, and the check whether Triton compiles it for given constants.

`KExpr` and `KStmt` hold what the typing rules read. They have no Lean variable: a constant
is a number (`constant i`), and its value is in the environment. A form that is not here has no
data, and the reader (`Read.lean`) reports it.
-/

namespace VeriTile.Triton.DSL.Checked
open Types

/-! ## Expressions -/

/-- An operation whose operands Triton types all, in order. A dtype is an operand of type
`TTy.dtype`, and a missing operand is `TTy.none`. -/
inductive Op where
  | binary (op : BinaryOp)
  | compare (op : CompareOp)
  | not | neg | invert
  | where_ | clamp | fdiv
  | extremum (largest : Bool)
  | pythonExtremum (largest : Bool)
  | math (function : MathFunction)
  | libdevice (function : String)
  | sigmoid | abs | toTensor
  | cast | castMethod
  | full | arange
  | load | atomic (op : AtomicOp)
  | reduce (kind : Reduction)
  | cdiv | zerosLike
  /-- `tl.dot`, with the accumulator and the dtype of the result. -/
  | dot
  /-- The elements in another shape. -/
  | moved
  /-- The last operand, where Triton needs the others while it compiles. -/
  | compileTime
  /-- `x.dtype` and `x.dtype.element_ty`. -/
  | dtypeOf | elementOf
  deriving DecidableEq, Repr

private def reject {α} (reason : String) : Rule α := .error { kind := .tritonRejects, subject := "", reason }

/-- The rule of `Types` for the operation. -/
def Op.rule : Op → List TTy → Rule TTy
  | .binary o, [a, b] => Plan.type <$> Types.binary o a b
  | .compare o, [a, b] => Plan.type <$> Types.compare o a b
  | .not, [a] => Plan.type <$> not_ a
  | .neg, [a] => Types.neg a
  | .invert, [a] => Types.invert a
  | .where_, [c, a, b] => (fun r => r.2.type) <$> Types.where_ c a b
  | .clamp, [x, a, b] => (fun r => .tensor r.compute) <$> Types.clamp x a b
  | .fdiv, [a, b] => (fun r => .tensor r.result) <$> Types.fdiv a b
  | .extremum l, [a, b] => (fun r => .tensor r.result) <$> Types.extremum l a b
  | .pythonExtremum l, [a, b] => Plan.type <$> Types.pythonExtremum l a b
  | .math f, [x] => TTy.tensor <$> Types.math f x
  | .libdevice f, [x] => TTy.tensor <$> Types.libdevice f x
  | .sigmoid, [x] => TTy.tensor <$> Types.sigmoid x
  | .abs, [x] => TTy.tensor <$> Types.abs x
  | .toTensor, [x] => toTensorCall x
  | .cast, [x, .dtype e] => (fun _ => .tensor e) <$> Types.cast x e
  | .castMethod, [x, .dtype e] => (fun _ => .tensor e) <$> Types.castMethod x e
  | .full, [x, .dtype e] => (fun _ => .tensor e) <$> Types.full x e
  | .arange, [a, b] => (fun _ => .tensor .int32) <$> Types.arange a b
  | .load, [p, m, o] => (fun r => .tensor r.result) <$> Types.load p m o
  -- Whether the pointer is a scalar is a question of shapes, which the lowering asks.
  | .atomic o, [p, x, m] => (fun r => .tensor r.1) <$> Types.atomic o true p x m
  | .reduce k, [.tensor e] =>
      if k matches .maxWithIndices | .minWithIndices then (fun r => .tuple [.tensor r.result, .tensor .int32]) <$> Types.reduce k e
      else (fun r => .tensor r.result) <$> Types.reduce k e
  | .cdiv, [a, b] => (fun r => r.quotient.type) <$> Types.cdiv a b
  | .zerosLike, [.tensor e] => .ok (.tensor e)
  | .dot, [.tensor a, .tensor b, acc, .dtype e] => match acc with
      | .none => TTy.tensor <$> Types.dot a b e none
      | .tensor c => TTy.tensor <$> Types.dot a b e (some c)
      | _ => reject "the accumulator must be a tensor"
  | .compileTime, args =>
      if args.dropLast.all fun t => (pythonTruth t).isSome then
        (match args.getLast? with | some t => .ok t | none => reject "it needs an operand")
      else reject "Triton needs this value while it compiles"
  | .moved, [x] => if x matches .tensor _ | .ptr _ then .ok x else reject "it needs a tensor"
  | .dtypeOf, [.tensor e] => .ok (.dtype e)
  | .elementOf, [.ptr e] | .elementOf, [.dtype e] => .ok (.dtype e)
  | _, _ => reject "the operands have no meaning here"

/-- It stays in the program although nothing uses its result. -/
def Op.isEffect : Op → Bool
  | .atomic _ => true
  | _ => false

inductive KExpr where
  /-- A literal, a dtype or a named constant. -/
  | value (type : TTy)
  | name (x : Var)
  | op (op : Op) (args : List KExpr)
  | boolOp (isAnd : Bool) (args : List KExpr)
  | conditional (test ifTrue ifFalse : KExpr)

inductive KStmt where
  | assign (x : Var) (e : KExpr)
  /-- `whole` is a name of its own for the value of the tuple. -/
  | assignTuple (whole : Var) (xs : List Var) (e : KExpr)
  | constexpr (x : Var) (e : KExpr)
  /-- The index of an iteration that a pass in front of the check wrote out. -/
  | index (x : Var) (e : KExpr)
  | eval (e : KExpr)
  | store (pointer value mask : KExpr)
  | staticAssert (test : KExpr)
  | branch (test : KExpr) (yes no : List KStmt)
  | while_ (test : KExpr) (body : List KStmt)
  | forRange (x : Var) (start stop step : KExpr) (body : List KStmt)
  /-- `j` is another number for each loop. -/
  | staticFor (x : Var) (j : Nat) (start stop step : KExpr) (body : List KStmt)
  | ret

/-- The type of a value, and whether a limit of the backend goes with it. -/
structure Typed where
  type : TTy
  limit : Bool := false

instance : HasType Typed := ⟨Typed.type⟩

private def needs (limit : Bool) : W Unit :=
  if limit then rejected "the backend has no version of an operation whose result is used" else .ok ()

mutual
/-- The type of an expression (`Walk.typeExpr`). -/
def KExpr.type : KExpr → W Typed
  | .value t => .ok { type := t }
  | .name x => .read x fun
      | .held t _ _ l => .ok { type := t, limit := l }
      | .unbound => rejected "a name is not defined on every path to this place"
  | .op o args => do
      let args ← KExpr.types args
      let (t, l) ← limited (o.rule (args.map (·.type)))
      let l := l || args.any (·.limit)
      if o.isEffect then needs l
      return { type := t, limit := l }
  | .boolOp isAnd args => do
      let state ← KExpr.bools isAnd args {}
      match ← used (boolEnd isAnd state) with
      | .operand x => return x
      | .combine xs => return { type := .tensor .int1, limit := xs.any (·.limit) }
  | .conditional c a b => do
      let c ← c.type
      match ← used (condition c.type) with
      | .constant t => if ← used (decides t) then a.type else b.type
      | .runtime _ => do
          let (a, b) := (← a.type, ← b.type)
          let (t, l) ← limited (conditionalArms a.type b.type)
          return { type := t.1, limit := l || a.limit || b.limit || c.limit }
def KExpr.types : List KExpr → W (List Typed)
  | [] => .ok []
  | e :: es => do
      let t ← e.type
      let ts ← KExpr.types es
      return t :: ts
/-- The operands of `and` and `or`. -/
def KExpr.bools (isAnd : Bool) : List KExpr → BoolState Typed → W (BoolState Typed)
  | [], s => .ok s
  | e :: es, s => do
      let s ← boolStep (m := W) (fun (_ : Unit) => e.type) isAnd s ()
      KExpr.bools isAnd es s
end

/-- Something that the program does: a limit of an operand is an error. -/
private def perform (args : List KExpr) (rule : List TTy → Rule Unit) : W Unit := do
  let args ← KExpr.types args
  let (_, l) ← limited (rule (args.map (·.type)))
  needs (l || args.any (·.limit))

private def assignment (e : Typed) : W Slot := do
  return .held (← used (assigned e.type)) false true e.limit

private def test (e : KExpr) : W Test := do
  let t ← e.type
  match ← used (condition t.type) with
  | .constant truth => return .known (← used (decides truth))
  | .runtime _ =>
      -- What runs under this condition would have its limit too.
      if t.limit then unsupported "a condition without a version in the backend"
      return .runtime

mutual
def KStmt.program : KStmt → List P
  | .assign x e => [.set x do assignment (← e.type)]
  | .assignTuple whole xs e =>
      .set whole (do assignment (← e.type)) :: xs.zipIdx.map fun (x, i) => .set x <| .read whole fun
        | .held (.tuple parts) _ _ l =>
            if parts.length < xs.length then rejected "the tuple has too few parts" else assignment { type := parts.getD i .none, limit := l }
        | _ => rejected "the value has no parts"
  | .constexpr x e => [.set x do
      let bound : Bool ← .read x fun | .unbound => .ok false | _ => .ok true
      if bound then rejected "a constexpr is defined once"
      let t ← e.type
      if (pythonTruth t.type).isNone then unsupported "the value of a constexpr is a tensor"
      return .held t.type true false t.limit]
  | .index x e => [.set x do
      let t ← e.type
      return .held t.type true false t.limit]
  | .eval e => [.check do discard e.type]
  | .store p x m => [.check <| perform [p, x, m] fun
      | [p, x, m] => discard <| Types.store p x m
      | _ => reject ""]
  | .staticAssert e => [.check do used (Types.staticAssert (← e.type).type)]
  | .branch t yes no => [.branch (test t) (KStmt.programs yes) (KStmt.programs no)]
  | .while_ t body => [.check do discard t.type, .loop none (KStmt.programs body), .check do used (whileCondition (← t.type).type)]
  | .forRange x a b c body => [.loop (some (x, do
      let ts ← KExpr.types [a, b, c]
      let (r, l) ← limited (match ts.map (·.type) with
        | [a, b, c] => range a b c
        | _ => reject "")
      needs (l || ts.any (·.limit))
      return .held (.tensor r.index) false true false)) (KStmt.programs body)]
  | .staticFor x j a b c body => [.staticFor x j (do
      match ← KExpr.types [a, b, c] with
      | [a, b, c] => used (staticRange a.type (some b.type) (some c.type))
      | _ => rejected "") (KStmt.programs body)]
  | .ret => []
/-- Triton does not look at what follows a `return` in the same list. -/
def KStmt.programs : List KStmt → List P
  | [] => []
  | .ret :: _ => []
  | s :: rest => s.program ++ KStmt.programs rest
end

/-! ## Kernels -/

/-- What a name holds before the first statement. -/
inductive Start where
  | value (type : TTy)
  /-- A dtype parameter of the kernel. -/
  | dtype (parameter : Nat)
  /-- A pointer to a dtype parameter. -/
  | ptr (parameter : Nat)

structure Kernel where
  /-- The names as Triton shows them. -/
  names : List String := []
  /-- The kinds of the named constants. -/
  constants : List ConstantKind := []
  start : List (Var × Start)
  body : List KStmt

def Start.cases : Start → Cases Reject Slot
  | .value t => .ok (.held t (t matches .py _ | .string _) false false)
  | .dtype p => .askDType (.num .anonymous p) fun d => .ok (.held (.dtype (.ofFloatDType d)) true false false)
  | .ptr p => .askDType (.num .anonymous p) fun d => .ok (.held (.ptr (.ofFloatDType d)) false false false)

section
variable {R : Type} [Field R] [LinearOrder R]

def Start.slot (v : Env R) : Start → Slot
  | .value t => .held t (t matches .py _ | .string _) false false
  | .dtype p => .held (.dtype (.ofFloatDType (v.dtype (.num .anonymous p)))) true false false
  | .ptr p => .held (.ptr (.ofFloatDType (v.dtype (.num .anonymous p)))) false false false

/-- Whether Triton compiles the kernel for these constants, or its error. -/
def check (k : Kernel) (v : Env R) : Except Reject Unit := do
  discard <| runs v (KStmt.programs k.body) (k.start.map fun p => (p.1, p.2.slot v))

/-- Triton compiles the kernel. -/
def Accepts (k : Kernel) (v : Env R) : Prop := check k v = .ok ()

end

end VeriTile.Triton.DSL.Checked
