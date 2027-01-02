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
  /-- Track the components when an integer division may need them. -/
  | tuple (trackValues : Bool := true)
  /-- `t[K]` of a tuple. -/
  | component
  /-- `x.dtype` and `x.dtype.element_ty`. -/
  | dtypeOf | elementOf
  /-- `x.dtype == e`, or `x.dtype.element_ty == e` for `element`; `!=` if not `equal`. -/
  | isDType (element equal : Bool)
  deriving DecidableEq, Repr

private def reject {α} (reason : String) : Rule α := .error { kind := .tritonRejects, subject := "", reason }

private def tuplePart (parts : List TTy) (n : PyNum) : Rule (TTy × Nat) := do
  let some n := n.toInt? | reject "the index of a tuple must be a Python integer"
  parts.zipIdx.foldr (init := reject "the tuple has no such part") fun (t, i) others => do
    let is (k : Int) : Rule Bool := liftM (n.within (some k) (some k) .both : Cases Reject Bool)
    if ← is i then return (t, i)
    if ← is (i - parts.length : Int) then return (t, i)
    others

/-- The rule of `Types` for the operation. -/
private def Op.ruleOf : Op → List TTy → Rule TTy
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
  | .tuple _, args => .ok (.tuple args)
  | .component, [.tuple parts, .py n] => Prod.fst <$> tuplePart parts n
  | .dtypeOf, [.tensor e] => .ok (.dtype e)
  | .elementOf, [.ptr e] | .elementOf, [.dtype e] => .ok (.dtype e)
  | .isDType element equal, [t, .dtype wanted] =>
      let same (b : Bool) : Rule TTy := .ok (.py (.bool (.known (b == equal))))
      match t, element with
      | .ptr e, true | .dtype e, true | .tensor e, false => same (e == wanted)
      -- The type of a pointer or a block is another one than that of a number.
      | .blockPtr _, _ | .ptr _, false => same false
      | _, _ => reject "it has no such type"
  | _, _ => reject "the operands have no meaning here"

/-- A Python integer or bool as an expression, also if it is known. -/
private def symbolic : TTy → TTy
  | .py (.int (.known n)) => .py (.int (.unknown (.int n)))
  | .py (.bool (.known b)) => .py (.bool (.unknown (.bool b)))
  | t => t

/-- Python computes integers from these operands. -/
private def inIntegers : Op → List TTy → Bool
  | .binary .truediv, _ => false
  | .binary .pow, [_, .py (.int (.known n))] => decide (0 ≤ n)
  | _, args => args.all fun t => t matches .py _

/-- The rule of `Types` for the operation. `Types` computes known numbers itself, in floats too. The answer is needed for
integers only, since Python rounds the others and Lean's kernel does not compute them. -/
def Op.rule (o : Op) (args : List TTy) : Rule TTy := o.ruleOf (if inIntegers o args then args else args.map symbolic)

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
  /-- An arm or the body of a loop that the lowered kernel does not have, since Triton visits it only for constants for
  which it rejects the kernel. -/
  | leftOut (body : List KStmt)
  | branch (test : KExpr) (yes no : List KStmt) (repeated : Option Nat := none)
  | while_ (test : KExpr) (body : List KStmt)
  | forRange (x : Var) (start stop step : KExpr) (body : List KStmt)
  /-- `j` is another number for each loop. -/
  | staticFor (x : Var) (j : Nat) (start stop step : KExpr) (body : List KStmt)
  | ret

/-- The type of a value, and whether a limit of the backend goes with it. -/
structure Typed where
  type : TTy
  limit : Bool := false
  folded : TensorConst := .runtime

instance : HasType Typed := ⟨Typed.type⟩

def Typed.constant (x : Typed) : TensorConst := .ofValue x.type x.folded

/-- Keep the operands' values while applying the same rules as the source
walk. Tuple selection and cdiv also need the intermediate typing result. -/
private def Op.typed (o : Op) (args : List Typed) : Rule (TTy × TensorConst) := do
  let types := args.map (·.type)
  let types := if inIntegers o types then types else types.map symbolic
  match o, args, types with
  | .component, x :: _, [.tuple parts, .py n] =>
    let (t, i) ← tuplePart parts n
    return (t, x.folded.part i)
  | .cdiv, [a, b], [x, d] =>
    let p ← Types.cdiv x d
    return (p.quotient.type, ← TensorConst.cdiv p a.constant b.constant)
  | _, _, _ =>
    let t ← o.ruleOf types
    let folded ← match o, args, t with
      | .binary op, [a, b], _ => TensorConst.binary op t a.constant b.constant
      | .neg, [a], _ => pure (TensorConst.unary false t a.constant)
      | .invert, [a], _ => pure (TensorConst.unary true t a.constant)
      | .cast, x :: _, .tensor e | .castMethod, x :: _, .tensor e | .full, x :: _, .tensor e =>
          pure (TensorConst.cast x.type e x.folded)
      | .moved, [x], _ | .toTensor, [x], _ => pure x.constant
      | .tuple true, _, _ => pure (.tuple (args.map (·.constant)))
      | .compileTime, _, _ => pure ((args.getLast?.map (·.folded)).getD .runtime)
      | _, _, _ => pure .runtime
    return (t, folded)

private def needs (limit : Bool) : W Unit :=
  if limit then rejected "the backend has no version of an operation whose result is used" else .ok ()

mutual
/-- The type of an expression (`Walk.typeExpr`). -/
def KExpr.type (m : Mode) : KExpr → W Typed
  | .value t => .ok { type := t }
  | .name x => .read x fun
      | .held t _ _ l n => .ok { type := t, limit := l, folded := n.common }
      | .unbound => rejected "a name is not defined on every path to this place"
  | .op o args => do
      let args ← KExpr.types m args
      let ((t, folded), l) ← limited m (o.typed args)
      let l := l || args.any (·.limit)
      if o.isEffect then needs l
      return { type := t, limit := l, folded }
  | .boolOp isAnd args => do
      let state ← KExpr.bools m isAnd args {}
      match ← used m (boolEnd isAnd state) with
      | .operand x => return x
      | .combine xs => return { type := .tensor .int1, limit := xs.any (·.limit) }
  | .conditional c a b => do
      let c ← c.type m
      match ← used m (condition c.type) with
      | .constant t => if ← used m (decides t) then a.type m else b.type m
      | .runtime _ => do
          let (a, b) := (← a.type m, ← b.type m)
          let (t, l) ← limited m (conditionalArms a.type b.type)
          return { type := t.1, limit := l || a.limit || b.limit || c.limit, folded := a.constant.join b.constant }
def KExpr.types (m : Mode) : List KExpr → W (List Typed)
  | [] => .ok []
  | e :: es => do
      let t ← e.type m
      let ts ← KExpr.types m es
      return t :: ts
/-- The operands of `and` and `or`. -/
def KExpr.bools (m : Mode) (isAnd : Bool) : List KExpr → BoolState Typed → W (BoolState Typed)
  | [], s => .ok s
  | e :: es, s => do
      let s ← letI : MonadLift Rule W := ⟨used m⟩; boolStep (m := W) (fun (_ : Unit) => e.type m) isAnd s ()
      KExpr.bools m isAnd es s
end

/-- Something that the program does: a limit of an operand is an error. -/
private def perform (m : Mode) (args : List KExpr) (rule : List TTy → Rule Unit) : W Unit := do
  let args ← KExpr.types m args
  let (_, l) ← limited m (rule (args.map (·.type)))
  needs (l || args.any (·.limit))

private def assignment (m : Mode) (e : Typed) : W Slot := do
  let t ← used m (assigned e.type)
  return .held t false true e.limit e.constant

private def test (m : Mode) (e : KExpr) : W Test := do
  let t ← e.type m
  match ← used m (condition t.type) with
  | .constant truth => return .known (← used m (decides truth))
  | .runtime _ =>
      -- What runs under this condition would have its limit too.
      if t.limit then unsupported "a condition without a version in the backend"
      return .runtime

mutual
def KStmt.program (m : Mode) : KStmt → List P
  | .assign x e => [.set x do assignment m (← e.type m)]
  | .assignTuple whole xs e =>
      .set whole (do assignment m (← e.type m)) :: xs.zipIdx.map fun (x, i) => .set x <| .read whole fun
        | .held (.tuple parts) _ _ l k =>
            if parts.length < xs.length then rejected "the tuple has too few parts" else assignment m { type := parts.getD i .none, limit := l, folded := k.part i }
        | _ => rejected "the value has no parts"
  | .constexpr x e => [.set x do
      let bound : Bool ← .read x fun | .unbound => .ok false | _ => .ok true
      if bound then rejected "a constexpr is defined once"
      let t ← e.type m
      if (pythonTruth t.type).isNone then unsupported "the value of a constexpr is a tensor"
      return .held t.type true false t.limit]
  | .index x e => [.set x do
      let t ← e.type m
      return .held t.type true false t.limit]
  | .eval e => [.check do discard (e.type m)]
  | .store p x k => [.check <| perform m [p, x, k] fun
      | [p, x, m] => discard <| Types.store p x m
      | _ => reject ""]
  | .staticAssert e => [.check do used m (Types.staticAssert (← e.type m).type)]
  | .branch t yes no repeated => [.branch (test m t) (KStmt.programs m yes) (KStmt.programs m no) repeated]
  | .while_ t body => [.check do discard (t.type m), .loop none (KStmt.programs m body), .check do used m (whileCondition (← t.type m).type)]
  | .forRange x a b c body => [.loop (some (x, do
      let ts ← KExpr.types m [a, b, c]
      let (r, l) ← limited m (match ts.map (·.type) with
        | [a, b, c] => range a b c
        | _ => reject "")
      needs (l || ts.any (·.limit))
      return .held (.tensor r.index) false true false)) (KStmt.programs m body)]
  | .staticFor x j a b c body => [.staticFor x j (do
      match ← KExpr.types m [a, b, c] with
      | [a, b, c] => used m (staticRange a.type (some b.type) (some c.type))
      | _ => rejected "") (KStmt.programs m body)]
  | .leftOut body => match m with
      | .triton => KStmt.programs m body
      | .lowered => [.check (rejected "the kernel has no such part")]
  | .ret => []
/-- Triton does not look at what follows a `return` in the same list. -/
def KStmt.programs (m : Mode) : List KStmt → List P
  | [] => []
  | .ret :: _ => []
  | s :: rest => s.program m ++ KStmt.programs m rest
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
def check (m : Mode) (k : Kernel) (v : Env R) : Except Reject Unit := do
  discard <| runs v (KStmt.programs m k.body) (k.start.map fun p => (p.1, p.2.slot v))

/-- The types of the kernel are those that Triton accepts, for these constants. Shapes are not checked. -/
def Accepts (k : Kernel) (v : Env R) : Prop := check .triton k v = .ok ()

/-- The kernel as the DSL lowers it has its types too, for these constants. -/
def Lowers (k : Kernel) (v : Env R) : Prop := check .lowered k v = .ok ()

instance (m : Mode) (k : Kernel) (v : Env R) : Decidable (check m k v = .ok ()) :=
  match check m k v with
  | .ok () => isTrue rfl
  | .error _ => isFalse (by simp)

instance (k : Kernel) (v : Env R) : Decidable (Accepts k v) := inferInstanceAs (Decidable (check .triton k v = .ok ()))
instance (k : Kernel) (v : Env R) : Decidable (Lowers k v) := inferInstanceAs (Decidable (check .lowered k v = .ok ()))

end

end VeriTile.Triton.DSL.Checked
