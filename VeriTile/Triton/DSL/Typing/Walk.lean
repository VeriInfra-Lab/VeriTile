import VeriTile.Triton.DSL.Typing.State
import VeriTile.Triton.DSL.Typing.View
import VeriTile.Triton.DSL.ErrorText

/-
The type of every expression of a kernel, and of every name after every statement.

`typeExpr` and `visit` go through a kernel as Triton 3.7.1 does and apply the rule of
`Types` for each form of `View`. The errors are in the state that `walkKernel` gives:
`TypeState.rejection?` is the reason why Triton rejects the kernel for every value of its
named constants, if it does, and `rejectedCases` has the values for which it does.

Shapes are not a part of this. An argument that needs one, such as an axis, only has to
be known while Triton compiles.
-/

open Lean

namespace VeriTile.Triton.DSL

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

end VeriTile.Triton.DSL

namespace VeriTile.Triton.DSL.Walk
open Types View
open ErrorText (shownName)

/-- What the walk knows of the kernel beside the state. -/
structure Context where
  /-- What each `$( … )` holds, by its text. -/
  terms : Std.HashMap String (Except String (Family Slot)) := {}
  /-- Why a name of the surrounding Lean context cannot be read. -/
  unreadable : NameMap String := {}
  /-- Only a division that can have a zero divisor needs the integer behind a local tensor. -/
  trackIntegerLocals : Bool := Bool.true
  /-- Equal tests share an index only if the value cannot change. -/
  repeated : Array (List Node) := #[]
  /-- The names that hold a tensor descriptor. -/
  descriptors : List Name := []
  /-- The helpers of the kernel: name, parameter and result. -/
  helpers : List (Name × Name × Node) := []
  /-- Other names of functions. -/
  aliases : List (Name × Name) := []
  /-- The number of `tl.static_range` loops around the statement. -/
  depth : Nat := 0
  /-- The statement stands in a `for` over `range` or in a `while`. -/
  inLoop : Bool := Bool.false
  /-- The program may run without the statement: a condition at run time decides about it. -/
  optional : Bool := Bool.false
  /-- The state after a statement has the starts of its suites (`TypeState.starts`). -/
  starts : Bool := Bool.false
  /-- The statements are those of the lowering, which writes every conversion as `x.to(…)`, also of a Python number. -/
  lowered : Bool := Bool.false
  /-- A walk whose tables take more than this stops (`TypeState.work`), and says nothing of the kernel then. -/
  largestWork : Option Nat := none
  /-- The kernel reuses the index name of a loop around it. The numbers that such a name has may be new ones in each
  visit of each loop, and nests of such loops multiply them, so there are more limits for them (`Context.stops`). -/
  reusesIndex : Bool := Bool.false

/-- The walk stops with these tables. Each new table with errors is compared with all of them, and one operation on
two names may multiply their tables. `TypeState.work` has neither. -/
def Context.stops (ctx : Context) (s : TypeState) : Bool :=
  ctx.largestWork.any (· < s.work) ||
    ctx.reusesIndex && (s.failures.length > 160 || s.names.any fun _ slot => slot.size > 100)

/-! ## Errors -/

/- Lean asks for a value of the type of a function that calls itself. These are only for
this file: elsewhere a value of a rule comes from the rule. -/
local instance : Nonempty (Result Typed) := ⟨.one (.ok { type := .none })⟩
local instance : Nonempty (Typing Unit) := ⟨pure ()⟩
local instance : Nonempty TypeState := ⟨{}⟩

private def fail {α} (reason : String) (subject : String := "") (kind : RejectKind := .tritonRejects) : Typing α :=
  fun _ place => .one (.error { error := { kind, subject, reason }, place })

/-- A rule for the operation `subject` that is no more than a condition. -/
private def require (holds : Bool) (subject reason : String) : Typing Unit :=
  if holds then pure () else fail reason subject

/-- A sentence of `ErrorText` for a name of Triton's modules. -/
private def ofModule? (name : Name) : Option String :=
  if ["tl", "libdevice", "triton", "triton_helpers"].contains name.getRoot.toString then some (ErrorText.languageName (shownName name))
  else none

/-! ## Names and dtypes -/

/-- What a name holds. A name in the state without a value has one on some path. -/
private def readValue (ctx : Context) (s : TypeState) (name : Name) : Typing Typed := fun facts place =>
  (s.slot name).bindWith none facts fun facts slot =>
    match slot with
    | .held held trace => .one (.ok ({ type := held.type, trace, folded := held.folded.common }, none))
    | .finishedIndex _ =>
        fail "Triton leaves it undefined after the loop; give the last index a name in the loop"
          s!"`{shownName name}`, the index of a `range` loop that has ended," .unsupported facts place
    | .unbound =>
        let error (kind : RejectKind) (reason : String) : Result _ :=
          .one (.error { error := { kind, subject := "", reason }, place, unbound := some name })
        if s.names.contains name then error .tritonRejects s!"`{shownName name}` is not defined on every path to this place"
        else match ctx.unreadable.find? name with
          | some reason => error .unsupported reason
          | none => error .tritonRejects ((ofModule? name).getD s!"`{shownName name}` is not defined")

/-- The type of the value of a name. What is made of it depends on the value. -/
private def readName (ctx : Context) (s : TypeState) (name : Name) : Typing TTy := do
  let x ← readValue ctx s name
  Typing.needs x.trace.limit?
  return x.type

/-- What the element type of a block pointer is. -/
private def blockElement : String := "it is the type of a block, and no dtype of numbers; read it from the pointer to the memory"

/-- `x.dtype`, where `x` has the type `t`. -/
private def dtypeOf (t : TTy) : Typing Elem := do
  match t with
  | .tensor e => return e
  | .py n => fail "it has no members" n.describe
  -- It is that of the numbers in memory, and Triton compiles this.
  | .descriptor e => fail s!"it is {e}; write the dtype itself" s!"the dtype of a tensor descriptor" .unsupported
  | t => fail "it is the type of a pointer, and the type of a number is needed here; write `.dtype.element_ty`" s!"the dtype of {t}"

/-- `x.dtype.element_ty`, where `x` is written as `text`. -/
private def elementOf (text : String) (t : TTy) : Typing Elem := do
  match t with
  | .ptr e | .dtype e => return e
  | .blockPtr e => fail blockElement s!"`{text}.dtype.element_ty` of {TTy.blockPtr e}"
  | .descriptor e => fail s!"`{text}.dtype` is {e} already" s!"`{text}.dtype.element_ty` of a tensor descriptor"
  | t => fail "it has no element type" s!"{t}"

/-- A dtype. `typed` gives the type of an expression. -/
private def typeRef (ctx : Context) (s : TypeState) (typed : Node → Result Typed) (type : TypeRef) : Typing Elem := do
  let shown (value : Node) : String := ErrorText.shown value.raw
  -- An expression without a view is a gap of the DSL.
  let ofExpression (value : Node) : Typing TTy := .of <| (typed value).map fun
    | .error f => .error (if !isMissing f.error then f else { f with error := {
        kind := .unsupported, subject := "the dtype of this expression", reason := "give the value a name, and read the dtype of the name" } })
    | x => x
  let ofName (n : Name) : Typing Elem := do match ← readName ctx s n with
    | .dtype e => return e
    | t => fail s!"it is {t}, and a dtype is needed here" s!"`{shownName n}`"
  match type with
  | .elem e => return e
  | .named n => ofName n
  | .ofName n => dtypeOf (← readName ctx s n)
  | .ofValue value =>
      let e ← dtypeOf (← ofExpression value)
      -- The lowering has the type of a float only.
      if !e.isInt then return e
      let reason := s!"it is {e}, and the DSL reads the dtype of a float only; give the value a name, and read the dtype of the name"
      fail reason s!"the dtype of `{shown value}`" .unsupported
  | .elementOf n => elementOf (shownName n) (← readName ctx s n)
  | .elementOfValue value => elementOf (shown value) (← ofExpression value)
  | .elementOfType n => match ← readName ctx s n with
      | .tensor e | .ptr e => return e
      | .blockPtr e => fail blockElement s!"`{shownName n}.type.element_ty` of {TTy.blockPtr e}"
      | .descriptor _ => fail s!"it is the type of a block; write `{shownName n}.dtype`" s!"`{shownName n}.type.element_ty` of a tensor descriptor"
      | t => fail "it has no element type" s!"the type of {t}"
  | .typeOf n =>
      -- A field of a Lean structure.
      if s.names.contains (.str n "type") then return ← ofName (.str n "type")
      match ← readName ctx s n with
      | .py x => fail "it has no members" x.describe
      | _ => fail s!"the DSL reads `{shownName n}.dtype` only" s!"`{shownName n}.type`" .unsupported
  | .value value => match ← ofExpression value with
      | .dtype _ => fail "write the dtype itself" s!"the dtype `{shown value}`" .unsupported
      | t => fail s!"it is {t}, and a dtype is needed here" s!"`{shown value}`"
  -- The pass knows that the integers in memory are not negative, whatever their width is.
  | .naturalView => return .int32

/-- The target of a cast. For the type of a block Triton takes that of its numbers (`cast`). -/
private def castTarget (ctx : Context) (s : TypeState) (typed : Node → Result Typed) (type : TypeRef) : Typing Elem := do
  match type with
  | .elementOf n | .elementOfType n => match ← readName ctx s n with
      | .blockPtr e => return e
      | _ => typeRef ctx s typed type
  | _ => typeRef ctx s typed type

/-! ## Functions that Triton writes in its own language -/

private def python (n : Int) : TTy := .py (.int (.known n))
private def pythonFloat (x : Float) : TTy := .py (.float (.known x))

private def op (op : BinaryOp) (a b : TTy) : Rule TTy := Plan.type <$> binary op a b

/-- Tensor arithmetic reads both operands, including their backend limits. -/
private def arithmetic (o : BinaryOp) (a b : Typed) : Typing Typed := do
  Typing.needs (a.trace.limit?.or b.trace.limit?)
  let type ← op o a.type b.type
  return { type, folded := ← (TensorConst.binary o type a.constant b.constant : Rule _) }

private def tensorOf (what : String) (t : TTy) : Rule Elem :=
  match t with
  | .tensor e => .ok e
  | _ => .error { kind := .tritonRejects, subject := s!"{what} of {t}", reason := "it needs a tensor" }

/-- `tl.philox` (`random.py`): the counters have the width of the first one. -/
private def philox (seed first : TTy) (others : List TTy) : Rule Elem := do
  let (seed, _) ← ownType seed
  unless seed.isInt do .error { kind := .tritonRejects, subject := "tl.philox", reason := s!"the seed is {seed}, and it must be an integer" }
  let (first, _) ← ownType first
  let word : Elem := .int Bool.false (if first.bits == 32 then .w32 else .w64)
  for counter in .tensor first :: others do discard <| bitcast (.tensor (← ownType counter).1) word
  return word

/-- `randint4x`: the offsets are a tensor, and their high words are taken by a shift. -/
private def randomWord (seed offset : TTy) : Rule Elem := do
  let e ← tensorOf "a random function with offsets" offset
  discard <| cast offset .uint32
  if e.bits > 32 then discard <| op .shr offset (python 32)
  philox seed (.tensor .uint32) []

/-- `uint_to_uniform_float`. -/
private def uniform (x : TTy) : Rule TTy := do
  let e ← tensorOf "uint_to_uniform_float" x
  unless e.isInt && e.bits ≥ 32 do
    .error { kind := .tritonRejects, subject := s!"uint_to_uniform_float of {x}", reason := "it needs an integer of 32 or 64 bits" }
  return .tensor .fp32

/-- `pair_uniform_to_normal`. -/
private def normalPair (a b : TTy) : Rule TTy := do
  let a ← extremum Bool.true (pythonFloat 1.0e-7) a
  let r ← math .sqrt (← op .mul (pythonFloat (-2.0)) (.tensor (← math .log (.tensor a.result))))
  let angle ← math .cos (← op .mul (pythonFloat 6.283185307179586) b)
  op .mul (.tensor r) (.tensor angle)

/-- `tl.swizzle2d` (L 80-116). -/
private def swizzle (i j sizeI sizeJ sizeG : TTy) : Rule TTy := do
  let held (t : Rule TTy) : Rule TTy := do assigned (← t)
  let ij ← held do op .add (← op .mul i sizeJ) j
  let block ← held (op .mul sizeG sizeJ)
  let group ← held (op .floordiv ij block)
  let above ← held (op .mul group sizeG)
  let rows := TTy.tensor (← extremum Bool.false (← op .sub sizeI above) sizeG).result
  let ij ← held (op .mod ij block)
  return .tuple [← op .add above (← op .mod ij rows), ← op .floordiv ij rows]

private def descriptorAtomics : List (String × AtomicOp) :=
  [AtomicOp.add, .max, .min, .and, .or, .xor].map fun op => ("atomic_" ++ op.name, op)

/-! ## Lean terms -/

/-- The key of a Lean term in `Context.terms`. -/
def termText (term : Syntax) : String := ErrorText.shown term

/-- A constant of this kind with its text. -/
def constantType (kind : ConstantKind) (text : String) : TTy :=
  let e := PyExpr.name (.mkSimple text) kind
  match kind with
  | .bool => .py (.bool (.unknown e))
  | .natural | .integer => .py (.int (.unknown e))
  | .float => .py (.float (.unknown e))
  | .string => .string (.unknown e)

private def typeTerm (ctx : Context) (s : TypeState) (term : Syntax) : Typing TTy := do
  let known (kind : ConstantKind) (value : Syntax) : Typing TTy := do
    match ctx.terms.get? (termText term) with
    | none =>
        -- A pass writes the count of a loop as a term, also if it is a constexpr of the kernel.
        if value.isIdent && (s.slot value.getId.eraseMacroScopes).all (·.held?.any (·.type matches .py _)) then
          return ← readName ctx s value.getId.eraseMacroScopes
        return constantType kind (termText value)
    | some (.error reason) => fail reason "" .unsupported
    | some (.ok slot) =>
        let slot ← Typing.family slot
        return (slot.held?.map (·.type)).getD (constantType kind (termText value))
  match leanValue term with
  | .argument e => return .tensor e
  -- The width is that of the argument, which only a cast to an unsigned type reads here.
  | .integerArgument _ => return .tensor .int32
  | .constant kind value => known kind value
  | .untyped term => known .natural term

/-- `float(x)` of Python. -/
private def toPythonFloat (ctx : Context) (s : TypeState) (value : Syntax) : Typing TTy := do
  match value.isStrLit? with
  | some text =>
      let text := text.trimAscii.toString.toLower
      let (negative, text) := if text.startsWith "-" then (Bool.true, (text.drop 1).toString) else (Bool.false, text)
      if text == "nan" then return pythonFloat (0.0 / 0.0)
      unless ["inf", "infinity"].contains text do fail "write the number without `float`" s!"`float` of a string" .unsupported
      return pythonFloat (if negative then -1.0 / 0.0 else 1.0 / 0.0)
  | none =>
      let number ← match value.isNatLit?, value.isScientificLit? with
        | some n, _ => pure (python n)
        | _, some (digits, negative, exponent) => pure (pythonFloat (Float.ofScientific digits negative exponent))
        | _, _ => typeTerm ctx s value
      match number with
      | .py (.float x) => return .py (.float x)
      | .py (.int (.known n)) => return pythonFloat (Float.ofInt n)
      | .py n => return .py (.float (.unknown (.toFloat n.expr)))
      | t => fail "it needs a Python number" s!"`float` of {t}"

/-! ## Expressions -/

/-- `x.shape`, also in parentheses. -/
private partial def shapeOf? (ctx : Context) (e : Node) : Option Name :=
  match viewExpr e ctx.descriptors with
  | .ok (.same e) => shapeOf? ctx e
  | .ok (.member name "shape") => if name == `tl then none else some name
  | _ => none

/-- A length that the DSL knows only as a shape. -/
private def length (text : String) : TTy := .py (.int (.unknown (.name (.mkSimple text) .natural)))

private def unpack (t : TTy) (size : Nat) : Typing (List TTy) := do
  match t with
  | .tuple parts =>
      if parts.length < size then fail s!"{size} names take the {parts.length} parts of a tuple" "this assignment"
      return parts
  | _ => fail s!"{size} names take the parts of a tuple, and the value is {t}" "this assignment"

/-- `t[K]`. A tuple has the parts `0` to `n - 1`, and `-n` to `-1` from the end. -/
private def component (x : Typed) (index : TTy) : Typing Typed := do
  let t := x.type
  let subject := s!"{t} indexed by {index}"
  let .tuple parts := t | fail "a tensor takes `:` and `None` only, and only a tuple has parts" subject
  let some index := (match index with | .py n => n.toInt? | _ => none) | fail "it must be a Python integer" subject
  let size : Int := parts.length
  for (_, i) in parts.zipIdx do
    let is (n : Int) : Typing Bool := liftM (m := Rule) (liftM (index.within (some n) (some n) .both : Cases Reject Bool))
    if ← is i then return { type := parts[i]?.getD .none, trace := x.trace.part i, folded := x.folded.part i }
    if ← is (i - size) then return { type := parts[i]?.getD .none, trace := x.trace.part i, folded := x.folded.part i }
  fail "the tuple has no such part" subject

/-- So many Python numbers does an expression keep apart. -/
def largestNumbers : Nat := 64

/-- A sum such as `(1 if a else 0) + (2 if b else 0) + …` may have a different number
for every case. If there are more than `largestNumbers`, Triton's number becomes one
unknown constant, named by the text of the expression. This loses only what the
conditions say of the number: no kernel is rejected for it. -/
private def bounded (e : Node) (x : Result Typed) : Result Typed :=
  if x.results.size ≤ largestNumbers then x else
  -- Another table is another number, also for the same text.
  let name := Name.num (.mkSimple (ErrorText.shown e.raw)) ((hash x.nodes).toNat % 2 ^ 32)
  let rec unknown (name : Name) : TTy → TTy
    | .py (.bool _) => .py (.bool (.unknown (.name name .bool)))
    | .py (.int _) => .py (.int (.unknown (.name name .integer)))
    | .py (.float _) => .py (.float (.unknown (.name name .float)))
    | .tuple parts => .tuple (parts.attach.zipIdx.map fun (⟨part, _⟩, i) => unknown (.num name i) part)
    | t => t
  x.map fun
    | .ok x => .ok { x with type := unknown name x.type }
    | .error e => .error e

/-- Something that stays in the program whatever its result is for. A limit of its
operands, or of what decides whether it runs, is an error. -/
private def effect {α} (s : TypeState) (action : Typing α) : Typing α := do
  Typing.effect do Typing.needs (← Typing.family s.control)
  Typing.effect action

/-- A number that is the same for two expressions or statements with the same text. -/
partial def textHash : Syntax → UInt64
  | .node _ kind args => args.foldl (fun found arg => mixHash found (textHash arg)) (hash kind)
  | .atom _ text => hash text
  | .ident _ _ name _ => hash name
  | .missing => 7

/-- The types of the expressions in one place, by their text. -/
structure KnownTypes where
  ctx : Context
  state : TypeState
  facts : Facts
  types : Std.HashMap UInt64 (Syntax × Result Typed) := {}

/-- The places whose expressions were typed last by `withKnownTypes`, the newest first. -/
private initialize knownTypes : IO.Ref (List KnownTypes) ← IO.mkRef []

private unsafe def KnownTypes.isAt (known : KnownTypes) (ctx : Context) (s : TypeState) (facts : Facts) : Bool :=
  ptrAddrUnsafe known.state == ptrAddrUnsafe s && ptrAddrUnsafe known.ctx == ptrAddrUnsafe ctx &&
    ptrAddrUnsafe known.facts == ptrAddrUnsafe facts

/-- `compute ()` at this point of the program. The compiler may move a pure computation to its first use, which is
where the table is taken, and the computation reads the table. -/
@[noinline] private def now {α : Type} (compute : Unit → α) : BaseIO α := do return compute ()

private unsafe def keptTypeImpl (ctx : Context) (s : TypeState) (facts : Facts) (e : Node)
    (compute : Unit → Result Typed) : Result Typed := unsafeBaseIO do
  let known :: _ ← knownTypes.get | return compute ()
  unless known.isAt ctx s facts && e.raw.getNumArgs > 1 do return compute ()
  let key := textHash e.raw
  if let some (text, type) := known.types[key]? then
    if text.structEq e.raw then return type
  let type ← now compute
  knownTypes.modify fun
    | known :: rest =>
        if known.isAt ctx s facts then { known with types := known.types.insert key (e.raw, type) } :: rest else known :: rest
    | [] => []
  return type

/-- `compute ()`, which is the type of `e`. In a place of `withKnownTypes` it is computed once. -/
@[implemented_by keptTypeImpl]
private def keptType (_ctx : Context) (_s : TypeState) (_facts : Facts) (_e : Node) (compute : Unit → Result Typed) :
    Result Typed := compute ()

private unsafe def withKnownTypesImpl {α : Type} (ctx : Context) (s : TypeState) (facts : Facts) (compute : Unit → α) : α :=
  unsafeBaseIO do
    knownTypes.modify fun known =>
      let (here, others) := known.partition (·.isAt ctx s facts)
      here.head?.getD { ctx, state := s, facts } :: others.take 15
    now compute

/-- `compute ()`, which types expressions in this place. The lowering asks for the type of each part of an
expression, so the types of the parts are kept: a long condition would be typed again for each of them. -/
@[implemented_by withKnownTypesImpl]
def withKnownTypes {α : Type} (_ctx : Context) (_s : TypeState) (_facts : Facts) (compute : Unit → α) : α := compute ()

partial def typeExpr (ctx : Context) (s : TypeState) (facts : Facts) (e : Node) : Result Typed :=
  match viewExpr e ctx.descriptors with
  | .error error => .one (.error { error, place := e.raw })
  | .ok view => typeView view
where
  sub (x : Node) : Result Typed := keptType ctx s facts x fun _ => typeExpr ctx s facts x
  run (action : Typing TTy) : Result Typed := bounded e (action.value facts e.raw)
  /-- For a value that may be one of the operands. -/
  runTyped (action : Typing Typed) : Result Typed := bounded e (action.valueTyped facts e.raw)
  /-- Each operand is typed once, before the cases of the operation. -/
  one (x : Node) (f : TTy → Typing TTy) : Result Typed :=
    let x := sub x
    run do f (← .of x)
  two (a b : Node) (f : TTy → TTy → Typing TTy) : Result Typed :=
    let (a, b) := (sub a, sub b)
    run do
      let a ← .of a
      f a (← .of b)
  operands (a b : Node) (f : Typed → Typed → Typing Typed) : Result Typed :=
    let (a, b) := (sub a, sub b)
    runTyped do f (← Typing.typed a) (← Typing.typed b)
  unary (x : Node) (f : TTy → Typing TTy) (value : TTy → TensorConst → TensorConst) : Result Typed :=
    let x := sub x
    runTyped do
      let x ← Typing.typed x
      Typing.needs x.trace.limit?
      let type ← f x.type
      return { type, folded := value type x.constant }
  converted (x : Node) (f : TTy → Typing Elem) : Result Typed :=
    let x := sub x
    runTyped do
      let x ← Typing.typed x
      Typing.needs x.trace.limit?
      let e ← f x.type
      return { type := .tensor e, folded := TensorConst.cast x.type e x.folded }
  all (xs : List Node) (f : List TTy → Typing TTy) : Result Typed :=
    let xs := xs.map sub
    run do f (← xs.mapM .of)
  three (a b c : Node) (f : TTy → TTy → TTy → Typing TTy) : Result Typed :=
    all [a, b, c] fun | [a, b, c] => f a b c | _ => return .none
  /-- A missing argument is `None`. -/
  option (x : Option Node) : Result Typed := (x.map sub).getD (.one (.ok { type := .none }))
  tuple (parts : List Typed) : Typed :=
    { type := .tuple (parts.map (·.type)), trace := .parts (parts.map (·.trace))
      folded := if ctx.trackIntegerLocals then .tuple (parts.map (·.constant)) else .runtime }
  tensor (e : Rule Elem) : Typing TTy := return .tensor (← e)
  dtype (type : Option TypeRef) : Typing (Option Elem) := match type with
    | none => return none
    | some type => some <$> typeRef ctx s sub type
  /-- A list of expressions, or one that holds a tuple. -/
  list (xs : List Node) : Result Typed :=
    let parts := xs.map sub
    runTyped do
      match ← parts.mapM Typing.typed with
      | [x] => return if x.type matches .tuple _ then x else tuple [x]
      | parts => return tuple parts
  /-- Members of Triton's objects that no other part of the DSL knows (C 870-884, 1377-1400, 1494-1505). -/
  members : TTy → List String
    | .descriptor _ => ["type", "dtype", "handle", "strides", "block_shape", "block_type"]
    | _ => ["handle", "numel"]
  parts (t : TTy) : List TTy := match t with | .tuple parts => parts | t => [t]
  /-- What Triton needs while it compiles is no tensor. -/
  compileTime (x : Node) : Typing Unit :=
    match shapeOf? ctx x, viewExpr x ctx.descriptors with
    | some name, _ => discard <| readName ctx s name
    | none, .ok (.tuple parts) => parts.forM compileTime
    | none, _ =>
        let type := sub x
        do
          for t in parts (← .of type) do
            if pythonTruth t == none then
              fail s!"`{ErrorText.shown x.raw}` is {t}, and Triton needs this value while it compiles the kernel"
  typeView (view : ExprView) : Result Typed := match view with
  | .number n => .one (.ok { type := .py n })
  | .string text => .one (.ok { type := .string (.known text) })
  | .none => .one (.ok { type := .none })
  | .dtype (.ofName name) => run do
      -- The dtype of a pointer is no dtype of numbers.
      match ← readName ctx s name with
      | .ptr _ | .blockPtr _ => fail "the DSL reads only its element type, `.dtype.element_ty`" s!"the dtype of a pointer" .unsupported
      | _ => return .dtype (← typeRef ctx s sub (.ofName name))
  | .dtype type => run do return .dtype (← typeRef ctx s sub type)
  | .name name => runTyped (readValue ctx s name)
  | .member name field => run do
      let whole := Name.str name field
      if let some text := ofModule? whole then fail text
      -- A field of a Lean structure.
      if s.names.contains whole then return ← readName ctx s whole
      match ← readName ctx s name, field with
      | .py n, "value" => return .py n
      | .py _, _ => fail s!"a Python number has no members in Triton" s!"`{shownName whole}`"
      | t, _ =>
          if field == "shape" then fail "read one length of it, such as `x.shape[0]`" s!"`{shownName whole}`" .unsupported
          else if Signatures.isTensorMember field then fail "write a call of `tl`" s!"`{shownName whole}`" .unsupported
          else if members t |>.contains field then fail "the DSL does not read this member" s!"`{shownName whole}`" .unsupported
          else match t with
            | .descriptor _ => fail s!"a tensor descriptor of Triton 3.7.1 has no member `{field}`"
            | _ => fail s!"a tensor of Triton 3.7.1 has no member `{field}`"
  | .lean term => run (typeTerm ctx s term)
  | .pythonFloat negated value => run do
      let x ← toPythonFloat ctx s value
      if negated then neg x else return x
  | .same x => sub x
  | .compileTime parts view =>
      let value := typeView view
      runTyped do
        for part in parts do compileTime part
        Typing.typed value
  | .tuple parts =>
      let parts := parts.map sub
      runTyped do return tuple (← parts.mapM Typing.typed)
  | .component t index =>
      match shapeOf? ctx t with
      | some name => one index fun
          | .py n => do
              discard <| readName ctx s name
              return length s!"{shownName name}.shape[{n.expr}]"
          | index => fail "it must be a Python integer" s!"a shape indexed by {index}"
      | none =>
          let (t, index) := (sub t, sub index)
          runTyped do
            let t ← Typing.typed t
            component t (← .of index)
  | .binary o a b =>
      if ctx.trackIntegerLocals then operands a b (arithmetic o)
      else two a b (fun a b => op o a b)
  | .compare op a b => two a b fun a b => return (← compare op a b).type
  | .sameDType name equal type => run do
      let same (b : Bool) : TTy := .py (.bool (.known (b == equal)))
      let wanted ← typeRef ctx s sub type
      let ofType : Typing TTy := do
        match (← readName ctx s name) with
        | .dtype e => return same (e == wanted)
        | t => return (← compare (if equal then .eq else .ne) t (.dtype wanted)).type
      match name with
      | .str (.str base "dtype") "element_ty" =>
          -- Triton compares the type of a block with that of a number.
          if (← readName ctx s base) matches .blockPtr _ then return same Bool.false
          return same ((← typeRef ctx s sub (.elementOf base)) == wanted)
      | .str (.str base "type") "element_ty" => match ← readName ctx s base with
          | .blockPtr _ => return same Bool.false
          -- For a tensor of pointers this is the type of a pointer, and the shape is not known here.
          | .ptr _ => return .py (.bool (.unknown (.name name .bool)))
          | _ => return same ((← typeRef ctx s sub (.elementOfType base)) == wanted)
      -- The type of a block is another one than that of a number, and the shape is not known here.
      | .str base "type" =>
          if s.names.contains name then return ← ofType
          same <$> (return (← typeRef ctx s sub (.typeOf base)) == wanted)
      | .str base "dtype" => match ← readName ctx s base with
          | .ptr _ | .blockPtr _ => return same Bool.false
          | _ => return same ((← typeRef ctx s sub (.ofName base)) == wanted)
      | _ => ofType
  | .boolOp isAnd first rest =>
      -- The state after an operand is a table of its own: which of the tensors there are
      -- does not matter, only their types.
      let few (s : BoolState Typed) : BoolState Typed :=
        let distinct := s.tensors.eraseDups
        { s with tensors := if distinct.length > 1 then distinct else s.tensors.take 2 }
      let state := (first :: rest).foldl (init := (.one (.ok {}) : Result (BoolState Typed))) fun state operand =>
        let operand := sub operand
        Typing.run (facts := facts) (place := e.raw) do
          few <$> boolStep (m := Typing) Typing.typed isAnd (← Typing.result state) operand
      runTyped do
        match ← boolEnd isAnd (← Typing.result state) with
        | .operand x => return x
        | .combine xs =>
            for x in xs do Typing.needs x.trace.limit?
            return { type := .tensor .int1 }
  | .not x => one x fun x => return (← not_ x).type
  | .neg x => unary x (fun t => neg t) (TensorConst.unary Bool.false)
  | .invert x => unary x (fun t => invert t) (TensorConst.unary Bool.true)
  | .conditional test yes no =>
      let (test, yes, no) := (sub test, sub yes, sub no)
      runTyped do
        match ← conditional (m := Typing) (α := Typed) Typing.typed test yes no with
        | .one _ arm => return arm
        | .both _ ((a, _), (b, _), type) =>
            discard <| Typing.of test
            Typing.needs (a.trace.limit?.or b.trace.limit?)
            return { type, folded := a.constant.join b.constant }
  | .isNone x equal =>
      let x := sub x
      run do return .py (.bool (.known (((← Typing.typed x).type matches .none) == equal)))
  | .tensorBinary o a b => two a b fun a b => do
      match a, b with
      | .py _, .py _ => op o (.tensor (← ownType a).1) (.tensor (← ownType b).1)
      | _, _ => op o a b
  | .pythonExtremum largest a b => two a b fun a b => return (← pythonExtremum largest a b).type
  | .extremum largest a b => two a b fun a b => return .tensor (← extremum largest a b).result
  | .fdiv a b => two a b fun a b => return .tensor (← fdiv a b).result
  | .divRn a b => two a b fun a b => return .tensor (← divRn a b).result
  | .umulhi a b => two a b fun a b => return .tensor (← umulhi a b).result
  | .cdiv a b => operands a b fun a b => do
      Typing.needs (a.trace.limit?.or b.trace.limit?)
      let p ← (cdiv a.type b.type : Rule _)
      return { type := p.quotient.type, folded := ← (TensorConst.cdiv p a.constant b.constant : Rule _) }
  | .hostCdiv a b => two a b fun a b => do
      require (a matches .py _ && b matches .py _) s!"triton.cdiv between {a} and {b}" "it needs two Python integers; use tl.cdiv"
      return (← cdiv a b).quotient.type
  | .clamp x low high => three x low high fun x low high => return .tensor (← clamp x low high).compute
  | .fma x y z => three x y z fun x y z => return .tensor (← fma x y z).compute
  | .where_ c a b => three c a b fun c a b => return (← where_ c a b).2.type
  | .libdevicePow a b => two a b fun a b => tensor (libdevicePow a b)
  | .wordAdd a b type => two a b fun a b => do
      for t in [a, b] do discard <| (ownType t : Rule _)
      return .tensor (← typeRef ctx s sub type)
  | .math f x => one x fun x => tensor (math f x)
  | .libdevice f x => one x fun x => tensor (libdevice f x)
  | .sigmoid x => one x fun x => tensor (sigmoid x)
  | .abs x => one x fun x => tensor (abs x)
  | .toTensor x => unary x (fun t => toTensorCall t) (fun _ k => k)
  | .wordOperand x => one x fun x => do
      let (e, _) ← (ownType x : Rule _)
      require (e.isInt && e.bits == 32) s!"the operand {x} of `add.u32`" "it needs an integer of 32 bits"
      return .tensor e
  | .cast x type rounding => converted x fun x => do
      let e ← castTarget ctx s sub type
      discard <| cast x e rounding
      return e
  | .castMethod x type rounding => converted x fun x => do
      -- The value has to have the method before the type is of interest.
      let isNumber := !ctx.lowered && x matches .py _
      if isNumber then discard <| castMethod x .fp32 rounding
      let e ← castTarget ctx s sub type
      discard <| if ctx.lowered then cast x e rounding else castMethod x e rounding
      return e
  | .bitcast x type => one x fun x => do
      let e ← castTarget ctx s sub type
      discard <| bitcast x e
      return .tensor e
  | .storeCast x type | .integerAs x type => converted x fun x => do
      let e ← typeRef ctx s sub type
      discard <| cast x e
      return e
  | .launchIndex => .one (.ok { type := .tensor .int32 })
  | .arange a b => two a b fun a b => do
      discard <| arange a b
      return .tensor .int32
  | .full value type => converted value fun value => do
      let some e ← dtype type | fail "the argument `dtype` is missing" "tl.full and tl.zeros"
      discard <| full value e
      return e
  | .zerosLike x => one x fun x => tensor (tensorOf "tl.zeros_like" x)
  | .moved f x => unary x (fun x => do
      match x with
      | .tensor _ | .ptr _ => return x
      -- `expand_dims` makes a tensor of a number (S 706-713).
      | .py _ => if f == "tl.expand_dims" || f == "tl.unsqueeze" then tensor (Prod.fst <$> ownType x) else tensor (tensorOf f x)
      | _ => tensor (tensorOf f x)) (fun _ k => k)
  | .joined f a b => two a b fun a b => tensor (joinBlocks f a b)
  | .split x => one x fun x => do
      let e ← tensorOf "tl.split" x
      return .tuple [.tensor e, .tensor e]
  | .splitPart x => one x fun x => tensor (tensorOf "tl.split" x)
  | .broadcast a b => two a b fun a b => do
      for t in [a, b] do require (t matches .tensor _ | .ptr _) s!"tl.broadcast of {a} and {b}" "it needs two tensors"
      return .tuple [a, b]
  | .gather x index => two x index fun x index => do
      let e ← tensorOf "tl.gather" x
      gatherIndex (← tensorOf "tl.gather with an index" index)
      return .tensor e
  | .swizzle2d i j sizeI sizeJ sizeG => all [i, j, sizeI, sizeJ, sizeG] fun
      | [i, j, a, b, c] => swizzle i j a b c
      | _ => return .none
  | .rank name => run do
      discard <| readName ctx s name
      return length s!"len({shownName name}.shape)"
  | .reduce kind x type => one x fun x => do
      -- The block is cast to the dtype.
      let type ← type.mapM (castTarget ctx s sub)
      let result ← reduce kind (← tensorOf kind.name x) type
      return match kind with
        | .maxWithIndices | .minWithIndices => .tuple [.tensor result.result, .tensor .int32]
        | _ => .tensor result.result
  | .topk x count => two x count fun x count => do
      let e ← tensorOf "tl.topk" x
      let .py k := count | fail "the number of elements must be a Python integer" s!"tl.topk with k={count}"
      -- The length of the block is a shape, so both cases stay open.
      let partial_ ← liftM (m := Rule) (liftM
        (Cases.truth (.name (.mkSimple s!"tl.topk with k={k.expr} leaves elements out") .bool) .both : Cases Reject Bool))
      return .tensor (← reduce .topk e none partial_).result
  | .histogram x mask =>
      let (x, mask) := (sub x, option mask)
      run do
        let result ← reduce .histogram (← tensorOf "tl.histogram" (← .of x))
        let mask ← .of mask
        require (mask matches .none | .tensor .int1) s!"tl.histogram with mask={mask}" "the mask must be an int1 tensor"
        return .tensor result.result
  | .associativeScan x _ => one x fun x => tensor (tensorOf "tl.associative_scan" x)
  | .dot a b acc type =>
      let (a, b, acc) := (sub a, sub b, option acc)
      run do
        let (a, b) := (← tensorOf "tl.dot" (← .of a), ← tensorOf "tl.dot" (← .of b))
        let acc ← match ← .of acc with
          | .none => pure none
          | t => some <$> tensorOf "tl.dot with acc" t
        tensor (dot a b ((← dtype type).getD .fp32) acc)
  | .welford args => all args fun args => do
      let e ← match args with
        | x :: mean :: _ => tensorPromote (← tensorOf "the Welford helper" x) (← ownType mean).1
        | _ => fail "it needs the values and the running mean" "the Welford helper"
      return .tuple [.tensor e, .tensor e, .tensor e]
  | .load pointer mask other _ volatile =>
      let (pointer, mask, other) := (sub pointer, option mask, option other)
      let action : Typing TTy := do
        let pointer ← .of pointer
        let mask ← .of mask
        return .tensor (← load pointer mask (← .of other)).result
      run (if volatile then effect s action else action)
  | .atomic op pointer value mask =>
      let (pointer, value, mask) := (sub pointer, sub value, option mask)
      run <| effect s do
        let pointer ← .of pointer
        let value ← .of value
        -- Whether the pointer is a scalar is a question of shapes, which the lowering asks.
        return .tensor (← atomic op Bool.true pointer value (← .of mask)).1
  | .atomicCas p c v => three p c v fun p c v => effect s do return .tensor (← atomicCas p c v).1
  | .blockPtr base shape strides offsets =>
      let (base, shape, strides, offsets) := (sub base, list shape, list strides, list offsets)
      run do
        let e ← blockBase (← .of base)
        for t in parts (← .of shape) ++ parts (← .of strides) do discard <| blockExtent t
        for t in parts (← .of offsets) do discard <| blockOffset t
        return .blockPtr e
  | .advance pointer offsets =>
      let (pointer, offsets) := (sub pointer, list offsets)
      run do
        let pointer ← .of pointer
        require (pointer matches .blockPtr _) s!"tl.advance of {pointer}" "it needs a block pointer"
        for t in parts (← .of offsets) do discard <| blockOffset t
        return pointer
  | .descriptor base shape strides =>
      let (base, shape, strides) := (sub base, list shape, list strides)
      run do
        let .ptr e ← .of base | fail "the base must be a pointer" "tl.make_tensor_descriptor"
        for t in parts (← .of shape) do discard <| descriptorExtent Bool.false t
        for t in parts (← .of strides) do discard <| descriptorExtent Bool.true t
        return .descriptor e
  | .descriptorRead value rows =>
      let (value, rows) := (sub value, option rows)
      runTyped do
        discard <| .of rows
        Typing.typed value
  | .descriptorCall name method args =>
      let args := args.map sub
      run <| (if ["load", "gather"].contains method then id else effect s) do
        let .descriptor memory ← readName ctx s name | fail s!"`{shownName name}` is no tensor descriptor here" s!"`{shownName name}.{method}`"
        let args ← args.mapM .of
        let offsets (ts : List TTy) : Typing Unit := do for t in ts.flatMap parts do discard <| blockOffset t
        let value (t : TTy) : Typing Elem := return (← ownType t).1
        match method, args with
        | "load", [at_] => offsets [at_]; tensor (descriptorLoad memory)
        | "gather", [rows, column] => do
            discard <| tensorOf "a gather with offsets" rows
            offsets [column]
            tensor (descriptorLoad memory)
        | "store", [at_, x] => do
            offsets [at_]
            discard <| descriptorStore memory (← value x)
            return .none
        | "scatter", [x, rows, column] => do
            discard <| tensorOf "a scatter with offsets" rows
            offsets [column]
            discard <| descriptorStore memory (← value x)
            return .none
        | method, [at_, x] => do
            let some op := descriptorAtomics.lookup method | fail "a tensor descriptor has no such method" s!"`{shownName name}.{method}`"
            offsets [at_]
            descriptorAtomic op memory (← value x)
            return .none
        | _, _ => fail "the DSL reads its arguments in order only" s!"`{shownName name}.{method}`" .unsupported
  | .random f args => all args fun args => do
      let four (t : TTy) : TTy := .tuple [t, t, t, t]
      match f, args with
      | .randint, seed :: offset :: _ => tensor (randomWord seed offset)
      | .randint4x, seed :: offset :: _ => return four (.tensor (← randomWord seed offset))
      | .rand, seed :: offset :: _ | .randn, seed :: offset :: _ => uniform (.tensor (← randomWord seed offset))
      | .rand4x, seed :: offset :: _ | .randn4x, seed :: offset :: _ => return four (← uniform (.tensor (← randomWord seed offset)))
      | .philox, seed :: a :: b :: c :: d :: _ => return four (.tensor (← philox seed a [b, c, d]))
      | .philoxWord, seed :: a :: b :: c :: d :: _ => tensor (philox seed a [b, c, d])
      | .philoxImpl, a :: _ => do
          let e ← tensorOf "philox_impl" a
          require (e == .uint32 || e == .uint64) s!"philox_impl of {a}" "it needs uint32 or uint64"
          return four a
      | .pairUniformToNormal, [a, b] => do
          let t ← normalPair a b
          return .tuple [t, t]
      | .uniform, [x] => uniform x
      | _, _ => fail "an argument is missing" "this random function"
  | .call function args =>
      let values := (args.positional ++ args.named.map (·.2)).map sub
      let name := (ctx.aliases.lookup function).getD function
      let last := match name with | .str _ last => last | _ => ""
      if (ctx.aliases.lookup function).isSome && ["finitef", "isfinited"].contains last then
        run do match ← values.mapM .of with
          | [x] => tensor (libdevice last x)
          | _ => fail "it takes one argument" s!"`{shownName function}`"
      else if (ctx.aliases.lookup function).isSome && last == "uint_to_uniform_float" then
        run do match ← values.mapM .of with
          | [x] => uniform x
          | _ => fail "it takes one argument" s!"`{shownName function}`"
      else match ctx.helpers.lookup function, values with
      | some (parameter, body), [x] =>
          let slot : Family Slot := x.map (facts := facts) fun
            | .ok x => .held { type := x.type } x.trace
            | .error _ => .unbound
          let result := typeExpr ctx (s.set parameter slot) facts body
          runTyped do
            discard <| Typing.typed x
            Typing.typed result
      | some _, _ => run (fail "it takes one argument" s!"`{shownName function}`")
      | none, _ => run (fail (ErrorText.calleeError function))
  | .isFp64 name => run do return .py (.bool (.known ((← typeRef ctx s sub (.ofName name)) == .fp64)))
  | .finiteHelper x => one x fun x => do
      discard <| (ownType x : Rule _)
      return .tensor .int1

/-! ## Statements -/

/-- The text has the name, or a member of it. -/
private partial def mentions (name : Name) : Syntax → Bool
  | .ident _ _ found _ => found.eraseMacroScopes == name || found.eraseMacroScopes.getRoot == name
  | .node _ _ args => args.any (mentions name)
  | _ => Bool.false

/-- Conditions built from local values and launch indices. In particular,
two loads with the same syntax need not return the same value. -/
private partial def pureTest (test : Node) : Bool :=
  match viewExpr test with
  | .ok v => pureView v
  | _ => Bool.false
where
  pureView : ExprView → Bool
    | .name _ | .number _ | .launchIndex => Bool.true
    | .compileTime parts v => parts.all pureTest && pureView v
    | .same x | .not x | .neg x | .invert x => pureTest x
    | .binary _ a b | .compare _ a b => pureTest a && pureTest b
    | .boolOp _ a bs => pureTest a && bs.all pureTest
    | _ => Bool.false

/-- In source order, the tests and the names that may change between them.
Loop writes also count at the back edge. -/
private partial def testsAndWrites (st : TSyntax `tritonStmt) : List (Node ⊕ Name) :=
  match viewStmt st with
  | .ok v => collect v
  | .error _ => []
where
  body (ss : Body) := ss.toList.flatMap testsAndWrites
  loop (ss : Body) (index : List Name) : List (Node ⊕ Name) :=
    let events := index.map Sum.inr ++ body ss
    events ++ (events.filterMap Sum.getRight?).eraseDups.map Sum.inr
  collect : StmtView → List (Node ⊕ Name)
    | .compileTime _ v => collect v
    | .assign (.name n) _ | .update n .. | .assignConstexpr n _ => [.inr n]
    | .assign (.tuple ns) _ => ns.map Sum.inr
    | .branch arms other => (arms.flatMap fun (t, ss) => .inl t :: body ss) ++ body other
    | .while_ _ ss => loop ss []
    | .for_ n _ _ _ ss | .staticFor n _ _ _ ss => loop ss [n]
    | _ => []

/-- Group occurrences of the same pure test, closing a group when an
operand is written. A later assignment cannot invalidate an earlier pair.
Syntax equality ignores positions but retains the actual launch axis. -/
def repeatedTests (statements : List (TSyntax `tritonStmt)) : Array (List Node) := Id.run do
  let mut active : List (Node × List Node) := []
  let mut closed := []
  for event in statements.flatMap testsAndWrites do
    match event with
    | .inl t =>
      if pureTest t then
        let prior := (active.lookup t).getD []
        active := (t, t :: prior) :: active.filter (·.1 != t)
    | .inr name =>
      let (written, kept) := active.partition fun (t, _) => mentions name t.raw
      closed := written ++ closed
      active := kept
  let groups := (active ++ closed).map Prod.snd
  return if groups.any (· matches _ :: _ :: _) then groups.toArray else #[]

/-- Locate this occurrence in its group. If generated syntax has the
same source info in different groups, do not correlate those uses. -/
def repeatedTest? (groups : Array (List Node)) (test : Node) : Option Nat := Id.run do
  let mut found : Option Nat := none
  for group in groups, i in [:groups.size] do
    if group.any (·.raw.eqWithInfo test.raw) then
      if found.isSome || group.length < 2 then return none
      found := some i
  return found

/-- What the author stores, if a pass has made a Bool of it for a pointer to Bools
(`SourceDType.storeValue`). -/
private def storedByte? (value : Node) : Option Node := do
  let .ok (.compare .ne byte zero) := viewExpr value | none
  let (.ok (.cast stored (.elem .int8) none), .ok (.lean _)) := (viewExpr byte, viewExpr zero) | none
  return stored

/-- An action whose value does not matter. -/
private def runUnit (facts : Facts) (place : Syntax) (action : Typing Unit) : Result Unit := action.run facts place

/-- The first `return` in the statements, also in a part that Triton does not visit (G 132-210). -/
private partial def returnIn? (statements : List (TSyntax `tritonStmt)) : Option Syntax :=
  statements.findSome? fun st => match viewStmt st with
    | .ok (.return_ _) => some st.raw
    | .ok (.branch arms otherwise) =>
        (arms.findSome? fun arm => returnIn? arm.2.toList) <|> returnIn? otherwise.toList
    | .ok (.while_ _ body) | .ok (.for_ _ _ _ _ body) | .ok (.staticFor _ _ _ _ body) => returnIn? body.toList
    | _ => none

/-- The names of the indices of `tl.static_range` loops. -/
partial def staticIndices (st : TSyntax `tritonStmt) : List Name :=
  let all (body : Body) : List Name := body.toList.flatMap staticIndices
  match viewStmt st with
  | .ok (.staticFor index _ _ _ body) => index :: all body
  | .ok (.branch arms otherwise) => arms.flatMap (all ·.2) ++ all otherwise
  | .ok (.while_ _ body) | .ok (.for_ _ _ _ _ body) => all body
  | _ => []

private def returnInLoop (place : Syntax) : Failure :=
  { error := { kind := .tritonRejects, subject := "a `return` inside a `for` or `while` loop"
               reason := "the loop has no way out before its end" }, place }

/-- The visit of a suite, which notes its start if the starts are of interest. Those of the suites
inside it are not. -/
private def noting (ctx : Context) (part : Nat) (facts : Facts) (s : TypeState) (visit : Context → TypeState → TypeState) : TypeState :=
  if !ctx.starts then visit ctx s else
    let after := visit { ctx with starts := Bool.false } { s with starts := [] }
    { after with starts := s.starts ++ [{ part, facts, names := s.names, control := s.control, returned := s.returned
                                          inLoop := ctx.inLoop, optional := ctx.optional, depth := ctx.depth }] }

mutual
/-- The state after a statement. -/
partial def visit (ctx : Context) (facts : Facts) (s : TypeState) (st : TSyntax `tritonStmt) (view : StmtView) : TypeState :=
  let place := st.raw
  let expr (e : Node) : Result Typed := typeExpr ctx s facts e
  let check (action : Typing Unit) : TypeState := s.check facts (runUnit facts place action)
  -- The program does it when it runs.
  let perform (action : Typing Unit) : TypeState := s.perform facts place action
  let assign (s : TypeState) (name : Name) (value : Typing Typed) : TypeState :=
    let value : Typing Slot := do
      unless name.isAtomic do fail "Triton does not assign attributes" s!"the assignment to `{shownName name}`"
      let x ← value
      let type ← assigned x.type
      let folded := if ctx.trackIntegerLocals then x.constant else .runtime
      return .held { type, folded } x.trace
    s.assign facts place name (value.slot facts place)
  match view with
  | .nothing | .helper .. | .helperAlias .. => s
  | .compileTime parts view =>
      let s := parts.foldl (init := s) fun s part => s.check facts <| runUnit facts part.raw (typeExpr.compileTime ctx s facts part)
      visit ctx facts s st view
  | .assign (.name name) value =>
      let index := isPythonIndexLiteral value.raw
      let value := expr value
      -- An iteration that a pass wrote out begins with the value of its index.
      if index then
        let held := value.map (facts := facts) fun
          | .ok x => .ok (.held { type := x.type, constexpr := Bool.true })
          | .error e => .error e
        let write := (s.write name).map fun old => if old == .kept then .outside else old
        let s := s.assign facts place name held
        { s with written := s.written.insert name write }
      else assign s name (Typing.typed value)
  | .assign (.tuple names) value =>
      match shapeOf? ctx value with
      | some x => (names.zipIdx).foldl (init := s) fun s (name, i) => assign s name do
          discard <| readName ctx s x
          return { type := length s!"{shownName x}.shape[{i}]" }
      | none =>
          -- The parts of a written tuple are tables of their own. One table for all would have each
          -- combination of their types.
          let written : List (Result Typed) := match viewExpr value ctx.descriptors with
            | .ok (.tuple parts) => if names.length ≤ parts.length then parts.map expr else []
            | _ => []
          if !written.isEmpty then
            let s := (names.zip written).foldl (init := s) fun s (name, part) => assign s name (Typing.typed part)
            (written.drop names.length).foldl (·.check facts ·) s
          else
            let value := expr value
            (names.zipIdx).foldl (init := s) fun s (name, i) => assign s name do
              let x ← Typing.typed value
              return { type := (← unpack x.type names.length)[i]?.getD .none, trace := x.trace.part i, folded := x.folded.part i }
  | .assignConstexpr name value =>
      let value := expr value
      let state := s.assign facts place name <| Typing.slot (facts := facts) (place := place) do
        let old ← Typing.family (s.slot name)
        unless old == .unbound do fail "it has a value already, and a constexpr is defined once" s!"the definition of `{shownName name}`"
        let type ← .of value
        -- Triton compiles the definition, and then no use of the name.
        if (pythonTruth type).isNone then
          fail s!"it is {type}, and a constexpr is known while Triton compiles; drop the annotation"
            s!"the value of `{shownName name}`" .unsupported
        return .held { type, constexpr := Bool.true }
      -- Triton does not count it among the names that a part of the kernel assigns (G 678-690).
      { state with written := state.written.insert name ((s.write name).map fun old => if old == .kept then .outside else old) }
  | .update name o value =>
      let value := expr value
      assign s name do
        let old ← readValue ctx s name
        arithmetic o old (← Typing.typed value)
  | .evaluate value => s.check facts (expr value)
  | .store pointer value mask =>
      let stored := (storedByte? value).map expr
      let (pointer, value, mask) := (expr pointer, expr value, typeExpr.option ctx s facts mask)
      perform do
        let pointer ← .of pointer
        let value ← .of (if pointer matches .ptr .int1 | .blockPtr .int8 then stored.getD value else value)
        discard <| store pointer value (← .of mask)
  | .descriptorWrite method pointer mask value rows =>
      let (pointer, mask, value, rows) := (expr pointer, expr mask, expr value, typeExpr.option ctx s facts rows)
      perform do
        let pointer ← .of pointer
        discard <| .of mask
        discard <| .of rows
        let value ← .of value
        match pointer with
        | .ptr memory =>
            let (e, _) ← (ownType value : Rule _)
            match descriptorAtomics.lookup method with
            | some op => descriptorAtomic op memory e
            | none => discard <| descriptorStore memory e
        | t => fail "it needs a pointer" s!"a write through {t}"
  | .branch arms otherwise => branches ctx facts s arms otherwise
  | .while_ test body =>
      s.visitLoop facts test.raw (.inr fun s => typeExpr ctx s facts test) fun s =>
        noting { ctx with inLoop := Bool.true } Visited.loopBody facts s fun ctx s => visitAll ctx facts s body.toList
  | .for_ index start stop step body =>
      let number (x : Option Node) (usual : Int) : Result Typed := (x.map expr).getD (.one (.ok { type := python usual }))
      let (start, stop, step) := (number start 0, number stop 0, number step 1)
      let type : Typing Elem := do
        let start ← .of start
        let stop ← .of stop
        return (← range start stop (← .of step)).index
      s.visitLoop facts place (.inl (index, type.runLimited facts place)) fun s =>
        noting { ctx with inLoop := Bool.true } Visited.loopBody facts s fun ctx s => visitAll ctx facts s body.toList
  | .staticFor index start stop step body =>
      let given := (start.toList ++ stop.toList ++ step.toList).map expr
      let indices : Typing StaticRange := do
        match ← given.mapM .of with
        | [stop] => staticRange stop
        | [start, stop] => staticRange start (some stop)
        | [start, stop, step] => staticRange start (some stop) (some step)
        | _ => fail "it takes one, two or three numbers" "tl.static_range"
      -- Two loops around each other differ in the depth, others in the place.
      let number := (place.getPos?.map (·.byteIdx)).getD 0 * 256 + ctx.depth
      s.visitStatic facts place index number (indices.run facts place) (reads := body.any (mentions index ·.raw))
          (isNested := ctx.depth > 0 || body.any fun st => !(staticIndices st).isEmpty) fun facts s =>
        noting { ctx with depth := ctx.depth + 1 } Visited.loopBody facts s fun ctx s => visitAll ctx facts s body.toList
  | .staticAssert test =>
      let test := expr test
      let result := runUnit facts place do staticAssert (← .of test)
      -- The lowered statement has no value where the test is false.
      let isBool := test.all fun
        | .ok x => (x.type matches .py (.bool _))
        | .error _ => Bool.false
      -- A test that is written as a constant has no term if it is false.
      let isFalse := test.only? matches some (.ok { type := .py (.bool (.known Bool.false)), .. })
      let stated := !ctx.optional && !ctx.inLoop && !s.returned && isBool && !isFalse
      let s := s.visit facts place Visited.asserted (fails := if isBool then none else some (result.map (· matches .error _) facts))
      s.check facts (if stated then { result with results := result.results.map (·.mapError ({ · with stated })) } else result)
  | .deviceAssert test mask =>
      let (test, mask) := (expr test, typeExpr.option ctx s facts mask)
      check do
        let test ← .of test
        deviceAssert Bool.false test (mask := ← .of mask)
  | .assume test =>
      let test := expr test
      perform do assume (← .of test)
  | .return_ values =>
      let s := if ctx.inLoop then s.check (α := Unit) facts (.one (.error (returnInLoop place))) else s
      let s := values.foldl (init := s) fun s value =>
        let type := typeExpr ctx s facts value
        s.check facts <| runUnit facts place do
          let t := (← Typing.typed type).type
          require ((pythonTruth t).isSome) s!"a `return` of {t}" "a kernel returns nothing"
      { s with returned := Bool.true }
  | .print device values => values.foldl (init := s) fun s value =>
      match shapeOf? ctx value with
      | some x => s.check facts (runUnit facts value.raw do discard <| readName ctx s x)
      | none =>
          let x := typeExpr ctx s facts value
          if device then s.perform facts value.raw (discard <| Typing.of x) else s.check facts x
  | .pointers types => types.foldl (init := s) fun s (name, type) =>
      s.assign facts place name <| Typing.slot (facts := facts) (place := place) do return .held { type := .ptr (← typeRef ctx s expr type) }
  | .argument name type =>
      s.assign facts place name <| Typing.slot (facts := facts) (place := place) do return .held { type := .tensor (← typeRef ctx s expr type) }

/-- `if`, then each `elif`, then `else`. -/
partial def branches (ctx : Context) (facts : Facts) (s : TypeState) (arms : List (Node × Body)) (otherwise : Body) : TypeState :=
  match arms with
  | [] => visitAll ctx facts s otherwise.toList
  | (test, body) :: rest =>
      let stops := if !ctx.inLoop then none else
        ((arms.findSome? fun arm => returnIn? arm.2.toList) <|> returnIn? otherwise.toList).map returnInLoop
      -- After a `return` in an arm, not every run comes here.
      let ctx := { ctx with optional := ctx.optional || s.returned }
      s.visitIf facts test.raw (typeExpr ctx s facts test) (stops := stops)
          (repeated := repeatedTest? ctx.repeated test) fun optional truth facts s =>
        let ctx := { ctx with optional := ctx.optional || optional }
        noting ctx (Visited.arm truth) facts s fun ctx s =>
          if truth then visitAll ctx facts s body.toList else branches ctx facts s rest otherwise

/-- The state after a list of statements. -/
partial def visitAll (ctx : Context) (facts : Facts) (s : TypeState) (statements : List (TSyntax `tritonStmt)) : TypeState :=
  let isReturn (st : TSyntax `tritonStmt × Except Reject StmtView) : Bool := st.2 matches .ok (.return_ _)
  let step (s : TypeState) (st : TSyntax `tritonStmt × Except Reject StmtView) : Id TypeState :=
    if ctx.stops s then s else match st with
    | (st, .error error) => s.check (α := Unit) facts (.one (.error { error, place := st.raw }))
    | (st, .ok view) => visit ctx facts s st view
  Types.statements isReturn step s (statements.map fun st => (st, viewStmt st ctx.descriptors))
end

/-! ## Kernels -/

/-- Tracking different integer values of the same type can multiply the cases of a
static loop that permutes local names. Skip it when all divisors are nonzero
literals. Still look for divisions inside the numerator. -/
partial def needsIntegerLocals (raw : Syntax) : Bool :=
  match (⟨raw⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $a:tritonExpr // $n:num) | `(tritonExpr| $a:tritonExpr % $n:num)
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $n:num)) =>
      n.getNat == 0 || needsIntegerLocals a.raw
  | _ => match raw with
    | .node _ _ args => args.any needsIntegerLocals
    | .atom _ word => word.contains "//" || word.contains "%" || word.contains "cdiv"
    | .ident _ _ name _ => name.eraseMacroScopes.toString.endsWith "cdiv"
    | _ => Bool.false

/-- The names that hold a tensor descriptor, and the helpers of the kernel. -/
private partial def collectDeclarations (ctx : Context) (statements : List (TSyntax `tritonStmt)) : Context :=
  statements.foldl (init := ctx) fun ctx st => match viewStmt st with
    | .ok view => of ctx view
    | .error _ => ctx
where
  isDescriptor (value : Node) : Bool := match viewExpr value with
    | .ok (.descriptor ..) => Bool.true
    | .ok (.compileTime _ (.descriptor ..)) => Bool.true
    | .ok (.same value) => isDescriptor value
    | _ => Bool.false
  of (ctx : Context) : StmtView → Context
    | .assign (.name name) value =>
        if isDescriptor value then { ctx with descriptors := name :: ctx.descriptors } else ctx
    | .helper name parameter value => { ctx with helpers := (name, parameter, value) :: ctx.helpers }
    | .helperAlias name function => { ctx with aliases := (name, function) :: ctx.aliases }
    | .branch arms otherwise => collectDeclarations (arms.foldl (fun ctx arm => collectDeclarations ctx arm.2.toList) ctx) otherwise.toList
    | .while_ _ body | .for_ _ _ _ _ body | .staticFor _ _ _ _ body => collectDeclarations ctx body.toList
    | .compileTime _ view => of ctx view
    | _ => ctx

def declarations (ctx : Context) (statements : List (TSyntax `tritonStmt)) : Context :=
  let trackIntegerLocals := statements.any (needsIntegerLocals ·.raw)
  { collectDeclarations ctx statements with
    trackIntegerLocals
    repeated := if trackIntegerLocals then repeatedTests statements else #[] }

/-- The statements without the values of the integer arguments. `A : i32 := a` is `A = $(a)`, then
the type of `A`. The launch gives such a value, and Triton does not compile the kernel for it. -/
def parameters : List (TSyntax `tritonStmt) → List (TSyntax `tritonStmt)
  | first :: second :: rest =>
      let isValue := match viewStmt first, viewStmt second with
        | .ok (.assign (.name x) _), .ok (.argument y _) => x == y
        | _, _ => Bool.false
      if isValue then second :: parameters rest else first :: parameters (second :: rest)
  | rest => rest

/-- What the names of the surrounding Lean context hold before the first statement. Two reads of one
argument are one value. -/
def startNames (names : List (Name × Family Slot)) : NameMap (Family Slot) :=
  names.foldl (fun all (name, slot) => all.insert name (slot.map (Slot.filled { place := 0, name }))) {}

/-- The state after the kernel. `names` is what the names of the surrounding Lean
context hold. With `allAnswers`, a number that a constant can be, but usually is not, counts too: a
zero that divides, or an integer that does not fit its type. With `visits`, the state has the parts of the
kernel that Triton visits. -/
def walkKernel (ctx : Context) (names : List (Name × Family Slot)) (statements : List (TSyntax `tritonStmt))
    (allAnswers visits : Bool := Bool.false) : TypeState :=
  let start : TypeState := { names := startNames names, visits := if visits then some {} else none }
  visitAll (declarations ctx statements) (if allAnswers then [.allAnswers] else []) start (parameters statements)

end VeriTile.Triton.DSL.Walk
