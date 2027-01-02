import VeriTile.Triton.DSL.SourceBinding

/-! The variables that a run-time loop does not carry.

Triton 3.7.1 visits the body of a `for` or `while` loop once to find the
variables that it changes (`_find_carries`). A variable is carried from one
iteration to the next when the value it has after that visit is another object
of the compiler than the value it had before. `z = y` gives `z` the object of
`y`. So a body that ends with `z = y`, where `z` and `y` held one object before
the loop, seems to leave `z` alone, also where `y` itself changes: Triton starts
each iteration with the first value of `z` again, and `z` has that value after
the loop.

This pass repeats the visit with one number for each object. A loop that drops
a variable with a new value gets the statements that restore it:

    z0 = z                 # before the loop
    for i in range(n):
        ...
        z = z0             # the end of the body

A cast to the type that a value has already returns the same object, as does
`tl.abs` of an unsigned or Bool value, and a compile-time condition selects the path
that is visited. Where the text does not decide these, both cases are followed;
a loop on which they differ is an error. -/
namespace VeriTile.Triton.DSL.LoopCarries
open Lean Elab Term
open SourceBinding (suites atomText branches loopIndex? isStaticRange assignment?)

/-- The names that stand for a parameter or a result of a helper function whose
call is written out, separated by blanks. Triton passes a new object there. -/
register_option veritile.helperBoundary : String := {
  defValue := ""
  descr := "names of a kernel body that stand for the parameters and results of helper functions"
}

/-- Elaborate a body in which `names` stand for parameters and results. -/
def withBoundary {α : Type} (names : List Name) (act : TermElabM α) : TermElabM α :=
  let old := veritile.helperBoundary
  withOptions (fun options => old.set options
    (String.intercalate " " (old.get options :: names.map (·.toString)))) act

/-- The object that an expression returns. -/
private inductive Value where
  | same (name : Name)
  | fresh
  | tuple (parts : List Value)
  | part (value : Value) (index : Nat)
  /-- `value` itself or a new object; the text says which cast it is. -/
  | either (value : Value) (text : String)
  /-- `tl.abs`: `value` itself when its type is unsigned or Bool. -/
  | absolute (value : Value) (text : String)
  | choice (condition : Syntax) (yes no : Value)
  deriving Inhabited

/-- What the text says of the element type of an expression. Types are written
`tl.int32`, and a pointer to such elements `*tl.int32`. -/
private inductive TypeOf where
  | unknown
  | named (type : String)
  /-- A number, with the type of the tensor that Triton makes of it. -/
  | number (type : String)
  | variable (name : Name)
  /-- `-a`, `~a` or `+a` of a constant `a`: Python makes an int32 number of a Bool. -/
  | signed (operand : TypeOf)
  /-- What a load from this address gives. -/
  | element (address : TypeOf)
  /-- `tl.sum`, `tl.max` or `tl.min` of a tensor. -/
  | reduction (sum : Bool) (operand : TypeOf)
  /-- The operator `where` stands for `tl.where`, and `maximum` for
  `tl.maximum` and `tl.minimum`, which make a tensor of each number. -/
  | binary (operator : String) (a b : TypeOf)
  /-- The index of a `range` loop with these bounds. -/
  | index (bounds : List TypeOf)
  /-- One of two values, which have the same type. -/
  | oneOf (a b : TypeOf)
  deriving Inhabited

private inductive Step where
  | assign (targets : List Name) (value : Value) (types : List TypeOf)
  | branch (static : Bool) (conditions : List (Syntax × List Step)) (last : List Step)
  | loop (id : Nat) (index : Option Name) (type : TypeOf) (body : List Step)
  | unrolled (index : Name) (values : Option (List Int)) (body : List Step)
  deriving Inhabited

/-! ### Reading the statements -/

private partial def spelled (raw : Syntax) : List String :=
  if raw.getKind == choiceKind then spelled raw[0]
  else if raw.isIdent then [raw.getId.eraseMacroScopes.toString (escape := Bool.false)]
  else if raw.isAtom then [atomText raw]
  else raw.getArgs.toList.flatMap spelled

private def text (raw : Syntax) : String := String.intercalate " " (spelled raw)

/-- Whether Triton knows a condition when it compiles the kernel: it reads
numbers, and of the variables their types and shapes only. -/
private partial def isStatic (runtime : List Name) (raw : Syntax) : Bool :=
  go (spelled raw)
where
  go : List String → Bool
    | [] => Bool.true
    | word :: rest =>
        let parts := word.splitOn "."
        let typed := ["dtype", "type", "shape", "ndim", "numel", "element_ty"]
        let read := runtime.contains (Name.mkSimple parts.head!) && !(parts.any typed.contains) &&
          !(match rest with
            | "." :: next :: _ => typed.any (next.startsWith ·)
            | _ => Bool.false)
        !read && !(word.startsWith "tl.load" || word.startsWith "tl.atomic" || word.startsWith "tl.program_id") && go rest

private def castTypes : List String :=
  ["tl.bool", "tl.int8", "tl.int16", "tl.int32", "tl.int64", "tl.uint8", "tl.uint16", "tl.uint32",
    "tl.uint64", "tl.float16", "tl.bfloat16", "tl.float32", "tl.float64"]

/-- The element type that a cast names: the last word of its text, apart from
the brackets and `bitcast=True`. -/
private def castTarget? (words : List String) : Option String :=
  if words.any fun word => (word.splitOn "broadcast_to").length > 1 || (word.splitOn "pointer_type").length > 1 then none
  else
    let last := words.reverse.dropWhile (· == ")")
    let last := match last with
      | _ :: "=" :: "bitcast" :: "," :: last => last
      | last => last
    last.head?.filter castTypes.contains

/-- A cast of a new object is a new object. -/
private def Value.cast (value : Value) (text : String) : Value :=
  match value with
  | .fresh => .fresh
  | value => .either value text

private def Value.abs (value : Value) (text : String) : Value :=
  match value with
  | .fresh => .fresh
  | value => .absolute value text

private partial def valueOf (runtime : List Name) (raw : Syntax) : Value :=
  if raw.getKind == choiceKind then valueOf runtime raw[0]
  else if raw.isIdent then
    let name := raw.getId.eraseMacroScopes
    if name.isAtomic then .same name else .fresh
  else
    let args := raw.getArgs
    let head := atomText raw[0]
    let middle := atomText raw[1]
    if args.size == 1 then valueOf runtime raw[0]
    else if head == "(" && args.size == 3 then valueOf runtime raw[1]
    else if head == "+" && args.size == 2 then valueOf runtime raw[1]
    else if ["tl.to_tensor(", "tl.multiple_of(", "tl.max_contiguous(", "tl.max_constancy("].contains head then
      valueOf runtime raw[1]
    else if ["tl.cast(", "tl.bitcast(", "tl.broadcast_to("].contains head then
      (valueOf runtime raw[1]).cast (text raw)
    else if head == "tl.abs(" && args.size == 3 then (valueOf runtime raw[1]).abs (text raw)
    else if head == "tl.full(" then
      -- `tl.full([], x, dtype)` is a cast of the scalar `x`.
      let shape := ((text raw).splitOn "[" |>.getD 1 "").trimAscii.toString
      if !shape.startsWith "]" then .fresh
      else match args.toList.drop 1 |>.filter (fun arg => !arg.isAtom && !arg.isIdent && arg.getNumArgs > 0) |>.getLast? with
        | some _ =>
            let values := (args.toList.drop 4).filterMap fun arg =>
              match valueOf runtime arg with
              | .fresh => none
              | value => if ["value", "dtype", "tl"].contains (text arg) then none else some value
            match values with
            | value :: _ => value.cast (text raw)
            | [] => .fresh
        | none => .fresh
    else if raw[0].isIdent && middle == "(" then
      match raw[0].getId.eraseMacroScopes with
      | .str receiver method =>
          if !receiver.isAtomic || receiver.isAnonymous then .fresh
          else if ["to", "bitcast", "broadcast_to"].contains method then .either (.same receiver) (text raw)
          else if method == "abs" then .absolute (.same receiver) (text raw)
          else .fresh
      | _ => .fresh
    else if middle == "." && ["to", "bitcast", "broadcast_to"].contains (atomText raw[2]) then
      (valueOf runtime raw[0]).cast (text raw)
    else if middle == "." && atomText raw[2] == "abs" then (valueOf runtime raw[0]).abs (text raw)
    else if ["and", "or"].contains middle then
      -- A constexpr operand leaves the other one as it is.
      let kept (condition value : Syntax) : Value :=
        if middle == "and" then .choice condition (valueOf runtime value) .fresh
        else .choice condition .fresh (valueOf runtime value)
      match isStatic runtime raw[0], isStatic runtime raw[2] with
      | Bool.true, Bool.false => kept raw[0] raw[2]
      | Bool.false, Bool.true => kept raw[2] raw[0]
      | _, _ => .fresh
    else match (⟨raw⟩ : TSyntax `tritonExpr) with
    | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
        if isStatic runtime c.raw then .choice c.raw (valueOf runtime a.raw) (valueOf runtime b.raw) else .fresh
    | _ =>
        match spelled raw with
        | name :: "[" :: index =>
            let name := Name.mkSimple name
            let index := index.dropLast
            if index.all [":", ","].contains then .same name
            else match index.map (·.toNat?) with
              | [some k] => .part (.same name) k
              | _ => .fresh
        | _ => .fresh

/-- The values on the right of an assignment to several names or of a tuple. -/
private partial def values (raw : Syntax) : List Syntax :=
  if raw.isAtom then []
  else if raw.getKind == nullKind || raw.getKind == groupKind then raw.getArgs.toList.flatMap values
  else [raw]

private def assignedValue (runtime : List Name) (raw : Syntax) (targets : Nat) (equal : Nat) : Value :=
  let right := raw.getArgs.toList.drop (equal + 1)
  let parts := right.flatMap values
  let called := right.any fun arg => (atomText arg).startsWith "tl."
  if called then
    if right.any (atomText · == "tl.broadcast(") then
      .tuple (parts.zipIdx.map fun (part, i) => (valueOf runtime part).cast s!"operand {i} of {text raw}")
    else .fresh
  else match parts with
    | [value] => if targets == 1 && right.any (atomText · == ",") then .tuple [valueOf runtime value] else valueOf runtime value
    | [] => .fresh
    | parts => .tuple (parts.map (valueOf runtime))

private partial def typeOf (runtime : List Name) (raw : Syntax) : TypeOf :=
  if raw.getKind == choiceKind then typeOf runtime raw[0]
  else if raw.isIdent then
    let name := raw.getId.eraseMacroScopes
    if name.isAtomic then .variable name else .unknown
  else if raw.isAtom then
    let word := atomText raw
    if word.toNat?.any (· < 2 ^ 31) then .number "tl.int32"
    else if word.front.isDigit && word.contains '.' && word.all (fun c => c.isDigit || c == '.') then .number "tl.float32"
    else .unknown
  else
    let args := raw.getArgs
    let head := atomText raw[0]
    let middle := atomText raw[1]
    let words := spelled raw
    -- The call itself, without a method after it.
    let call := atomText args.back! == ")" && !args.any (atomText · == ".")
    let cast := (middle == "(" && raw[0].isIdent && [`to, `bitcast].any fun method =>
        raw[0].getId.eraseMacroScopes.isStr && raw[0].getId.eraseMacroScopes.componentsRev.head? == some method) ||
      (args.toList.zip (args.toList.drop 1)).any fun (dot, method) =>
        atomText dot == "." && ["to", "bitcast"].contains (atomText method)
    if args.size == 1 then typeOf runtime raw[0]
    else if cast || ["tl.cast(", "tl.bitcast("].contains head then ((castTarget? words).map .named).getD .unknown
    else if head == "(" && args.size == 3 then typeOf runtime raw[1]
    else if ["+", "-", "~"].contains head && args.size == 2 then
      if isStatic runtime raw[1] then .signed (typeOf runtime raw[1]) else typeOf runtime raw[1]
    -- These make a tensor of a number first.
    else if ["tl.abs(", "tl.to_tensor("].contains head && args.size == 3 then
      match typeOf runtime raw[1] with
      | .number type => .named type
      | type => type
    else if ["tl.exp(", "tl.log(", "tl.sqrt(", "tl.rsqrt("].contains head && args.size == 3 then typeOf runtime raw[1]
    else if call && (head == "tl.program_id(" || head == "tl.num_programs(") then
      .named "tl.int32"
    else if call && (head == "tl.load(" || head.startsWith "tl.atomic_") then
      .element (typeOf runtime raw[1])
    else if call && ["tl.sum(", "tl.max(", "tl.min("].contains head &&
        !["dtype", "return_indices"].any words.contains then
      .reduction (head == "tl.sum(") (typeOf runtime raw[1])
    else if ["tl.maximum(", "tl.minimum("].contains head && args.size == 5 then .binary "maximum" (typeOf runtime raw[1]) (typeOf runtime raw[3])
    else if head == "tl.where(" && args.size == 7 then .binary "where" (typeOf runtime raw[3]) (typeOf runtime raw[5])
    else if let `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) := (⟨raw⟩ : TSyntax `tritonExpr) then
      .oneOf (typeOf runtime a.raw) (typeOf runtime b.raw)
    else if args.size != 3 then .unknown
    else if ["+", "-", "*", "//", "%", "&", "|", "^", "<<", ">>", "/"].contains middle then .binary middle (typeOf runtime raw[0]) (typeOf runtime raw[2])
    else if ["<", "<=", ">", ">=", "==", "!="].contains middle then .named "tl.bool"
    else .unknown

/-- The types of the values that an assignment gives to its targets. -/
private def assignedTypes (runtime : List Name) (raw : Syntax) (targets : List Name) (equal : Nat) (operator : String) : List TypeOf :=
  let right := raw.getArgs.toList.drop (equal + 1)
  match targets, right with
  | [target], [value] =>
      [if operator == "" then typeOf runtime value else .binary operator (.variable target) (typeOf runtime value)]
  | _, _ =>
      let parts := right.flatMap values
      if operator == "" && parts.length == targets.length && !right.any (fun arg => (atomText arg).startsWith "tl.") then
        parts.map (typeOf runtime)
      else targets.map fun _ => .unknown

/-- The type of the index of a `range` loop. A start or step that is not written
is an int32 number, and the keywords of `tl.range` are no bounds. -/
private def indexType (runtime : List Name) (raw : Syntax) : TypeOf :=
  if !["range(", "tl.range("].contains (atomText (raw.getArg 3)) then .unknown else
    let bounds := (raw.getArgs.toList.drop 4 |>.takeWhile (atomText · != ")") |>.flatMap values).filter fun bound =>
      (bound.getKind.toString.splitOn "RangeKwarg").length == 1
    .index (bounds.map (typeOf runtime) ++ (if bounds.length < 3 then [.number "tl.int32"] else []))

private structure Reading where
  next : Nat := 0
  runtime : List Name
  /-- The parameters and results of helper functions still to be bound. -/
  boundary : List Name

private partial def targetNames (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes]
  else if raw.isAtom then (if atomText raw == "_" then [`_] else [])
  else raw.getArgs.toList.flatMap targetNames

private partial def steps (statements : List Syntax) : StateT Reading MacroM (List Step) := do
  let mut out := []
  for st in statements do
    let inner := suites st
    if inner.isEmpty then
      let args := st.getArgs
      if SourceBinding.isConstexprAnnotation st then continue
      let some (equal, operator) := assignment? args | continue
      let targets := (args.toList.take equal).flatMap targetNames
      let state ← get
      let bound := targets.any state.boundary.contains
      let value := if operator != "" || bound then .fresh else assignedValue state.runtime st targets.length equal
      set {state with runtime := targets ++ state.runtime, boundary := state.boundary.filter (!targets.contains ·)}
      out := .assign targets value (assignedTypes state.runtime st targets equal operator) :: out
    else if isStaticRange st then
      let some index := loopIndex? st | continue
      let known? ← match RangeForms.staticLoop? st with
        | some (_, [], _) | none => pure none
        | some (_, bounds, _) => RangeForms.staticValues? bounds
      modify fun state => {state with runtime := state.runtime.filter (· != index)}
      let body ← steps inner.flatten
      out := .unrolled index known? body :: out
    else if atomText (st.getArg 0) == "if" then
      let (conditions, last) := branches st
      let before := (← get).runtime
      let static := conditions.all (isStatic before ·.1)
      let mut paths := []
      for (condition, suite) in conditions do paths := paths ++ [(condition, ← steps suite)]
      let last ← steps last
      out := .branch static paths last :: out
    else
      let id := (← get).next
      modify fun state => {state with next := id + 1}
      let index := loopIndex? st
      let runtime := (← get).runtime
      modify fun state => {state with runtime := index.toList ++ state.runtime}
      let body ← steps inner.flatten
      out := .loop id index (indexType runtime st) body :: out
  return out.reverse

/-! ### The types of the variables -/

/-- What is known of a type: nothing yet, one type, or that the text does not
say it. -/
private inductive Known where
  | nothing
  | number (type : String)
  | exactly (type : String)
  | unclear
  deriving BEq, Inhabited

/-- `*tl.int32` is a pointer. -/
private def isPointerType (type : String) : Bool := type.startsWith "*"

private def isBoolType (type : String) : Bool := type == "tl.bool" || type == "tl.int1"

/-- The type of `a op b` for operands of these types (`computation_type_impl`).
`number` says that `b` is a number of Python. -/
private def promoted (operator : String) (a b : String) (number : Bool) : Known :=
  let floating (type : String) := (type.splitOn "float").length > 1
  let half (type : String) := type == "tl.float16" || type == "tl.bfloat16"
  let unsigned (type : String) := type.startsWith "tl.uint"
  let width (type : String) := ((String.ofList (type.toList.filter (·.isDigit))).toNat?).getD 0
  let divides := ["/", "//", "%"].contains operator
  if ["where", "maximum"].contains operator && a == b && !number then .exactly a
  else if isBoolType a || isBoolType b then .unclear
  else if ["&", "|", "^", "<<", ">>"].contains operator && (floating a || floating b) then .unclear
  else if operator == "/" && !floating a && !floating b then .exactly "tl.float32"
  else if number && (floating a || !floating b) then .exactly (if divides && half a then "tl.float32" else a)
  else if a == "tl.float64" || b == "tl.float64" then .exactly "tl.float64"
  else if a == "tl.float32" || b == "tl.float32" then .exactly "tl.float32"
  else if a == "tl.float16" || b == "tl.float16" then .exactly (if divides then "tl.float32" else "tl.float16")
  else if a == "tl.bfloat16" || b == "tl.bfloat16" then
    .exactly (if a == b && !divides then "tl.bfloat16" else "tl.float32")
  else if unsigned a == unsigned b then .exactly (if width a > width b then a else b)
  else if unsigned a then .exactly (if width a ≥ width b then a else b)
  else .exactly (if width b ≥ width a then b else a)

private partial def Known.of (types : List (Name × Known)) : TypeOf → Known
  | .unknown => .unclear
  | .named type => .exactly type
  | .number type => .number type
  | .variable name => (types.lookup name).getD .unclear
  | .signed operand => match Known.of types operand with
      | .exactly type => if isBoolType type then .number "tl.int32" else .exactly type
      | known => known
  | .element address => match Known.of types address with
      | .exactly type => if isPointerType type then .exactly (type.drop 1).toString else .unclear
      | .number _ => .unclear
      | known => known
  | .reduction sum operand => match Known.of types operand with
      | .exactly type =>
          if ["tl.int32", "tl.int64", "tl.uint32", "tl.uint64", "tl.float32", "tl.float64"].contains type then .exactly type
          else if sum && ["tl.int8", "tl.int16"].contains type then .exactly "tl.int32"
          else if sum && ["tl.uint8", "tl.uint16"].contains type then .exactly "tl.uint32"
          else .unclear
      | .nothing => .nothing
      | _ => .unclear
  | .binary operator a b =>
      let (a, b) := (Known.of types a, Known.of types b)
      let pointer : Known → Bool
        | .exactly type => isPointerType type
        | _ => Bool.false
      if a == .nothing || b == .nothing then .nothing
      else if pointer a then (if ["+", "-"].contains operator && !pointer b then a else .unclear)
      else if pointer b then (if operator == "+" then b else .unclear)
      else match a, b with
        | .exactly a, .exactly b => promoted operator a b Bool.false
        | .exactly type, .number other | .number other, .exactly type => promoted operator type other (operator != "maximum")
        | .number a, .number b => if ["where", "maximum"].contains operator then promoted operator a b Bool.false else .unclear
        | _, _ => .unclear
  | .index bounds =>
      let types := bounds.map fun bound => match Known.of types bound with
        | .number type => .exactly type
        | known => known
      match types with
      | [] => .unclear
      | first :: rest => rest.foldl (init := first) fun
          | .exactly a, .exactly b => if [a, b].any fun type => (type.splitOn "int").length == 1 then .unclear
              else promoted "+" a b Bool.false
          | .nothing, _ | _, .nothing => .nothing
          | _, _ => .unclear
  | .oneOf a b =>
      let (a, b) := (Known.of types a, Known.of types b)
      if a == .nothing || a == b then b else if b == .nothing then a else .unclear

private partial def assignedIn (steps : List Step) : List (Name × TypeOf) :=
  steps.flatMap fun step => match step with
    | .assign targets _ types => targets.zip types
    | .branch _ conditions last => (conditions.flatMap fun (_, suite) => assignedIn suite) ++ assignedIn last
    | .loop _ index type body => (index.toList.map (·, type)) ++ assignedIn body
    | .unrolled index _ body => (index, .unknown) :: assignedIn body

/-- The type of each variable that every assignment gives the same one.
`numbers` are the numbers that the kernel reads by a name. -/
private partial def variableTypes (start : List (Name × Option String)) (numbers : List (Name × String))
    (steps : List Step) : List (Name × String) :=
  let assigned := assignedIn steps
  let names := (start.map (·.1) ++ assigned.map (·.1)).eraseDups
  let join (a b : Known) : Known :=
    let b := match b with
      | .number type => .exactly type
      | b => b
    if a == .nothing then b else if b == .nothing || a == b then a else .unclear
  let first (name : Name) : Known := (start.filter (·.1 == name)).foldl (init := .nothing) fun known (_, type?) =>
    join known ((type?.map .exactly).getD .unclear)
  let initial := names.map (fun name => (name, first name)) ++ numbers.map fun (name, type) => (name, .number type)
  let rec go (types : List (Name × Known)) : List (Name × Known) :=
    let next := assigned.foldl (init := types) fun next (name, type) =>
      let type := Known.of types type
      next.map fun entry => if entry.1 == name then (name, join entry.2 type) else entry
    if next == types then types else go next
  (go initial).filterMap fun
    | (name, .exactly type) => some (name, type)
    | _ => none

/-! ### Which names matter -/

private partial def namesOf : Value → List Name
  | .same name => [name]
  | .fresh => []
  | .tuple parts => parts.flatMap namesOf
  | .part value _ | .either value _ | .absolute value _ => namesOf value
  | .choice _ yes no => namesOf yes ++ namesOf no

/-- The names in assignments that copy an object, and whether a run-time loop
holds such an assignment. -/
private partial def copied (inLoop : Bool) (steps : List Step) : List Name × Bool :=
  steps.foldl (init := ([], Bool.false)) fun (names, found) step =>
    let (more, here) := match step with
      | .assign targets value _ =>
          let sources := namesOf value
          if sources.isEmpty then ([], Bool.false) else (targets ++ sources, inLoop)
      | .branch _ conditions last =>
          (conditions.map (·.2) ++ [last]).foldl (init := ([], Bool.false)) fun (names, found) suite =>
            let (more, here) := copied inLoop suite
            (more ++ names, here || found)
      | .loop _ _ _ body => copied Bool.true body
      | .unrolled _ _ body => copied inLoop body
    (more ++ names, here || found)

/-- The steps without the assignments that no copy has to do with. -/
private partial def relevant (names : List Name) (steps : List Step) : List Step :=
  steps.filterMap fun step => match step with
    | .assign targets _ _ => if targets.any names.contains then some step else none
    | .branch static conditions last =>
        let conditions := conditions.map fun (condition, suite) => (condition, relevant names suite)
        let last := relevant names last
        if conditions.all (·.2.isEmpty) && last.isEmpty then none else some (.branch static conditions last)
    | .loop id index type body =>
        let body := relevant names body
        if body.isEmpty then none else some (.loop id index type body)
    | .unrolled index values body =>
        let body := relevant names body
        if body.isEmpty then none else some (.unrolled index values body)

/-! ### The visit -/

private inductive Object where
  | number
  /-- A tensor or a pointer with a number for its type. -/
  | one (id type : Nat)
  | tuple (parts : List Object)
  deriving BEq, Inhabited

private abbrev Scope := List (Name × Object)

private structure Visit where
  /-- The types of the variables that the text says. -/
  types : List (Name × String)
  next : Nat := 0
  /-- What was assumed of casts and conditions. -/
  facts : List (String × Bool)
  /-- Types that are known to differ. -/
  distinct : List (Nat × Nat) := []
  /-- Types that a cast has named. -/
  named : List (Nat × String) := []
  /-- For each visit of a loop, the variables that it drops with a new value
  and those that it carries. -/
  loops : List (Nat × List Name × List Name) := []

/-- Why a visit stops. -/
private inductive Stop where
  /-- `facts` does not answer this question. -/
  | question (text : String)
  /-- Triton rejects the kernel in this case. -/
  | rejected

private abbrev VisitM := ExceptT Stop (StateT Visit MacroM)

private def number : VisitM Nat := do
  let id := (← get).next
  modify fun visit => {visit with next := id + 1}
  return id

private def new : VisitM Object := return .one (← number) (← number)

/-- A new object of the same type. -/
private partial def newLike : Object → VisitM Object
  | .number => return .number
  | .one _ type => return .one (← number) type
  | .tuple parts => return .tuple (← parts.mapM newLike)

/-- A new object of another type. -/
private partial def converted : Object → VisitM Object
  | .number => return .number
  | .one _ type => do
      let other ← number
      modify fun visit => {visit with distinct := (type, other) :: visit.distinct}
      return .one (← number) other
  | .tuple parts => return .tuple (← parts.mapM converted)

/-- Triton rejects a variable that changes its type in a loop or in one path of
an `if`. -/
private partial def sameType (a b : Object) : VisitM Unit := do
  match a, b with
  | .one _ a, .one _ b =>
      let distinct := (← get).distinct
      if distinct.contains (a, b) || distinct.contains (b, a) then throw .rejected
  | .tuple a, .tuple b => for (a, b) in a.zip b do sameType a b
  | _, _ => return ()

private def ask (question : String) : VisitM Bool := do
  match (← get).facts.lookup question with
  | some answer => return answer
  | none => throw (.question question)

/-- Note the type of an object that the variable `name` gets. -/
private def note (name : Name) (object : Object) : VisitM Unit := do
  let .one _ type := object | return
  let some known := (← get).types.lookup name | return
  unless (← get).named.any (·.1 == type) do
    modify fun visit => {visit with named := (type, known) :: visit.named}

private def typeName? (object : Object) : VisitM (Option String) := do
  let .one _ type := object | return none
  return (← get).named.lookup type

/-- The place of a statement: the values of the unrolled indices around it. -/
private abbrev Place := List (Name × Int)

private def holds (place : Place) (condition : Syntax) : VisitM Bool := do
  let mut condition := condition
  for (index, value) in place do condition ← RangeForms.replaceIndex index value condition
  match literalTruth? ⟨← foldPythonLiterals condition⟩ with
  | some known => return known
  | none => ask s!"if {text condition}"

private partial def objectOf (place : Place) (scope : Scope) : Value → VisitM Object
  | .same name => return (scope.lookup name).getD .number
  | .fresh => new
  | .tuple parts => return .tuple (← parts.mapM (objectOf place scope))
  | .part value index => do
      match ← objectOf place scope value with
      | .tuple parts => return parts.getD index .number
      | _ => new
  | .either value text => do
      let object ← objectOf place scope value
      if object == .number then return .number
      let target? := castTarget? (text.splitOn " ")
      let known? := (← typeName? object).bind fun own => target?.map (own == ·)
      let kept ← match known? with
        | some known => pure known
        | none => ask s!"{text} at {place.map (·.2)}"
      let result ← if kept then pure object else converted object
      match result, target? with
      | .one _ type, some target => modify fun visit => {visit with named := (type, target) :: visit.named}
      | _, _ => pure ()
      return result
  | .absolute value text => do
      let object ← objectOf place scope value
      let unsigned ← match ← typeName? object with
        | some type => pure (type.startsWith "tl.uint" || isBoolType type)
        | none => ask s!"{text} at {place.map (·.2)}"
      if unsigned then return object else newLike object
  | .choice condition yes no => do
      if ← holds place condition then objectOf place scope yes else objectOf place scope no

/-- A number becomes a new tensor when a variable gets it. -/
private partial def held : Object → VisitM Object
  | .number => new
  | .tuple parts => return .tuple (← parts.mapM held)
  | object => return object

private def Scope.set (scope : Scope) (name : Name) (object : Object) : Scope :=
  if scope.any (·.1 == name) then scope.map fun entry => if entry.1 == name then (name, object) else entry
  else scope ++ [(name, object)]

/-- Which names have one object. -/
private def Scope.classes (scope : Scope) : List (List Name) :=
  scope.map fun (_, object) => (scope.filter (·.2 == object)).map (·.1)

mutual
/-- The scope after the steps, and the names they define. -/
private partial def visit (dry : Bool) (place : Place) (steps : List Step) (scope : Scope) :
    VisitM (Scope × List Name) := do
  let mut scope := scope
  let mut defined := []
  for step in steps do
    let (next, more) ← visitStep dry place step scope
    scope := next
    defined := more ++ defined
  return (scope, defined)

private partial def visitStep (dry : Bool) (place : Place) (step : Step) (scope : Scope) :
    VisitM (Scope × List Name) := do
  match step with
  | .assign targets value _ =>
      let object ← held (← objectOf place scope value)
      match targets, object with
      | [name], .one .. => note name object
      | _, .tuple parts => for (name, part) in targets.zip parts do note name part
      | _, _ => pure ()
      match targets, object with
      | [name], _ => return (scope.set name object, [name])
      | _, .tuple parts =>
          return ((targets.zip parts).foldl (fun scope (name, part) => scope.set name part) scope, targets)
      | _, _ =>
          let mut scope := scope
          for name in targets do scope := scope.set name (← new)
          return (scope, targets)
  | .branch Bool.true conditions last =>
      for (condition, suite) in conditions do
        if ← holds place condition then return ← visit dry place suite scope
      visit dry place last scope
  | .branch Bool.false conditions last =>
      -- `elif` is an `if` in the `else` path.
      match conditions with
      | [] => visit dry place last scope
      | (_, suite) :: rest =>
          let (first, firstDefined) ← visit dry place suite scope
          let (second, secondDefined) ← visitStep dry place (.branch Bool.false rest last) scope
          let mut out := scope
          let mut defined := []
          for (name, _) in scope do
            let a := (first.lookup name).getD .number
            let b := (second.lookup name).getD .number
            sameType a b
            if a != b || (firstDefined.contains name && secondDefined.contains name) then
              out := out.set name (← newLike a)
              defined := name :: defined
          for name in firstDefined.eraseDups do
            if secondDefined.contains name && !scope.any (·.1 == name) then
              out := out.set name (← newLike ((first.lookup name).getD .number))
              defined := name :: defined
          return (out, defined)
  | .loop id index _ body =>
      let mut entry := scope
      for name in index.toList do
        let object ← new
        note name object
        entry := entry.set name object
      let (after, _) ← visit Bool.true place body entry
      for (name, object) in entry do
        unless index == some name do sameType object ((after.lookup name).getD object)
      let changed := entry.filter fun (name, object) => index != some name && after.lookup name != some object
      let mut start := entry
      for (name, object) in changed do start := start.set name (← newLike object)
      let (final, _) ← visit dry place body start
      let lost := entry.filter fun (name, object) =>
        index != some name && !changed.any (·.1 == name) && final.lookup name != some object
      unless dry do
        modify fun visit => {visit with loops := (id, lost.map (·.1), changed.map (·.1)) :: visit.loops}
      let mut out := entry
      for (name, object) in changed do out := out.set name (← newLike object)
      return (out, index.toList ++ changed.map (·.1))
  | .unrolled index known body =>
      let mut scope := scope
      let mut defined := []
      match known with
      | some known =>
          for value in known do
            scope := scope.filter (·.1 != index)
            let (next, more) ← visit dry ((index, value) :: place) body scope
            scope := next
            defined := more ++ defined
      | none =>
          -- The visit depends on which names have one object only, so nothing
          -- new comes after two iterations that leave the same.
          let mut before := []
          let mut count : Int := 0
          while count ≤ RangeForms.maxIterations do
            let classes := scope.classes
            if count > 0 && classes == before then break
            before := classes
            unless ← ask s!"iteration {count} of {index} at {place.map (·.2)}" do break
            scope := scope.filter (·.1 != index)
            let (next, more) ← visit dry ((`_, count) :: place) body scope
            scope := next
            defined := more ++ defined
            count := count + 1
      return (scope, defined)
end

/-- The most combinations of casts and conditions that are followed. -/
private def maxCases : Nat := 1024

/-- What the loops drop and carry, for every answer to the questions that the
text leaves open. -/
private def verdicts (types : List (Name × String)) (steps : List Step) (scope : Scope) :
    MacroM (Option (List (Nat × List Name × List Name))) := do
  let mut pending := [[]]
  let mut out := []
  let mut count := 0
  while !pending.isEmpty do
    let facts :: rest := pending | break
    count := count + 1
    if count > maxCases then return none
    let named := scope.filterMap fun (name, object) => match object, types.lookup name with
      | .one _ type, some known => some (type, known)
      | _, _ => none
    let (result, final) ← (visit Bool.false [] steps scope).run {types, next := 2 * scope.length, facts, named}
    match result with
    | .error .rejected => pending := rest
    | .error (.question question) => pending := ((question, Bool.true) :: facts) :: ((question, Bool.false) :: facts) :: rest
    | .ok _ =>
        out := final.loops ++ out
        pending := rest
  return some out

/-! ### The statements that restore a variable -/

private partial def restore (lost : List (Nat × List Name)) (statements : List Syntax) :
    StateT Nat MacroM (List Syntax) := do
  let mut out := []
  for st in statements do
    if (suites st).isEmpty then out := out ++ [st]; continue
    let isLoop := atomText (st.getArg 0) != "if" && !isStaticRange st
    let id ← get
    if isLoop then set (id + 1)
    let names := if isLoop then (lost.lookup id).getD [] else []
    let args := st.getArgs
    let mut inner := args
    let copy (name : Name) := mkIdent (Name.mkSimple s!"{RangeForms.loopEntryPrefix}{id}_{name}")
    for i in [0:args.size] do
      if SourceBinding.isSuite args i then
        let mut body ← restore lost args[i]!.getArgs.toList
        for name in names do
          let (variable', first) := (mkIdent name, copy name)
          body := body ++ [(← withRef st `(tritonStmt| $variable':ident = $first:ident)).raw]
        inner := inner.set! i (args[i]!.setArgs body.toArray)
    for name in names do
      let (variable', first) := (mkIdent name, copy name)
      out := out ++ [(← withRef st `(tritonStmt| $first:ident = $variable':ident)).raw]
    out := out ++ [st.setArgs inner]
  return out

/-- The loops of the body in the order of `steps`. -/
private partial def loops (statements : List Syntax) : List Syntax :=
  statements.flatMap fun st =>
    let inner := (suites st).flatMap loops
    if (suites st).isEmpty || atomText (st.getArg 0) == "if" || isStaticRange st then inner else st :: inner

private partial def identifiers (raw : Syntax) : List Name :=
  if raw.isIdent then [raw.getId.eraseMacroScopes] else raw.getArgs.toList.flatMap identifiers

private partial def annotated (raw : Syntax) : List Name :=
  if SourceBinding.isConstexprAnnotation raw then identifiers raw[0] else raw.getArgs.toList.flatMap annotated

/-- The numbers of the surrounding definition that the body reads, with the
type of the tensor that Triton makes of each. -/
private def outerNumbers (bound : List Name) (statements : List Syntax) : TermElabM (List (Name × String)) := do
  let own := bound ++ statements.flatMap annotated
  let mut out := []
  for name in ((statements.flatMap identifiers).filter (!own.contains ·)).eraseDups do
    let some declaration := (← getLCtx).findFromUserName? name | continue
    let type ← Meta.whnfR (← instantiateMVars declaration.type)
    if type.isConstOf ``Nat || type.isConstOf ``Int then out := (name, "tl.int32") :: out
  return out

/-- The type `fp32` of a signature as a body writes it, `tl.float32`. -/
def signatureType? (type : String) : Option String :=
  if castTypes.contains type then some type else
  [("fp16", "tl.float16"), ("bf16", "tl.bfloat16"), ("fp32", "tl.float32"), ("fp64", "tl.float64"),
    ("i8", "tl.int8"), ("i16", "tl.int16"), ("i32", "tl.int32"), ("i64", "tl.int64"),
    ("u8", "tl.uint8"), ("u16", "tl.uint16"), ("u32", "tl.uint32"), ("u64", "tl.uint64")].lookup type

/-- The body with the statements that restore what its loops drop. `start` are
the variables that the kernel starts with and their types, `*tl.float32` for a
pointer. -/
def apply (start : List (Name × Option String)) (statements : List Syntax) : TermElabM (List Syntax) := do
  let runtime := start.map (·.1)
  let boundary := ((veritile.helperBoundary.get (← getOptions)).splitOn " ").filter (· != "")
  let (read, _) ← liftMacroM <| (steps statements).run {runtime, boundary := boundary.map Name.mkSimple}
  let (names, found) := copied Bool.false read
  unless found do return statements
  let names := names.eraseDups
  let own := (runtime.filter names.contains).eraseDups
  let scope : Scope := own.zipIdx.map fun (name, id) => (name, .one (2 * id) (2 * id + 1))
  let numbers ← outerNumbers (runtime ++ (assignedIn read).map (·.1)) statements
  let some found ← liftMacroM <| verdicts (variableTypes start numbers read) (relevant names read) scope
    | throwError "a loop of this kernel assigns variables to each other, and whether Triton carries them depends on \
        too many casts and compile-time conditions to follow; assign computed values in the loop"
  let mut lost : List (Nat × List Name) := []
  for id in (found.map (·.1)).eraseDups do
    let visits := (found.filter (·.1 == id)).map (·.2)
    let dropped := (visits.flatMap (·.1)).eraseDups
    if let some name := dropped.find? fun name => visits.any (·.2.contains name) then
      throwErrorAt ((loops statements).getD id .missing) "Triton starts each iteration of this loop with the \
        first value of `{name}` when `{name}` and the variable that the body assigns to it are one object of its \
        compiler, and carries `{name}` otherwise; a cast, a compile-time condition or the iteration of an outer \
        `tl.static_range` loop decides that here, which the DSL does not read. Give `{name}` a value of its own before the loop, for example `{name} = {name} + 0`"
    lost := (id, dropped) :: lost
  if lost.all (·.2.isEmpty) then return statements
  let (out, _) ← liftMacroM <| (restore lost statements).run 0
  return out

end VeriTile.Triton.DSL.LoopCarries
