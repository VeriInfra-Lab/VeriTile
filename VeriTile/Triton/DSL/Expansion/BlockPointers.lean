import VeriTile.Triton.DSL.Expansion.PythonForms
import VeriTile.Triton.DSL.Expansion.Returns

/-! Where a block pointer can be read after control flow.

Triton 3.7.1 replaces a block pointer by its offsets in the pass
`TritonRewriteTensorPointer`, which stops on these uses:

* after a runtime `if` (or as a conditional expression), a pointer made on the
  first path. One made on the `else` path only compiles, and so does one that
  `tl.advance` moved on either path;
* after a runtime `if`, one of two pointers that both exist before it;
* a pointer that a `while` loop assigns and carries to its next iteration;
* a pointer that a `range` loop carries, when an iteration chooses as above
  between it and another one, or when it was such a choice before the loop.

A loop of the last two kinds compiles when nothing in it is of use: Triton
removes it (`usesLoop`).

An `if` with a `return` in it becomes a branch between blocks (`visit_if_top_level`),
and there the two pointers must be one: a pointer moved on one path only is lost
as well, and so is `q if c else q`. Where one of the paths returns, the other one alone decides the pointer,
but Triton keeps a choice between the two when that path ends with nothing: the
pointer is read only where a store or the assignment of the pointer stands on it
after the last `if` with a `return`, or at the end of the path of that `if` that
goes on (`endsWithStatement`).

A lost pointer is only wrong where it is read: a copy of it, and the pointer
`tl.advance` makes of it, are lost too.

The rules were read off by compiling each combination. -/

namespace VeriTile.Triton.DSL.BlockPointers
open Lean

/-- Where the value of a block pointer variable comes from, seen from the start
of a path. -/
inductive Origin where
  /-- The unchanged value that a variable has before the path. -/
  | before (name : Name)
  /-- Moved on the path, or chosen by control flow on it. -/
  | moved
  /-- Made on the path. -/
  | made
  deriving BEq, Inhabited

/-- The origins of the variables that a path assigns, and the value that a
variable has before it: two names of one block pointer have one value. With
`branches` the path belongs to an `if` that becomes a branch between blocks:
there a runtime choice between two names of one pointer is another value than
that pointer. `static` tells which conditions Triton decides itself. -/
structure Origins where
  assigned : List (Name × Origin) := []
  value : Name → Name := id
  branches : Bool := Bool.false
  static : TSyntax `tritonExpr → Bool := fun _ => Bool.false

/-- Whether the choice between the values of two paths cannot be read. -/
def lost : Origin → Origin → Bool
  | .made, _ => Bool.true
  | .before a, .before b => a != b
  | _, _ => Bool.false

private def join (first second : Origin) : Origin :=
  if lost first second then .made else if first == second then first else .moved

private def Origins.of (origins : Origins) (name : Name) : Origin :=
  (origins.assigned.lookup name).getD (.before (origins.value name))

/-- The origin of what a runtime condition chooses on both of its paths. -/
private def Origins.chosen (origins : Origins) (condition : Syntax) : Origin → Origin
  | .before name => if origins.branches && !origins.static ⟨condition⟩ then .moved else .before name
  | other => other

private def Origins.add (origins : Origins) (assigned : List (Name × Origin)) : Origins :=
  {origins with assigned := assigned ++ origins.assigned}

private def word (raw : Syntax) : String := if raw.isAtom then raw.getAtomVal.trimAscii.toString else ""

/-- The origin of the value of `e`, which is a block pointer. -/
partial def origin (origins : Origins) (e : TSyntax `tritonExpr) : Origin :=
  match e with
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      origins.chosen c (join (origin origins a) (origin origins b))
  | `(tritonExpr| ($e:tritonExpr)) => origin origins e
  | `(tritonExpr| $i:ident) => origins.of i.getId.eraseMacroScopes
  | _ =>
      match word (e.raw.getArg 0) with
      | "tl.make_block_ptr(" => .made
      | "tl.advance(" => if origin origins ⟨e.raw.getArg 1⟩ == .made then .made else .moved
      | _ => .moved

/-- The origins after the statements of a path. -/
private partial def walk (origins : Origins) (statements : List Syntax) : Origins :=
  statements.foldl (init := origins) fun origins st =>
    let args := st.getArgs
    let suites := (List.range args.size).filterMap fun i =>
      if i > 0 && word args[i-1]! == "{" then some (walk origins args[i]!.getArgs.toList) else none
    let written := (PythonForms.writtenNames st).eraseDups
    match (⟨st⟩ : TSyntax `tritonStmt) with
    | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) =>
        origins.add [(i.getId.eraseMacroScopes, origin origins e)]
    | _ =>
        match suites with
        | [] => origins
        | first :: rest =>
            if args.any fun arg => (word arg).startsWith "tl.static_range" then first
            else if ["if", "tl.if"].contains (word args[0]!) then
              let otherwise := args.any (word · == "else")
              let rest := if otherwise then rest else rest ++ [origins]
              origins.add <| written.map fun name =>
                let value := (rest.dropLast.foldr (fun path value => join (path.of name) value)
                  ((rest.getLast?.getD origins).of name))
                let value := join (first.of name) value
                (name, if otherwise then origins.chosen args[1]! value else value)
            else
              -- The value that a loop carries was assigned by an earlier iteration.
              origins.add <| written.map fun name => (name, match first.of name with
                | .moved => .moved
                | .before other => if other == origins.value name then origins.of name else .made
                | .made => .made)

/-- The variables whose block pointer cannot be read after a runtime `if` with
these paths, where `value` tells which variables are one pointer before it. A
variable of another type may be among them. -/
def lostAfter (value : Name → Name) (first second : List (TSyntax `tritonStmt)) : List Name :=
  let (first, second) := (first.map (·.raw), second.map (·.raw))
  let (atFirst, atSecond) := (walk {value} first, walk {value} second)
  ((first ++ second).flatMap PythonForms.writtenNames).eraseDups.filter fun name =>
    lost (atFirst.of name) (atSecond.of name)

private partial def storesOrAssigns (name : Name) (st : Syntax) : Bool :=
  (word (st.getArg 0)).startsWith "tl.store(" || (word (st.getArg 0)).startsWith "tl.atomic_" ||
    (match (⟨st⟩ : TSyntax `tritonStmt) with
      | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) =>
          i.getId.eraseMacroScopes == name && !e.raw[0].isIdent
      | _ => Bool.false) ||
    st.getArgs.any (storesOrAssigns name)

/-- Whether the part of a path that leads on, after its last `return`, has a
store or the assignment of the pointer `name`. -/
private partial def endsWithStatement (name : Name) (path : List (TSyntax `tritonStmt)) : MacroM Bool := do
  let after := (path.reverse.takeWhile fun st => !Returns.ends st.raw)
  if after.any (storesOrAssigns name ·.raw) then return Bool.true
  let some last := path.reverse.find? (Returns.ends ·.raw) | return Bool.false
  let some (_, yes, no) ← Returns.ifParts? last | return Bool.false
  if ← Returns.leaves yes then return ← endsWithStatement name no
  if ← Returns.leaves no then return ← endsWithStatement name yes
  return Bool.false

/-- `lostAfter` for an `if` with a `return` in it. `firstLeaves` and
`secondLeaves` tell which path never goes on after the `if`. -/
def lostAfterReturn (value : Name → Name) (static : TSyntax `tritonExpr → Bool)
    (first second : List (TSyntax `tritonStmt)) (firstLeaves secondLeaves : Bool) : MacroM (List Name) := do
  let (firstPath, secondPath) := (first, second)
  let (first, second) := (first.map (·.raw), second.map (·.raw))
  let (atFirst, atSecond) := (walk {value, branches := Bool.true, static} first,
    walk {value, branches := Bool.true, static} second)
  if firstLeaves && secondLeaves then return []
  ((first ++ second).flatMap PythonForms.writtenNames).eraseDups.filterM fun name => do
    let same := match atFirst.of name, atSecond.of name with
      | .before a, .before b => a == b
      | _, _ => Bool.false
    if same then return Bool.false
    if firstLeaves then return !(← endsWithStatement name secondPath)
    if secondLeaves then return !(← endsWithStatement name firstPath)
    return Bool.true

/-- The variables that hold a value made from a block pointer of `held` after
the statements, where the variables of `held` do before them. -/
private partial def madeFrom (held : List Name) (statements : List Syntax) : List Name :=
  statements.foldl (init := held) fun held st =>
    let args := st.getArgs
    let suites := (List.range args.size).filterMap fun i =>
      if i > 0 && word args[i-1]! == "{" then some (madeFrom held args[i]!.getArgs.toList) else none
    match (⟨st⟩ : TSyntax `tritonStmt) with
    | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) =>
        let name := i.getId.eraseMacroScopes
        let reads := (e.raw.find? fun node => node.isIdent && held.contains node.getId.eraseMacroScopes).isSome
        if reads then (name :: held).eraseDups else held.filter (· != name)
    | _ =>
        if suites.isEmpty then held else
        -- One of the suites runs, or none.
        let everyPath := ["if", "tl.if"].contains (word (args[0]?.getD .missing)) && args.any (word · == "else")
        ((if everyPath then [] else held) ++ suites.flatten).eraseDups

/-- Whether the block pointer `name` after an iteration of a loop is made from
one that the loop carries into the iteration. `value` is as for `lostAfter`:
an exchange of two names of one pointer changes nothing. -/
def carriedThrough (value : Name → Name) (pointers : List Name) (body : List (TSyntax `tritonStmt))
    (name : Name) : Bool :=
  pointers.any fun source =>
    (source == name || value source != value name) && (madeFrom [source] (body.map (·.raw))).contains name

/-- Whether Triton keeps a loop: its body has an effect, or a later statement
reads one of `results`, the variables other than block pointers that it carries. -/
def usesLoop (results : List Name) (body rest : List (TSyntax `tritonStmt)) : Bool :=
  let effect (node : Syntax) : Bool := node.isAtom &&
    ["tl.store", "tl.atomic_", "tl.debug_barrier", "tl.assume", "tl.device_assert", "tl.async_"].any
      fun start => (word node).startsWith start
  let descriptorWrite (node : Syntax) : Bool := node.isIdent && match node.getId.eraseMacroScopes with
    | .str (.str _ _) method => method == "store" || method == "scatter" || method.startsWith "atomic_"
    | _ => Bool.false
  body.any (fun st => (st.raw.find? fun node => effect node || descriptorWrite node).isSome) ||
    rest.any fun st => (st.raw.find? fun node =>
      node.isIdent && results.contains node.getId.eraseMacroScopes).isSome

/-- Whether `e` only copies, moves or chooses between block pointers. -/
partial def copies (e : TSyntax `tritonExpr) : Bool :=
  match e with
  | `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) => copies a && copies b
  | `(tritonExpr| ($e:tritonExpr)) => copies e
  | `(tritonExpr| $_:ident) => Bool.true
  | _ => match word (e.raw.getArg 0) with
      | "tl.make_block_ptr(" => Bool.true
      | "tl.advance(" => copies ⟨e.raw.getArg 1⟩
      | _ => Bool.false

/-- Whether the block pointer `e`, for which `copies` holds, is lost: it is made
of a lost variable, or a runtime condition chooses between two pointers. -/
partial def lostValue (value : Name → Name) (lostName : Name → Bool) (static : TSyntax `tritonExpr → Bool)
    (e : TSyntax `tritonExpr) : Bool :=
  let go := lostValue value lostName static
  match e with
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr)) =>
      go a || go b || (!static c && lost (origin {value} a) (origin {value} b))
  | `(tritonExpr| ($e:tritonExpr)) => go e
  | `(tritonExpr| $i:ident) => lostName i.getId.eraseMacroScopes
  | _ => word (e.raw.getArg 0) == "tl.advance(" && go ⟨e.raw.getArg 1⟩

/-- The entry that says which block pointer a variable holds: the number of the
binding that it is a copy of. -/
def copyKey (name : String) : String := "block pointer copy: " ++ name

/-- The block pointer that `name` holds: variables that are copies of one have
one value. -/
def pointerValue (env : Env) (name : Name) : Name := Id.run do
  let text := name.toString
  let mut rest := env
  repeat
    let entry :: after := rest | break
    if entry.1 == copyKey text then
      if let .dims [n] := entry.2.2.1 then return .num `pointer (n.raw.isNatLit?.getD 0)
    if entry.1 == text then return .num `pointer after.length
    rest := after
  return name

/-- Record at the head of `env`, whose newest binding is `name`, that it is a
copy of the pointer `value`. -/
def markCopy (name : String) (value : Name) (env : Env) : Env :=
  match value with
  | .num _ n => (copyKey name, .nat, .dims [⟨(Syntax.mkNumLit (toString n)).raw⟩], none) :: env
  | _ => env

end VeriTile.Triton.DSL.BlockPointers
