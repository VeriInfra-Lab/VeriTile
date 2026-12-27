import VeriTile.Triton.DSL.Expansion.PythonForms

/-! Where a block pointer can be read after control flow.

Triton 3.7.1 replaces a block pointer by its offsets in the pass
`TritonRewriteTensorPointer`, which stops on these uses:

* after a runtime `if` (or as a conditional expression), a pointer made on the
  first path. One made on the `else` path only compiles, and so does one that
  `tl.advance` moved on either path;
* after a runtime `if`, one of two pointers that both exist before it;
* a pointer that a `while` loop assigns and carries to its next iteration.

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

abbrev Origins := List (Name × Origin)

/-- Whether the choice between the values of two paths cannot be read. -/
def lost : Origin → Origin → Bool
  | .made, _ => Bool.true
  | .before a, .before b => a != b
  | _, _ => Bool.false

private def join (first second : Origin) : Origin :=
  if lost first second then .made else if first == second then first else .moved

private def Origins.of (origins : Origins) (name : Name) : Origin :=
  (origins.lookup name).getD (.before name)

private def word (raw : Syntax) : String := if raw.isAtom then raw.getAtomVal.trimAscii.toString else ""

/-- The origin of the value of `e`, which is a block pointer. -/
partial def origin (origins : Origins) (e : TSyntax `tritonExpr) : Origin :=
  match e with
  | `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) =>
      join (origin origins a) (origin origins b)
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
        (i.getId.eraseMacroScopes, origin origins e) :: origins
    | _ =>
        match suites with
        | [] => origins
        | first :: rest =>
            if args.any fun arg => (word arg).startsWith "tl.static_range" then first ++ origins
            else if ["if", "tl.if"].contains (word args[0]!) then
              let rest := if args.any (word · == "else") then rest else rest ++ [origins]
              written.map (fun name =>
                let value := (rest.dropLast.foldr (fun path value => join (path.of name) value)
                  ((rest.getLast?.getD origins).of name))
                (name, join (first.of name) value)) ++ origins
            else
              -- The value that a loop carries was assigned by an earlier iteration.
              written.map (fun name => (name, match first.of name with
                | .moved => .moved
                | .before other => if other == name then origins.of name else .made
                | .made => .made)) ++ origins

/-- The variables whose block pointer cannot be read after a runtime `if` with
these paths. A variable of another type may be among them. -/
def lostAfter (first second : List (TSyntax `tritonStmt)) : List Name :=
  let (first, second) := (first.map (·.raw), second.map (·.raw))
  let (atFirst, atSecond) := (walk [] first, walk [] second)
  ((first ++ second).flatMap PythonForms.writtenNames).eraseDups.filter fun name =>
    lost (atFirst.of name) (atSecond.of name)

end VeriTile.Triton.DSL.BlockPointers
