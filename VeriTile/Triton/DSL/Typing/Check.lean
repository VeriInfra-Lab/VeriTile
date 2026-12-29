import VeriTile.Triton.DSL.Typing.Walk

/-
The walk over the kernel that is being elaborated.

Here the names of the surrounding Lean context get their types: a number is a named
constant of the kernel, a region a pointer, and a `FloatDType` a dtype parameter.
`rejectKernel` gives the error of `Walk.kernelError?` at its place in the kernel. It
runs before the lowering and changes nothing.
-/

open Lean Meta Elab Term

namespace VeriTile.Triton.DSL.Walk
open Types View

/-- The error for a pointer whose element type nothing says. -/
def noElementType (name : String) : String :=
  s!"pointer `{name}` has no element type. Triton takes it from the call: declare it before the body, \
    `triton ({name} : *fp32) \{ … }`, or in the call signature"

/-- What a Lean value is for the kernel, or why it cannot be read. -/
private inductive Meaning where
  | slot (value : Family Slot)
  | unreadable (reason : String)

private def Meaning.of (type : TTy) : Meaning := .slot (.one (.held { type, constexpr := Bool.true }))

/-- A dtype for each value of the parameter. -/
private def eachDType (parameter : Name) (f : Elem → TTy) : Meaning :=
  let slot (d : FloatDType) : Family Slot := .one (.held { type := f (.ofFloatDType d), constexpr := Bool.true })
  .slot (.askDType parameter (slot .real) (slot .fp32) (slot .fp16) (slot .bf16) (slot .f8e4) (slot .f8e5))

private def floatDType? (e : Expr) : Option FloatDType :=
  [(``FloatDType.real, .real), (``FloatDType.fp32, .fp32), (``FloatDType.fp16, .fp16), (``FloatDType.bf16, .bf16),
    (``FloatDType.f8e4, .f8e4), (``FloatDType.f8e5, .f8e5)].findSome? fun (name, d) =>
      if e.isConstOf name then some d else none

private def nameOf (e : Expr) (text : String) : MetaM Name := do
  let .fvar id := e | return .mkSimple text
  return (← id.getDecl).userName

/-- A `FloatDType` that is known or a parameter. -/
private def dtypeMeaning (e : Expr) (text : String) (f : Elem → TTy) : MetaM Meaning := do
  let e ← whnf (← zetaReduce e)
  match floatDType? e with
  | some d => return .of (f (.ofFloatDType d))
  | none => return eachDType (← nameOf e text) f

/-- A pointer to a region, by the element type of the region. -/
private def pointerMeaning (type : Expr) (text : String) : MetaM Meaning := do
  let elem ← instantiateMVars type
  if elem.isAppOfArity ``FloatDType.toTileDType 1 then return ← dtypeMeaning elem.appArg! text .ptr
  match (← whnf elem).constName? with
  | some ``TileDType.fp32 => return .of (.ptr .fp32)
  | some ``TileDType.fp16 => return .of (.ptr .fp16)
  | some ``TileDType.bf16 => return .of (.ptr .bf16)
  | some ``TileDType.f8e4 => return .of (.ptr .fp8e4nv)
  | some ``TileDType.f8e5 => return .of (.ptr .fp8e5)
  | some ``TileDType.int | some ``TileDType.nat => return .of (.ptr .int32)
  | some ``TileDType.bool => return .of (.ptr .int1)
  | _ => return .unreadable (noElementType text)

/-- The number that a value is, if Lean computes it: for example one that `let` or
`def` gives a name. -/
private def integer? (kind : ConstantKind) (value : Expr) : MetaM (Option PyNum) := do
  let value ← whnf (← zetaReduce (← instantiateMVars value))
  match kind with
  | .bool =>
      if value.isConstOf ``Bool.true then return some (.bool (.known Bool.true))
      if value.isConstOf ``Bool.false then return some (.bool (.known Bool.false))
      return none
  | .natural => return (value.nat? <|> value.rawNatLit?).map fun n => .int (.known n)
  | .integer =>
      if value.isAppOfArity ``Int.ofNat 1 || value.isAppOfArity ``Int.negSucc 1 then
        let n ← whnf value.appArg!
        let some n := n.nat? <|> n.rawNatLit? | return none
        return some (.int (.known (if value.isAppOfArity ``Int.ofNat 1 then n else -(n + 1))))
      return value.int?.map fun n => .int (.known n)
  | _ => return none

private def meaning (value : Expr) (text : String) : MetaM Meaning := do
  let type ← whnfR (← instantiateMVars (← inferType value))
  let constant (kind : ConstantKind) : MetaM Meaning := do
    match ← (try integer? kind value catch _ => pure none) with
    | some n => return .of (.py n)
    | none => return .of (constantType kind text)
  match type.getAppFn.constName? with
  | some ``Nat => constant .natural
  | some ``Int => constant .integer
  | some ``Bool => constant .bool
  | some ``Real => return .of (constantType .float text)
  | some ``String => return .of (constantType .string text)
  | some ``FloatDType => dtypeMeaning value text .dtype
  | some ``Region => pointerMeaning type.appArg! text
  | _ => return .unreadable s!"`{text}` has the Lean type `{← ppExpr type}`; a constexpr has the type \
      `Nat`, `Int`, `ℝ` or `Bool`"

/-- The value of a term as it stands, or nothing if Lean has an error there. -/
private def valueOf? (term : Syntax) : TermElabM (Option Expr) :=
  try withoutModifyingState <| withoutErrToSorry do
    let value ← elabTerm term none
    synthesizeSyntheticMVarsNoPostponing
    let value ← instantiateMVars value
    return if value.hasMVar then none else some value
  catch _ => return none

private partial def names (stx : Syntax) (found : NameSet) : NameSet :=
  match stx with
  | .ident _ _ name _ => found.insert name
  | .node _ _ args => args.foldl (fun found arg => names arg found) found
  | _ => found

private partial def terms (stx : Syntax) (found : Std.HashMap String Syntax) : Std.HashMap String Syntax :=
  match (⟨stx⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| $($term:term)) => match leanValue term.raw with
      | .argument _ | .integerArgument _ => found
      | .constant .. | .untyped _ => found.insertIfNew (termText term) term
  | _ => stx.getArgs.foldl (fun found arg => terms arg found) found

/-- What the names of the Lean context are for the kernel. -/
private def readNames (statements : Array (TSyntax `tritonStmt)) :
    TermElabM (List (Name × Family Slot) × NameMap String) := do
  let context ← getLCtx
  let mut slots := []
  let mut unreadable := {}
  for name in (statements.foldl (fun found st => names st.raw found) {}).toList do
    for name in (if name.isAtomic then [name] else [name.getRoot, name]) do
      if slots.any (·.1 == name) || ["tl", "triton", "libdevice"].contains name.getRoot.toString then continue
      let value? ← match context.findFromUserName? name with
        | some decl => pure (if decl.isAuxDecl then none else some decl.toExpr)
        | none => if name.isAtomic && (← resolveGlobalName name).isEmpty then pure none else valueOf? (mkIdent name)
      let some value := value? | continue
      match ← meaning value (ErrorText.nameText name) with
      | .slot value => slots := (name, value) :: slots
      | .unreadable reason => unreadable := unreadable.insert name reason
  -- The grammar has words of its own for two dtype parameters.
  for (word, name) in [(`DTYPE, `dtype), (`OUT_DTYPE, `out_dtype)] do
    if let some decl := context.findFromUserName? name then
      if let .slot value ← meaning decl.toExpr (ErrorText.nameText word) then slots := (word, value) :: slots
  return (slots, unreadable)

/-- Throws the error of the kernel, if Triton rejects it for every value of its
constants. -/
def rejectKernel (statements : Array (TSyntax `tritonStmt)) : TermElabM Unit := do
  let (slots, unreadable) ← readNames statements
  let mut types := {}
  for (text, term) in (statements.foldl (fun found st => terms st.raw found) {}).toList do
    if let some value ← valueOf? term then
      types := types.insert text <| match ← meaning value text with
        | .slot slot => .ok slot
        | .unreadable reason => .error reason
  if let some failure := kernelError? { terms := types, unreadable } slots statements.toList then
    throwErrorAt failure.place "{failure.error.message}"

end VeriTile.Triton.DSL.Walk
