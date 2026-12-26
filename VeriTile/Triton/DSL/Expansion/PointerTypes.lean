import VeriTile.Triton.DSL.Expansion.DType
import Lean

/-! The element types of the pointers of a kernel. Triton takes them from the
call, so they stand outside the body: in a call signature, or in the header
`triton (X : *fp32) { … }`. This file reads the header, rejects a declaration
written among the statements, and rejects an access through a pointer that has
no element type. -/
namespace VeriTile.Triton.DSL
open Lean Elab Term Meta

/-- The Triton names of the element types, as `*fp32` spells them. -/
private def pointerElementNames : List (String × Name) :=
  [("i1", `tl.int1), ("i8", `tl.int8), ("i16", `tl.int16), ("i32", `tl.int32),
   ("i64", `tl.int64), ("u8", `tl.uint8), ("u16", `tl.uint16), ("u32", `tl.uint32),
   ("u64", `tl.uint64), ("fp16", `tl.float16), ("bf16", `tl.bfloat16), ("fp32", `tl.float32),
   ("fp64", `tl.float64), ("fp8e4nv", `tl.float8e4nv), ("fp8e5", `tl.float8e5)]

/-- The declarations the expansion reads, from the pointers of a header. -/
def pointerTypeStatements (pointers : Array (TSyntax ``tritonPointer)) :
    MacroM (Array (TSyntax `tritonStmt)) := do
  let mut names : List Name := []
  let mut declarations := #[]
  for pointer in pointers do
    let name : Ident := ⟨pointer.raw[0]⟩
    if names.contains name.getId then
      Macro.throwErrorAt name s!"pointer `{name.getId.eraseMacroScopes}` is declared twice"
    names := name.getId :: names
    let written := pointer.raw[3]
    let element := if written.isIdent then written else written[0]
    let mut dtype : TSyntax `tritonDType := ⟨written⟩
    if element.isIdent then
      let text := element.getId.eraseMacroScopes.toString
      let some full := pointerElementNames.lookup text
        | Macro.throwErrorAt element ("`*" ++ text ++ "` is not a pointer type the DSL knows; the element types are " ++
            ", ".intercalate (pointerElementNames.map Prod.fst))
      let some known ← dtypeSyntaxOfName? full | Macro.throwUnsupported
      dtype := known
    declarations := declarations.push (← `(tritonStmt| tl.region $name:ident = $dtype:tritonDType))
  return declarations

/-- `$(X)` for a pointer with a declared type is the pointer `X`: the name
carries the type, and every later pass reads it there. A type written inside
the parentheses would be a second one. -/
partial def namePointers (names : List Name) (raw : Syntax) : MacroM Syntax := do
  let rec pointer? (term : TSyntax `term) : MacroM (Option Ident) := do
    match term with
    | `($name:ident) => return if names.contains name.getId then some name else none
    | `(($inner:term)) => pointer? inner
    | `(($inner:term : $_:term)) =>
        if let some name ← pointer? inner then
          Macro.throwErrorAt term s!"pointer `{name.getId.eraseMacroScopes}` already has an element type; write its name"
        return none
    | _ => return none
  if let `(tritonExpr| $($term:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then
    if let some name ← pointer? term then
      return (← `(tritonExpr| $name:ident)).raw
    return raw
  match raw with
  | .node info kind args => return .node info kind (← args.mapM (namePointers names))
  | other => return other

macro_rules
  | `(triton ( $pointers:tritonPointer,* ) { $stmts:tritonStmt* }) => do
      let pointers := pointers.getElems
      let names := pointers.toList.map fun pointer => pointer.raw[0].getId
      let stmts ← stmts.mapM fun st => return (⟨← namePointers names st.raw⟩ : TSyntax `tritonStmt)
      let body := (← pointerTypeStatements pointers) ++ stmts
      `(triton { $body* })

/-- Pointer types come with the call. A declaration written among the
statements would be a line that Triton source does not have. -/
partial def rejectWrittenPointerTypes (raw : Syntax) : TermElabM Unit := do
  if let `(tritonStmt| tl.region $_:ident = $_:tritonDType $[, $_:ident = $_:tritonDType]*) := raw then
    if raw.getHeadInfo matches .original .. then
      throwErrorAt raw "Triton has no `tl.region`: a pointer's element type comes from the call. \
        Declare it before the body, `triton (X : *fp32) \{ … }`, or in the call signature"
  for arg in raw.getArgs do rejectWrittenPointerTypes arg

/-- The pointers whose element types the lowerings passed in. -/
partial def declaredPointerNames (raw : Syntax) : List Ident :=
  match (⟨raw⟩ : TSyntax `tritonStmt) with
  | `(tritonStmt| tl.region $i:ident = $_:tritonDType $[, $is:ident = $_:tritonDType]*) => i :: is.toList
  | _ => raw.getArgs.toList.flatMap declaredPointerNames

/-- The memory region an operation of the elaborated kernel starts from: its
argument of type `Region _`. -/
private def accessedRegion? (e : Expr) : MetaM (Option Expr) := do
  let .const operation _ := e.getAppFn | return none
  unless [``Op.ptrBase, ``Op.makeBlockPtr, ``Op.makeBlockPtrDyn, ``Op.makeBlockPtrDynOffsets,
      ``Op.makeBlockPtrDynMetadata, ``MemAccess.region].contains operation do return none
  for arg in e.getAppArgs do
    if (← whnf (← inferType arg)).isAppOfArity ``Region 1 then return some arg
  return none

private partial def castSource (region : Expr) : Expr :=
  if region.isAppOfArity ``Region.cast 3 then castSource region.appArg! else region

/-- Every memory operation of the elaborated kernel starts from a pointer with
an element type: one declared for this body, or a Lean parameter
`X : Region .fp32`. A bare `X : RegionName` states no type, and there is no
type to assume: Triton always has the one the call passes. The check reads the
elaborated operations, so no spelling of an access is outside it. -/
def requirePointerTypes (stmts : Array (TSyntax `tritonStmt)) (kernel : Expr) :
    TermElabM Unit := do
  let mut declared : List Expr := []
  for name in stmts.toList.flatMap fun st => declaredPointerNames st.raw do
    declared := (← instantiateMVars (← elabTerm name none)) :: declared
  let seen ← IO.mkRef (#[] : Array Expr)
  Meta.forEachExpr kernel fun operation => do
    if let some region ← accessedRegion? operation then
      seen.modify fun acc => if acc.contains region then acc else acc.push region
  for region in ← seen.get do
    let region := castSource region
    if declared.contains region then continue
    let type ← whnf (← inferType region)
    unless type.isAppOfArity ``Region 1 do continue
    unless (← whnf type.appArg!).isConstOf ``TileDType.real do continue
    let context ← getLCtx
    let name := match region with
      | .fvar id => (context.find? id).map LocalDecl.userName
      | _ => none
    let position := (name.bind fun name =>
      (mkNullNode (stmts.map TSyntax.raw)).find? fun node => node.isIdent && node.getId == name).getD (← getRef)
    throwErrorAt position m!"pointer `{region}` has no element type. Triton takes it from the call: \
      declare it before the body, `triton ({region} : *fp32) \{ … }`, or in the call signature"

end VeriTile.Triton.DSL
