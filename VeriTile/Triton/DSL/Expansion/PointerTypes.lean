import VeriTile.Triton.DSL.Expansion.DType
import VeriTile.Triton.DSL.RawSourceText
import Lean

/-! The types of the arguments of a kernel. Triton takes them from the call, so
they stand outside the body: in a call signature, or in the header
`triton (X : *fp32, n : i64) { … }`. This file reads the header, rejects a
declaration written among the statements, and rejects an access through a
pointer that has no element type. -/
namespace VeriTile.Triton.DSL
open Lean Elab Term Meta

/-- The Triton names of the element types, as `*fp32` spells them. -/
private def pointerElementNames : List (String × Name) :=
  [("i1", `tl.int1), ("i8", `tl.int8), ("i16", `tl.int16), ("i32", `tl.int32),
   ("i64", `tl.int64), ("u8", `tl.uint8), ("u16", `tl.uint16), ("u32", `tl.uint32),
   ("u64", `tl.uint64), ("fp16", `tl.float16), ("bf16", `tl.bfloat16), ("fp32", `tl.float32),
   ("fp64", `tl.float64), ("fp8e4nv", `tl.float8e4nv), ("fp8e5", `tl.float8e5)]

/-- The scalar argument types whose value the launch supplies as a register. -/
private def scalarArgumentNames : List (String × Name) :=
  [("fp32", `tl.float32), ("fp64", `tl.float64), ("i64", `tl.int64)]

/-- The integer argument types whose value a header can give. -/
private def integerArgumentNames : List (String × Name) :=
  [("i32", `tl.int32), ("i64", `tl.int64), ("u32", `tl.uint32), ("u64", `tl.uint64)]

/-- Whether a header argument is a pointer (`X : *fp32`), not a scalar. -/
def isPointerArgument (argument : TSyntax ``tritonArgument) : Bool :=
  argument.raw[2].getNumArgs != 0

/-- The declarations the expansion reads, from the arguments of a header. -/
def argumentTypeStatements (arguments : Array (TSyntax ``tritonArgument)) :
    MacroM (Array (TSyntax `tritonStmt)) := do
  let mut names : List Name := []
  let mut declarations := #[]
  for argument in arguments do
    let name : Ident := ⟨argument.raw[0]⟩
    if names.contains name.getId then
      Macro.throwErrorAt name s!"argument `{name.getId.eraseMacroScopes}` is declared twice"
    names := name.getId :: names
    let written := argument.raw[3]
    if argument.raw[4].getNumArgs != 0 then
      let value : TSyntax `term := ⟨argument.raw[4][1]⟩
      let type := (written.reprint.getD "").trimAscii.toString
      let known := integerArgumentNames.lookup type
      let some full := if isPointerArgument argument then none else known
        | Macro.throwErrorAt written "a value in the header is for an integer argument of type i32, i64, u32 or u64"
      let some dtype ← dtypeSyntaxOfName? full | Macro.throwUnsupported
      let carrier := if type.startsWith "u" then mkCIdent ``Nat else mkCIdent ``Int
      declarations := declarations ++ #[← `(tritonStmt| $name:ident = $(($value : $carrier))),
        ← `(tritonStmt| tl.source_integer $name:ident = $dtype:tritonDType)]
      continue
    unless isPointerArgument argument do
      let some full := scalarArgumentNames.lookup (written.reprint.getD "").trimAscii.toString
        | Macro.throwErrorAt written "a scalar argument of the header has type fp32, fp64 or i64; \
            give an int32 or unsigned argument its value, `n : i32 := value`, or use a call signature"
      let some dtype ← dtypeSyntaxOfName? full | Macro.throwUnsupported
      declarations := declarations.push (← `(tritonStmt| tl.param $name:ident : $dtype:tritonDType))
      continue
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
  | `(triton ( $arguments:tritonArgument,* ) { $stmts:tritonStmt* }) => do
      let arguments := arguments.getElems
      let names := (arguments.toList.filter isPointerArgument).map fun pointer => pointer.raw[0].getId
      let stmts ← stmts.mapM fun st => return (⟨← namePointers names st.raw⟩ : TSyntax `tritonStmt)
      let body := (← argumentTypeStatements arguments) ++ stmts
      `(triton { $body* })

/-- Argument types and ports come with the call. A declaration written among
the statements would be a line that Triton source does not have. -/
partial def rejectWrittenDeclarations (raw : Syntax) : TermElabM Unit := do
  if raw.getHeadInfo matches .original .. then
    if let `(tritonStmt| tl.region $_:ident = $_:tritonDType $[, $_:ident = $_:tritonDType]*) := raw then
      throwErrorAt raw "Triton has no `tl.region`: a pointer's element type comes from the call. \
        Declare it before the body, `triton (X : *fp32) \{ … }`, or in the call signature"
    if let `(tritonStmt| tl.param $_:ident : $_:tritonDType) := raw then
      throwErrorAt raw "Triton has no `tl.param`: the type of a scalar argument comes from the call. \
        Declare it before the body, `triton (n : i64) \{ … }`, or in the call signature"
    if let `(tritonStmt| tl.ports inputs=[$_:term,*], outputs=[$_:term,*]) := raw then
      throwErrorAt raw "Triton has no `tl.ports`: state the ports outside the body, \
        `ComputeKernel.withPorts [X] [Y] <| triton (…) \{ … }`, or in the call signature"
  for arg in raw.getArgs do rejectWrittenDeclarations arg

/-- The lowerings write intermediate forms with names of their own. A kernel
that wrote one would be text that Triton does not accept. -/
partial def rejectInternalNames (raw : Syntax) : TermElabM Unit := do
  -- A Lean term is not Triton source.
  if let `(tritonExpr| $($_:term)) := (⟨raw⟩ : TSyntax `tritonExpr) then return
  if raw.isAtom && raw.getHeadInfo matches .original .. then
    if raw.getAtomVal == "true" then throwErrorAt raw "Triton source writes `True`, not `true`"
    if raw.getAtomVal == "false" then throwErrorAt raw "Triton source writes `False`, not `false`"
    if let some message := RawSourceText.internalName? raw.getAtomVal then
      throwErrorAt raw "{message}"
  for arg in raw.getArgs do rejectInternalNames arg

/-- Two forms that are Python but not Triton 3.7.1: a member of a number,
`(1.0).to(tl.float32)` (`'float' object has no attribute 'to'`), and the
assignment to an attribute, `x.y = 1`. -/
partial def rejectNumberMembers (raw : Syntax) : TermElabM Unit := do
  let args := raw.getArgs
  if args.size ≥ 3 && args[1]!.isAtom then
    let head := args[1]!.getAtomVal.trimAscii.toString
    if head == "." then
      let receiver : TSyntax `tritonExpr := ⟨args[0]!⟩
      if !receiver.raw.isIdent &&
          ((pythonConstant? receiver).isSome || boolLiteralSyntax [] receiver) then
        throwErrorAt raw "a Python number has no members in Triton; write tl.cast(x, dtype)"
    if args[0]!.isIdent && head.endsWith "=" && !args[0]!.getId.eraseMacroScopes.isAtomic then
      throwErrorAt args[0]! "Attribute assignment is not supported in Triton"
  for arg in args do rejectNumberMembers arg

/-- `a, b = tl.split(x)`: `x` is evaluated once, then its two halves are
bound. Triton evaluates `x` before it assigns either name. -/
partial def lowerSplitStatements (stmts : Array (TSyntax `tritonStmt)) :
    MacroM (Array (TSyntax `tritonStmt)) := do
  let rec names (raw : Syntax) : List Name :=
    if raw.isIdent then [raw.getId.eraseMacroScopes] else raw.getArgs.toList.flatMap names
  let used := stmts.toList.flatMap fun st => names st.raw
  let rec go (raw : Syntax) : StateT Nat MacroM (Array Syntax) := do
    if raw.getKind == ``tritonSplitTuple then
      let mut next ← get
      while used.contains (Name.mkSimple s!"__veritile_split_operand_{next}") do next := next + 1
      set (next + 1)
      let operand := mkIdent (Name.mkSimple s!"__veritile_split_operand_{next}")
      let value : TSyntax `tritonExpr := ⟨raw[5]⟩
      let mut out := #[(← `(tritonStmt| $operand:ident = $value:tritonExpr)).raw]
      for (position, half) in [(0, "0"), (2, "1")] do
        let target := raw[position]
        let target := if target.isIdent || target.isAtom then target else target[0]
        if target.isIdent then
          let target : Ident := ⟨target⟩
          let half : TSyntax `num := ⟨Syntax.mkNumLit half⟩
          out := out.push (← `(tritonStmt| $target:ident = tl.__split_part($operand:ident, $half:num))).raw
      return out
    match raw with
    | .node info kind args =>
        let mut out := #[]
        for arg in args do out := out ++ (← go arg)
        return #[.node info kind out]
    | other => return #[other]
  let (lowered, _) ← (stmts.mapM fun st => go st.raw).run 0
  return lowered.flatten.map (⟨·⟩)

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
