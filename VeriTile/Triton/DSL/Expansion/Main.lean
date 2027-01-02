/-
VeriTile.Triton.DSL.Expansion

The expansion of a kernel body into the statements and expressions of the core
language. An author writes `triton (…) { … }` with Triton source inside; it is
read by `SourceBlock`, which hands the statements to the internal form
`lowered_triton { … }` that this module elaborates.

Example:

  def naiveSoftmaxKernel (xReg yReg : RegionName) (N : Nat) : ComputeKernel :=
    triton (xReg : *fp32, yReg : *fp32) {
      pid = tl.program_id(0)
      offs = pid * N + tl.arange(0, N)
      x = tl.load(xReg + offs)
      e = tl.exp(x)
      s = tl.sum(e)
      y = e / s
      tl.store(yReg + offs, y)
    }

Conventions:
  * A name that the kernel assigns is a register: `pid`, `x`, `e` become
    `Op.ref "pid"`, `Op.ref "x"`, …. Another name is a value of the surrounding
    Lean context: a region is a pointer argument, and a `Nat`, `Int`, `ℝ` or
    `Bool` is a constexpr argument.
  * An expression of constexpr arguments and literals is computed as Python
    computes it (`Constants`): `k // 2` rounds toward minus infinity. On
    tensors `//` and `%` are Triton's operations, which truncate toward zero.
  * A number becomes a constant of the type that Triton gives it beside the
    other operand. An ambiguous use is an error, not a guess.
  * `$( … )` around a Lean term is a mark of `lowered_triton` only; the text of
    a `triton` body has no such form.

Currently supported expressions: `tl.program_id(_)`,
`tl.arange(start, end)`, `tl.exp(_)`, `tl.exp2(_)`, `tl.log(_)`, `tl.log2(_)`,
`tl.sigmoid(_)`, `tl.sqrt(_)`, `tl.math.rsqrt(_)`/`tl.rsqrt(_)`, `libdevice.tanh(_)`, `tl.sin(_)`, `tl.cos(_)`,
`libdevice.tan(_)`, `libdevice.atan(_)`, `libdevice.cosh(_)`, `libdevice.sinh(_)`, `tl.erf(_)`,
`tl.extra.cuda.libdevice.erf(_)`, `tl.max(_)`, `tl.sum(_)`, `tl.load(ptrExpr)`,
binary `+ - * /`, parens, identifiers, numerals, antiquotation (`$(t)` for
Lean values in typed contexts / `RegionName` in pointer context).

`tl.arange(start, end)` lowers to `start + Op.arange (end - start)` at macro
time (no new AST constructor). The literal-0 case `tl.arange(0, e)` lowers to
`Op.arange e` directly, so existing proofs (e.g. via `scatter_readback`) remain
applicable verbatim. Triton 3.7.1 has no one-argument `tl.arange`, and the DSL
rejects it.

Currently supported statements: assignment (`name := expr`),
`tl.store(ptrExpr, value)`.

`Kernel.inputs` / `Kernel.outputs` are auto-populated by scanning the body for
`tl.load(...)` (input regions) and `tl.store(...)` (output regions). Order
follows body occurrence; no macro-time dedup since regions are Lean terms
(possibly equal at runtime but not statically). `Kernel.inputs/outputs` is
metadata only (not consumed by `exec`), so duplicates are harmless.
`ComputeKernel.withPorts [...] [...] <| triton (…) { … }` states the ordered
interface explicitly, including optional regions. It changes no memory
operation and does not establish memory safety. A call signature does the same
with `readPorts` and `writePorts`, which reach this module as `tl.ports`.

This module owns macro expansion only. Surface syntax, macro-time typing
helpers, and metadata scanning live in sibling `DSL.*` modules.
-/

import VeriTile.Triton.DSL.Expansion.Statement.Sequence
import VeriTile.Triton.DSL.Typing.Check

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000

namespace VeriTile.Triton.DSL

/-! ## Block elaborator -/

private def dInfoOfTileDTypeExpr? (e : Expr) : MetaM (Option DInfo) := do
  let e ← whnf e
  if e.isConstOf ``TileDType.real then
    pure (some .real)
  else if e.isConstOf ``TileDType.fp32 then
    pure (some .fp32)
  else if e.isConstOf ``TileDType.fp16 then
    pure (some .fp16)
  else if e.isConstOf ``TileDType.bf16 then
    pure (some .bf16)
  else if e.isConstOf ``TileDType.f8e4 then
    pure (some .f8e4)
  else if e.isConstOf ``TileDType.f8e5 then
    pure (some .f8e5)
  else if e.isConstOf ``TileDType.int then
    pure (some .int)
  else if e.isConstOf ``TileDType.nat then
    pure (some .nat)
  else if e.isConstOf ``TileDType.bool then
    pure (some .bool)
  else
    pure none

private def regionDTypeOfLocalType? (type : Expr) : MetaM (Option DInfo) := do
  let type ← whnf type
  match type with
  | Expr.app fn d =>
      if fn.isConstOf ``Region then
        dInfoOfTileDTypeExpr? d
      else
        pure none
  | _ => pure none

private def collectFiniteSourceExternalNames : TermElabM (List String) := do
  let mut names : List String := []
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail do
      names := names ++ [decl.userName.eraseMacroScopes.toString]
  return names

private def collectLocalRegionDTypes : TermElabM Inference.RegionDTypes := do
  let mut out : Inference.RegionDTypes := []
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail do
      match ← regionDTypeOfLocalType? decl.type with
      | some dtype => out := out ++ [(decl.userName.toString, dtype)]
      | none => pure ()
  pure out

/-- Names that a hygienic macro made, as plain names. A local of the context is
renamed with its uses; the other names of the body are the kernel's own. The
passes below compare names and write them into the kernel. -/
private partial def withPlainNames (stmts : Array (TSyntax `tritonStmt))
    (act : Array (TSyntax `tritonStmt) → TermElabM Expr) : TermElabM Expr := do
  let rec names (raw : Syntax) : List Name :=
    if raw.isIdent then (if raw.getId.hasMacroScopes then [raw.getId] else []) else raw.getArgs.toList.flatMap names
  let marked := (stmts.toList.flatMap fun st => names st.raw).eraseDups
  if marked.isEmpty then return ← act stmts
  let mut context ← getLCtx
  let mut renamed : List (Name × Name) := []
  for name in marked do
    if let some decl := context.findFromUserName? name then
      let plain := name.eraseMacroScopes
      let plain := if (context.findFromUserName? plain).isSome then plain.appendAfter s!" ({renamed.length})" else plain
      context := context.setUserName decl.fvarId plain
      renamed := (name, plain) :: renamed
  let rec rename (inTerm : Bool) (raw : Syntax) : Syntax := match raw with
    | .ident info _ name resolved =>
        if !name.hasMacroScopes then raw else
        match renamed.lookup name with
        | some plain => mkIdentFrom raw plain
        | none => if inTerm then raw else .ident info name.eraseMacroScopes.toString.toRawSubstring name.eraseMacroScopes resolved
    | .node info kind args =>
        .node info kind (args.mapIdx fun i arg => rename (inTerm || isLeanTerm args i) arg)
    | other => other
  Meta.withLCtx context (← Meta.getLocalInstances) <| act (stmts.map fun st => ⟨rename Bool.false st.raw⟩)

/-- The numbers and flags of the surrounding Lean context, which are the
constexpr arguments of the kernel, and its pointer arguments. -/
private def collectLocalConstants (pointers : List String) : TermElabM Env := do
  let mut out : Env := { pointerArguments := pointers }
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail || pointers.contains decl.userName.toString do
      let type ← whnfR (← instantiateMVars decl.type)
      let name := decl.userName.toString
      if type.isConstOf ``Nat || type.isConstOf ``Int then out := { out with integerConstants := name :: out.integerConstants }
      else if type.isConstOf ``Real then out := { out with realConstants := name :: out.realConstants }
      else if type.isConstOf ``Bool then out := { out with boolConstants := name :: out.boolConstants }
  return out

/-- The run-time arguments that the body declares (`tl.param x : tl.float32`).
A Lean value of that name is what the caller passes, no constexpr: Triton
computes with the argument in its declared type. -/
private def runtimeArguments (stmts : Array (TSyntax `tritonStmt)) : List Name :=
  stmts.toList.filterMap fun st => match st with
    | `(tritonStmt| tl.param $id:ident : $_:tritonDType) => some id.getId
    | _ => none

/-- The number that a term is, if it is known when the kernel is read. A
constant defined from an earlier one (`KK: tl.constexpr = K + 1`) may be bound
by `let`; its value takes the place of the name. -/
private def knownNat? (term : TSyntax `term) : TermElabM (Option Nat) := do
  let value ← elabTermEnsuringType term (mkConst ``Nat)
  synthesizeSyntheticMVarsNoPostponing
  let value ← whnf (← zetaReduce (← instantiateMVars value))
  return value.nat? <|> value.rawNatLit?

/-- The variables of the kernel: its run-time arguments and what it assigns. The
index of a `tl.static_range` loop is a number, also where the loop is written out. -/
private def kernelVariables (stmts : Array (TSyntax `tritonStmt)) : HeldNames :=
  let rec assigned (fuel : Nat) (raw : Syntax) : List Name := match fuel with
    | 0 => []
    | fuel + 1 =>
        let inner := raw.getArgs.toList.flatMap (assigned fuel)
        if (RangeForms.staticLoop? raw).isSome || raw.getNumArgs == 3 && isPythonIndexLiteral raw[2] then inner
        else if raw.getArgs.any fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{" then
          (Constants.assignedNames raw).filter (!(Constants.suiteNames raw).contains ·) ++ inner
        else Constants.assignedNames raw ++ inner
  (runtimeArguments stmts ++ stmts.toList.flatMap (assigned 1000 ·.raw)).map fun name => (name.toString, [.value])

/-- The constexpr names of the kernel with their types. An assigned name is a
variable of the kernel, and so is a run-time argument. -/
private def localNumberKinds (assigned : List Name) : TermElabM (List (String × Constants.Kind)) := do
  let mut out := []
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail do
      let name := decl.userName
      -- A later declaration hides an earlier one of the same name.
      out := out.filter fun (entry : String × Constants.Kind) => entry.1 != name.toString
      unless assigned.contains name do
        let type ← whnfR (← instantiateMVars decl.type)
        let kind? : Option Constants.Kind := if type.isConstOf ``Nat then some .nat
          else if type.isConstOf ``Int then some .int
          else if type.isConstOf ``Real then some .real
          else if type.isConstOf ``Bool then some .bool else none
        if let some kind := kind? then out := (name.toString, kind) :: out
  return out

private def localNatFVarName? (e : Expr) : TermElabM (Option String) := do
  let e ← whnf e
  match e with
  | Expr.fvar fvarId =>
      match (← getLCtx).find? fvarId with
      | some decl => pure (some decl.userName.toString)
      | none => pure none
  | _ => pure none

private def natEqAliasOfLocalType? (type : Expr) :
    TermElabM (Option (String × String)) := do
  let type ← whnf type
  let args := type.getAppArgs
  if type.getAppFn.isConstOf ``Eq && args.size == 3 then
    let α ← whnf args[0]!
    if α.isConstOf ``Nat then
      match (← localNatFVarName? args[1]!), (← localNatFVarName? args[2]!) with
      | some lhs, some rhs => pure (some (lhs, rhs))
      | _, _ => pure none
    else
      pure none
  else
    pure none

private def collectLocalNatEqAliases : TermElabM (List (String × String)) := do
  let mut out : List (String × String) := []
  for decl in (← getLCtx) do
    unless decl.isImplementationDetail do
      match ← natEqAliasOfLocalType? decl.type with
      | some pair => out := out ++ [pair]
      | none => pure ()
  pure out

partial def rewriteIdentAliases (aliases : List (String × String)) (stx : Syntax) :
    Syntax :=
  if stx.isIdent then
    let key := stx.getId.eraseMacroScopes.toString
    match aliases.find? (fun pair => pair.1 == key) with
    | some (_, target) => mkIdentFrom stx (Name.mkSimple target)
    | none => stx
  else
    match stx with
    | Syntax.node info kind args =>
        Syntax.node info kind (args.map (rewriteIdentAliases aliases))
    | other => other

/-- `receiver` as `method`, a name `receiver.f`, writes it: with the marks of a
reserved name. -/
private def writtenName (method : Ident) (receiver : Name) : String :=
  match method.raw with
  | .ident _ text _ _ => ".".intercalate (text.toString.splitOn ".").dropLast
  | _ => receiver.toString

/-- The conversions that the grammar reads in a form without a rule of its own:
`tl.cast(x, t, bitcast=True)`, and `x.to(y.dtype)`, where `x.to` is also a legal
qualified identifier and the call then reads as a call of a function `x.to`. -/
partial def lowerConversions (stx : Syntax) : TermElabM Syntax := withRef stx do
  if stx.getKind == ``tritonCastBitcast || stx.getKind == ``tritonCastBitcastLower then
    let x : TSyntax `tritonExpr := ⟨← lowerConversions stx[1]⟩
    let dt : TSyntax `tritonDType := ⟨stx[3]⟩
    return (← withRef stx `(tritonExpr| tl.bitcast($x, $dt))).raw
  if let `(tritonExpr| $method:ident($target:ident)) := (⟨stx⟩ : TSyntax `tritonExpr) then
    if let .str receiver "to" := method.getId.eraseMacroScopes then
      let name := target.getId.eraseMacroScopes
      if !receiver.isAnonymous && !name.isAtomic then
        match Parser.runParserCategory (← getEnv) `tritonExpr s!"({writtenName method receiver}).to({name})" with
        | .ok parsed => return PythonSyntaxText.relocate stx parsed
        | .error _ => throwErrorAt stx "the DSL does not support this call: `{ErrorText.shown stx}`"
  match stx with
  | .node info kind args => return .node info kind (← args.mapM lowerConversions)
  | other => return other

/-- The statements without what only the walk of the types reads: the types of the
arguments whose values stand in the body, values that nothing reads, and the mark of a number that `tl.cast`
converts, whose type the reader wrote in the form of a method. -/
private partial def withoutTypeNotes (stmts : Array (TSyntax `tritonStmt)) : Array (TSyntax `tritonStmt) :=
  (stmts.filter isRead).map fun st => ⟨plain st.raw⟩
where
  isRead (st : TSyntax `tritonStmt) : Bool :=
    !st.raw.isOfKind ``tritonBoundArgument && !st.raw.isOfKind ``tritonEvaluated
  plain (stx : Syntax) : Syntax :=
    if let `(tritonExpr| tl.__number($number:tritonExpr)) := (⟨stx⟩ : TSyntax `tritonExpr) then plain number.raw
    else match stx with
      | .node info kind args =>
          -- A loop bound may have a typing note inside any suite.
          .node info kind ((args.filter (!·.isOfKind ``tritonEvaluated)).map plain)
      | other => other

elab_rules : term
  | `(lowered_triton { $stmts:tritonStmt* }) => withPlainNames stmts fun stmts => do
      liftMacroM <| ConstexprAnnotations.check [] (stmts.map (·.raw))
      -- The walk sees the text before a pass puts a constant in the place of a test
      -- for `None` or of an annotated constexpr.
      let kernel ← Walk.checkKernel (← stmts.mapM fun st => do return ⟨← lowerConversions st.raw⟩)
      Walk.explainingUnbound kernel.unbound do
      -- The number of an index that the walk wrote is a literal like one of the text
      -- (`foldPythonLiteralsInBlock`).
      let stmts ← match kernel.statements with
        | some new => liftMacroM <| new.mapM fun st => return ⟨← foldPythonLiterals st.raw⟩
        | none => pure stmts
      let stmts ← PythonForms.lower (withoutTypeNotes stmts)
      let stmts ← liftMacroM <| lowerSplitStatements stmts
      let pointers := (stmts.toList.flatMap fun st => declaredPointerNames st.raw).map (·.getId)
      let stmts ← liftMacroM <| stmts.mapM fun st =>
        return (⟨← namePointers pointers (← PythonForms.pointersFirst pointers st.raw)⟩ : TSyntax `tritonStmt)
      let stmts : Array (TSyntax `tritonStmt) ←
        stmts.mapM fun st => do return ⟨← lowerConversions st.raw⟩
      -- Pre-pass: scan the body for identifiers that appear in `.nat`-pinning
      -- positions (offsets of static-ptr-add chains). The `expandStmt` cases
      -- for `name = tl.load(p)` / `name := tl.load(p)` consult this list
      -- when no explicit `dtype=` kwarg is given, defaulting to `.nat`
      -- instead of `.real` so that `name` participates correctly in pointer
      -- arithmetic downstream.
      let localRegionDTypes ← collectLocalRegionDTypes
      let natEqAliases ← collectLocalNatEqAliases
      let constants ← collectLocalConstants (pointers.map (·.toString))
      let finiteSourceExternalNames ← collectFiniteSourceExternalNames
      -- `t[K]`: a named constant that chooses a component of a tuple is a
      -- number when the kernel is read, as it is when Triton compiles.
      let numbers ← localNumberKinds
        (runtimeArguments stmts ++ stmts.toList.flatMap fun st => Constants.assignedNames st.raw)
      let mut constantIndices : List (Syntax × Syntax) := []
      for st in stmts do
        for node in st.raw.topDown do
          if let `(tritonExpr| $x:tritonExpr[($k:tritonExpr)]) := (⟨node⟩ : TSyntax `tritonExpr) then
            let value ← match literalInteger? k with
              | some n => pure (some n)
              | none => try
                  let some number ← liftMacroM <| Constants.number? numbers k | pure none
                  let value ← liftMacroM number.integer
                  let positive ← knownNat? (← `(Int.toNat $value))
                  let negative ← knownNat? (← `(Int.toNat (-$value)))
                  pure do return (← positive : Int) - (← negative : Int)
                catch _ => pure none
            let some n := value |
              throwErrorAt node "the index `{ErrorText.shown k}` has no value known when the kernel is read: \
                the type of `{ErrorText.shown node}` would depend on it"
            let size : TSyntax `num := ⟨Syntax.mkNumLit (toString n.natAbs)⟩
            let read ← if 0 ≤ n then `(tritonExpr| $x:tritonExpr[$size:num]) else `(tritonExpr| $x:tritonExpr[-$size:num])
            constantIndices := (node, read.raw) :: constantIndices
          if let `(tritonExpr| $x:tritonExpr[$k:ident]) := (⟨node⟩ : TSyntax `tritonExpr) then
            let value ← try knownNat? k catch _ => pure none
            match value with
            | some n =>
                let literal : TSyntax `num := ⟨Syntax.mkNumLit (toString n)⟩
                constantIndices := (node, (← `(tritonExpr| $x:tritonExpr[$literal:num])).raw) :: constantIndices
            | none =>
                throwErrorAt node "the index `{k.getId}` has no value known when the kernel is read: \
                  the type of `{x.raw.reprint.getD ""}[{k.getId}]` would depend on it"
      let stmts : Array (TSyntax `tritonStmt) ← liftMacroM <| stmts.mapM fun st =>
        return ⟨← Constants.evaluate numbers st.raw⟩
      let signedByteReads := (← getOptions).getBool signedByteReadsOption
      let report ← TypeReport.log?
      let expanded ← try liftMacroM do
        let resolved ← (expandDescriptorForms (kernelVariables stmts) (mkNullNode (stmts.map (·.raw)))).run' #[]
        let resolved ← resolved.replaceM fun node => pure ((constantIndices.find? (·.1 == node)).map (·.2))
        let resolved ← bindTupleVariables ((runtimeArguments stmts).map (·.toString))
          (← Inference.normalizeControlFlow resolved)
        let swizzled := (← expandSwizzleBindings resolved).getArgs
        let sourceStmts ← swizzled.toList.mapM fun st => do
          return (⟨← Inference.normalizeControlFlow (← rewriteFunctionalArith st)⟩ : TSyntax `tritonStmt)
        let mut explicitPorts : Option (Array (TSyntax `term) × Array (TSyntax `term)) := none
        let mut sourceBody : List (TSyntax `tritonStmt) := []
        for st in sourceStmts do
          match st with
          | `(tritonStmt| tl.ports inputs=[$ins:term,*], outputs=[$outs:term,*]) =>
              if explicitPorts.isSome then
                Macro.throwError "triton: only one top-level tl.ports declaration is allowed"
              explicitPorts := some (ins, outs)
          | _ => sourceBody := sourceBody ++ [st]
        -- Validate the original declaration names before equality aliases can
        -- rewrite syntax. Source helper metadata has its own lexical scope.
        let finiteStmts ← FiniteHelperSource.prepare sourceBody finiteSourceExternalNames
        let stmtList : List (TSyntax `tritonStmt) :=
          finiteStmts.map fun st => ⟨rewriteIdentAliases natEqAliases st.raw⟩
        -- `tl.source_integer` is consumed by the next pass; the variables it
        -- declares are runtime arguments, which the expansion must know.
        let runtimeIntegers := stmtList.flatMap fun st => declaredRuntimeIntegers st.raw
        -- They have their types from the start, since that pass drops the declarations.
        let types := kernel.types.map fun position => stmtList.foldlM (init := position) fun position st =>
          if st.raw.isOfKind ``tritonSourceInteger then (position.visit st (PythonForms.writtenNames st.raw)).after else pure position
        let stmtList ← RandomProfile.prepare stmtList
        -- Pre-pass: collect `region <name> = <dtype>` directives so the
        -- macro can default `tl.load(R + offs)` / `tl.store(R + offs, _)`
        -- to the declared element dtype instead of `.real`. Local Lean
        -- parameters typed as `Region d` are available here through the term
        -- elaborator and act as implicit region declarations.
        let declared :=
          Inference.collectRegionDTypes stmtList ++ localRegionDTypes
        let declaredRegions := argumentsOfOneType declared
          (stmtList.foldl (fun acc st => acc ++ declaredRegionTypes st.raw) []) stmtList
        let stmtList ← if declaredRegions.isEmpty then pure stmtList else
          stmtList.mapM fun st => do
            return (⟨← annotateDeclaredRegionLoads declaredRegions st.raw⟩ : TSyntax `tritonStmt)
        let pinned := Inference.collectNatPinned stmtList
        let intPinned := Inference.collectIntPinned stmtList
        let fpSource : FPSourceContext := {
          signedByteReads
          callSignature := stmtList.any (fun st => st.raw.getKind == ``tritonCallSignature)
          legacyPointerCasts := declared.all (·.2 == DInfo.real) &&
            !(sourceBody.any (fun st => Inference.hasConcreteRegionStorage st.raw ||
              st.raw.getKind == ``tritonSourceFiniteAlias ||
              st.raw.getKind == ``tritonSourceFiniteHelper)) }
        -- The declarations are the oldest entries: an argument is a pointer to
        -- its declared type until the program assigns the name.
        let environment := { constants with
          runtimeIntegers, entries := Inference.declaredPointers declared, types, report }
        let expandIn (env : Env) := do
          let (_, terms, _, _) ←
            expandStmts env pinned intPinned fpSource [] stmtList
          return terms
        let checked ← if ← Returns.needsCheck stmtList then
            let terms ← expandIn { environment with checksReturns := Bool.true }
            pure (some (← normalizePrecisionScopes none (← `(ComputeKernel.mk [] [] [$terms,*])).raw))
          else pure none
        let computeStmtTerms ← expandIn environment
        -- Auto-scan body: collect every region appearing in `tl.load(...)` (inputs)
        -- and `tl.store(...)` (outputs). Order = body occurrence; no macro-time
        -- dedup (a mix of literals and Lean terms can't be statically deduped, and
        -- `Kernel.inputs/outputs` is metadata-only, so duplicates are harmless).
        let (insArr, outsArr) := match explicitPorts with
          | some ports => ports
          | none => let (ins, outs) := Metadata.blockRegions sourceBody
                    (ins.toArray, outs.toArray)
        let result ← `(ComputeKernel.mk [$insArr,*] [$outsArr,*] [$computeStmtTerms,*])
        return (← normalizePrecisionScopes none result.raw, checked)
      finally TypeReport.write report
      let (expanded, checked) := expanded
      if let some checked := checked then
        let e ← elabTerm checked none
        synthesizeSyntheticMVarsNoPostponing
        let e ← instantiateMVars e
        if e.hasSyntheticSorry then return e
      let e ← elabTerm expanded none
      -- Resolve generated placeholders before declaration processing traverses
      -- the expanded expression. Large kernels otherwise repeatedly expand
      -- shared metavariable assignments, causing excessive memory use.
      synthesizeSyntheticMVarsNoPostponing
      let kernel ← instantiateMVars e
      requirePointerTypes stmts kernel
      return kernel

/-- `tl.TRITON_MAX_TENSOR_NUMEL` of Triton 3.7.1 is the Python integer
1048576. The name is replaced by that literal before literal arithmetic is
evaluated, so a kernel that names the limit is the kernel that writes the
number. -/
partial def expandLanguageConstants (literal : Syntax) (stx : Syntax) : Syntax :=
  match stx with
  | .node info kind args =>
      let named := match (⟨stx⟩ : TSyntax `tritonExpr) with
        | `(tritonExpr| $i:ident) =>
            i.getId.eraseMacroScopes.toString == "tl.TRITON_MAX_TENSOR_NUMEL"
        | _ => Bool.false
      if named then literal else .node info kind (args.map (expandLanguageConstants literal))
  | other => other

/-- Python evaluates arithmetic on literals before Triton sees the body. -/
@[macro tritonBlock]
def foldPythonLiteralsInBlock : Macro := fun source => do
  let named := expandLanguageConstants (← `(tritonExpr| 1048576)).raw source
  let prepared ← foldPythonLiterals named
  if prepared == source then Macro.throwUnsupported
  return prepared

end VeriTile.Triton.DSL
