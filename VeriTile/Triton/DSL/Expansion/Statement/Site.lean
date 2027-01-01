/-
VeriTile.Triton.DSL.Expansion.Statement.Site

A statement with what is known at its place, and the expanders that every kind
of statement uses.
-/

import VeriTile.Triton.DSL.Expansion.Annotation

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000

namespace VeriTile.Triton.DSL

/-- The keywords of `tl.max` / `tl.min` with `return_indices=True`. `ctx` is
the function name used in messages. -/
def parseMaxReturnIndicesKwargs (dims : List (TSyntax `term))
    (kwargs : TSyntaxArray `tritonReduceKwarg) (ctx : String := "tl.max") : MacroM Nat := do
  let mut seenAxis : Bool := Bool.false
  let mut seenReturn : Bool := Bool.false
  let mut axisIdx : Nat := 0
  for kw in (← wrapNegativeAxes ctx dims.length kwargs) do
    match kw with
    | `(tritonReduceKwarg| $n:num) =>
        if seenAxis then
          Macro.throwError (ctx ++ " return_indices: duplicate axis")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError (ctx ++ " return_indices: axis out of bounds")
        axisIdx := n.getNat
    | `(tritonReduceKwarg| axis = $n:num) =>
        if seenAxis then
          Macro.throwError (ctx ++ " return_indices: duplicate axis")
        seenAxis := Bool.true
        if n.getNat ≥ dims.length then
          Macro.throwError (ctx ++ " return_indices: axis out of bounds")
        axisIdx := n.getNat
    | `(tritonReduceKwarg| return_indices=True)
    | `(tritonReduceKwarg| return_indices=true) =>
        if seenReturn then Macro.throwError (ctx ++ " return_indices: duplicate return_indices")
        seenReturn := Bool.true
    | `(tritonReduceKwarg| return_indices=False)
    | `(tritonReduceKwarg| return_indices=false) =>
        Macro.throwError (ctx ++ " tuple binding requires `return_indices=True`")
    | `(tritonReduceKwarg| keep_dims=False)
    | `(tritonReduceKwarg| keep_dims = False)
    | `(tritonReduceKwarg| keep_dims = false) =>
        pure ()
    | `(tritonReduceKwarg| keep_dims=True)
    | `(tritonReduceKwarg| keep_dims = True)
    | `(tritonReduceKwarg| keep_dims = true) =>
        Macro.throwError (ctx ++ " return_indices: with `keep_dims=True`, unpack the two results in an assignment")
    | `(tritonReduceKwarg| $name:ident = $value:tritonExpr) =>
        let nm := name.getId.toString
        if nm == "return_indices_tie_break_left" then
          match value with
          | `(tritonExpr| True) | `(tritonExpr| true) => pure ()
          | _ => Macro.throwError (ctx ++ " return_indices: only literal True leftmost tie breaking is supported")
        else
          Macro.throwError
            ((ctx ++ " return_indices: unsupported kwarg `") ++ nm ++ "`")
    | other => ErrorText.unsupported other.raw "argument"
  unless seenReturn do
    Macro.throwError (ctx ++ " tuple binding requires `return_indices=True`")
  unless seenAxis do
    Macro.throwError (ctx ++ " return_indices requires an explicit axis")
  pure axisIdx

/-- Control-flow classification must also see a direct cast of a constexpr
bound; no assigned register is available for the ordinary signed-name scan. -/
partial def signedRangeBound (pins : List String) (value : TSyntax `tritonExpr) : Bool :=
  match value with
  | `(tritonExpr| ($inner:tritonExpr)) => signedRangeBound pins inner
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) =>
      signedRangeBound pins a || signedRangeBound pins b
  | `(tritonExpr| tl.cast($_:tritonExpr, $dtype:tritonDType)) =>
      (signedCastWidth? dtype).isSome
  | _ => Inference.isSignedExpr pins value ||
      (methodCast? value).any (fun cast => (signedCastWidth? cast.2).isSome)

/-- `v, i = tl.min(e, axis, return_indices=True)`. Triton 3.7.1
(`standard.min`) promotes bf16 to fp32 and then reduces the value and its
index together, keeping the leftmost index on ties. In the exact model that
pair is the ordinary minimum and the smallest-index argmin along the same
axis, so this lowers to `tl.min(e, axis=N)` and `tl.argmin(e, axis=N)`.
Triton keeps an fp16 or 8-bit floating operand narrow in this branch, which
the index-carrying minimum does not model yet, so those are rejected. -/
partial def expandMinReturnIndices (env : Env) (valueName indexName : TSyntax `ident)
    (e : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonReduceKwarg) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let original ← expandExpr env e
  let e ← if original.dtype == .bf16 then `(tritonExpr| ($e:tritonExpr).to(tl.float32))
    else pure e
  match original.dtype with
  | .real | .bf16 => pure ()
  | .fp16 | .f8e4 | .f8e5 =>
      Macro.throwError ("tl.min return_indices: Triton 3.7.1 keeps this operand in its own " ++
        "narrow type, which is not modeled; convert it with .to(tl.float32)")
  | _ => Macro.throwError "tl.min return_indices: unsupported or unspecialized storage dtype"
  let dims := match original.shape with | .dims ds => ds
  let axisIdx ← parseMaxReturnIndicesKwargs dims kwargs "tl.min"
  let axisLit : TSyntax `num := ⟨Syntax.mkNumLit (toString axisIdx)⟩
  let value ← expandExpr env (← `(tritonExpr| tl.min($e:tritonExpr, axis = $axisLit:num)))
  let index ← expandExpr env (← `(tritonExpr| tl.argmin($e:tritonExpr, axis = $axisLit:num)))
  let valueLit ← identAsStr valueName
  let indexLit ← identAsStr indexName
  let vdt ← value.dtype.term
  let vsh ← value.shape.term
  let idt ← index.dtype.term
  let ish ← index.shape.term
  let valueExpr ← match value.computeTerm with
    | some x => pure x
    | none => `(ComputeExpr.alg $value.term)
  let indexExpr ← match index.computeTerm with
    | some x => pure x
    | none => `(ComputeExpr.alg $index.term)
  let entries (n : TSyntax `ident) (o : EOut) : List Entry :=
    [(n.getId.eraseMacroScopes.toString, o.dtype, o.shape, o.computeDType?),
     (n.getId.getString!, o.dtype, o.shape, o.computeDType?),
     (n.getId.toString, o.dtype, o.shape, o.computeDType?)]
  let env' := env.prepend (entries indexName index ++ entries valueName value)
  pure (← `(Stmt.ifThen (Op.constBool Bool.true)
            [Stmt.assign $vdt $vsh $valueLit $value.term, Stmt.assign $idt $ish $indexLit $index.term]),
    ← `(ComputeStmt.ifThen (Op.constBool Bool.true)
            [ComputeStmt.assign $vdt $vsh $valueLit $valueExpr,
             ComputeStmt.assign $idt $ish $indexLit $indexExpr]),
    env', value.computeTerm.isSome || index.computeTerm.isSome)

/-- The Python integer `e` for a register of natural or of signed numbers. A negative number has no
value in a register of natural ones. -/
def pythonRegisterValue (env : Env) (isNatural : Bool) (e : TSyntax `tritonExpr) : MacroM (TSyntax `term) := do
  let e : TSyntax `tritonExpr := ⟨← resolveIndices env e⟩
  let some number ← pythonNumber? env e
    | Macro.throwErrorAt e "the DSL cannot compute this as a Python integer; use another name for the index of one of the loops"
  match isNatural, number.dtype == .nat with
  | Bool.true, Bool.true | Bool.false, Bool.false => return number.term
  | Bool.false, Bool.true => `(Op.castNatToInt $number.term)
  | Bool.true, Bool.false => `(Op.castIntToNat (Op.intRequire
      (Op.ge ComparableDType.int Broadcast.nil $number.term (Op.constInt 0)) $number.term))

/-- What a statement expands to: the statement of the exact semantics, that of
the rounded one, the variables after it, and whether it computes a rounded
value. -/
abbrev StatementOut := TSyntax `term × TSyntax `term × Env × Bool

/-- A statement with what is known at its place. -/
structure StatementSite where
  /-- The variables before the statement. -/
  env : Env
  /-- The names whose use needs a natural number. -/
  pinned : List String
  /-- The names whose use needs a signed number. -/
  intPinned : List String
  fpSource : FPSourceContext
  /-- What the enclosing `if`s decided at compile time. -/
  facts : StaticBoolFacts
  stx : TSyntax `tritonStmt
  /-- The pointers in force, with their element types. -/
  pointers : Inference.RegionDTypes
  /-- What the walk of the types finds in the statement. -/
  visit : Env.Visit
  /-- Expands another statement at this place. -/
  expandStatement : TSyntax `tritonStmt → MacroM StatementOut
  /-- Expands a list of statements, such as the body of a loop. -/
  expandStatements : Env → StaticBoolFacts → List (TSyntax `tritonStmt) →
    MacroM (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool)

namespace StatementSite

/-- An expression of the statement with the types of its loads written out. -/
def annotate (site : StatementSite) := annotateExpression site.env site.fpSource

/-- The expanders of an expression of the statement: it is annotated first. -/
def expandExpr (site : StatementSite) (env : Env) (e : TSyntax `tritonExpr) : MacroM EOut := do
  VeriTile.Triton.DSL.expandExpr env (← site.annotate e)

def expandBoolCondition (site : StatementSite) (env : Env) (e : TSyntax `tritonExpr) : MacroM EOut := do
  VeriTile.Triton.DSL.expandBoolCondition env (← site.annotate e)

def expandNatExpectedExpr (site : StatementSite) (env : Env) (e : TSyntax `tritonExpr) : MacroM EOut := do
  VeriTile.Triton.DSL.expandNatExpectedExpr env (← site.annotate e)

def expandIntExpectedExpr (site : StatementSite) (env : Env) (e : TSyntax `tritonExpr) : MacroM EOut := do
  VeriTile.Triton.DSL.expandIntExpectedExpr env (← site.annotate e)

def expandRandIntegerExpr (site : StatementSite) (env : Env) (type : Random.IntegerType) (e : TSyntax `tritonExpr) : MacroM EOut := do
  VeriTile.Triton.DSL.expandRandIntegerExpr env type (← site.annotate e)

def expandStaticPtrExpr (site : StatementSite) : StaticPtrExpander := fun env e => do
  VeriTile.Triton.DSL.expandStaticPtrExpr env (← site.annotate e)

def expandMinReturnIndices (site : StatementSite) (env : Env) (value index : TSyntax `ident) (e : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonReduceKwarg) := do
  VeriTile.Triton.DSL.expandMinReturnIndices env value index (← site.annotate e) kwargs

/-- A load that is a statement of its own has the element type beside it. -/
def elementType? (site : StatementSite) (p : TSyntax `tritonExpr) : MacroM (Option (TSyntax `tritonDType)) := do
  let some type := Inference.pointerElementType? site.pointers p | return none
  elementDTypeSyntax? type

/-- Whether a pointer points to declared fp64 storage. -/
def float64Pointer (site : StatementSite) (p : TSyntax `tritonExpr) : Bool := fpPointerDType? site.pointers p == some .real

/-- The element type of a pointer, where the DSL finds it. -/
def pointerDTypeHint (site : StatementSite) (p : TSyntax `tritonExpr) : Option DInfo := Inference.pointerElementDType? site.pointers p

/-- Whether an atomic on `p` acts on fp32 or declared fp64 storage. A Python
number given to such an atomic is converted as `pythonNumberThroughFP32`
says. -/
def floatingAtomic (site : StatementSite) (p : TSyntax `tritonExpr) : Bool :=
  [some DInfo.fp32, some DInfo.real].contains (fpPointerDType? site.pointers p)

/-- A value read by assignment from a region declared `tl.uint32` is recorded
as unsigned 32-bit in the environment. -/
def markUnsignedLoad (site : StatementSite) (p : TSyntax `tritonExpr)
    (out : TSyntax `term × TSyntax `term × Env × Bool) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  if let some width := unsignedPointerWidth? site.env p then
    return (out.1, out.2.1, markUnsigned width out.2.2.1, out.2.2.2)
  return out

/-- A load of fp64 cells is computed at fp64. -/
def preserveWideLoad (site : StatementSite) (p : TSyntax `tritonExpr) (e : EOut) : MacroM EOut := do
  if e.dtype == .real && fpPointerDType? site.pointers p == some .real then
    let ct ← fp64ComputeExpr e.term
    return { e with computeTerm := some ct, computeDType? := some .real }
  return e

/-- An earlier signed ABI binding must not override a later unsigned cast.
Consult the most recent register binding before the flow-insensitive pins
or older shadowed entries select a signed loop counter. -/
def signedNames (site : StatementSite) := (site.intPinned ++ boundNames (site.env.entries.filter fun entry =>
  entry.2.1 == DInfo.int || entry.2.1 == DInfo.int8 || entry.2.1 == DInfo.int32)).filter fun (name : String) =>
    match site.env.find? (fun entry => entry.1 == name) with
    | some current => current.2.1 != DInfo.nat
    | none => Bool.true

end StatementSite

end VeriTile.Triton.DSL
