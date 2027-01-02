import VeriTile.Triton.DSL.CallValue
import VeriTile.Triton.DSL.SourceBindings
import VeriTile.Triton.DSL.PythonConstants
import VeriTile.Triton.DSL.SourceDType
import VeriTile.Triton.DSL.CallProfile
import VeriTile.Triton.DSL.LoopCarries
import VeriTile.Triton.DSL.RawBodyControl
import VeriTile.Triton.DSL.RawSourceText
import VeriTile.Triton.DSL.RawBodyConstants
import VeriTile.Triton.DSL.ConstexprAnnotations
import VeriTile.Triton.DSL.PositionalBlockPointer
import VeriTile.Triton.DSL.RawBodyStores
import VeriTile.Triton.DSL.RawBodyDTypeControl
import VeriTile.Triton.DSL.RawBodyNestedLoads
import VeriTile.Triton.DSL.RangeForms
import VeriTile.Triton.DSL.SourceBinding
import VeriTile.Triton.DSL.PythonSyntaxText
import VeriTile.Triton.DSL.BodyReader
import VeriTile.Triton.DSL.ElaborationErrors
import Lean
import Lean.Meta.Tactic.Cases

/-! Call-site typing for a pasted Triton body. The signature describes pointer
storage and runtime scalar registers; it emits no kernel instruction. The body
uses ordinary Triton names, casts and implicit destination conversions. -/
namespace VeriTile.Triton

/-- A scalar expression supplied by a call, before the callee's first statement.
These bindings are separate from the pasted source body and preserve dtype. -/
structure ScalarArgument where
  name : RegName
  dtype : TileDType
  value : ComputeExpr dtype []

namespace ScalarArgument
noncomputable def fp32 (name : RegName) (value : ℝ) : ScalarArgument :=
  ⟨name,.real,.compute (.alg .fp32 (.const value))⟩
def integer (name : RegName) (value : Int) : ScalarArgument :=
  ⟨name,.int,.alg (.constInt value)⟩
def statement (arg : ScalarArgument) : ComputeStmt :=
  .assign arg.dtype [] arg.name arg.value
end ScalarArgument

/-- Instantiate a call without changing its source quotation. The prefix only
binds argument expressions, in order; it performs no memory operation. -/
def ComputeKernel.withScalarArguments (kernel : ComputeKernel) (args : List ScalarArgument) : ComputeKernel :=
  .mk kernel.inputs kernel.outputs (args.map ScalarArgument.statement ++ kernel.surfaceBody)


namespace DSL.CallSignature
open Lean Elab Term Meta
open CallProfile (listValues stringValue bindings)

syntax "tl.zeros(" "(" tritonExpr,*,? ")" ")" : tritonExpr
syntax "tl.zeros(" "(" tritonExpr,*,? ")" ", " tritonDType ")" : tritonExpr
syntax "tl.zeros(" "(" tritonExpr,*,? ")" ", " ident "=" tritonDType ")" : tritonExpr

private partial def pythonIntegerLiteral? (value : TSyntax `tritonExpr) : Option Int :=
  match value with
  | `(tritonExpr| $n:num) => some n.getNat
  | `(tritonExpr| ($value:tritonExpr)) => pythonIntegerLiteral? value
  | `(tritonExpr| -$value:tritonExpr) => (pythonIntegerLiteral? value).map Neg.neg
  | _ => none

private def integerDType (dtype : TSyntax `tritonDType) : Bool :=
  match dtype with
  | `(tritonDType| tl.int8) | `(tritonDType| tl.int16) | `(tritonDType| tl.int32)
  | `(tritonDType| tl.int64) | `(tritonDType| tl.uint8) | `(tritonDType| tl.uint16)
  | `(tritonDType| tl.uint32) | `(tritonDType| tl.uint64) => Bool.true
  | _ => Bool.false

/-- Keep direct integer/Boolean load casts recognizable by the typed load
lowering before any floating receiver-parenthesization is applied. -/
private def directLoadCast (dtype : TSyntax `tritonDType) : Bool :=
  integerDType dtype || (match dtype with
    | `(tritonDType| tl.int1) => Bool.true
    | _ => Bool.false)

private partial def loadOperand (value : TSyntax `tritonExpr) : Bool :=
  match value with
  | `(tritonExpr| ($value:tritonExpr)) => loadOperand value
  | `(tritonExpr| tl.load($_:tritonExpr $[, $_:tritonMemKwarg]*)) => Bool.true
  | `(tritonExpr| tl.load($_:tritonExpr, $_:tritonExpr $[, $_:tritonMemKwarg]*)) => Bool.true
  | _ => Bool.false

private partial def normalizeRawBody (parserEnv : Environment) (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw := raw.setArgs (← raw.getArgs.mapM (normalizeRawBody parserEnv))
  match raw with
  | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = ($x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)) =>
      return (← `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => do
      if directLoadCast dt then return raw
      return (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) => do
      if directLoadCast dt then return raw
      return (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))).raw
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) => do
      unless target.getId.eraseMacroScopes matches .str _ "dtype" do return raw
      let dtype : TSyntax `term := ⟨target.raw⟩
      return (← `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dtype:term))).raw
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($target:ident)) => do
      unless target.getId.eraseMacroScopes matches .str _ "dtype" do return raw
      let dtype : TSyntax `term := ⟨target.raw⟩
      return (← `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dtype:term))).raw
  | `(tritonExpr| tl.cast($value:tritonExpr, $dtype:tritonDType)) => do
      unless integerDType dtype do return raw
      let some n := pythonIntegerLiteral? value
        | if loadOperand value then
            return (← `(tritonExpr| ($value:tritonExpr).to($dtype:tritonDType))).raw
          else return raw
      -- A negative number stays as written: its cast is a signed integer. So
      -- does one that is no int64, which the cast converts or rejects.
      if n < 0 || n ≥ 2^63 then return raw
      let digits : TSyntax `num := ⟨Syntax.mkNumLit (toString n.natAbs)⟩
      let term ← `(term| ($digits:num : Nat))
      let value ← `(tritonExpr| $($term))
      return (← `(tritonExpr| tl.cast($value:tritonExpr, $dtype:tritonDType))).raw
  | `(tritonExpr| $method:ident($target:tritonExpr)) => do
      -- A raw Python token such as x.to is also a legal qualified Lean
      -- identifier. Parenthesize only its receiver to resolve that ambiguity.
      let .str receiver "to" := method.getId.eraseMacroScopes | return raw
      let `(tritonExpr| $name:ident) := target | return raw
      let name := name.getId.eraseMacroScopes
      let isAttribute := match name with
        | .str (.str _ "dtype") "element_ty" | .str (.str _ "type") "element_ty"
        | .str _ "dtype" => Bool.true
        | _ => Bool.false
      unless isAttribute || (← dtypeSyntaxOfName? name).isSome do return raw
      match Parser.runParserCategory parserEnv `tritonExpr
          ("(" ++ receiver.toString ++ ").to(" ++ name.toString ++ ")") with
      | .ok expression => return PythonSyntaxText.relocate raw expression
      | .error message => Macro.throwErrorAt raw message
  | `(tritonExpr| tl.zeros(($dims:tritonExpr,*))) =>
      return (← `(tritonExpr| tl.zeros([$dims,*]))).raw
  | `(tritonExpr| tl.zeros(($dims:tritonExpr,*), $dt:tritonDType)) =>
      return (← `(tritonExpr| tl.zeros([$dims,*], $dt:tritonDType))).raw
  | `(tritonExpr| tl.zeros(($dims:tritonExpr,*), $name:ident=$dt:tritonDType)) =>
      return (← `(tritonExpr| tl.zeros([$dims,*], $name:ident=$dt:tritonDType))).raw
  | `(tritonStmt| for $i:ident in range(0, $stop:tritonExpr) { $body:tritonStmt* }) =>
      return (← `(tritonStmt| for $i:ident in range($(0), $stop:tritonExpr, $(1)) { $body* })).raw
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr) { $body:tritonStmt* }) =>
      return (← `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $(1)) { $body* })).raw
  | `(tritonStmt| for $i:ident in range(0, $stop:tritonExpr, $step:tritonExpr) { $body:tritonStmt* }) =>
      return (← `(tritonStmt| for $i:ident in range($(0), $stop:tritonExpr, $step:tritonExpr) { $body* })).raw
  | _ => return raw

declare_syntax_cat tritonCallBinding
syntax ident " := " term : tritonCallBinding
syntax (name:=withCall) "with_triton_call " term " call_args " "[" tritonCallBinding,* "]" " in "
  "triton " RawSourceText.body : term

syntax (name:=withSignature) "with_triton_signature " term " in " "triton " RawSourceText.body : term

private def dtypeValue (value : Expr) : TermElabM Triton.SourceDType := do
  let value ← whnf value
  let kinds : List (Name × Triton.SourceDType) :=
    [(``Triton.SourceDType.fp16,.fp16),(``Triton.SourceDType.bf16,.bf16),
     (``Triton.SourceDType.fp32,.fp32),(``Triton.SourceDType.fp64,.fp64),
     (``Triton.SourceDType.f8e4,.f8e4),(``Triton.SourceDType.f8e5,.f8e5),
     (``Triton.SourceDType.i8,.i8),(``Triton.SourceDType.i16,.i16),
     (``Triton.SourceDType.i32,.i32),(``Triton.SourceDType.i64,.i64),
     (``Triton.SourceDType.u8,.u8),(``Triton.SourceDType.u16,.u16),
     (``Triton.SourceDType.u32,.u32),(``Triton.SourceDType.u64,.u64),
     (``Triton.SourceDType.boolean,.boolean)]
  if let some (_,kind) := kinds.find? (fun p => value.isConstOf p.1) then return kind
  throwError "call signature dtypes must be statically known"

private def scalarTypeValue (value : Expr) : TermElabM ScalarType := do
  let value ← whnf value
  if value.isConstOf ``ScalarType.fp32 then return .fp32
  if value.isConstOf ``ScalarType.fp64 then return .fp64
  if value.isConstOf ``ScalarType.i32 then return .i32
  if value.isConstOf ``ScalarType.i64 then return .i64
  if value.isConstOf ``ScalarType.u32 then return .u32
  if value.isConstOf ``ScalarType.u64 then return .u64
  throwError "runtime scalar type must be fp32, fp64, i32, i64, u32 or u64"

private def dtypeText : Triton.SourceDType → String
  | .fp16 => "fp16" | .bf16 => "bf16" | .fp32 => "fp32" | .fp64 => "fp64" | .f8e4 => "f8e4" | .f8e5 => "f8e5"
  | .i8 => "i8" | .i16 => "i16" | .i32 => "i32" | .i64 => "i64"
  | .u8 => "u8" | .u16 => "u16" | .u32 => "u32" | .u64 => "u64" | .boolean => "boolean"

private def scalarTypeText : ScalarType → String
  | .fp32 => "fp32" | .fp64 => "fp64" | .i32 => "i32" | .i64 => "i64" | .u32 => "u32" | .u64 => "u64"

private partial def rejectBodyMetadata (raw : Syntax) : TermElabM Unit := withRef raw do
  if raw.getKind == ``tritonCallSignature then
    throwErrorAt raw "call-signature metadata belongs outside the pasted body"
  if let `(tritonStmt| tl.region $_:ident = $_:tritonDType $[, $_:ident = $_:tritonDType]*) := raw then
    throwErrorAt raw "pointer types belong in the call signature, outside the pasted body"
  if let `(tritonStmt| tl.param $_:ident : $_:tritonDType) := raw then
    throwErrorAt raw "runtime scalar types belong in the call signature, outside the pasted body"
  for arg in raw.getArgs do rejectBodyMetadata arg

private partial def staticNatBound (constants assigned : List Name)
    (e : TSyntax `tritonExpr) : TermElabM (Option (TSyntax `term)) := do
  match e with
  | `(tritonExpr| ($inner:tritonExpr)) => staticNatBound constants assigned inner
  | `(tritonExpr| $n:num) =>
      -- Triton gives a larger number another type than int32.
      if n.getNat < 2 ^ 31 then return some (← `(($n : Nat))) else return none
  | `(tritonExpr| $($term:term)) =>
      let value ← elabTerm term none
      if ← isDefEq (← inferType value) (mkConst ``Nat) then return some term else return none
  | `(tritonExpr| $id:ident) =>
      let name := id.getId.eraseMacroScopes
      unless constants.contains name && !assigned.contains name do return none
      let term : TSyntax `term := ⟨id.raw⟩
      let value ← elabTerm term none
      if ← isDefEq (← inferType value) (mkConst ``Nat) then return some term else return none
  | `(tritonExpr| tl.cdiv($a:tritonExpr, $b:tritonExpr)) => do
      -- With a runtime argument it is arithmetic on tensors and no number of Python.
      if mentionsCallValue e then return none
      let some a ← staticNatBound constants assigned a | return none
      let some b ← staticNatBound constants assigned b | return none
      return some (← `(term| ((($a:term + $b:term - 1) / $b:term) : Nat)))
  | _ => return none

/-- A source bound translated by `StaticRanges` or `IntegerCallSyntax`. -/
private def markedStaticBound? (term : TSyntax `term) : Option (TSyntax `term) := do
  let `((($m) : $ty:ident)) := term | none
  guard (ty.getId.eraseMacroScopes == `VeriTile.Triton.DSL.StaticRangeBound)
  return m

/-- These adapters have already turned `//` and `tl.cdiv` into natural
division. Check their divisors in the suite that evaluates the bound. An
unmarked Lean term is a value supplied by the caller. -/
private def boundChecks (bound : TSyntax `term) : MacroM (Array Syntax) := do
  let mut checks := #[]
  for node in bound.raw.topDown do
    if let `($_:term / $d:term) := node then
      unless (lengthValue? d).any (· > 0) do
        checks := checks.push (← withRef d `(tritonStmt| tl.static_assert($(($d : Nat)) != 0))).raw
  return checks

/-- A per-call size has already been supplied before executing the body.
Select the existing constant-bound range constructor only for known immutable
Nat bounds. Runtime locals and signed casts retain their dynamic range path. -/
private def specializeRange (constants assigned : List Name) (raw : Syntax) : TermElabM (Array Syntax) := withRef raw do
  -- Preserve each Python expression before specializing its value to a Lean
  -- number. The check belongs to the same suite as the range.
  let keep (bounds : List (TSyntax `tritonExpr)) (loop : TSyntax `tritonStmt) :=
    liftMacroM (RangeForms.checkedBounds bounds #[loop.raw])
  if let `(tritonStmt| for $i:ident in range($n:tritonExpr) { $body:tritonStmt* }) := raw then
    if let some count ← staticNatBound constants assigned n then
      -- A bound marked by the `tl.static_range` adapters: the index is a
      -- Python integer, not the int32 tensor of a `range` loop.
      if let some m := markedStaticBound? count then
        let checks ← liftMacroM (boundChecks m)
        return checks.push (← liftMacroM `(tritonStmt| for $i in tl.static_range($($m)) { $body* })).raw
      return ← keep [n] (← liftMacroM `(tritonStmt| tl.for $i in $($count) { $body* }))
  if let `(tritonStmt| for $i:ident in range($a:tritonExpr, $b:tritonExpr) { $body:tritonStmt* }) := raw then
    if let some start ← staticNatBound constants assigned a then
      if let some stop ← staticNatBound constants assigned b then
        return ← keep [a, b] (← liftMacroM `(tritonStmt| for $i in range($($start), $($stop), $(1)) { $body* }))
  if let `(tritonStmt| for $i:ident in range($a:tritonExpr, $b:tritonExpr, $c:tritonExpr) { $body:tritonStmt* }) := raw then
    if let some start ← staticNatBound constants assigned a then
      if let some stop ← staticNatBound constants assigned b then
        if let some step ← staticNatBound constants assigned c then
          return ← keep [a, b, c] (← liftMacroM `(tritonStmt| for $i in range($($start), $($stop), $($step)) { $body* }))
  return #[raw]

private partial def specializeRanges (constants assigned : List Name) (raw : Syntax) : TermElabM Syntax := withRef raw do
  let args ← raw.getArgs.mapM (specializeRanges constants assigned)
  if raw.isOfKind nullKind then
    return raw.setArgs (← args.mapM (specializeRange constants assigned)).flatten
  return raw.setArgs args

private partial def withoutPlace : Syntax → Syntax
  | .node _ kind args => .node .none kind (args.map withoutPlace)
  | .atom _ value => .atom .none value
  | .ident _ text name resolved => .ident .none text name resolved
  | .missing => .missing

/-- A value without a place in the file stands where `use` reads it. -/
private partial def placedAt (use value : Syntax) : Syntax :=
  let info : SourceInfo → SourceInfo
    | .none => SourceInfo.fromRef use
    | known => known
  match value with
  | .node i kind args => .node (info i) kind (args.map (placedAt use))
  | .atom i value => .atom (info i) value
  | .ident i text name resolved => .ident (info i) text name resolved
  | .missing => .missing

/-- Immutable runtime integers are supplied by the invocation, not promoted to
Python constexprs. This specializes the mathematical index projection; native
ABI-width bounds remain the caller's explicit contract obligation. -/
private partial def bindSourceValues (values : List (Name × TSyntax `tritonExpr)) (raw : Syntax) :
    MacroM Syntax := withRef raw do
  if raw.isIdent then
    if let some (_, value) := values.find? (fun p => p.1 == raw.getId.eraseMacroScopes) then
      return placedAt raw value.raw
  if let `(tritonExpr| $id:ident) := raw then
    if let some (_, value) := values.find? (fun p => p.1 == id.getId.eraseMacroScopes) then
      return placedAt raw value.raw
  let expression : TSyntax `tritonExpr := ⟨raw⟩
  if let some (receiver, dtype) := methodCast? expression then
    let next ← bindSourceValues values receiver.raw
    if next != receiver.raw then
      let receiver : TSyntax `tritonExpr := ⟨next⟩
      return (← `(tritonExpr| ($receiver).to($dtype:tritonDType))).raw
  match raw with
  | .node info kind args => return .node info kind (← args.mapM (bindSourceValues values))
  | _ => return raw

private def rejectArgumentMutation (names : List Name) (raw : Syntax) : TermElabM Unit := do
  if let some name := (Constants.assignedNames raw).find? fun name => names.contains name.eraseMacroScopes then
    throwErrorAt raw "`{name}` is a value that the kernel takes from its module or its call, and this body assigns it; \
      give the variable another name"

/-- A top-level self-cast preserves the source argument as a runtime register.
Other mutations still fail closed until their control-flow joins are modeled. -/
private def argumentSignedCast? (raw : Syntax) : Option Name := do
  let `(tritonStmt| $target:ident = $value:tritonExpr) := raw | none
  let (receiver,dtype) ← (methodCast? value) <|> (match value with
    | `(tritonExpr| tl.cast($receiver:tritonExpr, $dtype:tritonDType)) => some (receiver,dtype)
    | _ => none)
  let name ← if receiver.raw.isIdent then some receiver.raw.getId.eraseMacroScopes
    else match receiver with
      | `(tritonExpr| $name:ident) => some name.getId.eraseMacroScopes
      | _ => none
  match dtype with
  | `(tritonDType| tl.int8) | `(tritonDType| tl.int16)
  | `(tritonDType| tl.int32) | `(tritonDType| tl.int64) => pure ()
  | _ => none
  if target.getId.eraseMacroScopes == name
    then some target.getId.eraseMacroScopes else none

/-- Specialize call integers through their checked, pure self-casts. Every
source assignment remains an instruction; later uses receive the cast value,
rather than the original argument. Floating operations are not propagated. -/
private def bindInvocationStatements (values : List (Name × TSyntax `tritonExpr))
    (captured : List Name) (stmts : Array (TSyntax `tritonStmt)) :
    MacroM (Array (TSyntax `tritonStmt)) := do
  let mut current := values
  let mut result := #[]
  for stmt in stmts do
    if let some name := argumentSignedCast? stmt.raw then
      if captured.contains name then
        let `(tritonStmt| $target:ident = $rhs:tritonExpr) := stmt
          | Macro.throwErrorAt stmt "expected an integer argument self-cast"
        let rhs : TSyntax `tritonExpr := ⟨← bindSourceValues current rhs.raw⟩
        result := result.push (← withRef stmt `(tritonStmt| $target:ident = $rhs:tritonExpr))
        current := current.map (fun entry => if entry.1 == name then (name,rhs) else entry)
        continue
    result := result.push ⟨← bindSourceValues current stmt.raw⟩
  return result

/-- Literal specialization cannot erase the source argument's FP32 rounding.
Accept it only when elaboration already placed every use under FP32 evaluation.
Other contexts use the ordinary runtime register interface. -/
private partial def checkFP32CallPrecision (expression : Expr) (fp32 : Bool := Bool.false) : TermElabM Unit := do
  if expression.isAppOf ``CallValue.fp32 then
    unless fp32 do throwError "per-call FP32 literal requires an FP32 computation context; use runtime scalar binding"
    return
  if expression.isAppOf ``ComputeOp.alg then
    let args := expression.getAppArgs
    if args.size ≥ 2 then
      checkFP32CallPrecision args.back! (args[args.size-2]!.isConstOf ``ComputeDType.fp32)
      return
  if expression.isAppOf ``Op.withPrecision then
    let args := expression.getAppArgs
    if args.size ≥ 2 then
      checkFP32CallPrecision args.back! (args[args.size-2]!.isConstOf ``IndexComputePrecision.fp32)
      return
  match expression with
  | .app f a => checkFP32CallPrecision f fp32; checkFP32CallPrecision a fp32
  | .lam _ type body _ | .forallE _ type body _ =>
      checkFP32CallPrecision type fp32
      checkFP32CallPrecision body fp32
  | .letE _ type value body _ =>
      checkFP32CallPrecision type fp32
      checkFP32CallPrecision value fp32
      checkFP32CallPrecision body fp32
  | .mdata _ value | .proj _ _ value => checkFP32CallPrecision value fp32
  | _ => pure ()

/-- A bare function-terminal return falls through the same function end.
Nested and nonterminal returns retain the ordinary control-flow checks. -/
private def withoutTerminalReturn (stmts : Array (TSyntax `tritonStmt)) :
    Array (TSyntax `tritonStmt) :=
  match stmts.back? with
  | some st => if st.raw.getKind == ``tritonReturn then stmts.pop else stmts
  | none => stmts

/-- Specialize only finite dtype discriminators in caller metadata. Source
statements are elaborated unchanged in every branch. Recursive or indexed
inductives and kernel runtime values are never case-split by this helper. -/
private def finitePointerDiscriminator? (profile : Expr) : TermElabM (Option FVarId) := do
  let entries ← bindings pure (← mkAppM ``Triton.CallSignature.pointers #[profile])
  for (_, kind) in entries do
    let kind ← whnf kind
    if kind.isConst then continue
    for id in (collectFVars {} kind).fvarIds do
      let type ← whnf (← inferType (mkFVar id))
      let .const typeName _ := type | continue
      let .inductInfo info ← getConstInfo typeName | continue
      unless info.numParams == 0 && info.numIndices == 0 &&
          !info.ctors.isEmpty && info.ctors.length ≤ 32 do continue
      let finite ← info.ctors.allM fun ctor => do
        let .ctorInfo c ← getConstInfo ctor | return Bool.false
        return c.numFields == 0
      if finite then return some id
  return none

private partial def elaborateCall (profile : TSyntax `term) (raw : Syntax)
    (callValues : Option (Array (TSyntax `tritonCallBinding))) (expected : Option Expr) : TermElabM Expr := do
      let parsed := BodyReader.ownForms own_modules% (← getEnv) (← BodyReader.read raw)
      let `(lowered_triton { $stmts:tritonStmt* }) := parsed
        | throwErrorAt raw "expected a complete Triton function body"
      let stmts := withoutTerminalReturn stmts
      let stmts ← liftMacroM <| SourceBinding.markReusedIndices stmts
      let profile ← elabTermEnsuringType profile (mkConst ``Triton.CallSignature)
      let profile ← instantiateMVars profile
      if let some discriminator ← finitePointerDiscriminator? profile then
        let goal ← mkFreshExprSyntheticOpaqueMVar (mkConst ``Triton.ComputeKernel)
        let branches ← goal.mvarId!.cases discriminator
        for branch in branches do
          branch.mvarId.withContext do
            let selected ← exprToSyntax (branch.subst.apply profile)
            let result ← elaborateCall selected raw callValues (some (← branch.mvarId.getType))
            branch.mvarId.assign result
        return ← instantiateMVars goal
      let pointers ← bindings dtypeValue (← mkAppM ``Triton.CallSignature.pointers #[profile])
      let floating ← bindings pure (← mkAppM ``Triton.CallSignature.floatingPointers #[profile])
      let mut storageBindings : List (Ident × TSyntax `term) := []
      let mut aliases : List (Expr × Ident) := []
      let mut floatingPointers : List (String × Ident) := []
      for (name, value) in floating do
        let mut selectedAlias := none
        for (previous, id) in aliases do
          if ← isDefEq value previous then selectedAlias := some id
        let id ← match selectedAlias with
          | some id => pure id
          | none => do
            let fresh ← mkFreshId
            let id := mkIdent (Name.mkSimple ("veritile_storage_" ++ (fresh.toString.map (fun c => if c.isAlphanum then c else '_'))))
            aliases := aliases ++ [(value,id)]
            storageBindings := storageBindings ++ [(id,← exprToSyntax value)]
            pure id
        floatingPointers := floatingPointers ++ [(name,id)]
      let scalars ← bindings scalarTypeValue (← mkAppM ``Triton.CallSignature.scalars #[profile])
      let constants ← (← listValues (← mkAppM ``Triton.CallSignature.constexpr #[profile])).mapM stringValue
      let readPorts ← (← listValues (← mkAppM ``Triton.CallSignature.readPorts #[profile])).mapM stringValue
      let writePorts ← (← listValues (← mkAppM ``Triton.CallSignature.writePorts #[profile])).mapM stringValue
      let naturalViews ← (← listValues (← mkAppM ``Triton.CallSignature.naturalViews #[profile])).mapM stringValue
      for ports in [readPorts,writePorts] do
        unless ports.eraseDups.length == ports.length && ports.all (fun name =>
            (pointers.map Prod.fst ++ floatingPointers.map Prod.fst).contains name) do
          throwError "memory ports must be distinct pointer parameter names"
      let names := pointers.map Prod.fst ++ floatingPointers.map Prod.fst ++ scalars.map Prod.fst ++ constants
      unless names.eraseDups.length == names.length do throwError "duplicate name in call signature"
      let sourceConstants ← bindings stringValue (← mkAppM ``Triton.CallSignature.sourceConstants #[profile])
      let imports ← bindings stringValue (← mkAppM ``Triton.CallSignature.unaryImports #[profile])
      let moduleNames := sourceConstants.map Prod.fst ++ imports.map Prod.fst
      unless moduleNames.eraseDups.length == moduleNames.length &&
          moduleNames.all (fun name => !names.contains name) do
        throwError "module bindings must be distinct from parameters and each other"
      liftMacroM <| SourceBindings.validateUnary imports
      let environment ← getEnv
      let sourceValues ← sourceConstants.mapM fun (name,source) =>
        liftMacroM <| SourceBindings.constant environment name source
      for stmt in stmts do rejectArgumentMutation (sourceValues.map Prod.fst) stmt.raw
      let stmts ← liftMacroM <| stmts.mapM fun stmt => do
        let lowered ← SourceBindings.lowerUnary imports stmt.raw
        return (⟨← bindSourceValues sourceValues lowered⟩ : TSyntax `tritonStmt)
      for stmt in stmts do rejectBodyMetadata stmt.raw
      -- The body may assign the name of a constexpr or of an argument of the
      -- call, which makes it a variable from there on.
      let assigned := (stmts.toList.flatMap fun st => Constants.assignedNames st.raw).eraseDups
      let runtime := scalars.map fun (name, _) => Name.mkSimple name
      SourceBinding.checkPointers (stmts.map (·.raw))
      let stmts : Array (TSyntax `tritonStmt) :=
        ((← liftMacroM <| SourceBinding.unrollAnnotated (stmts.toList.map (·.raw))).map (⟨·⟩)).toArray
      liftMacroM <| ConstexprAnnotations.check runtime (stmts.map (·.raw))
      for st in stmts do
        liftMacroM <| RangeForms.rejectRuntimeCounts runtime st.raw
      let changed := (constants.map Name.mkSimple).filter assigned.contains
      let flags ← (constants.map Name.mkSimple).filterM fun name => do
        let some decl := (← getLCtx).findFromUserName? name | return Bool.false
        return (← whnfR (← instantiateMVars decl.type)).isConstOf ``Bool
      let scope ← SourceBinding.initial runtime changed (changed ++ flags)
      let pointerNames := (pointers.map Prod.fst ++ floatingPointers.map Prod.fst).map Name.mkSimple
      let followed := if stmts.any (RangeForms.isMark ·.raw) then (stmts.toList.flatMap (RangeForms.indexNames ·.raw)).eraseDups else []
      let scope := {scope with pointers := pointerNames, followed}
      SourceBinding.checkFinishedIndices runtime (stmts.toList.map (·.raw))
      let start := pointers.map (fun (name, type) => (Name.mkSimple name, (LoopCarries.signatureType? (dtypeText type)).map ("*" ++ ·))) ++
        floatingPointers.map (fun (name, _) => (Name.mkSimple name, none)) ++
        scalars.map (fun (name, type) => (Name.mkSimple name, LoopCarries.signatureType? (scalarTypeText type)))
      let carried ← LoopCarries.apply start (stmts.toList.map (·.raw))
      let bound ← SourceBinding.bindStatements scope carried
      let hidden := scope.arguments.map (·.1)
      let constants := constants.map fun name =>
        if hidden.contains (Name.mkSimple name) then (SourceBinding.argumentName (Name.mkSimple name)).toString (escape := Bool.false)
        else name
      SourceBinding.withHidden [] hidden do
      -- `tl.range` and the multi-argument `tl.static_range` become the loop
      -- forms the source passes below read.
      let ranged ← liftMacroM (RangeForms.rewrite (mkNullNode bound) followed)
      let stmts : Array (TSyntax `tritonStmt) := (ranged[0]?.getD (mkNullNode bound)).getArgs.map (⟨·⟩)
      let selfCast (name : Name) (st : TSyntax `tritonStmt) : Bool := argumentSignedCast? st.raw == some name
      let reassigned := scalars.filterMap fun (name, kind) =>
        let name := Name.mkSimple name
        if (kind matches .i32 | .i64) && stmts.any fun st =>
            !selfCast name st && (Constants.assignedNames st.raw).contains name
        then some name else none
      let mut values : List (Name × TSyntax `tritonExpr) := []
      let captured := if callValues.isSome then
        scalars.filterMap (fun (name,kind) =>
          if (kind matches .i32 | .i64) &&
              !reassigned.contains (Name.mkSimple name) && stmts.any (selfCast (Name.mkSimple name))
          then some (Name.mkSimple name) else none)
        else []
      let mut fp32Values := Bool.false
      if let some args := callValues then
        for arg in args do
          let `(tritonCallBinding| $id:ident := $value:term) := arg
            | throwErrorAt arg "invalid call argument binding"
          let name := id.getId.eraseMacroScopes
          if values.any (fun p => p.1 == name) then throwErrorAt arg "duplicate call argument binding"
          let some (_, kind) := scalars.find? (fun p => p.1 == name.toString)
            | throwErrorAt arg "binding is not a runtime scalar parameter"
          let value : TSyntax `term := ⟨SourceBinding.renameHidden hidden value⟩
          let argument ← elabTerm value none
          let dtype ← inferType argument
          let expression ← match kind with
            | .fp32 => do
                unless ← isDefEq dtype (mkConst ``Real) do
                  throwErrorAt value "per-call FP32 literal must have a Real carrier"
                fp32Values := Bool.true
                liftMacroM `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.fp32 $value:term : ℝ)))
            | .i32 => do
                if ← isDefEq dtype (mkConst ``Nat) then
                  liftMacroM `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural32 $value:term : Nat)))
                else if ← isDefEq dtype (mkConst ``Int) then
                  liftMacroM `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer32 $value:term : Int)))
                else throwErrorAt value "per-call integer value must have a Nat or Int carrier"
            | .i64 => do
                if ← isDefEq dtype (mkConst ``Nat) then
                  liftMacroM `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.natural64 $value:term : Nat)))
                else if ← isDefEq dtype (mkConst ``Int) then
                  liftMacroM `(tritonExpr| $((VeriTile.Triton.DSL.CallValue.integer64 $value:term : Int)))
                else throwErrorAt value "per-call integer value must have a Nat or Int carrier"
            | .u32 | .u64 => throwErrorAt value "an unsigned runtime argument is bound through integer_args"
            | .fp64 => throwErrorAt value "per-call FP64 specialization is unsupported; use runtime scalar binding"
          values := values ++ [(name, expression)]
        unless scalars.all (fun (name,kind) =>
            (kind matches .fp32 | .fp64) || values.any (fun p => p.1.toString == name)) do
          throwError "every integer runtime scalar needs an explicit call binding"
        for stmt in stmts do
          if (argumentSignedCast? stmt.raw).any captured.contains then continue
          rejectArgumentMutation ((values.map Prod.fst).filter (!reassigned.contains ·)) stmt.raw
      -- An argument that the body assigns starts as a variable with its value.
      let starts ← liftMacroM <| (values.filter fun entry => reassigned.contains entry.1).mapM fun (name, value) => do
        let id := mkIdent name
        `(tritonStmt| $id:ident = $value:tritonExpr)
      let bodyValues := values.filter fun entry => !reassigned.contains entry.1
      let stmts ← liftMacroM <| bindInvocationStatements bodyValues captured stmts
      let stmts := starts.toArray ++ stmts
      let (constantBindings,prepared) ← liftMacroM <|
        RawBodyConstants.prepare (constants.map Name.mkSimple) [] (pointerNames ++ scalars.map (.mkSimple ·.1)) stmts.toList
      let mut weakConstants : List (Name × TSyntax `tritonExpr) := []
      for constant in constants do
        -- An assigned constexpr is written out already.
        if hidden.any fun name => (SourceBinding.argumentName name).toString (escape := Bool.false) == constant then continue
        let name := Name.mkSimple constant
        let id : TSyntax `term := ⟨mkIdent name⟩
        let value ← elabTerm id none
        let dtype ← inferType value
        if (← isDefEq dtype (mkConst ``Nat)) || (← isDefEq dtype (mkConst ``Bool)) ||
            (← isDefEq dtype (mkConst ``String)) then continue
        let expression ←
          if ← isDefEq dtype (mkConst ``Int) then
            liftMacroM `(tritonExpr| $(($id:term : Int)))
          else if ← isDefEq dtype (mkConst ``Real) then
            liftMacroM `(tritonExpr| $(($id:term : ℝ)))
          else if ← isDefEq dtype (mkConst ``Bool) then
            liftMacroM `(tritonExpr| $(($id:term : Bool)))
          else throwError "unsupported constexpr carrier; expected Nat, Int, Real, Bool or String"
        weakConstants := weakConstants ++ [(name, ⟨withoutPlace expression.raw⟩)]
      let stmts ← liftMacroM <| prepared.toArray.mapM fun st => do
        return (⟨← bindSourceValues weakConstants st.raw⟩ : TSyntax `tritonStmt)
      let parserEnv ← getEnv
      let stmts ← liftMacroM <| stmts.mapM fun stmt =>
        return (⟨← normalizeRawBody parserEnv (← PositionalBlockPointer.normalize (← RawBodyControl.normalize stmt.raw))⟩ : TSyntax `tritonStmt)
      let stmts ← liftMacroM <| stmts.mapM fun stmt =>
        return (⟨← PythonConstants.lower stmt.raw⟩ : TSyntax `tritonStmt)
      let (reads, writes) := Metadata.blockRegions stmts.toList
      for region in reads ++ writes do
        unless region.raw.isIdent do throwErrorAt region "call signature requires named external pointer parameters"
      for (regions,ports) in [(reads,readPorts),(writes,writePorts)] do
        unless ports.isEmpty do
          for region in regions do
            let `(term| $id:ident) := region | throwErrorAt region "expected a pointer parameter"
            unless ports.contains id.getId.eraseMacroScopes.toString do
              throwErrorAt region "observed memory access is missing from the declared call ports"
      let term ← liftMacroM do
        let mut declarations : Array (TSyntax `tritonStmt) := #[← `(tritonStmt| tl.call_signature)]
        unless readPorts.isEmpty && writePorts.isEmpty do
          let explicitPorts (names : List String) : Array (TSyntax `term) :=
            (names.map (fun name => (⟨mkIdent (Name.mkSimple name)⟩ : TSyntax `term))).toArray
          let inputs := if readPorts.isEmpty then reads.toArray else explicitPorts readPorts
          let outputs := if writePorts.isEmpty then writes.toArray else explicitPorts writePorts
          declarations := declarations.push (← `(tritonStmt| tl.ports inputs=[$inputs,*], outputs=[$outputs,*]))
        let mut dtypeBindings : List (String × TSyntax `term) := []
        for (name, kind) in pointers do
          let id := mkIdent (Name.mkSimple name)
          let some dt ← dtypeSyntaxOfName? (SourceDType.dtypeName kind)
            | Macro.throwError "unsupported pointer dtype"
          let dt ← if naturalViews.contains name then `(tritonDType| tl.natural_view) else pure dt
          declarations := declarations.push (← `(tritonStmt| tl.region $id:ident = $dt:tritonDType))
          let dtypeTerm ← match kind with
            | .fp16 => pure (some (← `(FloatDType.fp16)))
            | .bf16 => pure (some (← `(FloatDType.bf16)))
            | .fp32 => pure (some (← `(FloatDType.fp32)))
            | .fp64 => pure (some (← `(FloatDType.real)))
            | .f8e4 => pure (some (← `(FloatDType.f8e4)))
            | .f8e5 => pure (some (← `(FloatDType.f8e5)))
            | _ => pure none
          if let some dtypeTerm := dtypeTerm then dtypeBindings := dtypeBindings ++ [(name,dtypeTerm)]
        for (name, dtype) in floatingPointers do
          let id := mkIdent (Name.mkSimple name)
          declarations := declarations.push (← `(tritonStmt| tl.region $id:ident = storage_dtype($dtype:ident)))
          dtypeBindings := dtypeBindings ++ [(name,⟨dtype.raw⟩)]
        for (name, kind) in scalars do
          let bound := values.any fun p => p.1.toString == name
          if !bound && kind matches .i32 then
            Macro.throwError "int32 runtime arguments require an explicit call_args binding"
          if !bound && kind matches .u32 | .u64 then
            Macro.throwError "unsigned runtime arguments require an explicit integer_args binding"
          let id := mkIdent (Name.mkSimple name)
          let dtName := match kind with
            | .fp32 => `tl.float32 | .fp64 => `tl.float64 | .i64 => `tl.int64
            | .i32 => `tl.int32 | .u32 => `tl.uint32 | .u64 => `tl.uint64
          let some dt ← dtypeSyntaxOfName? dtName
            | Macro.throwError "unsupported scalar dtype"
          declarations := declarations.push (← if bound then `(tritonStmt| tl.bound_argument $id:ident : $dt:tritonDType)
            else `(tritonStmt| tl.param $id:ident : $dt:tritonDType))
        RawBodyDTypeControl.emit dtypeBindings (fun selected => do
          let mut body := selected
          for (name, kind) in pointers do
            body ← RawBodyStores.lower (fun value => do
              if kind == .boolean then return ← SourceDType.storeValue kind value
              let some dtype ← dtypeSyntaxOfName? (SourceDType.dtypeName kind)
                | Macro.throwError "unsupported implicit store dtype"
              withRef value `(tritonExpr| tl.implicit_store_cast($value:tritonExpr, $dtype:tritonDType)))
              [Name.mkSimple name] body
          for (name, dtype) in floatingPointers do
            body ← RawBodyStores.lower (fun value => withRef value
              `(tritonExpr| tl.implicit_store_cast($value:tritonExpr, storage_dtype($dtype:ident)))) [Name.mkSimple name] body
          body ← RawBodyNestedLoads.lower body
          let emitted := declarations ++ body.toArray
          `(lowered_triton { $emitted* })) stmts.toList
      let elaborate (term : TSyntax `term) : TermElabM Expr := do
        let term ← liftMacroM <| constantBindings.reverse.foldlM (init:=term) fun body (name,value) =>
          `(let $name:ident : Nat := $value:term; $body:term)
        let term ← liftMacroM <| storageBindings.reverse.foldlM (init:=term) fun body (name,value) =>
          `(let $name:ident : FloatDType := $value:term; $body:term)
        let term : TSyntax `term := ⟨← specializeRanges (constants.map Name.mkSimple) [] term.raw⟩
        ElaborationErrors.explained assigned bound.toList (← getRef) raw (elabTerm term expected)
      let result ← elaborate term
      let result ← if fp32Values then do
        synthesizeSyntheticMVarsNoPostponing
        let result ← instantiateMVars result
        checkFP32CallPrecision result
        pure result
        else pure result
      -- Provenance markers guide source typing only. Erase them after the
      -- typed operations (including integer-to-float conversion) are fixed.
      return result.replace fun e =>
        if e.isAppOfArity ``CallValue.fp32 1 ||
            e.isAppOfArity ``CallValue.natural 1 ||
            e.isAppOfArity ``CallValue.integer 1 ||
            e.isAppOfArity ``CallValue.natural32 1 || e.isAppOfArity ``CallValue.integer32 1 ||
            e.isAppOfArity ``CallValue.natural64 1 ||
            e.isAppOfArity ``CallValue.integer64 1 then some e.appArg! else none

@[term_elab withSignature] def elaborateSignature : TermElab := fun stx expected =>
  elaborateCall ⟨stx[1]⟩ stx.getArgs.back! none expected

@[term_elab withCall] def elaborateInvocation : TermElab := fun stx expected => do
  let args := stx[4].getSepArgs.map (fun arg => (⟨arg⟩ : TSyntax `tritonCallBinding))
  elaborateCall ⟨stx[1]⟩ stx.getArgs.back! (some args) expected

end DSL.CallSignature


end VeriTile.Triton
