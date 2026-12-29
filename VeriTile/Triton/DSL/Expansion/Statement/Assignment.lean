/-
VeriTile.Triton.DSL.Expansion.Statement.Assignment

The expansion of assignments: tuples, loads, values and updates such as `+=`.
-/

import VeriTile.Triton.DSL.Expansion.Statement.Site

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000

namespace VeriTile.Triton.DSL

namespace StatementSite

/-- The type in which the load that is assigned to `dest` reads its cells. -/
def loadDTypeHint (site : StatementSite) (dest : Ident) (p : TSyntax `tritonExpr) : MacroM (Option DInfo) := do
  let regionHint := site.pointerDTypeHint p
  -- What a variable is used for says nothing about a load of floats.
  let pinHint : Option DInfo :=
    if readsFloats site.pointers p then none
    else if site.intPinned.contains dest.getId.toString then some .int
    else if site.pinned.contains dest.getId.toString then some .nat
    else none
  pure (regionHint.orElse (fun _ => pinHint))

/-- The result of an int1 cast is Bool, but an explicitly integer mask buffer
must still be read through the integer memory channel. As with tl.where,
integer truthiness is a nonzero comparison, not a bool-typed load. -/
def integerBoolLoadCast (site : StatementSite) (p : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonMemKwarg)
    (mask : Option (TSyntax `tritonExpr)) : MacroM (Option EOut) := do
  let hint := site.pointerDTypeHint p
  if hint != some DInfo.int && hint != some DInfo.int32 then return none
  let loaded := (← expandLoad site.expandExpr site.expandStaticPtrExpr site.env p kwargs (elementType := ← site.elementType? p)
    (defaultDType := hint) (positionalMask := mask)).forgetStorageWidth
  ensureDType .int loaded.dtype "integer load cast to int1"
  let zero ← coerceShape (← `(Op.constInt 0)) SInfo.scalar loaded.shape
    "integer load cast to int1"
  let (bc, _) ← broadcastTerm loaded.shape loaded.shape "integer load cast to int1"
  return some ⟨← `(Op.ne ComparableDType.int $bc $loaded.term $zero),
    .bool, loaded.shape, none, none⟩

/-- `integerBoolLoadCast` on a load that is cast to Bool. -/
def integerBoolLoadCast? (site : StatementSite) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  match e with
  | `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to(tl.int1))
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to(tl.int1)) =>
      site.integerBoolLoadCast p kwargs (some mask)
  | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to(tl.int1))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to(tl.int1)) =>
      site.integerBoolLoadCast p kwargs none
  | _ => return none

/-- Preserve signed source storage and apply explicit i32 narrowing before
assignment inference. Same-width i32 casts retain their existing AST. -/
def signedLoadCast? (site : StatementSite) (dest : Ident) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  match e with
  | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to(tl.int32))
  | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to(tl.int64))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to(tl.int32))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to(tl.int64)) =>
      let hint ← site.loadDTypeHint dest p
      if hint == some DInfo.int || hint == some DInfo.int32 then
        let loaded ← expandLoad site.expandExpr site.expandStaticPtrExpr site.env p kwargs (elementType := ← site.elementType? p)
          (defaultDType := hint)
        let same32 := match e with
          | `(tritonExpr| (tl.load($_ $[, $_:tritonMemKwarg]*)).to(tl.int32))
          | `(tritonExpr| tl.load($_ $[, $_:tritonMemKwarg]*).to(tl.int32)) => Bool.true
          | _ => Bool.false
        if same32 then
          if let some cast ← machineIntegerCast? (← `(tritonDType| tl.int32)) loaded then
            return some cast
        return some loaded.forgetStorageWidth
      return none
  | _ => return none

/-- Read integer cells at their source dtype before applying a machine
destination cast. In particular, int64 seeds remain signed loads. -/
partial def machineLoadCast? (site : StatementSite) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  let cast? ← match e with
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
        pure (some (← `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)), dt))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
        pure (some (← `(tritonExpr| tl.load($p $[, $kwargs:tritonMemKwarg]*)), dt))
    | `(tritonExpr| tl.cast($a:tritonExpr, $dt:tritonDType)) => pure (some (a, dt))
    | _ => pure (methodCast? e)
  let some (a, dt) := cast? | return none
  if (unsignedCastWidth? dt).isNone && !signedMachineCast dt then return none
  let rec loadInteger (a : TSyntax `tritonExpr) : MacroM (Option EOut) := do
    match a with
    | `(tritonExpr| ($inner:tritonExpr)) => loadInteger inner
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
        let hint := site.pointerDTypeHint p
        if hint != some DInfo.int && hint != some DInfo.int32 &&
            hint != some DInfo.int8 && hint != some DInfo.nat then return none
        return ← machineIntegerCast? dt (← expandLoad site.expandExpr site.expandStaticPtrExpr
          site.env p kwargs (elementType := ← site.elementType? p) (defaultDType := hint) (positionalMask := some mask))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
        let hint := site.pointerDTypeHint p
        if hint != some DInfo.int && hint != some DInfo.int32 &&
            hint != some DInfo.int8 && hint != some DInfo.nat then return none
        return ← machineIntegerCast? dt (← expandLoad site.expandExpr site.expandStaticPtrExpr
          site.env p kwargs (elementType := ← site.elementType? p) (defaultDType := hint))
    | _ => return none
  loadInteger a

/-- Keep the pointer's known floating storage type through a load/cast
assignment. The cast target describes the result, not the memory cell.
Ordinary fp32/real loads already use the real carrier; preserve their
existing expansion and handle the distinct storage channels here. -/
def floatLoadCast (site : StatementSite) (dest : Ident) (p : TSyntax `tritonExpr)
    (kwargs : TSyntaxArray `tritonMemKwarg) (mask : Option (TSyntax `tritonExpr))
    (dt : TSyntax `tritonDType) : MacroM (Option EOut) := do
  let hint ← site.loadDTypeHint dest p
  let dst ← expandDType dt
  match hint with
  | some .fp16 | some .bf16 | some .f8e4 | some .f8e5 | some (.floatVar _) => pure ()
  | some .real =>
      -- The mathematical real carrier alone is not fp64 storage evidence.
      -- Only explicit floating provenance enables this load/cast repair.
      if fpPointerDType? site.pointers p != some .real then return none
      if dst != .real && dst != .fp32 then return none
  | _ => return none
  match dst with
  | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => pure ()
  | _ => return none
  let loaded ← expandLoad site.expandExpr site.expandStaticPtrExpr site.env p kwargs (elementType := ← site.elementType? p)
    (defaultDType := hint) (positionalMask := mask)
  let loaded ← if hint == some DInfo.real then do
    let ct ← fp64ComputeExpr loaded.term
    pure { loaded with computeTerm := some ct, computeDType? := some .real }
    else pure loaded
  return some (← explicitFloatCast dst loaded)

/-- `floatLoadCast` on a load that is cast. -/
def floatLoadCast? (site : StatementSite) (dest : Ident) (e : TSyntax `tritonExpr) : MacroM (Option EOut) := do
  match e with
  | `(tritonExpr| (tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      site.floatLoadCast dest p kwargs (some mask) dt
  | `(tritonExpr| (tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)).to($dt:tritonDType))
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      site.floatLoadCast dest p kwargs none dt
  | _ => return none

/-- An in-place arithmetic update has the same load/cast operand as an
ordinary assignment. Resolve its storage from the pointer at this program
point; the target of `.to` must not become the load's storage dtype. -/
def expandUpdateOperand (site : StatementSite) (dest : Ident) (e : TSyntax `tritonExpr) : MacroM EOut := do
  if let some loaded ← site.machineLoadCast? e then return loaded
  if let some loaded ← site.floatLoadCast? dest e then return loaded
  if let some loaded ← site.signedLoadCast? dest e then return loaded
  -- A machine cast establishes the signed result before address-use
  -- inference. Keep its negative values until the final address projection.
  let signedCast := match e with
    | `(tritonExpr| tl.cast($_:tritonExpr, $dt:tritonDType)) => (signedCastWidth? dt).isSome
    | _ => (methodCast? e).any (fun pair => (signedCastWidth? pair.2).isSome)
  if signedCast then
    let inferred ← site.expandExpr site.env ⟨← annotateLoadStorage site.pointers e.raw⟩
    if inferred.dtype == .int32 || inferred.dtype == .int then return inferred
  let e : TSyntax `tritonExpr := ⟨← annotateFloatingLoadStorage site.pointers e.raw⟩
  let e : TSyntax `tritonExpr := ⟨← annotateLoadStorage site.pointers e.raw⟩
  site.expandExpr site.env e

/-- The assignment of an expanded value. -/
def emitAssign (site : StatementSite) (dest : Ident) (e' : EOut) : MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let nameLit ← identAsStr dest
  let dt ← e'.dtype.term
  let sh ← e'.shape.term
  let exprTerm ←
    match e'.computeTerm with
    | some ce => pure ce
    | none => `(ComputeExpr.alg $e'.term)
  pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
    ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
    (dest.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
    e'.computeTerm.isSome)

/-- The value of an assignment to `dest`. -/
def expandAssignment (site : StatementSite) (dest : Ident) (e : TSyntax `tritonExpr) : MacroM EOut := do
  -- This source operation must be materialized in a Bool register before
  -- algorithm-layer composition. Do not add an expandExpr fallback that
  -- would let where/if silently discard its compute-only child.
  match e with
  | `(tritonExpr| tl.__finite_helper_resolved($argument:tritonExpr)) =>
      let input ← site.expandExpr site.env argument
      if ← finiteHelperIsFP64 input then
        return ← explicitFiniteClassifier .fp64 input
      else
        -- Keep the helper's explicit cast even for an already-fp32 operand.
        return ← explicitFiniteClassifier .fp32 (← explicitFloatCast .fp32 input)
  | `(tritonExpr| libdevice.finitef($input:tritonExpr)) =>
      return ← explicitFiniteClassifier .fp32 (← site.expandExpr site.env input)
  | `(tritonExpr| libdevice.isfinited($input:tritonExpr)) =>
      return ← explicitFiniteClassifier .fp64 (← site.expandExpr site.env input)
  | _ => pure ()
  if let some loaded ← site.machineLoadCast? e then return loaded
  if let some loaded ← site.integerBoolLoadCast? e then return loaded
  if let some loaded ← site.floatLoadCast? dest e then return loaded
  if let some loaded ← site.signedLoadCast? dest e then return loaded
  -- A machine cast establishes the signed result before address-use
  -- inference. Keep its negative values until the final address projection.
  let signedCast := match e with
    | `(tritonExpr| tl.cast($_:tritonExpr, $dt:tritonDType)) => (signedCastWidth? dt).isSome
    | _ => (methodCast? e).any (fun pair => (signedCastWidth? pair.2).isSome)
  if signedCast then
    let inferred ← site.expandExpr site.env ⟨← annotateLoadStorage site.pointers e.raw⟩
    if inferred.dtype == .int32 || inferred.dtype == .int then return inferred
  let e : TSyntax `tritonExpr := ⟨← annotateFloatingLoadStorage site.pointers e.raw⟩
  let e : TSyntax `tritonExpr := ⟨← annotateLoadStorage site.pointers e.raw⟩
  -- A name may first hold a packed integer and later its dequantized float.
  -- A whole-body address/bitwise pin must not override this explicit cast.
  let explicitConversion := containsExplicitConversion site.env e.raw
  if explicitConversion then
    let inferred ← site.expandExpr site.env e
    match inferred.dtype with
    | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => return inferred
    | _ => pure ()
  if site.intPinned.contains dest.getId.toString then
    -- An unsigned value keeps its type and its wrap, and so does an unsigned
    -- argument of the kernel.
    if let some (.tensor Bool.false _) := integerType? site.env e then return ← site.expandExpr site.env e
    if let some (_, Bool.false, _) := boundRuntimeInteger? site.env (← `(tritonStmt| $dest:ident = $e:tritonExpr)) then
      return ← site.expandExpr site.env e
    -- A value of a floating type stays floating, whether it reads a floating
    -- variable or makes a floating tensor itself.
    let floating ← if hasFloatingRegister site.env e.raw then pure Bool.true
      else try pure (← floatingType? site.env e).isSome catch _ => pure Bool.false
    if floating then
      let inferred ← site.expandExpr site.env e
      match inferred.dtype with
      | .real | .fp32 | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ => return inferred
      | _ => pure ()
    -- A packed signed word keeps its machine width through shifts and bit
    -- operations. Address inference must not turn it into an unbounded Int
    -- before the next bitwise operation or bitcast.
    let wordOperation := match e with
      | `(tritonExpr| $_:tritonExpr << $_:tritonExpr)
      | `(tritonExpr| $_:tritonExpr >> $_:tritonExpr)
      | `(tritonExpr| $_:tritonExpr & $_:tritonExpr)
      | `(tritonExpr| $_:tritonExpr | $_:tritonExpr)
      | `(tritonExpr| $_:tritonExpr ^ $_:tritonExpr) => Bool.true
      | _ => Bool.false
    if wordOperation then
      let inferred ← site.expandExpr site.env e
      if inferred.dtype == .int8 || inferred.dtype == .int32 then return inferred
    -- Signed offset propagation can also reach a named pointer binding.
    -- Keep its pointer dtype: only the offset is an integer expression.
    if (Inference.pointerElementDType? site.pointers e).isSome then
      let inferred ← site.expandExpr site.env e
      if inferred.dtype == DInfo.ptr then return inferred
    -- The name may hold an integer elsewhere and a Bool from here on.
    if operandInteger? site.env e == some .bool then return ← site.expandExpr site.env e
    return ← site.expandIntExpectedExpr site.env e
  -- Propagate a signed register learned from a typed load, even when a
  -- later address use caused the preliminary scan to request Nat. Pointer
  -- expressions retain their ordinary pointer expansion.
  -- Per-call propagation may replace a signed argument by its explicit cast.
  -- Recognize that cast inside cdiv as well as a signed register reference;
  -- address-use pins must not turn the resulting quotient into Nat.
  if signedRangeBound site.signedNames e then
    let inferred ← site.expandExpr site.env e
    if inferred.forgetStorageWidth.dtype == DInfo.int then return inferred
  -- A name used as an address or a range bound is a natural number when
  -- its value is one; a signed value keeps its own type.
  if site.pinned.contains dest.getId.toString then
    -- An int32 value that is computed is signed whatever uses it: the
    -- address conversion happens where the address is formed.
    let own? ← try pure (some (← site.expandExpr site.env e)) catch _ => pure none
    if let some own := own? then
      if [DInfo.int, .ptr, .blockPtr].contains own.forgetStorageWidth.dtype then return own
      -- A floating value that an address converts stays one: `P + e.to(tl.int32)`.
      if [DInfo.fp32, .fp16, .bf16].contains own.dtype || own.dtype == .real && own.computeTerm.isSome then
        return own
    if certainPythonInteger site.env e then
      try return ← site.expandNatExpectedExpr site.env e
      catch _ => return ← site.expandIntExpectedExpr site.env e
    return ← site.expandNatExpectedExpr site.env e
  site.expandExpr site.env e

/-- `dest = old + rhs`, which moves a pointer when `old` is one. -/
def expandSelfAddAssign (site : StatementSite) (dest old : Ident) (rhs : TSyntax `tritonExpr) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  if dest.getId.getString! != old.getId.getString! || (← updateIsOperation site.env old rhs) then
    let sumExpr : TSyntax `tritonExpr ← `(tritonExpr| $old:ident + $rhs:tritonExpr)
    -- This is an ordinary assignment, so use its full type inference.
    -- Address pins must not override an already signed induction variable.
    let e' ← site.expandAssignment dest sumExpr
    site.emitAssign dest e'
  else
    let rawName := old.getId.toString
    let userName := old.getId.getString!
    let erasedName := old.getId.eraseMacroScopes.toString
    let some (envName, lhsDType, lhsShape, lhsComputeDType?) :=
        site.env.find? (fun entry =>
          entry.1 == rawName || entry.1 == userName || entry.1 == erasedName)
      | do
          let nameLit ← identAsStr dest
          -- The first source self-add binds an external pointer just as a
          -- later self-add updates a pointer register. Keep signed source
          -- arithmetic through the complete displacement in either case.
          let rhs0 := (← site.expandExpr site.env rhs).forgetStorageWidth
          let rhs' ← match rhs0.dtype with
            | .nat => pure rhs0
            | .int => pure rhs0
            | _ => site.expandNatExpectedExpr site.env rhs
          ensureAlgorithmOnly "pointer rebind assignment" rhs'
          let region : TSyntax `term := ⟨old.raw⟩
          let lhsTerm ← `(Op.ptrBase $region)
          let (bc, outShape) ← broadcastTerm SInfo.scalar rhs'.shape "pointer rebind assignment"
          let outShapeTerm ← outShape.term
          let term ← pointerAddTerm bc lhsTerm rhs'
          return (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
            ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
            (dest.getId.toString, .ptr, outShape, none) :: site.env,
            Bool.false)
    let nameLit : TSyntax `term := Syntax.mkStrLit envName
    if lhsDType == .ptr then
      let rhs0 := (← site.expandExpr site.env rhs).forgetStorageWidth
      let rhs' ←
        match rhs0.dtype with
        | .nat => pure rhs0
        | .int => pure rhs0
        | _ => site.expandNatExpectedExpr site.env rhs
      ensureAlgorithmOnly "pointer rebind assignment" rhs'
      let lhsShapeTerm ← lhsShape.term
      let lhsTerm ← `(Op.ref TileDType.ptr $lhsShapeTerm $nameLit)
      let (bc, outShape) ← broadcastTerm lhsShape rhs'.shape "pointer rebind assignment"
      let outShapeTerm ← outShape.term
      let term ← pointerAddTerm bc lhsTerm rhs'
      return (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
        ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
        (dest.getId.toString, .ptr, outShape, none) ::
          (envName, .ptr, outShape, none) :: site.env,
        Bool.false)
    let lhsShapeTerm ← lhsShape.term
    let lhsDTypeTerm ← lhsDType.term
    let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
    let lhsComputeTerm? ←
      match lhsComputeDType? with
      | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
      | some .real => pure (some (← fp64ComputeExpr lhsTerm))
      | some _ =>
          Macro.throwError
            ("identifier `" ++ envName ++ "` has unsupported compute dtype annotation")
      | none => pure none
    let lhs : EOut :=
      { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
        computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
    let rhs0 ←
      if lhsDType == .nat then
        site.expandNatExpectedExpr site.env rhs
      else
        site.expandExpr site.env rhs
    let rhs' ←
      if lhs.dtype == .real && rhs0.dtype == .nat then
        match ← expandLeanAntiquoteAs? .real rhs with
        | some out => pure out
        | none => pure rhs0
      else
        pure rhs0
    let (lhs, rhs') ← coerceNatIntOperands "`+=`" lhs rhs'
    let (lhs, rhs') ← coerceRealArithOperands "`+=`" lhs rhs'
    ensureComputeArithComposable "`+=` lhs" lhs
    ensureComputeArithComposable "`+=` rhs" rhs'
    ensureSameDType lhs.dtype rhs'.dtype "`+=`"
    let np ← lhs.dtype.numericProof
    let (bc, outShape) ← broadcastTerm lhs.shape rhs'.shape "`+=`"
    let eTerm ← `(Op.add $np $bc $lhs.term $rhs'.term)
    let (computeTerm?, computeDType?) ← floatingComputeArith? "`+=`" eTerm lhs rhs'
    let e' : EOut :=
      { term := eTerm, dtype := lhs.dtype, shape := outShape,
        computeTerm := computeTerm?, computeDType? := computeDType? }
    -- Integer updates are checked like the binary operators they abbreviate.
    let e' ← signedNaturalArith site.env "integer +" (← `(tritonExpr| $old:ident + $rhs:tritonExpr)) e'
    let dt ← e'.dtype.term
    let sh ← e'.shape.term
    let exprTerm ←
      match e'.computeTerm with
      | some ce => pure ce
      | none => `(ComputeExpr.alg $e'.term)
    pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
      ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
      (dest.getId.toString, e'.dtype, e'.shape, e'.computeDType?) ::
        (envName, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
      e'.computeTerm.isSome)

/-- Statements that assign several names. -/
partial def expandTupleAssignment (site : StatementSite) (otherwise : MacroM StatementOut) : MacroM StatementOut := do
  match site.stx with
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.__philox_profiled($cfg:term, $seed:tritonExpr, $c0:tritonExpr,
        $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr)) => do
      let some types := RandomProfile.directConfigTypes? cfg |
        Macro.throwError "tl.philox: malformed internal source profile"
      let operands := #[seed, c0, c1, c2, c3]
      let mut expanded : Array EOut := #[]
      for index in [:5] do
        expanded := expanded.push (← site.expandRandIntegerExpr site.env types[index]! operands[index]!)
      expandDirectPhilox site.env #[r0, r1, r2, r3] cfg (← `((10 : Nat))) expanded
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.__philox_rounds_profiled($rounds:term, $cfg:term, $seed:tritonExpr, $c0:tritonExpr,
        $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr)) => do
      let some types := RandomProfile.directConfigTypes? cfg |
        Macro.throwError "tl.philox: malformed internal source profile"
      let operands := #[seed, c0, c1, c2, c3]
      let mut expanded : Array EOut := #[]
      for index in [:5] do
        expanded := expanded.push (← site.expandRandIntegerExpr site.env types[index]! operands[index]!)
      expandDirectPhilox site.env #[r0, r1, r2, r3] cfg rounds expanded
  | `(tritonStmt| $_:ident, $_:ident, $_:ident, $_:ident =
      tl.philox($_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) =>
      Macro.throwError "the DSL does not support `tl.philox` in this statement"
  | `(tritonStmt| $valueName:ident, $indexName:ident = tl.max($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      let original ← site.expandExpr site.env e
      rejectFloat8 "tl.max return_indices" original.dtype
      -- Triton 3.7.1 promotes bf16 before either max branch; fp16 is
      -- retained specifically when indices are requested.
      let e' ← if original.dtype == .bf16 then do
          let term ← widenedMathTerm "tl.max return_indices" original
          pure (⟨term, .real, original.shape, some (← fp32ComputeExpr term), some .fp32⟩ : EOut)
        else pure original
      match e'.dtype with
      | .real | .fp32 | .fp16 | .f8e4 | .f8e5 => pure ()
      | _ => Macro.throwError "tl.max return_indices: unsupported or unspecialized storage dtype"
      let outDType ← e'.dtype.term
      let dims := match e'.shape with | .dims ds => ds
      let axisIdx ← parseMaxReturnIndicesKwargs dims kwargs
      let outDims ← eraseNth dims axisIdx
      let outShape := SInfo.dims outDims
      let outShapeTerm ← outShape.term
      let axisAt ← axisTerm axisIdx dims.length
      let valueLit ← identAsStr valueName
      let indexLit ← identAsStr indexName
      let (valueOp, indexOp) ← if e'.dtype == .real then
          let value ← if e'.computeDType?.isSome then
              `(Op.indexedMaxValue FloatDType.real $axisAt $e'.term)
            else `(Op.reduceMax $axisAt Bool.false $e'.term)
          let index ← match e'.computeDType? with
            | some .fp32 => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp32))
            | some .real => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp64))
            | _ => `(Op.argMax $axisAt $e'.term)
          pure (value, index)
        else do
          let fp ← e'.dtype.floatProof
          pure (← `(Op.indexedMaxValue $fp $axisAt $e'.term),
            ← `(Op.argMaxTyped $fp $axisAt $e'.term))
      let valueStmt ← `(Stmt.assign $outDType $outShapeTerm $valueLit $valueOp)
      let indexStmt ← `(Stmt.assign TileDType.nat $outShapeTerm $indexLit $indexOp)
      let (valueExpr?, precision?) ← floatingComputeArith? "tl.max return_indices" valueOp e' e'
      let valueExpr ← match valueExpr? with
        | some x => pure x
        | none => `(ComputeExpr.alg $valueOp)
      let indexExpr ← `(ComputeExpr.alg $indexOp)
      let valueCompute ← `(ComputeStmt.assign $outDType $outShapeTerm $valueLit $valueExpr)
      let indexCompute ← `(ComputeStmt.assign TileDType.nat $outShapeTerm $indexLit $indexExpr)
      let site.env' :=
        (indexName.getId.eraseMacroScopes.toString, DInfo.nat, outShape, none) ::
        (indexName.getId.getString!, DInfo.nat, outShape, none) ::
          (indexName.getId.toString, DInfo.nat, outShape, none) ::
          (valueName.getId.eraseMacroScopes.toString, e'.dtype, outShape, precision?) ::
          (valueName.getId.getString!, e'.dtype, outShape, precision?) ::
          (valueName.getId.toString, e'.dtype, outShape, precision?) :: site.env
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$valueStmt, $indexStmt]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$valueCompute, $indexCompute]),
        site.env', valueExpr?.isSome)
  | `(tritonStmt| $valueName:ident, $indexName:ident := tl.max($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      let original ← site.expandExpr site.env e
      rejectFloat8 "tl.max return_indices" original.dtype
      -- Triton 3.7.1 promotes bf16 before either max branch; fp16 is
      -- retained specifically when indices are requested.
      let e' ← if original.dtype == .bf16 then do
          let term ← widenedMathTerm "tl.max return_indices" original
          pure (⟨term, .real, original.shape, some (← fp32ComputeExpr term), some .fp32⟩ : EOut)
        else pure original
      match e'.dtype with
      | .real | .fp32 | .fp16 | .f8e4 | .f8e5 => pure ()
      | _ => Macro.throwError "tl.max return_indices: unsupported or unspecialized storage dtype"
      let outDType ← e'.dtype.term
      let dims := match e'.shape with | .dims ds => ds
      let axisIdx ← parseMaxReturnIndicesKwargs dims kwargs
      let outDims ← eraseNth dims axisIdx
      let outShape := SInfo.dims outDims
      let outShapeTerm ← outShape.term
      let axisAt ← axisTerm axisIdx dims.length
      let valueLit ← identAsStr valueName
      let indexLit ← identAsStr indexName
      let (valueOp, indexOp) ← if e'.dtype == .real then
          let value ← if e'.computeDType?.isSome then
              `(Op.indexedMaxValue FloatDType.real $axisAt $e'.term)
            else `(Op.reduceMax $axisAt Bool.false $e'.term)
          let index ← match e'.computeDType? with
            | some .fp32 => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp32))
            | some .real => `(Op.argMaxTyped FloatDType.real $axisAt $e'.term (some IndexComputePrecision.fp64))
            | _ => `(Op.argMax $axisAt $e'.term)
          pure (value, index)
        else do
          let fp ← e'.dtype.floatProof
          pure (← `(Op.indexedMaxValue $fp $axisAt $e'.term),
            ← `(Op.argMaxTyped $fp $axisAt $e'.term))
      let valueStmt ← `(Stmt.assign $outDType $outShapeTerm $valueLit $valueOp)
      let indexStmt ← `(Stmt.assign TileDType.nat $outShapeTerm $indexLit $indexOp)
      let (valueExpr?, precision?) ← floatingComputeArith? "tl.max return_indices" valueOp e' e'
      let valueExpr ← match valueExpr? with
        | some x => pure x
        | none => `(ComputeExpr.alg $valueOp)
      let indexExpr ← `(ComputeExpr.alg $indexOp)
      let valueCompute ← `(ComputeStmt.assign $outDType $outShapeTerm $valueLit $valueExpr)
      let indexCompute ← `(ComputeStmt.assign TileDType.nat $outShapeTerm $indexLit $indexExpr)
      let site.env' :=
        (indexName.getId.eraseMacroScopes.toString, DInfo.nat, outShape, none) ::
        (indexName.getId.getString!, DInfo.nat, outShape, none) ::
          (indexName.getId.toString, DInfo.nat, outShape, none) ::
          (valueName.getId.eraseMacroScopes.toString, e'.dtype, outShape, precision?) ::
          (valueName.getId.getString!, e'.dtype, outShape, precision?) ::
          (valueName.getId.toString, e'.dtype, outShape, precision?) :: site.env
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$valueStmt, $indexStmt]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$valueCompute, $indexCompute]),
        site.env', valueExpr?.isSome)
  | `(tritonStmt| $valueName:ident, $indexName:ident = tl.min($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      site.expandMinReturnIndices site.env valueName indexName e kwargs
  | `(tritonStmt| $valueName:ident, $indexName:ident := tl.min($e:tritonExpr $[, $kwargs:tritonReduceKwarg]*)) => do
      site.expandMinReturnIndices site.env valueName indexName e kwargs
  | `(tritonStmt| $lhs0:ident, $lhs1:ident = tl.broadcast($a:tritonExpr, $b:tritonExpr)) => do
      rejectCompileTimeConstant site.env "tl.broadcast" a
      rejectCompileTimeConstant site.env "tl.broadcast" b
      let (aOut, b') ← broadcastedOperands site.env a b
      let mkAssign (name : Ident) (e' : EOut) : MacroM (TSyntax `term × TSyntax `term) := do
        let nameLit ← identAsStr name
        let dt ← e'.dtype.term
        let sh ← e'.shape.term
        let exprTerm ←
          match e'.computeTerm with
          | some ce => pure ce
          | none => `(ComputeExpr.alg $e'.term)
        pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
          ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm))
      let (aStmt, aCompute) ← mkAssign lhs0 aOut
      let (bStmt, bCompute) ← mkAssign lhs1 b'
      let site.env' :=
        (lhs1.getId.toString, b'.dtype, b'.shape, b'.computeDType?) ::
        (lhs0.getId.toString, aOut.dtype, aOut.shape, aOut.computeDType?) :: site.env
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$aStmt, $bStmt]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$aCompute, $bCompute]),
        site.env', aOut.computeTerm.isSome || b'.computeTerm.isSome)
  | `(tritonStmt| $lhs0:ident, _ = tl.broadcast($a:tritonExpr, $b:tritonExpr)) => do
      rejectCompileTimeConstant site.env "tl.broadcast" a
      rejectCompileTimeConstant site.env "tl.broadcast" b
      let (aOut, _) ← broadcastedOperands site.env a b
      let nameLit ← identAsStr lhs0
      let dt ← aOut.dtype.term
      let sh ← aOut.shape.term
      let exprTerm ←
        match aOut.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $aOut.term)
      let stmt ← `(Stmt.assign $dt $sh $nameLit $aOut.term)
      let compute ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm)
      let site.env' := (lhs0.getId.toString, aOut.dtype, aOut.shape, aOut.computeDType?) :: site.env
      pure (stmt, compute, site.env', aOut.computeTerm.isSome)
  | `(tritonStmt| $lhs0:ident, $lhs1:ident := tl.broadcast($a:tritonExpr, $b:tritonExpr)) => do
      rejectCompileTimeConstant site.env "tl.broadcast" a
      rejectCompileTimeConstant site.env "tl.broadcast" b
      let (aOut, b') ← broadcastedOperands site.env a b
      let mkAssign (name : Ident) (e' : EOut) : MacroM (TSyntax `term × TSyntax `term) := do
        let nameLit ← identAsStr name
        let dt ← e'.dtype.term
        let sh ← e'.shape.term
        let exprTerm ←
          match e'.computeTerm with
          | some ce => pure ce
          | none => `(ComputeExpr.alg $e'.term)
        pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
          ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm))
      let (aStmt, aCompute) ← mkAssign lhs0 aOut
      let (bStmt, bCompute) ← mkAssign lhs1 b'
      let site.env' :=
        (lhs1.getId.toString, b'.dtype, b'.shape, b'.computeDType?) ::
        (lhs0.getId.toString, aOut.dtype, aOut.shape, aOut.computeDType?) :: site.env
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$aStmt, $bStmt]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$aCompute, $bCompute]),
        site.env', aOut.computeTerm.isSome || b'.computeTerm.isSome)
  | `(tritonStmt| $lhs0:ident, _ := tl.broadcast($a:tritonExpr, $b:tritonExpr)) => do
      rejectCompileTimeConstant site.env "tl.broadcast" a
      rejectCompileTimeConstant site.env "tl.broadcast" b
      let (aOut, _) ← broadcastedOperands site.env a b
      let nameLit ← identAsStr lhs0
      let dt ← aOut.dtype.term
      let sh ← aOut.shape.term
      let exprTerm ←
        match aOut.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $aOut.term)
      let stmt ← `(Stmt.assign $dt $sh $nameLit $aOut.term)
      let compute ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm)
      let site.env' := (lhs0.getId.toString, aOut.dtype, aOut.shape, aOut.computeDType?) :: site.env
      pure (stmt, compute, site.env', aOut.computeTerm.isSome)
  | `(tritonStmt| $outMean:ident, $outM2:ident, $outWeight:ident = triton_helpers.welford_reduce($x:tritonExpr, $mean:tritonExpr, $m2:tritonExpr, $weight:tritonExpr, $first:tritonExpr)) => do
      let values ← #[x, mean, m2, weight].mapM (site.expandExpr site.env)
      for value in values do
        ensureDType .real value.dtype "welford_reduce"
        ensureShape values[0]!.shape value.shape "welford_reduce"
        unless value.computeDType? == some .fp32 do
          Macro.throwError "welford_reduce requires explicit FP32 operands"
      let targets := [outMean.getId.toString, outM2.getId.toString, outWeight.getId.toString]
      unless targets.eraseDups.length == 3 do
        Macro.throwError "welford_reduce requires three distinct targets"
      let rec mentionsReduce (stx : Syntax) : Bool :=
        (stx.isIdent && targets.contains stx.getId.toString) || stx.getArgs.any mentionsReduce
      if (#[x, mean, m2, weight, first]).any (fun expr => mentionsReduce expr.raw) then
        Macro.throwError "welford_reduce targets must be separate from its input expressions"
      let .dims dims := values[0]!.shape
      let shape ← dims.toArray.mapM (fun dim => `(tritonExpr| $($dim:term)))
      let dtypeName := mkIdent `dtype
      let (alg, compute, nextEnv, hasCompute) ←
        site.expandStatement
        (← `(tritonStmt| if $first:tritonExpr {
          $outWeight:ident = tl.full([$shape,*], 1.0, $dtypeName:ident=tl.float32)
          $outMean:ident = $x:tritonExpr
          $outM2:ident = tl.zeros([$shape,*], tl.float32)
        } else {
          $outWeight:ident = $weight:tritonExpr + 1.0
          $outMean:ident = $mean:tritonExpr + ($x:tritonExpr - $mean:tritonExpr) / $outWeight:ident
          $outM2:ident = $m2:tritonExpr + ($x:tritonExpr - $mean:tritonExpr) * ($x:tritonExpr - $outMean:ident)
        }))
      -- Shape annotations emitted through the inline source can contain an
      -- extra `(dim : Nat)` wrapper. Both branches have the checked input
      -- shape definitionally; keep that original macro-time shape key.
      let nextEnv := targets.foldl (fun result name =>
        (name, DInfo.real, values[0]!.shape, some DInfo.fp32) :: result) nextEnv
      pure (alg, compute, nextEnv, hasCompute)
  | `(tritonStmt| $outMean:ident, $outM2:ident, $outWeight:ident = triton_helpers.welford($mean:tritonExpr, $m2:tritonExpr, $weight:tritonExpr, 1, tree=$($tree:term))) => do
      let values ← #[mean, m2, weight].mapM (site.expandExpr site.env)
      for value in values do
        ensureDType .real value.dtype "welford"
        ensureShape values[0]!.shape value.shape "welford"
        unless value.computeDType? == some .fp32 do
          Macro.throwError "welford requires explicit FP32 operands"
      let .dims [row, _] := values[0]!.shape
        | Macro.throwError "welford requires [1, N] tiles and axis 1"
      unless termIsOne row do
        Macro.throwError "welford requires [1, N] tiles and axis 1"
      let targets := [outMean.getId.toString, outM2.getId.toString, outWeight.getId.toString]
      unless targets.eraseDups.length == 3 do
        Macro.throwError "welford requires three distinct targets"
      let rec mentionsTree (stx : Syntax) : Bool :=
        (stx.isIdent && targets.contains stx.getId.toString) || stx.getArgs.any mentionsTree
      if (#[mean, m2, weight]).any (fun expr => mentionsTree expr.raw) then
        Macro.throwError "welford targets must be separate from its input expressions"
      let meanTerm ← values[0]!.scopedFloatingTerm
      let m2Term ← values[1]!.scopedFloatingTerm
      let weightTerm ← values[2]!.scopedFloatingTerm
      let triple ← `(WelfordSource.expressions $meanTerm $m2Term $weightTerm $tree)
      let exprs : Array (TSyntax `term) := #[← `(Op.full [1] ($triple).mean),
        ← `(Op.full [1] ($triple).m2), ← `(Op.full [1] ($triple).weight)]
      let mut alg : Array (TSyntax `term) := #[]
      let mut compute : Array (TSyntax `term) := #[]
      let mut nextEnv := site.env
      for (name, expr) in #[outMean, outM2, outWeight].zip exprs do
        let nameLit ← identAsStr name
        alg := alg.push (← `(Stmt.assign .real [1] $nameLit $expr))
        compute := compute.push (← `(ComputeStmt.assign TileDType.real [1] $nameLit
          (ComputeExpr.compute (ComputeOp.alg ComputeDType.fp32 $expr))))
        nextEnv := (name.getId.toString, DInfo.real, .dims [← `(1)], some DInfo.fp32) :: nextEnv
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$alg,*]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$compute,*]), nextEnv, Bool.true)
  | `(tritonStmt| $_outMean:ident, $_outM2:ident, $_outWeight:ident = triton_helpers.welford($_mean:tritonExpr, $_m2:tritonExpr, $_weight:tritonExpr, $_axis:num, tree=$($_tree:term))) =>
      Macro.throwError "welford requires [1, N] tiles and axis 1"
  | `(tritonStmt| $_lhs0:ident, $_lhs1:ident = $fn:ident($_args:tritonExpr,*)) =>
      unknownTupleCall fn
  | `(tritonStmt| $_lhs0:ident, $_lhs1:ident, $_lhs2:ident = $fn:ident($_args:tritonExpr,*)) =>
      unknownTupleCall fn
  | `(tritonStmt| $_lhs0:ident, $_lhs1:ident, _ = $fn:ident($_args:tritonExpr,*)) =>
      unknownTupleCall fn
  | `(tritonStmt| $_:ident, $_:ident $[, $lhsRest:ident]* = $_:tritonExpr, $_:tritonExpr $[, $rhsRest:tritonExpr]*)
  | `(tritonStmt| $_:ident, $_:ident $[, $lhsRest:ident]* := $_:tritonExpr, $_:tritonExpr $[, $rhsRest:tritonExpr]*) => do
      unless lhsRest.size == rhsRest.size do
        Macro.throwError
          ("multiple assignment: left side has " ++ toString (lhsRest.size + 2) ++
           " targets but right side has " ++ toString (rhsRest.size + 2) ++ " values")
      -- One assignment after the other, each with the rules of `a = e`. A value
      -- that reads a target was moved before this statement (`PythonForms`).
      let parts ← ((Inference.tupleAssignment? site.stx).getD []).mapM fun (name, e) =>
        withRef e `(tritonStmt| $name:ident = $e:tritonExpr)
      let (alg, compute, nextEnv, hasCompute) ← site.expandStatements site.env site.facts parts
      pure (← `(Stmt.ifThen (Op.constBool Bool.true) [$alg,*]),
        ← `(ComputeStmt.ifThen (Op.constBool Bool.true) [$compute,*]), nextEnv, hasCompute)
  | _ => otherwise

/-- Assignments of a load or a value, and `+=`, `-=`, `*=` and `/=`. -/
def expandAssignmentStatement (site : StatementSite) (otherwise : MacroM StatementOut) : MacroM StatementOut := do
  match site.stx with
  | `(tritonStmt| $i:ident := tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let hint ← site.loadDTypeHint i p
      let loaded ← expandLoad site.expandExpr site.expandStaticPtrExpr site.env p kwargs (elementType := ← site.elementType? p)
        (defaultDType := hint) (positionalMask := some mask)
        (fp64Storage := fpPointerDType? site.pointers p == some .real)
      site.markUnsignedLoad p (← site.emitAssign i (← site.preserveWideLoad p loaded))
  | `(tritonStmt| $i:ident = tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let hint ← site.loadDTypeHint i p
      let loaded ← expandLoad site.expandExpr site.expandStaticPtrExpr site.env p kwargs (elementType := ← site.elementType? p)
        (defaultDType := hint) (positionalMask := some mask)
        (fp64Storage := fpPointerDType? site.pointers p == some .real)
      site.markUnsignedLoad p (← site.emitAssign i (← site.preserveWideLoad p loaded))
  | `(tritonStmt| $i:ident := tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let nameLit ← identAsStr i
      let hint ← site.loadDTypeHint i p
      let loaded ← expandLoad site.expandExpr site.expandStaticPtrExpr site.env p kwargs (elementType := ← site.elementType? p) (defaultDType := hint)
        (fp64Storage := fpPointerDType? site.pointers p == some .real)
      let e' ← site.preserveWideLoad p loaded
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      site.markUnsignedLoad p (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident = tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) => do
      let nameLit ← identAsStr i
      let hint ← site.loadDTypeHint i p
      let loaded ← expandLoad site.expandExpr site.expandStaticPtrExpr site.env p kwargs (elementType := ← site.elementType? p) (defaultDType := hint)
        (fp64Storage := fpPointerDType? site.pointers p == some .real)
      let e' ← site.preserveWideLoad p loaded
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      site.markUnsignedLoad p (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident = $j:ident + $rhs:tritonExpr) => do
      site.expandSelfAddAssign i j rhs
  | `(tritonStmt| $i:ident := $j:ident + $rhs:tritonExpr) => do
      site.expandSelfAddAssign i j rhs
  | `(tritonStmt| $i:ident % $e:tritonExpr) => do
      discard <| site.expandExpr site.env (← `(tritonExpr| $i:ident % $e:tritonExpr))
      let alg ← `(Stmt.ifThen (Op.constBool Bool.true) ([] : List Stmt))
      let compTerm ←
        `(ComputeStmt.ifThen (Op.constBool Bool.true) ([] : List ComputeStmt))
      pure (alg, compTerm, site.env, Bool.false)
  | `(tritonStmt| $i:ident := $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let e' ← site.expandAssignment i e
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident = $e:tritonExpr) => do
      let nameLit ← identAsStr i
      checkNumberOrTensor site.env e
      let e' ← site.expandAssignment i e
      -- A variable assigned an integer literal is a Python integer, which
      -- takes its type where it is used; those uses read the literal. Where
      -- an `if` or a loop carries the variable, Triton makes it an int32
      -- tensor, so the register it leaves behind is an integer one.
      let floatingRegister := match site.env with
        | entry :: _ => entry.1 == floatingLiteralRegisterKey i.getId.toString
        | [] => Bool.false
      let literal? := if floatingRegister then none else pythonIntegerLiteralValue? e
      let e' ← match e'.dtype, literal? with
        -- One of an unsigned type is held as the values of that type are.
        | _, some value =>
          if (literalTensorType? e).any (!·.1) then
            let magnitude := Syntax.mkNumLit (toString value.natAbs)
            pure (⟨← `(Op.constNat $magnitude), .nat, e'.shape, none, none⟩ : EOut)
          else if e'.dtype != .real then pure e'
          else
            let magnitude := Syntax.mkNumLit (toString value.natAbs)
            let term ← if value < 0 then `(Op.constInt (-($magnitude : Int)))
              else `(Op.constInt $magnitude)
            pure (⟨term, .int, e'.shape, none, none⟩ : EOut)
        | _, none => pure e'
      -- An assigned named integer is an int32 tensor (`to_tensor`), which
      -- Triton makes of a value below 2^31. A variable that
      -- `tl.source_integer` declares holds a runtime argument instead.
      let own ← if indexExpression site.env e || (Constants.isChoice e && certainPythonInteger site.env e) then
          indexNeedsFit site.env e (integerTypeRange Bool.true 32).1 (integerTypeRange Bool.true 32).2
        else pure (namedPythonInteger site.env e)
      let e' ← if own && e'.computeTerm.isNone &&
            !site.env.any (·.1 == runtimeIntegerKey i.getId.toString) then
          let fitted := match e'.term with
            | `(Op.natFit $_ $_) | `(Op.intFit $_ $_) => Bool.true
            | _ => Bool.false
          if fitted then pure e'
          else if storageCarrier e'.dtype == .nat then
            pure { e' with term := ← `(Op.natFit ⟨IntType.i32, FitKind.undefined⟩ $e'.term) }
          else if storageCarrier e'.dtype == .int then
            pure { e' with term := ← `(Op.intFit ⟨IntType.i32, FitKind.undefined⟩ $e'.term) }
          else pure e'
        else pure e'
      if (pythonDoubleMarker? e'.term).isSome then
        Macro.throwErrorAt e "a Python float computed from a tl.static_range index stays a Python constant in Triton and takes its type where it is used; write the expression where the tensor uses it"
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      -- `tl.program_id`, `tl.num_programs` and a copy of a `range` index are
      -- int32 tensors in Triton, never Python integers.
      let newEnv := (i.getId.toString, e'.dtype, e'.shape, e'.computeDType?) :: site.env
      let newEnv :=
        if e'.dtype == .nat && tensorScalarSource site.env e then markTensorIndex newEnv else newEnv
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        newEnv,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident += $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let name := i.getId.toString
      if ← updateIsOperation site.env i e then
        return ← site.expandStatement (← `(tritonStmt| $i:ident = $i:ident + ($e)))
      if site.env.any (fun entry => entry.1 == name) then
        let (lhsDType, lhsShape) ← lookupEnv site.env name
        match lhsDType with
        | .ptr =>
            let rhs0 := (← site.expandExpr site.env e).forgetStorageWidth
            let rhs ←
              match rhs0.dtype with
              | .nat => pure rhs0
              | .int => pure rhs0
              | _ => site.expandNatExpectedExpr site.env e
            ensureAlgorithmOnly "`+=` pointer offset" rhs
            let lhsShapeTerm ← lhsShape.term
            let lhsTerm ← `(Op.ref TileDType.ptr $lhsShapeTerm $nameLit)
            let (bc, outShape) ← broadcastTerm lhsShape rhs.shape "`+=` pointer offset"
            let outShapeTerm ← outShape.term
            let term ← pointerAddTerm bc lhsTerm rhs
            pure (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
              ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
              (name, .ptr, outShape, none) :: site.env,
              Bool.false)
        | _ =>
            let lhsShapeTerm ← lhsShape.term
            let lhsDTypeTerm ← lhsDType.term
            let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
            let lhsComputeDType? := lookupComputeDType? site.env name
            let lhsComputeTerm? ←
              match lhsComputeDType? with
              | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
              | some .real => pure (some (← fp64ComputeExpr lhsTerm))
              | some _ =>
                  Macro.throwError
                    ("identifier `" ++ name ++ "` has unsupported compute dtype annotation")
              | none => pure none
            let lhs : EOut :=
              { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
                computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
            let rhs0 ← site.expandUpdateOperand i e
            let rhs ←
              if lhs.dtype == .real && rhs0.dtype == .nat then
                match ← expandLeanAntiquoteAs? .real e with
                | some out => pure out
                | none => pure rhs0
              else
                pure rhs0
            let (lhs, rhs) ← coerceRealArithOperands "`+=`" lhs rhs
            ensureComputeArithComposable "`+=` lhs" lhs
            ensureComputeArithComposable "`+=` rhs" rhs
            ensureSameDType lhs.dtype rhs.dtype "`+=`"
            let np ← lhs.dtype.numericProof
            let (bc, outShape) ← broadcastTerm lhs.shape rhs.shape "`+=`"
            let eTerm ← `(Op.add $np $bc $lhs.term $rhs.term)
            let (computeTerm?, computeDType?) ← floatingComputeArith? "`+=`" eTerm lhs rhs
            let e' : EOut :=
              { term := eTerm, dtype := lhs.dtype, shape := outShape,
                computeTerm := computeTerm?, computeDType? := computeDType? }
            -- Integer updates are checked like the binary operators they abbreviate.
            let e' ← signedNaturalArith site.env "integer +" (← `(tritonExpr| $i:ident + $e:tritonExpr)) e'
            let dt ← e'.dtype.term
            let sh ← e'.shape.term
            let exprTerm ←
              match e'.computeTerm with
              | some ce => pure ce
              | none => `(ComputeExpr.alg $e'.term)
            pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
              ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
              (name, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
              e'.computeTerm.isSome)
      else
          let rhs0 := (← site.expandExpr site.env e).forgetStorageWidth
          let rhs ←
            match rhs0.dtype with
            | .nat => pure rhs0
            | .int => pure rhs0
            | _ => site.expandNatExpectedExpr site.env e
          ensureAlgorithmOnly "`+=` pointer offset" rhs
          let region : TSyntax `term := ⟨i.raw⟩
          let lhsTerm ← `(Op.ptrBase $region)
          let (bc, outShape) ← broadcastTerm SInfo.scalar rhs.shape "`+=` pointer offset"
          let outShapeTerm ← outShape.term
          let term ← pointerAddTerm bc lhsTerm rhs
          pure (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
            ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
            (name, .ptr, outShape, none) :: site.env,
            Bool.false)
  | `(tritonStmt| $i:ident -= $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let name := i.getId.toString
      if ← updateIsOperation site.env i e then
        return ← site.expandStatement (← `(tritonStmt| $i:ident = $i:ident - ($e)))
      unless site.env.any (fun entry => entry.1 == name) do
        -- A pointer argument becomes a variable, as in `X = X - e`.
        if (pointerType? site.env name).isSome then
          return ← site.expandStatement
            (← `(tritonStmt| $i:ident = ($i:ident + 0) - ($e:tritonExpr)))
        Macro.throwError ("`-=`: unknown identifier `" ++ name ++ "`")
      let (lhsDType, lhsShape) ← lookupEnv site.env name
      if lhsDType == .ptr then
        if let some negated ← narrowNegatedOffset? site.env e then
          return ← site.expandStatement (← `(tritonStmt| $i:ident += $negated:tritonExpr))
        let rhs0 := (← site.expandExpr site.env e).forgetStorageWidth
        let rhs ←
          match rhs0.dtype with
          | .nat => pure rhs0
          | .int => pure rhs0
          | _ => site.expandNatExpectedExpr site.env e
        ensureAlgorithmOnly "`-=` pointer offset" rhs
        let lhsShapeTerm ← lhsShape.term
        let lhsTerm ← `(Op.ref TileDType.ptr $lhsShapeTerm $nameLit)
        let (bc, outShape) ← broadcastTerm lhsShape rhs.shape "`-=` pointer offset"
        let outShapeTerm ← outShape.term
        let term ← pointerSubTerm site.env (← `(tritonExpr| -($e:tritonExpr))) bc lhsTerm rhs
        pure (← `(Stmt.assign TileDType.ptr $outShapeTerm $nameLit $term),
          ← `(ComputeStmt.assign TileDType.ptr $outShapeTerm $nameLit (ComputeExpr.alg $term)),
          (name, .ptr, outShape, none) :: site.env,
          Bool.false)
      else if lhsDType == .blockPtr then
        Macro.throwError "`-=`: block pointer subtraction is not supported"
      else
      let lhsShapeTerm ← lhsShape.term
      let lhsDTypeTerm ← lhsDType.term
      let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
      let lhsComputeDType? := lookupComputeDType? site.env name
      let lhsComputeTerm? ←
        match lhsComputeDType? with
        | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
        | some .real => pure (some (← fp64ComputeExpr lhsTerm))
        | some _ =>
            Macro.throwError
              ("identifier `" ++ name ++ "` has unsupported compute dtype annotation")
        | none => pure none
      let lhs : EOut :=
        { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
          computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
      let rhs0 ← site.expandUpdateOperand i e
      let rhs ←
        if lhs.dtype == .real && rhs0.dtype == .nat then
          match ← expandLeanAntiquoteAs? .real e with
          | some out => pure out
          | none => pure rhs0
        else
          pure rhs0
      let (lhs, rhs) ← coerceRealArithOperands "`-=`" lhs rhs
      ensureComputeArithComposable "`-=` lhs" lhs
      ensureComputeArithComposable "`-=` rhs" rhs
      ensureSameDType lhs.dtype rhs.dtype "`-=`"
      let np ← lhs.dtype.numericProof
      let (bc, outShape) ← broadcastTerm lhs.shape rhs.shape "`-=`"
      let eTerm ← `(Op.sub $np $bc $lhs.term $rhs.term)
      let (computeTerm?, computeDType?) ← floatingComputeArith? "`-=`" eTerm lhs rhs
      let e' : EOut :=
        { term := eTerm, dtype := lhs.dtype, shape := outShape,
          computeTerm := computeTerm?, computeDType? := computeDType? }
      -- Integer updates are checked like the binary operators they abbreviate.
      let e' ← if e'.dtype == .nat then
          signedNaturalDifference site.env "integer -" (← `(tritonExpr| $i:ident - $e:tritonExpr)) e'
        else signedFit site.env "integer -" (← `(tritonExpr| $i:ident - $e:tritonExpr)) e'
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (name, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident *= $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let name := i.getId.toString
      if ← updateIsOperation site.env i e then
        return ← site.expandStatement (← `(tritonStmt| $i:ident = $i:ident * ($e)))
      unless site.env.any (fun entry => entry.1 == name) do
        Macro.throwError ("`*=`: unknown identifier `" ++ name ++ "`")
      let (lhsDType, lhsShape) ← lookupEnv site.env name
      if lhsDType == .ptr || lhsDType == .blockPtr then
        Macro.throwError "`*=`: pointer multiplication is not supported"
      let lhsShapeTerm ← lhsShape.term
      let lhsDTypeTerm ← lhsDType.term
      let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
      let lhsComputeDType? := lookupComputeDType? site.env name
      let lhsComputeTerm? ←
        match lhsComputeDType? with
        | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
        | some .real => pure (some (← fp64ComputeExpr lhsTerm))
        | some _ =>
            Macro.throwError
              ("identifier `" ++ name ++ "` has unsupported compute dtype annotation")
        | none => pure none
      let lhs : EOut :=
        { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
          computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
      let rhs0 ← site.expandUpdateOperand i e
      let rhs ←
        if lhs.dtype == .real && rhs0.dtype == .nat then
          match ← expandLeanAntiquoteAs? .real e with
          | some out => pure out
          | none => pure rhs0
        else
          pure rhs0
      let (lhs, rhs) ← coerceRealArithOperands "`*=`" lhs rhs
      ensureComputeArithComposable "`*=` lhs" lhs
      ensureComputeArithComposable "`*=` rhs" rhs
      ensureSameDType lhs.dtype rhs.dtype "`*=`"
      let np ← lhs.dtype.numericProof
      let (bc, outShape) ← broadcastTerm lhs.shape rhs.shape "`*=`"
      let eTerm ← `(Op.mul $np $bc $lhs.term $rhs.term)
      let (computeTerm?, computeDType?) ← floatingComputeArith? "`*=`" eTerm lhs rhs
      let e' : EOut :=
        { term := eTerm, dtype := lhs.dtype, shape := outShape,
          computeTerm := computeTerm?, computeDType? := computeDType? }
      -- Integer updates are checked like the binary operators they abbreviate.
      let e' ← signedNaturalArith site.env "integer *" (← `(tritonExpr| $i:ident * $e:tritonExpr)) e'
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (name, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
        e'.computeTerm.isSome)
  | `(tritonStmt| $i:ident /= $e:tritonExpr) => do
      let nameLit ← identAsStr i
      let name := i.getId.toString
      if (← choiceBesideDouble? site.env (← `(tritonExpr| $i:ident)) e).isSome then
        return ← site.expandStatement (← `(tritonStmt| $i:ident = $i:ident / ($e)))
      unless site.env.any (fun entry => entry.1 == name) do
        Macro.throwError ("`/=`: unknown identifier `" ++ name ++ "`")
      let (lhsDType, lhsShape) ← lookupEnv site.env name
      if lhsDType == .ptr || lhsDType == .blockPtr then
        Macro.throwError "`/=`: pointer division is not supported"
      let lhsShapeTerm ← lhsShape.term
      let lhsDTypeTerm ← lhsDType.term
      let lhsTerm ← `(Op.ref $lhsDTypeTerm $lhsShapeTerm $nameLit)
      let lhsComputeDType? := lookupComputeDType? site.env name
      let lhsComputeTerm? ←
        match lhsComputeDType? with
        | some .fp32 => pure (some (← fp32ComputeExpr lhsTerm))
        | some .real => pure (some (← fp64ComputeExpr lhsTerm))
        | some _ =>
            Macro.throwError
              ("identifier `" ++ name ++ "` has unsupported compute dtype annotation")
        | none => pure none
      let lhs : EOut :=
        { term := lhsTerm, dtype := lhsDType, shape := lhsShape,
          computeTerm := lhsComputeTerm?, computeDType? := lhsComputeDType? }
      let rhs0 ← site.expandUpdateOperand i e
      let rhs ←
        if lhs.dtype == .real && rhs0.dtype == .nat then
          match ← expandLeanAntiquoteAs? .real e with
          | some out => pure out
          | none => pure rhs0
        else
          pure rhs0
      let (lhs, rhs) ← coerceRealArithOperands "`/=`" lhs rhs
      ensureComputeArithComposable "`/=` lhs" lhs
      ensureComputeArithComposable "`/=` rhs" rhs
      ensureSameDType lhs.dtype rhs.dtype "`/=`"
      let np ← lhs.dtype.numericProof
      let (bc, outShape) ← broadcastTerm lhs.shape rhs.shape "`/=`"
      let eTerm ← `(Op.div $np $bc $lhs.term $rhs.term)
      let (computeTerm?, computeDType?) ← floatingComputeArith? "`/=`" eTerm lhs rhs
      let e' : EOut :=
        { term := eTerm, dtype := lhs.dtype, shape := outShape,
          computeTerm := computeTerm?, computeDType? := computeDType? }
      let dt ← e'.dtype.term
      let sh ← e'.shape.term
      let exprTerm ←
        match e'.computeTerm with
        | some ce => pure ce
        | none => `(ComputeExpr.alg $e'.term)
      pure (← `(Stmt.assign $dt $sh $nameLit $e'.term),
        ← `(ComputeStmt.assign $dt $sh $nameLit $exprTerm),
        (name, e'.dtype, e'.shape, e'.computeDType?) :: site.env,
        e'.computeTerm.isSome)
  | _ => otherwise

end StatementSite

end VeriTile.Triton.DSL
