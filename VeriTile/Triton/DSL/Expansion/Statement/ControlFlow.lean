/-
VeriTile.Triton.DSL.Expansion.Statement.ControlFlow

The expansion of loops and `if`.
-/

import VeriTile.Triton.DSL.Expansion.Statement.Site

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000

namespace VeriTile.Triton.DSL

/-- A source literal may arrive through a typed antiquotation. Ignore only
parentheses and its type annotation; never evaluate a runtime expression. -/
private partial def rangeStepNumeral? (raw : Syntax) : Option Nat :=
  let term : TSyntax `term := ⟨raw⟩
  match term with
  | `($n:num) => some n.getNat
  | `(($value:term)) => rangeStepNumeral? value.raw
  | `(($value:term : $_type:term)) => rangeStepNumeral? value.raw
  | _ => none

namespace StatementSite

/-- A bound written with a difference of int32 values may be negative, and
then the loop runs no iteration: it is the signed loop. -/
partial def differenceBound (site : StatementSite) (value : TSyntax `tritonExpr) : Bool :=
  match value with
  | `(tritonExpr| ($inner:tritonExpr)) => site.differenceBound inner
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => site.differenceBound a || site.differenceBound b
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) => site.differenceBound a || site.differenceBound b
  | `(tritonExpr| $a:num - $b:num) => a.getNat < b.getNat
  | `(tritonExpr| $_:tritonExpr - $_:tritonExpr) => (arithUnsignedWidth? site.env value).isNone
  | _ => Bool.false

/-- Whether a bound of `range` is a signed number. -/
def signedBounds (site : StatementSite) (start stop : TSyntax `tritonExpr) : MacroM Bool := do
  if signedRangeBound site.signedNames start || signedRangeBound site.signedNames stop ||
      site.differenceBound start || site.differenceBound stop then return Bool.true
  -- A bound that is a computed int32 value is signed.
  let signed (bound : TSyntax `tritonExpr) : MacroM Bool :=
    try pure ((← site.expandExpr site.env bound).forgetStorageWidth.dtype == DInfo.int) catch _ => pure Bool.false
  return (← signed start) || (← signed stop)

/-- Triton gives the index of a `range` loop the promoted type of its bounds
(`integer_promote_impl` over start, stop and step, each made a tensor
first, so a Python integer counts as int32): uint64 bounds give a uint64
index, whose arithmetic wraps at 64 bits, and an int64 bound gives an
int64 index. -/
def markRangeIndex (site : StatementSite) (bounds : List (TSyntax `tritonExpr)) (indexEnv : Env) : Env :=
  let typeOf (e : TSyntax `tritonExpr) : Option Nat × Nat :=
    (unsignedWidthIn site.env e, (signedWidthIn site.env e).getD 32)
  let join (a b : Option Nat × Nat) : Option Nat × Nat :=
    let signedOf (t : Option Nat × Nat) : Nat := if t.1.isSome then 0 else t.2
    (joinUnsignedWidth a.1 b.1 Bool.false Bool.false (some a.2) (some b.2),
      max (signedOf a) (signedOf b))
  match bounds.map typeOf with
  | [] => markTensorIndex indexEnv
  | first :: rest =>
      match rest.foldl join first with
      | (some width, _) => markUnsigned width indexEnv
      | (none, width) => markWideIndex (width == 64) (markTensorIndex indexEnv)

/-- The type that Triton gives a bound of `range` once it is a tensor. -/
def boundType (site : StatementSite) (bound : TSyntax `tritonExpr) : Option IntegerType :=
  (integerType? site.env bound).map (·.asTensor bound)

/-- The type of an index that the DSL does not read: that of three tensors of
8 or 16 bits. -/
def rejectIndexType (site : StatementSite) (bounds : List (TSyntax `tritonExpr)) : MacroM Unit := do
  let narrow (bound : TSyntax `tritonExpr) : Bool := match site.boundType bound with
    | some (.tensor _ width) => width < 32
    | _ => (signedWidthIn site.env bound).any (· < 32)
  if bounds.all narrow then
    Macro.throwErrorAt site.stx "range: with three tensors of 8 or 16 bits Triton gives the index \
      that narrow type, which is not modeled; convert a bound with .to(tl.int32)"

/-- The two paths of an `if`. When the condition is a runtime value, a
variable that is a natural int32 value on one path and a signed int32
value on the other is int32 on both in Triton: the natural assignment is
converted, and a variable that only one path assigns is converted
before the `if` (`expandStmts` does that on `branchSignedCarryPrefix`). -/
def expandIfBranches (site : StatementSite) (cond : TSyntax `tritonExpr) (thenList elseList : List (TSyntax `tritonStmt)) :
    MacroM ((Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool) ×
      (Array (TSyntax `term) × Array (TSyntax `term) × Env × Bool)) := do
  let expandBranches (thenList elseList : List (TSyntax `tritonStmt)) := do
    let thenResult ← site.expandStatements (site.visit.suite (Visited.arm Bool.true) site.env)
      (withStaticBool site.env site.facts cond Bool.true) thenList
    let elseResult ← site.expandStatements (site.visit.suite (Visited.arm Bool.false) site.env)
      (withStaticBool site.env site.facts cond Bool.false) elseList
    pure (thenResult, elseResult)
  let mut branches ← expandBranches thenList elseList
  if !staticBoolCond? site.env cond then
    let thenNames := naturalBesideSignedNames site.env branches.1.2.2.1 branches.2.2.2.1
    let elseNames := naturalBesideSignedNames site.env branches.2.2.2.1 branches.1.2.2.1
    if !thenNames.isEmpty || !elseNames.isEmpty then
      branches ← expandBranches (← convertAssignmentsToInt32 site.env thenNames thenList)
        (← convertAssignmentsToInt32 site.env elseNames elseList)
    if let some name := branchSignedCarry? site.env branches.1.2.2.1 branches.2.2.2.1 then
      throw (Macro.Exception.error Syntax.missing (branchSignedCarryPrefix ++ name))
  pure branches

/-- The variables after the two paths of an `if`. -/
def joinBranches (site : StatementSite) (ctx : String) (cond : TSyntax `tritonExpr) (thenList elseList : List (TSyntax `tritonStmt))
    (thenEnv elseEnv : Env) : MacroM Env := do
  if staticBoolCond? site.env cond then return mergeStaticBranchEnv cond site.env thenEnv elseEnv
  let constant := compileTimeConstant site.env cond
  let returns := (thenList ++ elseList).any (Returns.ends ·.raw)
  let (firstLeaves, secondLeaves) := (← Returns.leaves thenList, ← Returns.leaves elseList)
  if constant && returns then
    -- Triton compiles one of the paths, and only one that goes on is of use.
    if firstLeaves then return elseEnv
    if secondLeaves then return thenEnv
  let joined ← joinRuntimeBranchEnv ctx site.env thenEnv elseEnv (if constant then some cond else none)
  if constant then return joined
  let value := BlockPointers.pointerValue site.env
  let here ← if returns then BlockPointers.lostAfterReturn value (compileTimeConstant site.env) thenList elseList firstLeaves secondLeaves
    else pure (BlockPointers.lostAfter value thenList elseList)
  let names := here.map (·.toString) ++
    (boundNames joined.entries).filter fun name => (!firstLeaves && envIsLostBlockPointer thenEnv name) ||
      (!secondLeaves && envIsLostBlockPointer elseEnv name)
  return names.eraseDups.foldl (init := joined) fun joined (name : String) =>
    if joined.any fun entry => entry.1 == name && entry.2.1 == .blockPtr then markLostBlockPointer joined name
    else joined

/-- A step that is a tensor: not a Python integer (a written integer, a
constant of the kernel, arithmetic on these). -/
def tensorRangeStep (site : StatementSite) (step : TSyntax `tritonExpr) : Bool := !pythonIntegerSyntax site.env step

/-- `tensorStep`: the step is a signed tensor, whose sign is known only when
the kernel runs. Triton 3.7.1 emits the loop `for (i = start; i < stop;
i += step)` for it, whatever its sign: nothing runs when `start >= stop`,
and otherwise a step of zero or below never reaches `stop`. So the loop
stands under `if start < stop`, and a step that is not positive has no
value there (it is the step 0 of `forRangeInt`). -/
def expandSignedRange (site : StatementSite) (i : Ident) (start stop stride : TSyntax `tritonExpr)
    (stmts : TSyntaxArray `tritonStmt) (tensorStep : Bool := Bool.false) (indexWidth? : Option Nat := none) (env : Env := site.env) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let nameLit ← identAsStr i
  -- Triton gives the index the promoted type of the bounds: int64 when one
  -- is int64, int32 when every bound is int32 or narrower or a Python integer.
  let wide := if [start, stop, stride].any fun bound => signedWidthIn env bound == some 64 then 64 else 32
  let start' ← site.expandIntExpectedExpr env start
  -- A named start is an int32 tensor (`to_tensor`).
  let start' ← if wide == 32 && indexWidth?.isNone && unwrittenInteger env start && storageCarrier start'.dtype == .int then
      pure { start' with term := ← `(Op.intFit ⟨IntType.i32, FitKind.undefined⟩ $start'.term) }
    else pure start'
  let stop' ← site.expandIntExpectedExpr env stop
  -- A step written as a positive constant in a signed type needs no guard.
  let positiveConstant := match stride with
    | `(tritonExpr| tl.cast($value:tritonExpr, $_:tritonDType)) =>
        match value with
        | `(tritonExpr| $_:num) | `(tritonExpr| $($_:term)) => Bool.true
        | _ => Bool.false
    | _ => Bool.false
  let tensorStep := tensorStep && !positiveConstant
  let computedStride : MacroM EOut := do
    unless tensorStep do return ← site.expandNatExpectedExpr env stride
    let narrow := (signedWidthIn env stride).any (· < 32)
    let integer ← site.expandIntExpectedExpr env
      (← if narrow then `(tritonExpr| tl.cast($stride:tritonExpr, tl.int32)) else pure stride)
    return ⟨← `(Op.castIntToNat $integer.term),.nat,integer.shape,none,none⟩
  let stride' ← match stride with
    | `(tritonExpr| tl.cast($value:tritonExpr, $dtype:tritonDType)) => do
      let number := match value with
        | `(tritonExpr| $n:num) => some n.getNat
        | `(tritonExpr| $($value:term)) => rangeStepNumeral? value.raw
        | _ => none
      match signedCastWidth? dtype,number with
      | some width,some n =>
        unless 0 < n && n < 2^(width-1) do
          Macro.throwErrorAt stride "signed range requires a positive representable constant step"
        let integer ← site.expandIntExpectedExpr env stride
        pure ⟨← `(Op.castIntToNat $integer.term),.nat,integer.shape,none,none⟩
      | _,_ => computedStride
    | _ => computedStride
  withRef start <| ensureShape SInfo.scalar start'.shape "signed range start"
  withRef stop <| ensureShape SInfo.scalar stop'.shape "signed range stop"
  withRef stride <| ensureShape SInfo.scalar stride'.shape "signed range stride"
  let bodyEnv := env.push (i.getId.toString, DInfo.int, SInfo.scalar, none)
  let bodyEnv := markSigned (indexWidth?.getD wide) bodyEnv
  let (algBody, computeBody, loopExitEnv, bodyHasCompute) ←
    site.expandStatements bodyEnv site.facts stmts.toList
  checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
  if tensorStep then
    let nonEmpty ← `(Op.lt ComparableDType.int Broadcast.nil $start'.term $stop'.term)
    return (← `(Stmt.ifThen $nonEmpty
          [Stmt.forRangeInt $nameLit $start'.term $stop'.term $stride'.term [$algBody,*]]),
      ← `(ComputeStmt.ifThen $nonEmpty
          [ComputeStmt.forRangeInt $nameLit $start'.term $stop'.term $stride'.term [$computeBody,*]]),
      env, bodyHasCompute)
  pure (← `(Stmt.forRangeInt $nameLit $start'.term $stop'.term $stride'.term [$algBody,*]),
    ← `(ComputeStmt.forRangeInt $nameLit $start'.term $stop'.term $stride'.term [$computeBody,*]),
    env, bodyHasCompute)

/-- `range(start, stop, -step)`: the index counts down from `start` while it
is above `stop`. `negatedStop` says the stop was written `-stop`. -/
def expandReverseRange (site : StatementSite) (i : Ident) (start stop step : TSyntax `tritonExpr) (negatedStop : Bool)
    (stmts : TSyntaxArray `tritonStmt) (indexWidth? : Option Nat := none) (env : Env := site.env) :
    MacroM (TSyntax `term × TSyntax `term × Env × Bool) := do
  let nameLit ← identAsStr i
  let name := i.getId.toString
  let revName := "__rev_" ++ name
  let revNameLit : TSyntax `term := Syntax.mkStrLit revName
  let start' ← site.expandIntExpectedExpr env start
  let stop' ← site.expandIntExpectedExpr env stop
  let step' ← site.expandNatExpectedExpr env step
  withRef start <| ensureShape SInfo.scalar start'.shape "reverse range start"
  withRef stop <| ensureShape SInfo.scalar stop'.shape "reverse range stop"
  withRef step <| ensureShape SInfo.scalar step'.shape "reverse range step"
  -- Triton gives the index the promoted type of the bounds.
  let wide := [start, stop, step].any fun bound =>
    signedWidthIn env bound == some 64
  let bodyEnv := markSigned (indexWidth?.getD (if wide then 64 else 32))
    (env.prepend [
      (name, DInfo.int, SInfo.scalar, none),
      (revName, DInfo.int, SInfo.scalar, none)])
  let (algBody, computeBody, loopExitEnv, bodyHasCompute) ←
    site.expandStatements bodyEnv site.facts stmts.toList
  checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
  -- Mirror the signed interval: j = -i runs from -start to -stop.
  -- The interpreter captures all bounds once, including for an empty loop.
  let zero ← `(Op.constInt 0)
  let lower ← `(Op.sub NumericDType.int Broadcast.nil $zero $start'.term)
  -- The mirrored stop: the written `-stop` itself, or the negation of a
  -- stop written without a sign.
  let upper ← if negatedStop then pure stop'.term
    else `(Op.sub NumericDType.int Broadcast.nil $zero $stop'.term)
  let revRef ← `(Op.ref TileDType.int [] $revNameLit)
  let idxTerm ← `(Op.sub NumericDType.int Broadcast.nil $zero $revRef)
  let idxAssign ← `(Stmt.assign TileDType.int [] $nameLit $idxTerm)
  let computeIdxAssign ←
    `(ComputeStmt.assign TileDType.int [] $nameLit (ComputeExpr.alg $idxTerm))
  let loop ← `(Stmt.forRangeInt $revNameLit $lower $upper $step'.term [$idxAssign, $algBody,*])
  let computeLoop ← `(ComputeStmt.forRangeInt $revNameLit $lower $upper $step'.term
          [$computeIdxAssign, $computeBody,*])
  pure (loop, computeLoop, env, bodyHasCompute)

/-- A natural number that Python knows. -/
def knownNatural (site : StatementSite) (e : TSyntax `tritonExpr) : MacroM Bool := match writtenIntegerValue? e with
  | some value => pure (decide (0 ≤ value))
  | none => if !pythonIntegerSyntax site.env e then pure Bool.false else
      try
        let natural ← site.expandNatExpectedExpr site.env e
        -- A signed constexpr is a natural number under a condition.
        return (natural.term.raw.find? fun part =>
          part.isIdent && (part.getId.eraseMacroScopes.toString.splitOn "intRequire").length > 1).isNone
      catch _ => pure Bool.false

/-- A bound of `range` as the signed number that Triton compares. Triton casts
each bound to the type of the index with the sign of that type, whatever
the sign of the bound: a uint8 bound beside int32 is sign-extended, and an
int32 bound beside uint64 is extended with zeros. The loop then compares
the bits as signed numbers. -/
def comparedBound (site : StatementSite) (signed : Bool) (width : Nat) (e : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) := do
  let some (.tensor boundSigned boundWidth) := site.boundType e | return e
  let sameBits := signed || boundWidth == width
  if let some value := writtenIntegerValue? e then
    let bits := value % (2 ^ boundWidth : Int)
    let read := if sameBits && bits ≥ (2 ^ (boundWidth - 1) : Int) then bits - 2 ^ boundWidth else bits
    if read == value then return e
    let magnitude := Syntax.mkNumLit (toString read.natAbs)
    return ← if read < 0 then `(tritonExpr| -$magnitude:num) else `(tritonExpr| $magnitude:num)
  if (sameBits && pythonIntegerSyntax site.env e) || (← site.knownNatural e) then return e
  match sameBits, boundSigned, boundWidth with
  | Bool.true, Bool.true, _ => return e
  | Bool.true, Bool.false, 8 => `(tritonExpr| tl.cast(tl.cast($e:tritonExpr, tl.int8), tl.int32))
  | Bool.true, Bool.false, 16 => `(tritonExpr| tl.cast(tl.cast($e:tritonExpr, tl.int16), tl.int32))
  | Bool.true, Bool.false, 32 => `(tritonExpr| tl.cast($e:tritonExpr, tl.int32))
  | Bool.true, Bool.false, _ | Bool.false, Bool.false, _ => `(tritonExpr| tl.cast($e:tritonExpr, tl.int64))
  | Bool.false, Bool.true, 8 => `(tritonExpr| tl.cast(tl.cast($e:tritonExpr, tl.uint8), tl.int64))
  | Bool.false, Bool.true, 16 => `(tritonExpr| tl.cast(tl.cast($e:tritonExpr, tl.uint16), tl.int64))
  | Bool.false, Bool.true, _ => `(tritonExpr| tl.cast(tl.cast($e:tritonExpr, tl.uint32), tl.int64))

/-- The loop over `range(start, stop, step)` where a bound is unsigned, and
`none` where every bound is signed. `descending` says that the step is the
constexpr `-step`. -/
def expandUnsignedRange? (site : StatementSite) (i : Ident) (start stop step : TSyntax `tritonExpr) (descending : Bool)
    (stmts : TSyntaxArray `tritonStmt) :
    MacroM (Option (TSyntax `term × TSyntax `term × Env × Bool)) := do
  let types := [start, stop, step].map site.boundType
  unless types.any (fun type => type matches some (.tensor Bool.false _)) do return none
  let index? := match types with
    | first :: rest => rest.foldl (init := first) fun a b => do promoteTensorTypes (← a) (← b)
    | [] => none
  let some (.tensor signed width) := index?
    | Macro.throwErrorAt site.stx "range: a bound is unsigned and the DSL does not know the type of another one, which \
        decides how Triton extends it; convert the bounds with .to(tl.int32) or .to(tl.int64)"
  let start' ← site.comparedBound signed width start
  let stop' ← site.comparedBound signed width stop
  let step' ← site.comparedBound signed width step
  if (writtenIntegerValue? step').any (· ≤ 0) then
    Macro.throwErrorAt step "range: this step is not a positive number in the type that Triton gives the index, and \
      the loop does not end"
  if signed then
    if descending then return some (← site.expandReverseRange i start' stop' step' Bool.false stmts (some width))
    return some (← site.expandSignedRange i start' stop' step' stmts (site.tensorRangeStep step) (some width))
  if !descending && (← site.knownNatural start') && (← site.knownNatural step') then
    let nameLit ← identAsStr i
    let first ← site.expandNatExpectedExpr site.env start'
    let last ← site.expandIntExpectedExpr site.env stop'
    let stride ← site.expandNatExpectedExpr site.env step'
    withRef stop <| ensureShape SInfo.scalar last.shape "range stop"
    let last ← `(Op.castIntToNat $last.term)
    let bodyEnv := markUnsigned width (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
    let (algBody, computeBody, loopExitEnv, bodyHasCompute) ←
      site.expandStatements bodyEnv site.facts stmts.toList
    checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
    return some (← `(Stmt.forRangeDyn $nameLit $first.term $last $stride.term [$algBody,*]),
      ← `(ComputeStmt.forRangeDyn $nameLit $first.term $last $stride.term [$computeBody,*]),
      site.env, bodyHasCompute)
  -- Any other loop counts the signed numbers, and its body starts with the
  -- index in its own type.
  let counter := mkIdent (Name.mkSimple ("__range_" ++ i.getId.toString))
  let index ← if width == 64 then `(tritonStmt| $i:ident = tl.cast($counter:ident, tl.uint64))
    else `(tritonStmt| $i:ident = tl.cast($counter:ident, tl.uint32))
  let body := #[index] ++ stmts
  let outside := { site.env with entries := site.env.entries.filter (!·.1 == i.getId.toString) }
  let (alg, compute, _, hasCompute) ←
    if descending then site.expandReverseRange counter start' stop' step' Bool.false body (some width) outside
    else site.expandSignedRange counter start' stop' step' body (site.tensorRangeStep step) (some width) outside
  return some (alg, compute, site.env, hasCompute)

/-- Loops over a range. -/
def expandLoop (site : StatementSite) (otherwise : MacroM StatementOut) : MacroM StatementOut := do
  match site.stx with
  | `(tritonStmt| tl.for $i:ident in $($n:term) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      -- The index is an int32 tensor, as that of `for i in range(n)`.
      let bodyEnv := markTensorIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), site.env, bodyHasCompute)
  | `(tritonStmt| tl.for $i:ident in $n:num { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      -- The index is an int32 tensor, as that of `for i in range(n)`.
      let bodyEnv := markTensorIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), site.env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in range($stop:tritonExpr) { $stmts:tritonStmt* }) => do
      let startExpr ← `(tritonExpr| 0)
      if let some loop ← site.expandUnsignedRange? i startExpr stop (← `(tritonExpr| 1)) Bool.false stmts then return loop
      if ← site.signedBounds startExpr stop then
        return ← site.expandSignedRange i startExpr stop (← `(tritonExpr| 1)) stmts
      let nameLit ← identAsStr i
      -- A bound that is a signed value, such as an int64 sum or
      -- `pid + -1`, makes the loop the signed one.
      let natural? ← try pure (some (← site.expandNatExpectedExpr site.env stop)) catch _ => pure none
      let some stop' := natural? |
        return ← site.expandSignedRange i startExpr stop (← `(tritonExpr| 1)) stmts
      withRef stop <| ensureShape SInfo.scalar stop'.shape "range stop"
      let bodyEnv := site.markRangeIndex [startExpr, stop] (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      let zero ← `(Op.constNat 0)
      let one ← `(Op.constNat 1)
      pure (← `(Stmt.forRangeDyn $nameLit $zero $stop'.term $one [$algBody,*]),
        ← `(ComputeStmt.forRangeDyn $nameLit $zero $stop'.term $one [$computeBody,*]),
        site.env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in range($($start:term), $($stop:term), $($step:term)) { $stmts:tritonStmt* }) => do
      let startExpr ← `(tritonExpr| $($start:term))
      let stopExpr ← `(tritonExpr| $($stop:term))
      if ← site.signedBounds startExpr stopExpr then
        return ← site.expandSignedRange i startExpr stopExpr (← `(tritonExpr| $($step:term))) stmts
      let nameLit ← identAsStr i
      let bodyEnv := markTensorIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forRange $nameLit $start $stop $step [$algBody,*]),
        ← `(ComputeStmt.forRange $nameLit $start $stop $step [$computeBody,*]), site.env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr) { $stmts:tritonStmt* }) => do
      if let some loop ← site.expandUnsignedRange? i start stop (← `(tritonExpr| 1)) Bool.false stmts then return loop
      if ← site.signedBounds start stop then
        return ← site.expandSignedRange i start stop (← `(tritonExpr| 1)) stmts
      -- A bound that is a signed value and not a natural number.
      let signedBound ← try
          discard <| site.expandNatExpectedExpr site.env start
          discard <| site.expandNatExpectedExpr site.env stop
          pure Bool.false
        catch _ => pure Bool.true
      if signedBound then
        return ← site.expandSignedRange i start stop (← `(tritonExpr| 1)) stmts
      let nameLit ← identAsStr i
      let start' ← site.expandNatExpectedExpr site.env start
      let stop' ← site.expandNatExpectedExpr site.env stop
      withRef start <| ensureShape SInfo.scalar start'.shape "range start"
      withRef stop <| ensureShape SInfo.scalar stop'.shape "range stop"
      let bodyEnv := site.markRangeIndex [start, stop] (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      let one ← `(Op.constNat 1)
      pure (← `(Stmt.forRangeDyn $nameLit $start'.term $stop'.term $one [$algBody,*]),
        ← `(ComputeStmt.forRangeDyn $nameLit $start'.term $stop'.term $one [$computeBody,*]),
        site.env, bodyHasCompute)
  -- Triton counts down only for a step that is a negative Python integer.
  -- `-t` for a tensor `t` is a tensor: the loop counts up by it.
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, -$stop:tritonExpr, -$step:tritonExpr) { $stmts:tritonStmt* }) => do
      let negated ← `(tritonExpr| -$stop)
      let counted ← if site.tensorRangeStep step then `(tritonExpr| -$step) else pure step
      site.rejectIndexType [start, negated, counted]
      if let some loop ← site.expandUnsignedRange? i start negated counted (!site.tensorRangeStep step) stmts then return loop
      if site.tensorRangeStep step then
        return ← site.expandSignedRange i start (← `(tritonExpr| -$stop)) (← `(tritonExpr| -$step)) stmts Bool.true
      site.expandReverseRange i start stop step Bool.true stmts
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, -$step:tritonExpr) { $stmts:tritonStmt* }) => do
      let counted ← if site.tensorRangeStep step then `(tritonExpr| -$step) else pure step
      site.rejectIndexType [start, stop, counted]
      if let some loop ← site.expandUnsignedRange? i start stop counted (!site.tensorRangeStep step) stmts then return loop
      if site.tensorRangeStep step then
        return ← site.expandSignedRange i start stop (← `(tritonExpr| -$step)) stmts Bool.true
      site.expandReverseRange i start stop step Bool.false stmts
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $step:tritonExpr) { $stmts:tritonStmt* }) => do
      site.rejectIndexType [start, stop, step]
      if let some loop ← site.expandUnsignedRange? i start stop step Bool.false stmts then return loop
      -- A tensor step that is not a natural-number value: a signed tensor.
      let signedStep ← if (signedWidthIn site.env step).any (· < 32) then pure Bool.true
        else if site.tensorRangeStep step then
          try discard <| site.expandNatExpectedExpr site.env step; pure Bool.false
          catch _ => pure Bool.true
        else pure Bool.false
      if signedStep then
        return ← site.expandSignedRange i start stop step stmts Bool.true
      if ← site.signedBounds start stop then
        return ← site.expandSignedRange i start stop step stmts
      -- A bound that is a signed value and not a natural number.
      let signedBound ← try
          discard <| site.expandNatExpectedExpr site.env start
          discard <| site.expandNatExpectedExpr site.env stop
          pure Bool.false
        catch _ => pure Bool.true
      if signedBound then
        return ← site.expandSignedRange i start stop step stmts
      let nameLit ← identAsStr i
      let start' ← site.expandNatExpectedExpr site.env start
      let stop' ← site.expandNatExpectedExpr site.env stop
      let step' ← site.expandNatExpectedExpr site.env step
      withRef start <| ensureShape SInfo.scalar start'.shape "range start"
      withRef stop <| ensureShape SInfo.scalar stop'.shape "range stop"
      withRef step <| ensureShape SInfo.scalar step'.shape "range step"
      let bodyEnv := site.markRangeIndex [start, stop, step] (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forRangeDyn $nameLit $start'.term $stop'.term $step'.term [$algBody,*]),
        ← `(ComputeStmt.forRangeDyn $nameLit $start'.term $stop'.term $step'.term [$computeBody,*]),
        site.env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in tl.static_range($($n:term)) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none)) (fromZero := Bool.true)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), site.env, bodyHasCompute)
  | `(tritonStmt| for $i:ident in tl.static_range($n:num) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
        (fromZero := Bool.true) (count := some n.getNat)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), site.env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in $($start:term), $($stop:term), $($step:term) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forRange $nameLit $start $stop $step [$algBody,*]),
        ← `(ComputeStmt.forRange $nameLit $start $stop $step [$computeBody,*]), site.env, bodyHasCompute)
  | `(tritonStmt| tl.__python_range $i:ident in ($stop:tritonExpr, $step:num) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      -- An empty range may end below zero.
      let stop ← pythonRegisterValue site.env Bool.false stop
      let stop ← `(Op.castIntToNat $stop)
      let bodyEnv := markPythonIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forRangeDyn $nameLit (Op.constNat 0) $stop (Op.constNat $step) [$algBody,*]),
        ← `(ComputeStmt.forRangeDyn $nameLit (Op.constNat 0) $stop (Op.constNat $step) [$computeBody,*]), site.env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in ascending $($start:term), $($stop:term), $($step:term) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex (site.env.push (i.getId.toString, DInfo.int, SInfo.scalar, none))
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forRangeInt $nameLit (Op.constInt $start) (Op.constInt $stop) (Op.constNat $step) [$algBody,*]),
        ← `(ComputeStmt.forRangeInt $nameLit (Op.constInt $start) (Op.constInt $stop) (Op.constNat $step)
              [$computeBody,*]),
        site.env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in descending $($start:term), $($stop:term), $($step:term) { $stmts:tritonStmt* }) => do
      -- Counting down from `start` to above `stop` is counting `-i` up from
      -- `-start` to below `-stop`, as for a descending `range`.
      let nameLit ← identAsStr i
      let name := i.getId.toString
      let revName := "__rev_" ++ name
      let revNameLit : TSyntax `term := Syntax.mkStrLit revName
      let bodyEnv := markPythonIndex (site.env.prepend [
        (name, DInfo.int, SInfo.scalar, none),
        (revName, DInfo.int, SInfo.scalar, none)])
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      let revRef ← `(Op.ref TileDType.int [] $revNameLit)
      let idxTerm ← `(Op.sub NumericDType.int Broadcast.nil (Op.constInt 0) $revRef)
      let idxAssign ← `(Stmt.assign TileDType.int [] $nameLit $idxTerm)
      let computeIdxAssign ←
        `(ComputeStmt.assign TileDType.int [] $nameLit (ComputeExpr.alg $idxTerm))
      pure (← `(Stmt.forRangeInt $revNameLit (Op.constInt (-$start)) (Op.constInt (-$stop)) (Op.constNat $step)
              [$idxAssign, $algBody,*]),
        ← `(ComputeStmt.forRangeInt $revNameLit (Op.constInt (-$start)) (Op.constInt (-$stop)) (Op.constNat $step)
              [$computeIdxAssign, $computeBody,*]),
        site.env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in $($n:term) { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none)) (fromZero := Bool.true)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), site.env, bodyHasCompute)
  | `(tritonStmt| tl.static_range $i:ident in $n:num { $stmts:tritonStmt* }) => do
      let nameLit ← identAsStr i
      let bodyEnv := markPythonIndex (site.env.push (i.getId.toString, DInfo.nat, SInfo.scalar, none))
        (fromZero := Bool.true) (count := some n.getNat)
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements bodyEnv site.facts stmts.toList
      checkLoopCarried (some i.getId.toString) bodyEnv loopExitEnv
      pure (← `(Stmt.forLoop $nameLit $n [$algBody,*]),
        ← `(ComputeStmt.forLoop $nameLit $n [$computeBody,*]), site.env, bodyHasCompute)
  | _ => otherwise

/-- `if`, `while` and `return`. -/
def expandControlFlow (site : StatementSite) : MacroM StatementOut := do
  match site.stx with
  | `(tritonStmt| tl.if $cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) => do
      let cond' ← site.expandBoolCondition site.env cond
      withRef cond <| ensureDType .bool cond'.dtype "tl.if condition"
      withRef cond <| ensureShape SInfo.scalar cond'.shape "tl.if condition"
      let ((algThen, computeThen, thenEnv, thenHasCompute), (algElse, computeElse, elseEnv, elseHasCompute)) ←
        site.expandIfBranches cond thenStmts.toList elseStmts.toList
      let nextEnv ← site.joinBranches "tl.if" cond thenStmts.toList elseStmts.toList thenEnv elseEnv
      pure (← `(Stmt.ifThenElse $cond'.term [$algThen,*] [$algElse,*]),
        ← `(ComputeStmt.ifThenElse $cond'.term [$computeThen,*] [$computeElse,*]),
        nextEnv,
        cond'.computeTerm.isSome || thenHasCompute || elseHasCompute)
  | `(tritonStmt| tl.if $cond:tritonExpr { $stmts:tritonStmt* }) => do
      let cond' ← site.expandBoolCondition site.env cond
      withRef cond <| ensureDType .bool cond'.dtype "tl.if condition"
      withRef cond <| ensureShape SInfo.scalar cond'.shape "tl.if condition"
      let ((algBody, computeBody, bodyEnv, bodyHasCompute), _) ← site.expandIfBranches cond stmts.toList []
      let bodyEnv ← site.joinBranches "tl.if" cond stmts.toList [] bodyEnv site.env
      pure (← `(Stmt.ifThen $cond'.term [$algBody,*]),
        ← `(ComputeStmt.ifThen $cond'.term [$computeBody,*]),
        bodyEnv,
        bodyHasCompute)
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } else { $se:tritonStmt* }) =>
      site.expandStatement
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { $se:tritonStmt* } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } else { $se:tritonStmt* }) =>
      site.expandStatement
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { if $c2:tritonExpr { $s2:tritonStmt* } else { $se:tritonStmt* } } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } elif $c3:tritonExpr { $s3:tritonStmt* } else { $se:tritonStmt* }) =>
      site.expandStatement
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { if $c2:tritonExpr { $s2:tritonStmt* } else { if $c3:tritonExpr { $s3:tritonStmt* } else { $se:tritonStmt* } } } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* }) =>
      site.expandStatement
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* }) =>
      site.expandStatement
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { if $c2:tritonExpr { $s2:tritonStmt* } } }))
  | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } elif $c3:tritonExpr { $s3:tritonStmt* }) =>
      site.expandStatement
        (← `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } else { if $c1:tritonExpr { $s1:tritonStmt* } else { if $c2:tritonExpr { $s2:tritonStmt* } else { if $c3:tritonExpr { $s3:tritonStmt* } } } }))
  | `(tritonStmt| if $cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) => do
      let cond' ← site.expandBoolCondition site.env cond
      withRef cond <| ensureDType .bool cond'.dtype "if condition"
      withRef cond <| ensureShape SInfo.scalar cond'.shape "if condition"
      let ((algThen, computeThen, thenEnv, thenHasCompute), (algElse, computeElse, elseEnv, elseHasCompute)) ←
        site.expandIfBranches cond thenStmts.toList elseStmts.toList
      let nextEnv ← site.joinBranches "if" cond thenStmts.toList elseStmts.toList thenEnv elseEnv
      pure (← `(Stmt.ifThenElse $cond'.term [$algThen,*] [$algElse,*]),
        ← `(ComputeStmt.ifThenElse $cond'.term [$computeThen,*] [$computeElse,*]),
        nextEnv,
        cond'.computeTerm.isSome || thenHasCompute || elseHasCompute)
  | `(tritonStmt| if $cond:tritonExpr { $stmts:tritonStmt* }) => do
      let cond' ← site.expandBoolCondition site.env cond
      withRef cond <| ensureDType .bool cond'.dtype "if condition"
      withRef cond <| ensureShape SInfo.scalar cond'.shape "if condition"
      let ((algBody, computeBody, bodyEnv, bodyHasCompute), _) ← site.expandIfBranches cond stmts.toList []
      let bodyEnv ← site.joinBranches "if" cond stmts.toList [] bodyEnv site.env
      pure (← `(Stmt.ifThen $cond'.term [$algBody,*]),
        ← `(ComputeStmt.ifThen $cond'.term [$computeBody,*]),
        bodyEnv,
        bodyHasCompute)
  | `(tritonStmt| while $cond:tritonExpr { $stmts:tritonStmt* }) => do
      -- Triton 3.7.1 needs a run-time Bool scalar as its condition.
      if compileTimeConstant site.env cond || boolLiteralSyntax site.env cond then
        Macro.throwErrorAt cond "while: the condition is known when the kernel is compiled; Triton rejects this"
      if (← site.expandExpr site.env cond).dtype != .bool then
        Macro.throwErrorAt cond "while: the condition must be a Bool; Triton rejects a number here"
      let cond' ← site.expandBoolCondition site.env cond
      withRef cond <| ensureDType .bool cond'.dtype "while condition"
      withRef cond <| ensureShape SInfo.scalar cond'.shape "while condition"
      -- A block pointer that the body assigns can be read only after the
      -- assignment, in the same iteration.
      let carried := (PythonForms.writtenNames site.stx.raw).map (·.toString) |>.eraseDups |>.filter fun (name : String) =>
        (site.env.find? (·.1 == name)).any (·.2.1 == .blockPtr)
      let env := carried.foldl markLostBlockPointer site.env
      let (algBody, computeBody, loopExitEnv, bodyHasCompute) ← site.expandStatements env site.facts stmts.toList
      checkLoopCarried none env loopExitEnv
      pure (← `(Stmt.whileLoop $cond'.term [$algBody,*]),
        ← `(ComputeStmt.whileLoop $cond'.term [$computeBody,*]), env, bodyHasCompute)
  | `(tritonStmt| return) =>
      Macro.throwError "`return` is not supported at this place"
  | _ => ErrorText.unsupported site.stx.raw "statement"

end StatementSite

end VeriTile.Triton.DSL
