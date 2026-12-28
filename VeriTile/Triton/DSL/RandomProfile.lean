import Lean
import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.Typing
import VeriTile.Triton.Random.SourceProfile
import VeriTile.Triton.Random.DirectProfile

/-! Source-profile preprocessing for canonical random operations.
Machine integer provenance is separate from the existing mathematical Env/EOut.
This pass establishes source dtypes, not the native correctness of arbitrary
mathematical integer arithmetic. Dynamic intermediate bounds belong in the
source contract. Unknown widths and constexpr promotions are rejected.
-/
namespace VeriTile.Triton.Random

/-- Legal zero-based arange sizes for pinned Triton 3.7.1. The native tensor
size limit is 1048576 and the positive interval length is a power of two. -/
def ArangeSizeDomain (n : Nat) : Prop :=
  0 < n ∧ n ≤ 1048576 ∧ ∃ k : Nat, n = 2^k

/-- Explicit source constexpr adapter. Lean checks the representability proof;
the adapter does not change the mathematical value or make a runtime register
into a constexpr. Use its fully rooted name in a DSL antiquotation. -/
def i32NatConstexpr (n : Nat) (_h : n < 2^31) : Nat := n

/-- Stronger symbolic block-size adapter, retaining all arange shape conditions. -/
def i32ArangeSize (n : Nat) (_h : ArangeSizeDomain n) : Nat := n

/-- Explicit source constexpr round-count adapter. Nat includes zero and needs
no machine-width restriction. This records a constexpr source parameter. -/
def roundsConstexpr (n : Nat) : Nat := n

/-- A constexpr round count known to be at least `least`: `extra + least`.
Four Philox counters of different shapes agree in shape from the fourth round
on, so a count of at least four fixes the result shapes. -/
def roundsAtLeast (least extra : Nat) : Nat := extra + least

end VeriTile.Triton.Random

open Lean
namespace VeriTile.Triton.DSL.RandomProfile

open VeriTile.Triton.Random (IntegerType)

private structure Info where
  machine : Option IntegerType := none
  /-- For a written integer: the type Triton gives it where it becomes a
  tensor by itself, as a seed does. -/
  tensorType : Option IntegerType := none
  constant : Option (TSyntax `term) := none
  literal : Option Nat := none
  arangeSize : Bool := Bool.false
  externalInput : Bool := Bool.false
  /-- The value of a variable. Triton makes a Python integer that is assigned
  to a variable a tensor of its `tensorType`. -/
  held : Bool := Bool.false
  /-- A number made of the index of a `tl.static_range` loop that stays a loop.
  Triton unrolls the loop, so it is a Python integer. -/
  index : Bool := Bool.false
  deriving Inhabited

/-- The Triton type of a value: a variable that holds a Python integer has
the type the integer gets as a tensor. -/
private def Info.typed (info : Info) : Option IntegerType :=
  if info.held then info.machine <|> info.tensorType else info.machine

/-- Whether the expression is a Python integer and not a tensor. -/
private def Info.isPythonInteger (info : Info) : Bool :=
  !info.held && (info.constant.isSome || info.literal.isSome || info.index)

/-- The value of a Python integer. A variable has none: it holds a tensor. -/
private def Info.constexpr? (info : Info) : Option (TSyntax `term) :=
  if info.held then none else info.constant

private structure Ctx where
  values : List (String × Info) := []
  regions : List (String × IntegerType) := []
  uniformHelpers : List String := []
  deriving Inhabited

private def key (i : TSyntax `ident) : String :=
  i.getId.eraseMacroScopes.toString

private def Ctx.lookup (ctx : Ctx) (i : TSyntax `ident) : Info :=
  ((ctx.values.find? (fun p => p.1 == key i)).map Prod.snd).getD {}

private def Ctx.bind (ctx : Ctx) (i : TSyntax `ident) (value : Info) : Ctx :=
  { ctx with values := (key i, value) :: ctx.values.filter (fun p => p.1 != key i) }

private def integerType? : TSyntax `tritonDType → Option IntegerType
  | `(tritonDType| tl.int32) => some .i32
  | `(tritonDType| tl.int64) => some .i64
  | `(tritonDType| tl.uint32) => some .u32
  | `(tritonDType| tl.uint64) => some .u64
  | _ => none

private def integerTerm : IntegerType → MacroM (TSyntax `term)
  | .i32 => `(VeriTile.Triton.Random.IntegerType.i32)
  | .i64 => `(VeriTile.Triton.Random.IntegerType.i64)
  | .u32 => `(VeriTile.Triton.Random.IntegerType.u32)
  | .u64 => `(VeriTile.Triton.Random.IntegerType.u64)

/-- Recognize exact source integer tags emitted by this pass. -/
def integerTypeTerm? : TSyntax `term → Option IntegerType
  | `(VeriTile.Triton.Random.IntegerType.i32) => some .i32
  | `(VeriTile.Triton.Random.IntegerType.i64) => some .i64
  | `(VeriTile.Triton.Random.IntegerType.u32) => some .u32
  | `(VeriTile.Triton.Random.IntegerType.u64) => some .u64
  | _ => none

/-- Recover only the exact profile syntax emitted by this prepass. Main uses
it to select the signed/unsigned mathematical load carrier for each operand. -/
partial def configTypes? (cfg : TSyntax `term) : Option (IntegerType × IntegerType) :=
  match cfg with
  | `(($inner:term)) => configTypes? inner
  | `(({ seedType := $s:term, offsetType := $o:term, nRounds := $_:term } :
      VeriTile.Triton.Random.SourceProfile)) => do
      return (← integerTypeTerm? s, ← integerTypeTerm? o)
  | _ => none

private def wordTypeTerm? : TSyntax `term → Option IntegerType
  | `(VeriTile.Triton.Random.Direct.WordType.i32) => some .i32
  | `(VeriTile.Triton.Random.Direct.WordType.u32) => some .u32
  | _ => none

/-- Recover only a complete direct profile generated by this prepass. -/
partial def directConfigTypes? (cfg : TSyntax `term) : Option (Array IntegerType) :=
  match cfg with
  | `(($inner:term)) => directConfigTypes? inner
  | `(({ seedType := $seed:term, c0Type := $c0:term, c1Type := $c1:term, c2Type := $c2:term, c3Type := $c3:term } :
      VeriTile.Triton.Random.Direct.Profile)) => do
      return #[← integerTypeTerm? seed, ← wordTypeTerm? c0, ← wordTypeTerm? c1,
        ← wordTypeTerm? c2, ← wordTypeTerm? c3]
  | _ => none

private def literalArangeSize (n : Nat) : Bool :=
  n > 0 && n ≤ 1048576 && (List.range 21).any (fun k => n == 2^k)

private def literalInfo (n : Nat) : MacroM Info := do
  let t : TSyntax `term := ⟨Syntax.mkNumLit (toString n)⟩
  return { machine := if n < 2^31 then some .i32 else none
           tensorType := if n < 2^31 then some .i32 else if n < 2^32 then some .u32
             else if n < 2^63 then some .i64 else if n < 2^64 then some .u64 else none
           constant := some t, literal := some n, arangeSize := literalArangeSize n }

/-- Only rooted constants are recognized: a local function with a matching
short name cannot impersonate the checked adapter and bypass its proof. -/
private partial def termInfo (t : TSyntax `term) : MacroM Info := do
  match t with
  | `(($e:term)) => termInfo e
  | `(($e:term : Nat)) =>
      let info ← termInfo e
      if info.constant.isSome then return { info with constant := some t }
      return { externalInput := e.raw.isIdent }
  | `(($e:term : Int)) => return { externalInput := e.raw.isIdent }
  | `($n:num) => literalInfo n.getNat
  | `(_root_.VeriTile.Triton.Random.i32NatConstexpr $_n:term $_h:term) =>
      return { machine := some .i32, constant := some t }
  | `(_root_.VeriTile.Triton.Random.i32ArangeSize $_n:term $_h:term) =>
      return { machine := some .i32, constant := some t, arangeSize := Bool.true }
  | `(_root_.VeriTile.Triton.Random.roundsConstexpr $_n:term) =>
      return { constant := some t }
  | `(_root_.VeriTile.Triton.Random.roundsAtLeast $_least:num $_extra:term) =>
      return { constant := some t }
  | _ => return {}

private def promote (a b : IntegerType) : Option IntegerType :=
  if a == b then some a else
    match a, b with
    | .i32, .i64 | .i64, .i32 => some .i64
    | .u32, .u64 | .u64, .u32 => some .u64
    | .i32, .u32 | .u32, .i32 => some .u32
    | .i64, .u32 | .u32, .i64 => some .i64
    | .i32, .u64 | .u64, .i32 | .i64, .u64 | .u64, .i64 => some .u64
    | _, _ => none

private def signed64AndInfo (left right : Info) : Info :=
  if left.machine == some .i64 &&
      (right.machine == some .i64 || right.machine == some .i32 ||
       right.machine == some .u32 || right.literal.any (fun n => n < 2^63)) then
    { machine := some .i64 }
  else {}

private def arithmeticInfo (mul : Bool) (a b : Info) : MacroM Info := do
  -- A variable is a tensor, also one that holds an integer literal. What is
  -- known of its value is kept for the arguments that must be constant.
  if a.held || b.held then
    let value ← match a.literal, b.literal with
      | some x, some y => literalInfo (if mul then x*y else x+y)
      | _, _ => pure {}
    return { value with machine := do promote (← a.typed) (← b.typed), tensorType := none, held := Bool.true }
  match a.literal, b.literal with
  | some x, some y => literalInfo (if mul then x*y else x+y)
  | _, _ =>
      if (a.index || b.index) && a.isPythonInteger && b.isPythonInteger then return { index := Bool.true }
      -- Python constexpr arithmetic happens before tensor promotion. Two
      -- symbolic bounded operands do not imply a bounded sum or product.
      if a.constant.isSome && b.constant.isSome then return {}
      return { machine := do promote (← a.machine) (← b.machine) }

private partial def pointerRegion? : TSyntax `tritonExpr → Option String
  | `(tritonExpr| $i:ident) => some (key i)
  | `(tritonExpr| ($e:tritonExpr)) => pointerRegion? e
  | `(tritonExpr| $p:tritonExpr + $_off:tritonExpr) => pointerRegion? p
  | _ => none

private def loadInfo (ctx : Ctx) (p : TSyntax `tritonExpr) : Info :=
  { machine := do
      let r ← pointerRegion? p
      let pair ← ctx.regions.find? (fun pair => pair.1 == r)
      pure pair.2 }

private def castInfo (source : Info) (dst : TSyntax `tritonDType) : Info :=
  match source.machine, integerType? dst with
  | some src, some dst =>
      if dst == .u32 || dst == .u64 || src == dst || (src == .i32 && dst == .i64) || (src == .i64 && dst == .i32)
      then { machine := some dst }
      else {} -- Other signed destination conversions are not admitted here.
  | _, _ => {}

private def integerMethodCast? (e : TSyntax `tritonExpr) :
    Option (TSyntax `tritonExpr × TSyntax `tritonDType) := do
  let k := e.raw.getKind
  let args := e.raw.getArgs
  if k == ``tritonMethodCast || k == ``tritonIdentMethodCast ||
      k == ``tritonIdentMethodCastSpaced then
    if h : args.size = 5 ∨ args.size = 6 then
      return (⟨args[0]'(by omega)⟩, ⟨args[args.size - 2]'(by omega)⟩)
    else none
  else if k == ``tritonDottedIdentMethodCast then
    if h : args.size = 4 then
      let i := args[0]
      match i.getId.eraseMacroScopes with
      | .str base "to" =>
          if base.isAnonymous then none
          else return (⟨mkIdentFrom i base⟩, ⟨args[2]⟩)
      | _ => none
    else none
  else none

private partial def exprInfo (ctx : Ctx) (e : TSyntax `tritonExpr) : MacroM Info := do
  if e.raw.isIdent then return { ctx.lookup ⟨e.raw⟩ with externalInput := Bool.false }
  if let some (base, dt) := integerMethodCast? e then
    return castInfo (← exprInfo ctx base) dt
  match e with
  | `(tritonExpr| $n:num) => literalInfo n.getNat
  | `(tritonExpr| $($t:term)) => termInfo t
  | `(tritonExpr| -$n:num) =>
      return { tensorType := if n.getNat ≤ 2^31 then some .i32
                 else if n.getNat ≤ 2^63 then some .i64 else none }
  | `(tritonExpr| $i:ident) => return { ctx.lookup i with externalInput := Bool.false }
  | `(tritonExpr| ($a:tritonExpr)) => exprInfo ctx a
  | `(tritonExpr| tl.program_id($axisExpr:tritonExpr))
  | `(tritonExpr| tl.program_id(axis=$axisExpr:tritonExpr)) =>
      let axisInfo ← exprInfo ctx axisExpr
      match axisInfo.literal with
      | some n => return { machine := if n < 3 then some .i32 else none }
      | none => return {}
  | `(tritonExpr| tl.arange($end_:tritonExpr)) =>
      let info ← exprInfo ctx end_
      return { machine := if info.arangeSize then some .i32 else none }
  | `(tritonExpr| tl.arange($start:tritonExpr, $end_:tritonExpr)) =>
      let first ← exprInfo ctx start
      let last ← exprInfo ctx end_
      return { machine := if first.literal == some 0 && last.arangeSize then some .i32 else none }
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
      arithmeticInfo Bool.false (← exprInfo ctx a) (← exprInfo ctx b)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
      arithmeticInfo Bool.true (← exprInfo ctx a) (← exprInfo ctx b)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) =>
      let left ← exprInfo ctx a
      let right ← exprInfo ctx b
      if left.isPythonInteger && right.isPythonInteger then
        return { index := left.index || right.index }
      return { machine := do promote (← left.typed) (← right.typed), held := Bool.true }
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr) =>
      return signed64AndInfo (← exprInfo ctx a) (← exprInfo ctx b)
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) =>
      let left ← exprInfo ctx a
      let right ← exprInfo ctx b
      return if left.machine == some .i64 && right.literal.any (fun n => n < 64)
        then { machine := some .i64 } else {}
  | `(tritonExpr| $a:tritonExpr[$_:tritonIndex,*]) =>
      let info ← exprInfo ctx a
      return { info with
        constant := none
        literal := none
        arangeSize := Bool.false
        externalInput := Bool.false }
  | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      return castInfo (loadInfo ctx p) dt
  | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($dt:tritonDType)) =>
      return castInfo (loadInfo ctx p) dt
  | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) =>
      return loadInfo ctx p
  | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) =>
      return loadInfo ctx p
  | `(tritonExpr| tl.cast($a:tritonExpr, $dt:tritonDType)) =>
      return castInfo (← exprInfo ctx a) dt
  | `(tritonExpr| tl.randint($_:tritonExpr, $_:tritonExpr $[$_:tritonRoundsArg]?)) =>
      return { machine := some .u32 }
  | _ => return {}

private partial def containsFeature (raw : Syntax) : Bool :=
  raw.getKind == ``tritonRand || raw.getKind == ``tritonRandRounds ||
  raw.getKind == ``tritonRandRoundsKw || raw.getKind == ``tritonRandProfiled ||
  raw.getKind == ``tritonSourceInteger || raw.getKind == ``tritonPhiloxTuple ||
  raw.getKind == ``tritonPhiloxTupleProfiled ||
  raw.getKind == ``tritonSourceUniformHelper || raw.getKind == ``tritonSourceHelperCall ||
  raw.getKind == ``tritonUniform32Profiled || raw.getKind == ``tritonUnsignedAddProfiled ||
  raw.getKind == ``tritonUnsignedMulProfiled || raw.getKind == ``tritonSignedAnd64Profiled ||
  raw.getKind == ``tritonSignedShift64Profiled ||
  raw.getKind == ``tritonPhiloxTupleRounds || raw.getKind == ``tritonPhiloxTupleRoundsProfiled ||
  raw.getKind == ``tritonPhiloxFieldProfiled || raw.getKind == ``tritonUnsignedShift64Profiled ||
  raw.getKind == ``tritonRandint ||
  raw.getKind == ``tritonRandn || raw.getKind == ``tritonRandint4x ||
  raw.getKind == ``tritonRand4x || raw.getKind == ``tritonRandn4x ||
  raw.getKind == ``tritonPairUniformToNormal || raw.getKind == ``tritonPhiloxImpl ||
  raw.getArgs.any containsFeature

/-- Registers that hold the results of a tuple-valued random function while
its targets are assigned, when a target also occurs among the arguments. -/
def randomLibraryPrefix : String := "__veritile_random_lib_"

/-- The expression of an optional round count. -/
def roundsExpr? (rounds : Option (TSyntax `tritonRoundsArg)) : Option (TSyntax `tritonExpr) :=
  match rounds with
  | none => none
  | some r =>
      match r with
      | `(tritonRoundsArg| , $e:tritonExpr) => some e
      | `(tritonRoundsArg| , n_rounds= $e:tritonExpr) => some e
      | _ => none

private partial def mentionsName (names : Array String) (raw : Syntax) : Bool :=
  (raw.isIdent && names.contains raw.getId.eraseMacroScopes.toString) ||
    raw.getArgs.any (mentionsName names)

/-- `uint_to_uniform_float` of Triton 3.7.1 on a uint32 word. -/
private def uniformOf (word : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
  `(tritonExpr| tl.__uniform32_profiled($word:tritonExpr))

/-- One result of Triton 3.7.1's `pair_uniform_to_normal(u1, u2)`:
`r * cos(th)` or `r * sin(th)` with `r = sqrt(-2.0 * log(maximum(1.0e-7, u1)))`
and `th = 6.283185307179586 * u2`. -/
private def normalOf (sine : Bool) (u1 u2 : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
  if sine then
    `(tritonExpr| tl.sqrt(-2.0 * tl.log(tl.maximum(1.0e-7, $u1:tritonExpr))) *
      tl.sin(6.283185307179586 * $u2:tritonExpr))
  else
    `(tritonExpr| tl.sqrt(-2.0 * tl.log(tl.maximum(1.0e-7, $u1:tritonExpr))) *
      tl.cos(6.283185307179586 * $u2:tritonExpr))

/-- The four words of a Philox call whose operands are already rewritten. -/
private def philoxWords (cfg n : TSyntax `term)
    (seed c0 c1 c2 c3 : TSyntax `tritonExpr) : MacroM (Array (TSyntax `tritonExpr)) := do
  let mut words : Array (TSyntax `tritonExpr) := #[]
  for field in [0, 1, 2, 3] do
    let k : TSyntax `num := ⟨Syntax.mkNumLit (toString field)⟩
    words := words.push (← `(tritonExpr| tl.__philox_field_profiled($cfg:term, $n:term, $k:num,
      $seed:tritonExpr, $c0:tritonExpr, $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr)))
  return words

private partial def containsReservedDirectName (raw : Syntax) : Bool :=
  (raw.isIdent && (raw.getId.eraseMacroScopes.toString.startsWith "__veritile_direct_random_" ||
    raw.getId.eraseMacroScopes.toString.startsWith randomLibraryPrefix)) ||
    raw.getArgs.any containsReservedDirectName

private def directProfile (ctx : Ctx) (seed c0 c1 c2 c3 : TSyntax `tritonExpr) :
    MacroM (TSyntax `term) := do
  let seedInfo ← exprInfo ctx seed
  let some seedType := (seedInfo.machine <|> seedInfo.tensorType) |
    Macro.throwError "tl.philox: seed requires an explicit supported source integer profile"
  let seedType ← integerTerm seedType
  let wordType (operand : TSyntax `tritonExpr) : MacroM (TSyntax `term) := do
    match (← exprInfo ctx operand).machine with
    | some .i32 => `(VeriTile.Triton.Random.Direct.WordType.i32)
    | some .u32 => `(VeriTile.Triton.Random.Direct.WordType.u32)
    | _ => Macro.throwError "tl.philox: every counter requires an int32 or uint32 source profile"
  let c0Type ← wordType c0
  let c1Type ← wordType c1
  let c2Type ← wordType c2
  let c3Type ← wordType c3
  `(({ seedType := $seedType, c0Type := $c0Type, c1Type := $c1Type, c2Type := $c2Type, c3Type := $c3Type } :
      VeriTile.Triton.Random.Direct.Profile))

/-- A round count written as `roundsAtLeast least extra`. -/
private partial def roundsAtLeast? : TSyntax `term → Option (Nat × TSyntax `term)
  | `(($inner:term)) => roundsAtLeast? inner
  | `(($inner:term : Nat)) => roundsAtLeast? inner
  | `(_root_.VeriTile.Triton.Random.roundsAtLeast $least:num $extra:term) => some (least.getNat, extra)
  | _ => none

private partial def readsName (name : String) (raw : Syntax) : Bool :=
  (raw.isIdent && raw.getId.eraseMacroScopes.toString == name) || raw.getArgs.any (readsName name)

private def roundTerm (ctx : Ctx) (rounds : Option (TSyntax `tritonExpr)) :
    MacroM (TSyntax `term) := do
  match rounds with
  | none => `((10 : Nat))
  | some e =>
      match (← exprInfo ctx e).constexpr? with
      | some t => `(($t : Nat))
      | none =>
          if ctx.values.any fun entry => readsName entry.1 e.raw then
            Macro.throwErrorAt e
              "tl.rand: n_rounds must be known when the kernel is compiled: a number or a constexpr name of type `Nat`"
          match e with
          | `(tritonExpr| $extra:tritonExpr + $least:num) =>
              let extra ← DSL.natDimTerm "tl.rand n_rounds" extra
              if least.getNat < 4 then `(($extra + $least : Nat))
              else `((_root_.VeriTile.Triton.Random.roundsAtLeast $least:num $extra : Nat))
          | _ => DSL.natDimTerm "tl.rand n_rounds" e

mutual

private partial def rewriteUnsignedArithmetic (ctx : Ctx) (multiply : Bool)
    (left right : TSyntax `tritonExpr) : MacroM (Option Syntax) := do
  let li ← exprInfo ctx left
  let ri ← exprInfo ctx right
  let result ← arithmeticInfo multiply li ri
  let width ← match result.machine with
    | some .u32 => pure 32
    | some .u64 => pure 64
    | _ => return none
  if li.constant.isSome && ri.constant.isSome then return none
  let some lt := li.machine | return none
  let some rt := ri.machine | return none
  let lt ← integerTerm lt
  let rt ← integerTerm rt
  let width : TSyntax `num := ⟨Syntax.mkNumLit (toString width)⟩
  let left' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx left.raw⟩
  let right' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx right.raw⟩
  if multiply then
    return some (← `(tritonExpr| tl.__unsigned_mul_profiled(
      $width:num, $lt:term, $rt:term, $left':tritonExpr, $right':tritonExpr))).raw
  return some (← `(tritonExpr| tl.__unsigned_add_profiled(
    $width:num, $lt:term, $rt:term, $left':tritonExpr, $right':tritonExpr))).raw

private partial def rewriteRand (ctx : Ctx) (seed offsets : TSyntax `tritonExpr)
    (rounds : Option (TSyntax `tritonExpr)) : MacroM Syntax := do
  let seedInfo ← exprInfo ctx seed
  let some seedType := (seedInfo.machine <|> seedInfo.tensorType) |
    Macro.throwError
      "tl.rand: seed has no supported source integer profile; state the type of the argument in the header, `triton (seed : i32 := value) { … }`, or in the call signature"
  let offsetInfo ← exprInfo ctx offsets
  -- Triton calls `offset.to(tl.uint32)`: a Python integer has no such method.
  if offsetInfo.isPythonInteger then
    Macro.throwError "tl.rand: the offset is a Python integer; Triton rejects this (the offset must be a tensor)"
  let some offsetType := offsetInfo.typed |
    Macro.throwError
      "tl.rand: the integer type of the offsets is not known; for `tl.arange(0, B)` with a symbolic `B` give a proof `h` that `B` is a legal size: `with_triton_call … arange_args [B := h] in triton { … }`"
  let st ← integerTerm seedType
  let ot ← integerTerm offsetType
  let n ← roundTerm ctx rounds
  let cfg ← `(({ seedType := $st, offsetType := $ot, nRounds := $n } :
    VeriTile.Triton.Random.SourceProfile))
  let seed' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx seed.raw⟩
  let offsets' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx offsets.raw⟩
  return (← `(tritonExpr| tl.__rand_profiled($cfg, $seed', $offsets'))).raw

/-- `randint4x(seed, offset)` of Triton 3.7.1: `philox(seed, offset_lo,
offset_hi, _0, _0)` with `offset_lo = offset.to(tl.uint32)`, `_0 = offset_lo * 0`
and `offset_hi = (offset >> 32).to(tl.uint32)` for a 64-bit offset, `_0`
otherwise. -/
private partial def randintWords (ctx : Ctx) (who : String) (seed offset : TSyntax `tritonExpr)
    (rounds : Option (TSyntax `tritonRoundsArg)) : MacroM (Array (TSyntax `tritonExpr)) := do
  let seedInfo ← exprInfo ctx seed
  let some seedType := (seedInfo.machine <|> seedInfo.tensorType) |
    Macro.throwError (who ++ ": seed has no supported source integer profile; state the type of the argument in the header, `triton (seed : i32 := value) { … }`, or in the call signature")
  let offsetInfo ← exprInfo ctx offset
  -- Triton calls `offset.to(tl.uint32)`: a Python integer has no such method.
  if offsetInfo.isPythonInteger then
    Macro.throwError (who ++ ": the offset is a Python integer; Triton rejects this (the offset must be a tensor)")
  let some offsetType := offsetInfo.typed |
    Macro.throwError (who ++ ": the integer type of the offsets is not known; for `tl.arange(0, B)` with a symbolic `B` give a proof `h` that `B` is a legal size: `with_triton_call … arange_args [B := h] in triton { … }`")
  -- The four counters are uint32 words by construction.
  let seedTerm ← integerTerm seedType
  let word ← `(VeriTile.Triton.Random.Direct.WordType.u32)
  let cfg ← `(({ seedType := $seedTerm, c0Type := $word, c1Type := $word, c2Type := $word, c3Type := $word } :
    VeriTile.Triton.Random.Direct.Profile))
  let lo ← `(tritonExpr| ($offset:tritonExpr).to(tl.uint32))
  let zero ← `(tritonExpr| $lo:tritonExpr * 0)
  let seed' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx seed.raw⟩
  let lo' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx lo.raw⟩
  let zero' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx zero.raw⟩
  let hi' : TSyntax `tritonExpr ← match offsetType with
    | .i32 | .u32 => pure zero'
    | .i64 =>
        let hi ← `(tritonExpr| (($offset:tritonExpr) >> 32).to(tl.uint32))
        pure ⟨← rewriteRaw ctx hi.raw⟩
    | .u64 =>
        -- The shift of an unsigned value fills with zeros.
        let offset' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx offset.raw⟩
        `(tritonExpr| (tl.__unsigned_shift64_profiled($offset':tritonExpr, 32)).to(tl.uint32))
  philoxWords cfg (← roundTerm ctx (roundsExpr? rounds)) seed' lo' hi' zero' zero'

private partial def rewriteRaw (ctx : Ctx) (raw : Syntax) : MacroM Syntax := do
  if raw.getKind == ``tritonUniform32Profiled ||
      raw.getKind == ``tritonUnsignedAddProfiled || raw.getKind == ``tritonUnsignedMulProfiled ||
      raw.getKind == ``tritonSignedAnd64Profiled || raw.getKind == ``tritonSignedShift64Profiled ||
      raw.getKind == ``tritonPhiloxFieldProfiled || raw.getKind == ``tritonUnsignedShift64Profiled then
    Macro.throwError "direct random profile expressions are internal syntax"
  let e : TSyntax `tritonExpr := ⟨raw⟩
  match e with
  | `(tritonExpr| tl.randint($seed:tritonExpr, $offset:tritonExpr $[$rounds:tritonRoundsArg]?)) =>
      return (← randintWords ctx "tl.randint" seed offset rounds)[0]!.raw
  | `(tritonExpr| tl.randn($seed:tritonExpr, $offset:tritonExpr $[$rounds:tritonRoundsArg]?)) =>
      -- `randn` of Triton 3.7.1: the first result of the pair made from the
      -- first two words.
      let words ← randintWords ctx "tl.randn" seed offset rounds
      return (← normalOf Bool.false (← uniformOf words[0]!) (← uniformOf words[1]!)).raw
  | `(tritonExpr| $helper:ident($argument:tritonExpr)) =>
      unless ctx.uniformHelpers.contains (key helper) do
        let name := helper.getId.eraseMacroScopes
        if name == `tl.toReal then
          Macro.throwErrorAt helper "tl.toReal: Triton 3.7.1 has no such function; write x.to(tl.float32)"
        if name.getRoot == `tl then
          Macro.throwErrorAt helper s!"{name}: the DSL has no such function; documents/TritonSubset.md lists the ones Triton 3.7.1 has and the DSL does not"
        Macro.throwErrorAt helper s!"{name}: no function of this name is in scope; give a helper function to the call, `with_triton_call … pure_functions […]`"
      unless (← exprInfo ctx argument).machine == some .u32 do
        Macro.throwError "uint_to_uniform_float requires a uint32 source profile"
      let argument' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx argument.raw⟩
      return (← `(tritonExpr| tl.__uniform32_profiled($argument':tritonExpr))).raw
  | `(tritonExpr| $left:tritonExpr + $right:tritonExpr) =>
      if let some result ← rewriteUnsignedArithmetic ctx Bool.false left right then return result
      let left' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx left.raw⟩
      let right' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx right.raw⟩
      return (← `(tritonExpr| $left':tritonExpr + $right':tritonExpr)).raw
  | `(tritonExpr| $left:tritonExpr * $right:tritonExpr) =>
      if let some result ← rewriteUnsignedArithmetic ctx Bool.true left right then return result
      let left' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx left.raw⟩
      let right' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx right.raw⟩
      return (← `(tritonExpr| $left':tritonExpr * $right':tritonExpr)).raw
  | `(tritonExpr| $left:tritonExpr & $right:tritonExpr) =>
      let li ← exprInfo ctx left
      let ri ← exprInfo ctx right
      -- Another right operand is an ordinary `&`.
      if (signed64AndInfo li ri).machine == some .i64 then
        let rightType ← integerTerm (ri.machine.getD .i64)
        let left' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx left.raw⟩
        let right' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx right.raw⟩
        return (← `(tritonExpr| tl.__signed_and64_profiled($rightType:term, $left':tritonExpr, $right':tritonExpr))).raw
      let left' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx left.raw⟩
      let right' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx right.raw⟩
      return (← `(tritonExpr| $left':tritonExpr & $right':tritonExpr)).raw
  | `(tritonExpr| $left:tritonExpr >> $right:tritonExpr) =>
      let li ← exprInfo ctx left
      if li.machine == some .i64 then
        let some count := (← exprInfo ctx right).literal |
          Macro.throwError "signed int64 right shift requires a literal count below 64"
        unless count < 64 do
          Macro.throwError "signed int64 right shift requires a literal count below 64"
        let count : TSyntax `num := ⟨Syntax.mkNumLit (toString count)⟩
        let left' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx left.raw⟩
        return (← `(tritonExpr| tl.__signed_shift64_profiled($left':tritonExpr, $count:num))).raw
      let left' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx left.raw⟩
      let right' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx right.raw⟩
      return (← `(tritonExpr| $left':tritonExpr >> $right':tritonExpr)).raw
  | `(tritonExpr| tl.rand($seed:tritonExpr, $offsets:tritonExpr)) =>
      rewriteRand ctx seed offsets none
  | `(tritonExpr| tl.rand($seed:tritonExpr, $offsets:tritonExpr, $rounds:tritonExpr))
  | `(tritonExpr| tl.rand($seed:tritonExpr, $offsets:tritonExpr, n_rounds=$rounds:tritonExpr)) =>
      rewriteRand ctx seed offsets (some rounds)
  | `(tritonExpr| tl.__rand_profiled($_:term, $_:tritonExpr, $_:tritonExpr)) =>
      Macro.throwError "tl.__rand_profiled is internal syntax; use tl.rand with source profiles"
  | `(tritonExpr| $($_:term)) => return raw
  | `(tritonExpr| tl.arange($i:ident)) =>
      match (ctx.lookup i).constexpr? with
      | some t => return (← `(tritonExpr| tl.arange($($t)))).raw
      | none => return raw
  | `(tritonExpr| tl.arange($start:tritonExpr, $i:ident)) =>
      match (ctx.lookup i).constexpr? with
      | some t => return (← `(tritonExpr| tl.arange($start, $($t)))).raw
      | none => return raw
  | _ =>
      match raw with
      | .node info kind args => return .node info kind (← args.mapM (rewriteRaw ctx))
      | _ => return raw

end

private def sameConstant (a b : Option (TSyntax `term)) : Bool :=
  match a, b with
  | none, none => Bool.true
  | some x, some y => x.raw == y.raw
  | _, _ => Bool.false

private def mergeCtx (a b : Ctx) : Ctx :=
  { values := a.values.filterMap fun (name, x) => do
      let (_, y) ← b.values.find? (fun p => p.1 == name)
      pure (name, { machine := if x.typed == y.typed then x.typed else none
                    held := x.held || y.held
                    constant := if sameConstant x.constant y.constant then x.constant else none
                    literal := if x.literal == y.literal then x.literal else none
                    arangeSize := x.arangeSize && y.arangeSize
                    index := x.index && y.index
                    externalInput := Bool.false })
    regions := a.regions.filter (fun x => b.regions.any (fun y => x == y))
    uniformHelpers := a.uniformHelpers.filter b.uniformHelpers.contains }

private def rejectHelperRebinding (ctx : Ctx) (name : TSyntax `ident) : MacroM Unit := do
  if ctx.uniformHelpers.contains (key name) then
    Macro.throwError "cannot rebind an explicitly declared random source helper"

private def loopHeads : List String := ["for", "tl.for", "tl.static_range"]

private def assignmentAtoms : List String := ["=", ":=", "+=", "-=", "*=", "/=", ">>="]

/-- Every name a statement may assign, at any depth: assignment targets and
loop indices. A keyword argument's name is included, which only forgets more. -/
private partial def assignedNames (raw : Syntax) : List String :=
  let args := raw.getArgs.toList
  let targets := match args.findIdx? (fun x =>
      x.isAtom && assignmentAtoms.contains x.getAtomVal.trimAscii.toString) with
    | some i => ((args.take i).filter (·.isIdent)).map (·.getId.eraseMacroScopes.toString)
    | none => []
  let index := match args with
    | first :: index :: _ =>
        if first.isAtom && loopHeads.contains first.getAtomVal.trimAscii.toString && index.isIdent
        then [index.getId.eraseMacroScopes.toString] else []
    | _ => []
  targets ++ index ++ args.flatMap assignedNames

private partial def identifiersOf (raw : Syntax) : List String :=
  if raw.isIdent then [raw.getId.eraseMacroScopes.toString]
  else raw.getArgs.toList.flatMap identifiersOf

/-- The profiles left by a statement the pass does not otherwise know. A
statement can give a value only to a name it mentions: with an assignment
sign, to the names before it; without one, to any of its names. Those lose
their profile. A statement holding a block of statements is not understood
at all, and no profile is kept after it. -/
private def forgetWritten (ctx : Ctx) (raw : Syntax) : Ctx :=
  let args := raw.getArgs.toList
  if args.any (fun x => x.isAtom && x.getAtomVal.trimAscii.toString == "{") then
    { ctx with values := [], uniformHelpers := [] }
  else
    let written := match args.findIdx? (fun x =>
        x.isAtom && assignmentAtoms.contains x.getAtomVal.trimAscii.toString) with
      | some sign => (args.take sign).flatMap identifiersOf
      | none => identifiersOf raw
    { ctx with values := ctx.values.filter (fun p => !written.contains p.1)
               uniformHelpers := ctx.uniformHelpers.filter (fun name => !written.contains name) }

/-- Assign the results of a tuple-valued random function. The values are
already rewritten and read only the arguments. When a target also occurs
among the arguments, every value is computed before any target is assigned. -/
private def assignTuple (ctx : Ctx) (targets : Array (TSyntax `ident))
    (arguments values : Array (TSyntax `tritonExpr)) (info : Info) :
    MacroM (List (TSyntax `tritonStmt) × Ctx) := do
  for target in targets do rejectHelperRebinding ctx target
  let names := targets.map key
  let mut stmts : List (TSyntax `tritonStmt) := []
  if arguments.any (fun e => mentionsName names e.raw) then
    let mut holds : Array (TSyntax `ident) := #[]
    for index in [:values.size] do
      let hold := mkIdent (Name.mkSimple (randomLibraryPrefix ++ toString index))
      let value := values[index]!
      stmts := stmts ++ [← `(tritonStmt| $hold:ident = $value:tritonExpr)]
      holds := holds.push hold
    for index in [:targets.size] do
      let target := targets[index]!
      let hold := holds[index]!
      stmts := stmts ++ [← `(tritonStmt| $target:ident = $hold:ident)]
  else
    for index in [:targets.size] do
      let target := targets[index]!
      let value := values[index]!
      stmts := stmts ++ [← `(tritonStmt| $target:ident = $value:tritonExpr)]
  return (stmts, targets.foldl (fun acc target => acc.bind target info) ctx)

mutual

private partial def prepareStmts (ctx : Ctx) (stmts : List (TSyntax `tritonStmt)) :
    MacroM (List (TSyntax `tritonStmt) × Ctx) := do
  match stmts with
  | [] => return ([], ctx)
  | st :: rest =>
      let (head, next) ← prepareStmt ctx st
      let (tail, finalCtx) ← prepareStmts next rest
      return (head ++ tail, finalCtx)

/-- An `if` with `elif` branches. Every condition is an expression of the
names before the statement, and every branch starts from them. The profiles
afterwards are those every branch agrees on, and those before the statement
too when there is no `else`. -/
private partial def prepareBranches (ctx : Ctx) (st : TSyntax `tritonStmt) :
    MacroM (List (TSyntax `tritonStmt) × Ctx) := do
  let atom (x : Syntax) (text : String) : Bool := x.isAtom && x.getAtomVal.trimAscii.toString == text
  let mut args := st.raw.getArgs
  let mut merged : Option Ctx := none
  for position in [1:args.size] do
    let arg := args[position]!
    if arg.isAtom then continue
    if atom args[position - 1]! "{" then
      let (prepared, after) ← prepareStmts ctx (arg.getArgs.toList.map (⟨·⟩))
      args := args.set! position (mkNullNode (prepared.map (·.raw)).toArray)
      merged := some (match merged with | some m => mergeCtx m after | none => after)
    else
      args := args.set! position (← rewriteRaw ctx arg)
  let after := merged.getD ctx
  let after := if args.any (fun x => atom x "else") then after else mergeCtx after ctx
  return ([⟨st.raw.setArgs args⟩], after)

/-- A statement of no other kind that holds a random call and no statement
block: the calls in the expressions after its assignment sign, or in all of
it when it assigns nothing, are expanded in place. -/
private partial def prepareOther (ctx : Ctx) (st : TSyntax `tritonStmt) :
    MacroM (List (TSyntax `tritonStmt) × Ctx) := do
  let mut args := st.raw.getArgs
  if args.any (fun x => x.isAtom && x.getAtomVal.trimAscii.toString == "{") then
    Macro.throwError
      "tl.rand: source-profile preprocessing does not support this statement/control-flow form"
  let first := match args.findIdx? (fun x =>
      x.isAtom && assignmentAtoms.contains x.getAtomVal.trimAscii.toString) with
    | some sign => sign + 1
    | none => 0
  for position in [first:args.size] do
    unless args[position]!.isAtom do
      args := args.set! position (← rewriteRaw ctx args[position]!)
  return ([⟨st.raw.setArgs args⟩], forgetWritten ctx st.raw)

/-- A `for` or `while` loop. Its body runs any number of times, so a name the loop
assigns has no profile on entry to the body: what an earlier iteration left
in it need not be what stood there before the loop. Names the loop does not
assign keep theirs, and the profiles after the loop are those that hold both
before it and after its body. -/
private partial def prepareLoop? (ctx : Ctx) (st : TSyntax `tritonStmt) :
    MacroM (Option (List (TSyntax `tritonStmt) × Ctx)) := do
  let args := st.raw.getArgs
  let some head := args[0]? | return none
  unless head.isAtom do return none
  if ["if", "tl.if"].contains head.getAtomVal.trimAscii.toString then
    return some (← prepareBranches ctx st)
  let repeated := head.getAtomVal.trimAscii.toString == "while"
  unless repeated || loopHeads.contains head.getAtomVal.trimAscii.toString do return none
  let some brace := args.findIdx? (fun x => x.isAtom && x.getAtomVal.trimAscii.toString == "{") |
    return none
  let some body := args[brace + 1]? | return none
  -- Python evaluates the bounds once, before the first iteration.
  let mut args := args
  for position in [2:if repeated then 0 else brace] do
    if containsFeature args[position]! then
      args := args.set! position (← rewriteRaw ctx args[position]!)
  let st : TSyntax `tritonStmt := ⟨st.raw.setArgs args⟩
  let assigned := assignedNames st.raw
  -- An iteration may leave another value in a name the loop assigns. Its type
  -- stays: Triton rejects a loop that changes it, except `tl.static_range`,
  -- which it unrolls. `kept` are the names the body is seen to leave at the
  -- type they enter with.
  let enter (kept : List String) (c : Ctx) : Ctx :=
    { c with values := c.values.filterMap fun (name, info) =>
               if !assigned.contains name then some (name, info)
               else if kept.contains name then some (name, { machine := info.typed, held := Bool.true })
               else none
             uniformHelpers := c.uniformHelpers.filter (fun name => !assigned.contains name) }
  let unrolled := (args.extract 0 brace).any fun arg =>
    (arg.find? fun node => node.isAtom && node.getAtomVal.trimAscii.toString.startsWith "tl.static_range").isSome
  -- The index of `range(…)` with int32 bounds is an int32 tensor.
  let bounds := (args.extract 2 brace).filter (fun x => !x.isAtom)
  let mut indexType : Option IntegerType := if bounds.isEmpty || repeated || unrolled then none else some .i32
  for bound in bounds do
    unless (← exprInfo ctx ⟨bound⟩).machine == some .i32 do indexType := none
  let mut kept := if unrolled then [] else
    (ctx.values.filter fun (name, info) => assigned.contains name && info.typed.isSome).map (·.1)
  repeat
    let inner := enter kept ctx
    -- The condition of a `while` is read before every iteration.
    let st : TSyntax `tritonStmt ← if repeated && containsFeature args[1]! then
        pure ⟨st.raw.setArg 1 (← rewriteRaw inner args[1]!)⟩
      else pure st
    let bodyCtx := match indexType, args[1]? with
      | some machine, some index =>
          if index.isIdent then inner.bind ⟨index⟩ { machine := some machine, held := Bool.true } else inner
      | _, some index =>
          if unrolled && index.isIdent then inner.bind ⟨index⟩ { tensorType := some .i32, index := Bool.true }
          else inner
      | _, _ => inner
    let (prepared, after) ← prepareStmts bodyCtx (body.getArgs.toList.map (⟨·⟩))
    let stable := kept.filter fun name =>
      let left := mkIdent (Name.mkSimple name)
      (after.lookup left).typed == (inner.lookup left).typed
    if stable.length == kept.length then
      let loop := st.raw.setArg (brace + 1) (mkNullNode (prepared.map (·.raw)).toArray)
      return some ([⟨loop⟩], mergeCtx after inner)
    kept := stable
  return none

private partial def prepareStmt (ctx : Ctx) (st : TSyntax `tritonStmt) :
    MacroM (List (TSyntax `tritonStmt) × Ctx) := do
  match st with
  | `(tritonStmt| tl.source_helper $helper:ident = tl.uint_to_uniform_float) =>
      let name := key helper
      if ctx.uniformHelpers.contains name || ctx.values.any (fun p => p.1 == name) ||
          ctx.regions.any (fun p => p.1 == name) then
        Macro.throwError "random source helper binding must be fresh and unambiguous"
      return ([], { ctx with uniformHelpers := name :: ctx.uniformHelpers })
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.philox($seed:tritonExpr, $c0:tritonExpr, $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr)) =>
      for target in [r0, r1, r2, r3] do rejectHelperRebinding ctx target
      let cfg ← directProfile ctx seed c0 c1 c2 c3
      let seed' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx seed.raw⟩
      let c0' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx c0.raw⟩
      let c1' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx c1.raw⟩
      let c2' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx c2.raw⟩
      let c3' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx c3.raw⟩
      let next := [r0, r1, r2, r3].foldl
        (fun acc target => acc.bind target { machine := some .u32 }) ctx
      return ([← `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
        tl.__philox_profiled($cfg:term, $seed':tritonExpr, $c0':tritonExpr,
          $c1':tritonExpr, $c2':tritonExpr, $c3':tritonExpr))], next)
  | `(tritonStmt| $_:ident, $_:ident, $_:ident, $_:ident =
      tl.__philox_profiled($_:term, $_:tritonExpr, $_:tritonExpr,
        $_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) =>
      Macro.throwError "tl.__philox_profiled is internal syntax; use tl.philox"
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.philox($seed:tritonExpr, $c0:tritonExpr, $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr
        $rounds:tritonRoundsArg)) =>
      for target in [r0, r1, r2, r3] do rejectHelperRebinding ctx target
      let cfg ← directProfile ctx seed c0 c1 c2 c3
      let n ← roundTerm ctx (roundsExpr? (some rounds))
      let seed' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx seed.raw⟩
      let c0' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx c0.raw⟩
      let c1' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx c1.raw⟩
      let c2' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx c2.raw⟩
      let c3' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx c3.raw⟩
      let next := [r0, r1, r2, r3].foldl
        (fun acc target => acc.bind target { machine := some .u32 }) ctx
      return ([← `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
        tl.__philox_rounds_profiled($n:term, $cfg:term, $seed':tritonExpr, $c0':tritonExpr,
          $c1':tritonExpr, $c2':tritonExpr, $c3':tritonExpr))], next)
  | `(tritonStmt| $_:ident, $_:ident, $_:ident, $_:ident =
      tl.__philox_rounds_profiled($_:term, $_:term, $_:tritonExpr, $_:tritonExpr,
        $_:tritonExpr, $_:tritonExpr, $_:tritonExpr)) =>
      Macro.throwError "tl.__philox_rounds_profiled is internal syntax; use tl.philox"
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.randint4x($seed:tritonExpr, $offset:tritonExpr $[$rounds:tritonRoundsArg]?)) =>
      let words ← randintWords ctx "tl.randint4x" seed offset rounds
      assignTuple ctx #[r0, r1, r2, r3] #[seed, offset] words { machine := some .u32 }
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.rand4x($seed:tritonExpr, $offset:tritonExpr $[$rounds:tritonRoundsArg]?)) =>
      let words ← randintWords ctx "tl.rand4x" seed offset rounds
      assignTuple ctx #[r0, r1, r2, r3] #[seed, offset] (← words.mapM uniformOf) {}
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.randn4x($seed:tritonExpr, $offset:tritonExpr $[$rounds:tritonRoundsArg]?)) =>
      -- `randn4x` of Triton 3.7.1: two pairs, from words (1, 2) and (3, 4).
      let u ← (← randintWords ctx "tl.randn4x" seed offset rounds).mapM uniformOf
      assignTuple ctx #[r0, r1, r2, r3] #[seed, offset]
        #[← normalOf Bool.false u[0]! u[1]!, ← normalOf Bool.true u[0]! u[1]!,
          ← normalOf Bool.false u[2]! u[3]!, ← normalOf Bool.true u[2]! u[3]!] {}
  | `(tritonStmt| $r0:ident, $r1:ident = tl.pair_uniform_to_normal($u1:tritonExpr, $u2:tritonExpr)) =>
      let u1' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx u1.raw⟩
      let u2' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx u2.raw⟩
      assignTuple ctx #[r0, r1] #[u1, u2]
        #[← normalOf Bool.false u1' u2', ← normalOf Bool.true u1' u2'] {}
  | `(tritonStmt| $r0:ident, $r1:ident, $r2:ident, $r3:ident =
      tl.philox_impl($c0:tritonExpr, $c1:tritonExpr, $c2:tritonExpr, $c3:tritonExpr,
        $k0:tritonExpr, $k1:tritonExpr $[$rounds:tritonRoundsArg]?)) =>
      -- `philox_impl` of Triton 3.7.1, statement by statement. The constants
      -- are the uint32 set when `c0` is uint32 and the uint64 set when it is
      -- uint64; any other type fails Triton's `static_assert`. `umulhi`
      -- converts its constant with `to_tensor`; `mul` and `add` take theirs
      -- as Python integers. Each round's names are new, so the simultaneous
      -- `_c0, _c2 = c0, c2` needs no copies.
      -- A literal round count is written out round by round, each round
      -- with new names, so the shapes may change from round to round. Any
      -- other constexpr count becomes the `static_range` loop of the source,
      -- whose body then has to keep every shape and type.
      let literal? : Option Nat := match roundsExpr? rounds with
        | none => some 10
        | some e => match e with
            | `(tritonExpr| $n:num) => some n.getNat
            | _ => none
      let machine := (← exprInfo ctx c0).machine
      let (roundA, roundB, keyA, keyB) ← match machine with
        | some .u32 => pure (0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85)
        | some .u64 => pure (0xD2E7470EE14C6C93, 0xCA5A826395121157, 0x9E3779B97F4A7C15, 0xBB67AE8584CAA73B)
        | _ => Macro.throwError "tl.philox_impl: the first counter requires a uint32 or uint64 source profile; Triton rejects every other type"
      let number (value : Nat) : MacroM (TSyntax `tritonExpr) :=
        let literal : TSyntax `num := ⟨Syntax.mkNumLit (toString value)⟩
        `(tritonExpr| $literal:num)
      let (a, b, ka, kb) := (← number roundA, ← number roundB, ← number keyA, ← number keyB)
      let name (slot round : Nat) : TSyntax `ident :=
        mkIdent (Name.mkSimple (randomLibraryPrefix ++ toString slot ++ "_" ++ toString round))
      for target in [r0, r1, r2, r3] do rejectHelperRebinding ctx target
      let mut stmts : List (TSyntax `tritonStmt) := []
      let operands := #[c0, c1, c2, c3, k0, k1]
      for slot in [:6] do
        let hold := name slot 0
        let operand := operands[slot]!
        stmts := stmts ++ [← `(tritonStmt| $hold:ident = $operand:tritonExpr)]
      -- `tl.mul(B, x, sanitize_overflow=False)` and the two `tl.add` are
      -- written in the form the earlier operator pass gives them.
      let roundStmts (x0 x1 x2 x3 y0 y1 n0 n1 n2 n3 m0 m1 : TSyntax `ident) :
          MacroM (List (TSyntax `tritonStmt)) := do
        let read (i : TSyntax `ident) : MacroM (TSyntax `tritonExpr) := `(tritonExpr| $i:ident)
        let (x0, x1, x2, x3, y0, y1) := (← read x0, ← read x1, ← read x2, ← read x3, ← read y0, ← read y1)
        return [
          ← `(tritonStmt| $n0:ident = tl.umulhi(tl.to_tensor($b:tritonExpr), $x2:tritonExpr) ^ $x1:tritonExpr ^ $y0:tritonExpr),
          ← `(tritonStmt| $n2:ident = tl.umulhi(tl.to_tensor($a:tritonExpr), $x0:tritonExpr) ^ $x3:tritonExpr ^ $y1:tritonExpr),
          ← `(tritonStmt| $n1:ident = tl.__unsanitized(($b:tritonExpr) * ($x2:tritonExpr))),
          ← `(tritonStmt| $n3:ident = tl.__unsanitized(($a:tritonExpr) * ($x0:tritonExpr))),
          ← `(tritonStmt| $m0:ident = tl.__unsanitized(($y0:tritonExpr) + ($ka:tritonExpr))),
          ← `(tritonStmt| $m1:ident = tl.__unsanitized(($y1:tritonExpr) + ($kb:tritonExpr)))]
      -- A count known to be at least `lead` (`roundsAtLeast lead extra`)
      -- lists its first `lead` rounds and loops over the rest. From the
      -- fourth round on every counter has the shape all six operands
      -- broadcast to, so a lead of four makes any loop body shape-preserving.
      let (lead, loop?) ← match literal? with
        | some n => pure (n, none)
        | none => do
            let count ← roundTerm ctx (roundsExpr? rounds)
            match roundsAtLeast? count with
            | some (least, extra) => pure (least, some extra)
            | none => pure (0, some count)
      for round in [:lead] do
        stmts := stmts ++ (← roundStmts
          (name 0 round) (name 1 round) (name 2 round) (name 3 round) (name 4 round) (name 5 round)
          (name 0 (round + 1)) (name 1 (round + 1)) (name 2 (round + 1)) (name 3 (round + 1))
          (name 4 (round + 1)) (name 5 (round + 1)))
      let last := lead
      if let some count := loop? then
        let index := mkIdent (Name.mkSimple (randomLibraryPrefix ++ "round"))
        let (old0, old2) := (name 0 (lead + 1), name 2 (lead + 1))
        let (p0, p1, p2, p3, q0, q1) :=
          (name 0 lead, name 1 lead, name 2 lead, name 3 lead, name 4 lead, name 5 lead)
        let body : Array (TSyntax `tritonStmt) :=
          #[← `(tritonStmt| $old0:ident = $p0:ident), ← `(tritonStmt| $old2:ident = $p2:ident)] ++
          (← roundStmts old0 p1 old2 p3 q0 q1 p0 p1 p2 p3 q0 q1).toArray
        stmts := stmts ++ [← `(tritonStmt| for $index:ident in tl.static_range($($count)) { $body* })]
      let targets := #[r0, r1, r2, r3]
      for slot in [:4] do
        let target := targets[slot]!
        let result := name slot last
        stmts := stmts ++ [← `(tritonStmt| $target:ident = $result:ident)]
      let (prepared, after) ← prepareStmts ctx stmts
      -- Operands of one type keep it through every round.
      let mut uniform := machine
      for operand in operands do
        unless (← exprInfo ctx operand).machine == machine do uniform := none
      return (prepared, targets.foldl (fun acc target => acc.bind target { machine := uniform }) after)
  -- A scalar argument of the call signature has the type declared for it.
  | `(tritonStmt| tl.param $i:ident : $dt:tritonDType) =>
      rejectHelperRebinding ctx i
      return ([st], ctx.bind i { machine := integerType? dt })
  | `(tritonStmt| tl.source_integer $i:ident = $dt:tritonDType) =>
      let info := ctx.lookup i
      unless info.externalInput do
        Macro.throwError
          "tl.source_integer: expected a preceding direct external Int/Nat scalar binding; computed values and aliases cannot acquire an ABI profile"
      let some machine := integerType? dt |
        Macro.throwError
          "tl.source_integer: supported source ABIs are int32, int64, uint32 and uint64"
      if info.machine.isSome && info.machine != some machine then
        Macro.throwError "tl.source_integer: conflicting ABI declarations for one binding"
      return ([], ctx.bind i { info with machine := some machine })
  | `(tritonStmt| tl.region $i:ident = $dt:tritonDType $[, $is:ident = $dts:tritonDType]*) =>
      let pairs := (i, dt) :: (is.zip dts).toList
      for (name, _) in pairs do rejectHelperRebinding ctx name
      let regions := pairs.foldl (fun rs (i, dt) =>
        let rs := rs.filter (fun p => p.1 != key i)
        match integerType? dt with
        | some d => (key i, d) :: rs
        | none => rs) ctx.regions
      return ([st], { ctx with regions := regions })
  | `(tritonStmt| $i:ident = $e:tritonExpr) =>
      rejectHelperRebinding ctx i
      let info ← exprInfo ctx e
      let e' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx e.raw⟩
      -- The index of an iteration that is written out stays a Python integer.
      return ([← `(tritonStmt| $i:ident = $e':tritonExpr)],
        ctx.bind i { info with held := !isPythonIndexLiteral e.raw, index := Bool.false })
  | `(tritonStmt| $i:ident := $e:tritonExpr) =>
      rejectHelperRebinding ctx i
      let info ← exprInfo ctx e
      let e' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx e.raw⟩
      return ([← `(tritonStmt| $i:ident := $e':tritonExpr)], ctx.bind i { info with held := Bool.true, index := Bool.false })
  | `(tritonStmt| $i:ident += $e:tritonExpr) =>
      rejectHelperRebinding ctx i
      let left ← `(tritonExpr| $i:ident)
      if let some rewritten ← rewriteUnsignedArithmetic ctx Bool.false left e then
        let expression : TSyntax `tritonExpr := ⟨rewritten⟩
        let info ← arithmeticInfo Bool.false (ctx.lookup i) (← exprInfo ctx e)
        return ([← `(tritonStmt| $i:ident = $expression:tritonExpr)], ctx.bind i { info with held := Bool.true })
      let info ← arithmeticInfo Bool.false (ctx.lookup i) (← exprInfo ctx e)
      return ([⟨← rewriteRaw ctx st.raw⟩], ctx.bind i { machine := info.machine, held := Bool.true })
  | `(tritonStmt| $i:ident *= $e:tritonExpr) =>
      rejectHelperRebinding ctx i
      let left ← `(tritonExpr| $i:ident)
      if let some rewritten ← rewriteUnsignedArithmetic ctx Bool.true left e then
        let expression : TSyntax `tritonExpr := ⟨rewritten⟩
        let info ← arithmeticInfo Bool.true (ctx.lookup i) (← exprInfo ctx e)
        return ([← `(tritonStmt| $i:ident = $expression:tritonExpr)], ctx.bind i { info with held := Bool.true })
      let info ← arithmeticInfo Bool.true (ctx.lookup i) (← exprInfo ctx e)
      return ([⟨← rewriteRaw ctx st.raw⟩], ctx.bind i { machine := info.machine, held := Bool.true })
  | `(tritonStmt| $i:ident -= $e:tritonExpr) =>
      rejectHelperRebinding ctx i
      let right ← exprInfo ctx e
      return ([⟨← rewriteRaw ctx st.raw⟩], ctx.bind i
        { machine := do promote (← (ctx.lookup i).typed) (← right.typed), held := Bool.true })
  | `(tritonStmt| $i:ident /= $_e:tritonExpr) =>
      rejectHelperRebinding ctx i
      -- The target may change its integer promotion or cease to be constexpr;
      -- unrelated offsets/seeds retain their established source provenance.
      return ([⟨← rewriteRaw ctx st.raw⟩], ctx.bind i {})
  | `(tritonStmt| if $cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      let cond' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx cond.raw⟩
      let (ts, tc) ← prepareStmts ctx thenStmts.toList
      let (es, ec) ← prepareStmts ctx elseStmts.toList
      let ts := ts.toArray
      let es := es.toArray
      return ([← `(tritonStmt| if $cond':tritonExpr { $ts:tritonStmt* } else { $es:tritonStmt* })], mergeCtx tc ec)
  | `(tritonStmt| tl.if $cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      let cond' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx cond.raw⟩
      let (ts, tc) ← prepareStmts ctx thenStmts.toList
      let (es, ec) ← prepareStmts ctx elseStmts.toList
      let ts := ts.toArray
      let es := es.toArray
      return ([← `(tritonStmt| tl.if $cond':tritonExpr { $ts:tritonStmt* } else { $es:tritonStmt* })], mergeCtx tc ec)
  | `(tritonStmt| if $cond:tritonExpr { $thenStmts:tritonStmt* }) =>
      let cond' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx cond.raw⟩
      let (ts, tc) ← prepareStmts ctx thenStmts.toList
      let ts := ts.toArray
      return ([← `(tritonStmt| if $cond':tritonExpr { $ts:tritonStmt* })], mergeCtx tc ctx)
  | `(tritonStmt| tl.if $cond:tritonExpr { $thenStmts:tritonStmt* }) =>
      let cond' : TSyntax `tritonExpr := ⟨← rewriteRaw ctx cond.raw⟩
      let (ts, tc) ← prepareStmts ctx thenStmts.toList
      let ts := ts.toArray
      return ([← `(tritonStmt| tl.if $cond':tritonExpr { $ts:tritonStmt* })], mergeCtx tc ctx)
  | `(tritonStmt| tl.store($_p:tritonExpr, $_v:tritonExpr)) =>
      return ([⟨← rewriteRaw ctx st.raw⟩], ctx)
  | `(tritonStmt| tl.store($_p:tritonExpr, $_v:tritonExpr, $_kw:tritonMemKwarg $[, $_kws:tritonMemKwarg]*)) =>
      return ([⟨← rewriteRaw ctx st.raw⟩], ctx)
  | _ =>
      if let some loop ← prepareLoop? ctx st then return loop
      -- Unrecognized control flow may reassign any register. Never carry
      -- old width evidence through it or expand a nested rand out of scope.
      if containsFeature st.raw then return ← prepareOther ctx st
      return ([st], forgetWritten ctx st.raw)

end

/-- Blocks without the new source forms are byte-for-byte syntax unchanged. -/
def prepare (stmts : List (TSyntax `tritonStmt)) : MacroM (List (TSyntax `tritonStmt)) := do
  if !stmts.any (fun s => containsFeature s.raw) then return stmts
  if stmts.any (fun s => containsReservedDirectName s.raw) then
    Macro.throwError "source identifiers cannot use the reserved __veritile_direct_random_ prefix"
  return (← prepareStmts {} stmts).1

end VeriTile.Triton.DSL.RandomProfile
