/-
VeriTile.Triton.DSL.Inference

Syntax-level inference of `.nat` dtype hints for `tl.load(...)` bindings.

The DSL macro expands top-to-bottom; when expanding a binding
`name = tl.load(p)` it must commit to a dtype before knowing how `name`
is later used. Without a hint, `tl.load` defaults to `.real`. If `name`
is then used as a pointer offset (e.g. `Region + name * stride + ...`),
that requires `.nat` and macro expansion fails.

This module pre-scans the kernel body and returns the set of identifier
names that appear in `.nat`-pinning syntactic positions. The macro looks
up the binding name in this set when no explicit `dtype=` kwarg is given
and uses `.nat` as the default in that case.
-/

import VeriTile.Triton.DSL.Syntax
import VeriTile.Triton.DSL.Typing

open Lean

namespace VeriTile.Triton.DSL.Inference

open VeriTile.Triton.DSL (DInfo)

/-- Use the same nested-if syntax for all inference passes and expansion.
Every condition and arm remains present, including a missing final else.
No constexpr or runtime condition is evaluated by this normalization. -/
partial def normalizeControlFlow (raw : Syntax) : MacroM Syntax := withRef raw do
  let raw ← match raw with
    | .node info kind args =>
        pure (.node info kind (← args.mapM normalizeControlFlow))
    | other => pure other
  let st : TSyntax `tritonStmt := ⟨raw⟩
  let next? ← match st with
    | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* }) =>
        pure (some (← `(tritonStmt| if $c0 { $s0* } else { if $c1 { $s1* } })))
    | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } else { $se:tritonStmt* }) =>
        pure (some (← `(tritonStmt| if $c0 { $s0* } else { if $c1 { $s1* } else { $se* } })))
    | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* }) =>
        pure (some (← `(tritonStmt| if $c0 { $s0* } else { if $c1 { $s1* } elif $c2 { $s2* } })))
    | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } else { $se:tritonStmt* }) =>
        pure (some (← `(tritonStmt| if $c0 { $s0* } else { if $c1 { $s1* } elif $c2 { $s2* } else { $se* } })))
    | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } elif $c3:tritonExpr { $s3:tritonStmt* }) =>
        pure (some (← `(tritonStmt| if $c0 { $s0* } else { if $c1 { $s1* } elif $c2 { $s2* } elif $c3 { $s3* } })))
    | `(tritonStmt| if $c0:tritonExpr { $s0:tritonStmt* } elif $c1:tritonExpr { $s1:tritonStmt* } elif $c2:tritonExpr { $s2:tritonStmt* } elif $c3:tritonExpr { $s3:tritonStmt* } else { $se:tritonStmt* }) =>
        pure (some (← `(tritonStmt| if $c0 { $s0* } else { if $c1 { $s1* } elif $c2 { $s2* } elif $c3 { $s3* } else { $se* } })))
    | _ => pure none
  match next? with
  | some next => normalizeControlFlow next.raw
  | none => pure raw

private def dottedToBaseName? (i : TSyntax `ident) : Option String :=
  let name := i.getId.eraseMacroScopes.toString
  if name.endsWith ".to" then
    some (name.dropEnd 3).toString
  else
    none

/-- Walk an expression that occupies a `.nat`-required position and
collect every identifier appearing within it. Recurses through
arithmetic (`+ - * / // % << >> & | ^ ~ not`), parens, and the unit-axis
index `e[…]` of `:` and `None` plus `tl.expand_dims`.
Stops at antiquotations (`$(...)`), `tl.load`, `tl.cast`, and any other
constructor whose result type is fixed independently. -/
partial def natExprIdents : TSyntax `tritonExpr → List String := fun stx =>
  if stx.raw.getKind == ``VeriTile.Triton.DSL.tritonDottedIdentMethodCast then
    let args := stx.raw.getArgs
    if h : args.size = 4 then
      let i : TSyntax `ident := ⟨args[0]⟩
      match dottedToBaseName? i with
      | some name => [name]
      | none => []
    else []
  else
  match stx with
  | `(tritonExpr| $r:ident) => [r.getId.toString]
  | `(tritonExpr| ($e:tritonExpr)) => natExprIdents e
  | `(tritonExpr| $a:tritonExpr +  $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr -  $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr *  $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr /  $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr %  $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr &  $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr |  $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| $a:tritonExpr ^  $b:tritonExpr) => natExprIdents a ++ natExprIdents b
  | `(tritonExpr| ~ $e:tritonExpr) => natExprIdents e
  | `(tritonExpr| not $e:tritonExpr) => natExprIdents e
  | `(tritonExpr| $e:tritonExpr[$_:tritonIndex,*]) => natExprIdents e
  | `(tritonExpr| tl.expand_dims($e:tritonExpr, $_:tritonReduceKwarg)) => natExprIdents e
  | `(tritonExpr| tl.expand_dims($e:tritonExpr, $_:num)) => natExprIdents e
  | `(tritonExpr| tl.broadcast_to($e:tritonExpr, [$_:tritonExpr,*])) => natExprIdents e
  | _ => []

/-- The names of identifiers that have been previously assigned in the
kernel body. Used to distinguish a static pointer base (a parameter
identifier) from a locally-bound pointer name. -/
abbrev Assigned := List String

private def addUnique (xs : List String) (x : String) : List String :=
  if xs.contains x then xs else x :: xs

private def addManyUnique (xs ys : List String) : List String :=
  ys.foldl addUnique xs

private def anyContained (needles haystack : List String) : Bool :=
  needles.any (fun x => haystack.contains x)

private def typedRegionTermIsInt? (r : TSyntax `term) : Bool :=
  match r with
  | `(($_:term : Region .int)) => Bool.true
  | `(($_:term : Region TileDType.int)) => Bool.true
  | _ => Bool.false

private partial def staticPtrRootIsIntRegion? (stx : TSyntax `tritonExpr) : Bool :=
  match stx with
  | `(tritonExpr| $($r:term)) => typedRegionTermIsInt? r
  | `(tritonExpr| ($e:tritonExpr)) => staticPtrRootIsIntRegion? e
  | `(tritonExpr| $a:tritonExpr + $_b:tritonExpr) => staticPtrRootIsIntRegion? a
  | _ => Bool.false

private partial def intSourceExpr? : TSyntax `tritonExpr → Bool := fun stx =>
  match stx with
  | `(tritonExpr| tl.cast($_:tritonExpr, tl.int64)) => Bool.true
  | `(tritonExpr| $(($_:term : Int))) => Bool.true
  | `(tritonExpr| tl.program_id($_:tritonExpr).to(tl.int32)) => Bool.true
  | `(tritonExpr| tl.program_id($_:tritonExpr).to(tl.int64)) => Bool.true
  | `(tritonExpr| tl.program_id($_:tritonExpr).to(tl.int16)) => Bool.true
  | `(tritonExpr| tl.program_id($_:tritonExpr).to(tl.int8)) => Bool.true
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr).to(tl.int32)) => Bool.true
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr).to(tl.int64)) => Bool.true
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr).to(tl.int16)) => Bool.true
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr).to(tl.int8)) => Bool.true
  | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) =>
      staticPtrRootIsIntRegion? p
  | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) =>
      staticPtrRootIsIntRegion? p
  | `(tritonExpr| $a:tritonExpr +  $b:tritonExpr) => intSourceExpr? a || intSourceExpr? b
  | `(tritonExpr| $a:tritonExpr -  $b:tritonExpr) => intSourceExpr? a || intSourceExpr? b
  | `(tritonExpr| $a:tritonExpr *  $b:tritonExpr) => intSourceExpr? a || intSourceExpr? b
  | `(tritonExpr| $a:tritonExpr /  $b:tritonExpr) => intSourceExpr? a || intSourceExpr? b
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => intSourceExpr? a || intSourceExpr? b
  | `(tritonExpr| $a:tritonExpr %  $b:tritonExpr) => intSourceExpr? a || intSourceExpr? b
  | `(tritonExpr| ($e:tritonExpr)) => intSourceExpr? e
  | `(tritonExpr| ($e:tritonExpr).to(tl.int32)) => intSourceExpr? e
  | `(tritonExpr| ($e:tritonExpr).to(tl.int64)) => intSourceExpr? e
  | `(tritonExpr| ($e:tritonExpr).to(tl.int16)) => intSourceExpr? e
  | `(tritonExpr| ($e:tritonExpr).to(tl.int8)) => intSourceExpr? e
  | _ => Bool.false

private partial def signedSubExpr? : TSyntax `tritonExpr → Bool := fun stx =>
  match stx with
  | `(tritonExpr| $a:tritonExpr -  $b:tritonExpr) =>
      !(intSourceExpr? a) && !(intSourceExpr? b)
  | `(tritonExpr| ($e:tritonExpr)) => signedSubExpr? e
  | _ => Bool.false

/-- Test whether `stx` would be recognized as a static pointer
expression by the macro's `expandStaticPtrExpr`. Mirrors the cases there. -/
private partial def isStaticPtr (assigned : Assigned) :
    TSyntax `tritonExpr → Bool := fun stx =>
  match stx with
  | `(tritonExpr| $($_t:term)) => Bool.true
  | `(tritonExpr| $r:ident) => !(assigned.contains r.getId.toString)
  | `(tritonExpr| ($e:tritonExpr)) => isStaticPtr assigned e
  | `(tritonExpr| $a:tritonExpr + $_b:tritonExpr) => isStaticPtr assigned a
  | _ => Bool.false

/-- For a static-ptr-add chain (i.e. `isStaticPtr` returned `true`),
return the `.nat`-required offset sub-expressions. For a chain
`(((base + b1) + b2) + b3)`, this returns `[b1, b2, b3]`. -/
private partial def staticPtrChainOffsets :
    TSyntax `tritonExpr → List (TSyntax `tritonExpr) := fun stx =>
  match stx with
  | `(tritonExpr| ($e:tritonExpr)) => staticPtrChainOffsets e
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
      b :: staticPtrChainOffsets a
  | _ => []

/-- For an expression in a "pointer expression" context (the address
argument of `tl.load`, `tl.store`, `tl.atomic_*`), collect the
identifiers pinned to `.nat` by the offsets of any static-ptr-add chain
inside it. -/
private partial def pinsFromPtrExpr (assigned : Assigned)
    (stx : TSyntax `tritonExpr) : List String :=
  if isStaticPtr assigned stx then
    let offsets := staticPtrChainOffsets stx
    offsets.foldl (fun acc o => acc ++ natExprIdents o) []
  else
    match stx with
    | `(tritonExpr| ($e:tritonExpr)) => pinsFromPtrExpr assigned e
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
        let basePins :=
          match a with
          | `(tritonExpr| $r:ident) =>
              if assigned.contains r.getId.toString then natExprIdents b else []
          | _ => []
        basePins ++ pinsFromPtrExpr assigned a ++ pinsFromPtrExpr assigned b
    | _ => []

/-- For an expression in a value-position context, collect identifiers
pinned to `.nat`. The two ways an expression contributes pins:
1. The expression is itself a static-ptr-add chain (e.g. RHS of
   `name = Region + offset`); harvest its offset idents.
2. The expression syntactically contains a `tl.load(ptr_expr)` whose
   `ptr_expr` is a static-ptr-add chain; recurse into the load's
   pointer arg. -/
private partial def pinsFromExpr (assigned : Assigned) :
    TSyntax `tritonExpr → List String := fun stx =>
  let topPins :=
    if isStaticPtr assigned stx then
      let offsets := staticPtrChainOffsets stx
      offsets.foldl (fun acc o => acc ++ natExprIdents o) []
    else []
  let belowPins :=
    match stx with
    | `(tritonExpr| ($e:tritonExpr)) => pinsFromExpr assigned e
    | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
        let kwargPins :=
          kwargs.foldl (fun (acc : List String) kw =>
            match kw with
            | `(tritonMemKwarg| $_:ident = $val:tritonExpr) => acc ++ pinsFromExpr assigned val
            | _ => acc) []
        pinsFromPtrExpr assigned p ++ pinsFromExpr assigned mask ++ kwargPins
    | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
        let kwargPins :=
          kwargs.foldl (fun (acc : List String) kw =>
            match kw with
            | `(tritonMemKwarg| $_:ident = $val:tritonExpr) => acc ++ pinsFromExpr assigned val
            | _ => acc) []
        pinsFromPtrExpr assigned p ++ kwargPins
    | `(tritonExpr| tl.make_block_ptr($_:ident=$p:tritonExpr,
        $_:ident=($_parent:tritonExpr,*), $_:ident=($_strides:tritonExpr,*),
        $_:ident=($_offsets:tritonExpr,*), $_:ident=($_block:tritonExpr,*))) =>
        pinsFromPtrExpr assigned p
    | `(tritonExpr| tl.make_block_ptr($_:ident=$p:tritonExpr,
        $_:ident=($_parent:tritonExpr,*), $_:ident=($_strides:tritonExpr,*),
        $_:ident=($_offsets:tritonExpr,*), $_:ident=($_block:tritonExpr,*),
        $_:ident=($_order:num,*))) =>
        pinsFromPtrExpr assigned p
    | _ => []
  topPins ++ belowPins

/-- Assignment-level `.nat` dependencies: if the LHS is later known to
be `.nat`, identifiers occurring in arithmetic/indexing positions on
the RHS must also be `.nat`. -/
private partial def natDepsFromAssignedExpr :
    TSyntax `tritonExpr → List String := fun stx =>
  natExprIdents stx

/-- A local pointer value can be built from another pointer plus a Nat
offset. If the LHS is later used as a pointer, the returned first list
contains local pointer bases that also become pointer-used, and the
second list contains Nat offsets that must be pinned. -/
private partial def ptrDepsFromAssignedExpr (assigned : Assigned) :
    TSyntax `tritonExpr → List String × List String := fun stx =>
  match stx with
  | `(tritonExpr| ($e:tritonExpr)) => ptrDepsFromAssignedExpr assigned e
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
      match a with
      | `(tritonExpr| $r:ident) =>
          let name := r.getId.toString
          if assigned.contains name then
            ([name], natExprIdents b)
          else if isStaticPtr assigned stx then
            ([], staticPtrChainOffsets stx |>.foldl (fun acc o => acc ++ natExprIdents o) [])
          else
            ([], [])
      | _ =>
          if isStaticPtr assigned stx then
            ([], staticPtrChainOffsets stx |>.foldl (fun acc o => acc ++ natExprIdents o) [])
          else
            ([], [])
  | _ => ([], [])

/-- Local identifiers used directly as memory pointers, e.g. `tl.load(p)`
after `p = base + off`. -/
private partial def ptrUsesFromPtrExpr (assigned : Assigned) :
    TSyntax `tritonExpr → List String := fun stx =>
  match stx with
  | `(tritonExpr| ($e:tritonExpr)) => ptrUsesFromPtrExpr assigned e
  | `(tritonExpr| $r:ident) =>
      let name := r.getId.toString
      if assigned.contains name then [name] else []
  | `(tritonExpr| $a:tritonExpr + $_b:tritonExpr) =>
      ptrUsesFromPtrExpr assigned a
  | _ => []

/-- Loads inside assignments consume local pointer bindings just as stores
do. Traverse casts and nested expressions too, so address dependencies reach
the offsets used to build a pointer even if it is only ever read. -/
private partial def readPtrUses (assigned : Assigned) (raw : Syntax) : List String :=
  let e : TSyntax `tritonExpr := ⟨raw⟩
  let here := match e with
    | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($_dt:tritonDType))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($_dt:tritonDType))
    | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($_dt:tritonDType, fp_downcast_rounding=$_:str))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($_dt:tritonDType, fp_downcast_rounding=$_:str))
    | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($_dt:ident))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($_dt:ident))
    | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($_base:ident.$_field:ident))
    | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*).to($_base:ident.$_field:ident)) =>
        ptrUsesFromPtrExpr assigned p
    | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) =>
        ptrUsesFromPtrExpr assigned p
    | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) =>
        ptrUsesFromPtrExpr assigned p
    | _ => []
  here ++ raw.getArgs.toList.flatMap (readPtrUses assigned)

/-- Conditional comparison dependencies. Comparisons are not always Nat
comparisons (`cur_logits > 0` is real), so we only use these after the
fixed point already knows at least one side is Nat. -/
private partial def cmpDepsFromExpr :
    TSyntax `tritonExpr → List (List String × List String) := fun stx =>
  let cmp (a b : TSyntax `tritonExpr) :=
    let ids := natExprIdents a ++ natExprIdents b
    [(ids, ids)]
  match stx with
  | `(tritonExpr| ($e:tritonExpr)) => cmpDepsFromExpr e
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) => cmp a b
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) => cmp a b
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) => cmp a b
  | `(tritonExpr| $a:tritonExpr > $b:tritonExpr) => cmp a b
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) => cmp a b
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => cmp a b
  | `(tritonExpr| tl.logical_and($a:tritonExpr, $b:tritonExpr)) =>
      cmpDepsFromExpr a ++ cmpDepsFromExpr b
  | `(tritonExpr| tl.logical_or($a:tritonExpr, $b:tritonExpr)) =>
      cmpDepsFromExpr a ++ cmpDepsFromExpr b
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      cmpDepsFromExpr a ++ cmpDepsFromExpr b
  | `(tritonExpr| tl.where($c:tritonExpr, $t:tritonExpr, $f:tritonExpr)) =>
      cmpDepsFromExpr c ++ cmpDepsFromExpr t ++ cmpDepsFromExpr f
  | `(tritonExpr| libdevice.pow($a:tritonExpr, $b:tritonExpr)) =>
      cmpDepsFromExpr a ++ cmpDepsFromExpr b
  | _ => []

private partial def directPinsFromExpr (assigned : Assigned) :
    TSyntax `tritonExpr → List String := fun stx =>
  if stx.raw.getKind == ``VeriTile.Triton.DSL.tritonDottedIdentMethodCast then
    -- A cast of a local identifier has no address computation to pin.
    -- In particular, `bits.to(tl.float16)` does not make `bits` a Nat.
    -- Address uses of the result still propagate through `natDeps`.
    []
  else
  if stx.raw.getKind == ``VeriTile.Triton.DSL.tritonMethodCastRounding then
    let args := stx.raw.getArgs
    if h : 0 < args.size then directPinsFromExpr assigned ⟨args[0]⟩ else []
  else
  if stx.raw.getKind == ``VeriTile.Triton.DSL.tritonMethodCast ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonMethodCastDTypeIdent ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonMethodCastElementTy ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonMethodCastElementTyIdent ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonIdentMethodCast ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonIdentMethodCastSpaced ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonIdentMethodCastDTypeIdent ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonIdentMethodCastDTypeIdentSpaced ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonIdentMethodCastElementTyIdent ||
      stx.raw.getKind == ``VeriTile.Triton.DSL.tritonIdentMethodCastElementTyIdentSpaced then
    let args := stx.raw.getArgs
    if h : args.size = 5 then
      let e : TSyntax `tritonExpr := ⟨args[0]⟩
      directPinsFromExpr assigned e
    else if h : args.size = 6 then
      let e : TSyntax `tritonExpr := ⟨args[0]⟩
      directPinsFromExpr assigned e
    else
      []
  else
  match stx with
  | `(tritonExpr| ($e:tritonExpr)) => directPinsFromExpr assigned e
  | `(tritonExpr| tl.cast($e:tritonExpr, $_:tritonDType, fp_downcast_rounding=$_:str)) =>
      directPinsFromExpr assigned e
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, $_:tritonExpr)) =>
      directPinsFromExpr assigned e
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, $align:tritonExpr)) =>
      directPinsFromExpr assigned e ++ directPinsFromExpr assigned align
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, $align:tritonExpr)) =>
      directPinsFromExpr assigned e ++ directPinsFromExpr assigned align
  | `(tritonExpr| tl.make_block_ptr($_:ident=$p:tritonExpr,
        $_:ident=($_parent:tritonExpr,*), $_:ident=($_strides:tritonExpr,*),
        $_:ident=($_offsets:tritonExpr,*), $_:ident=($_block:tritonExpr,*))) =>
      pinsFromPtrExpr assigned p
  | `(tritonExpr| tl.make_block_ptr($_:ident=$p:tritonExpr,
        $_:ident=($_parent:tritonExpr,*), $_:ident=($_strides:tritonExpr,*),
        $_:ident=($_offsets:tritonExpr,*), $_:ident=($_block:tritonExpr,*),
        $_:ident=($_order:num,*))) =>
      pinsFromPtrExpr assigned p
  | `(tritonExpr| tl.where($c:tritonExpr, $t:tritonExpr, $f:tritonExpr)) =>
      directPinsFromExpr assigned c ++ directPinsFromExpr assigned t ++ directPinsFromExpr assigned f
  | `(tritonExpr| libdevice.pow($a:tritonExpr, $b:tritonExpr)) =>
      directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr +  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr -  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr *  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr /  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr %  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr << $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr >> $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr &  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr |  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr ^  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr <  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr <= $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr >  $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr >= $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| $a:tritonExpr != $b:tritonExpr) => directPinsFromExpr assigned a ++ directPinsFromExpr assigned b
  | `(tritonExpr| ~ $e:tritonExpr) => directPinsFromExpr assigned e
  | `(tritonExpr| not $e:tritonExpr) => directPinsFromExpr assigned e
  | `(tritonExpr| - $e:tritonExpr) => directPinsFromExpr assigned e
  | `(tritonExpr| $e:tritonExpr[$_:tritonIndex,*]) => directPinsFromExpr assigned e
  | `(tritonExpr| tl.load($p:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let kwargPins :=
        kwargs.foldl (fun (acc : List String) kw =>
          match kw with
          | `(tritonMemKwarg| $_:ident = $val:tritonExpr) =>
              acc ++ directPinsFromExpr assigned val
          | _ => acc) []
      pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned mask ++ kwargPins
  | `(tritonExpr| tl.load($p:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      let kwargPins :=
        kwargs.foldl (fun (acc : List String) kw =>
          match kw with
          | `(tritonMemKwarg| $_:ident = $val:tritonExpr) =>
              acc ++ directPinsFromExpr assigned val
          | _ => acc) []
      pinsFromPtrExpr assigned p ++ kwargPins
  | _ => pinsFromExpr assigned stx

private def memKwargPins (assigned : Assigned)
    (kwargs : TSyntaxArray `tritonMemKwarg) : List String :=
  kwargs.foldl (fun (acc : List String) kw =>
    match kw with
    | `(tritonMemKwarg| $_:ident = $val:tritonExpr) => acc ++ directPinsFromExpr assigned val
    | _ => acc) []

private def memKwargCmpDeps
    (kwargs : TSyntaxArray `tritonMemKwarg) : List (List String × List String) :=
  kwargs.foldl (fun (acc : List (List String × List String)) kw =>
    match kw with
    | `(tritonMemKwarg| $_:ident = $val:tritonExpr) => acc ++ cmpDepsFromExpr val
    | _ => acc) []

structure ScanInfo where
  directPins : List String := []
  natDeps : List (String × List String) := []
  ptrUses : List String := []
  ptrDeps : List (String × List String × List String) := []
  cmpDeps : List (List String × List String) := []
  intPins : List String := []
  intDeps : List String := []
  signedSubPins : List String := []
  deriving Inhabited

private def ScanInfo.append (a b : ScanInfo) : ScanInfo :=
  { directPins := a.directPins ++ b.directPins
    natDeps := a.natDeps ++ b.natDeps
    ptrUses := a.ptrUses ++ b.ptrUses
    ptrDeps := a.ptrDeps ++ b.ptrDeps
    cmpDeps := a.cmpDeps ++ b.cmpDeps
    intPins := a.intPins ++ b.intPins
    intDeps := a.intDeps ++ b.intDeps
    signedSubPins := a.signedSubPins ++ b.signedSubPins }

private def assignmentInfo (assigned : Assigned) (lhs : List String)
    (rhs : List (TSyntax `tritonExpr)) : ScanInfo :=
  let directPins := rhs.foldl (fun acc e => acc ++ directPinsFromExpr assigned e) []
  let cmpDeps := rhs.foldl (fun acc e => acc ++ cmpDepsFromExpr e) []
  let natDeps := (lhs.zip rhs).map (fun (l, e) => (l, natDepsFromAssignedExpr e))
  let ptrDeps := (lhs.zip rhs).map (fun (l, e) =>
    let (bases, offsets) := ptrDepsFromAssignedExpr assigned e
    (l, bases, offsets))
  let intPins := (lhs.zip rhs).foldl
    (fun acc (l, e) => if intSourceExpr? e then addUnique acc l else acc) []
  let intDeps := rhs.foldl
    (fun acc e => if intSourceExpr? e then addManyUnique acc (natExprIdents e) else acc) []
  let signedSubPins := (lhs.zip rhs).foldl
    (fun acc (l, e) => if signedSubExpr? e then addUnique acc l else acc) []
  { directPins := directPins, natDeps := natDeps, ptrDeps := ptrDeps,
    ptrUses := rhs.flatMap (fun e => readPtrUses assigned e.raw),
    cmpDeps := cmpDeps, intPins := intPins, intDeps := intDeps,
    signedSubPins := signedSubPins }

mutual

private partial def commonAssigned (base thenAssigned elseAssigned : Assigned) : Assigned :=
  thenAssigned.filter (fun name => !(base.contains name) && elseAssigned.contains name)

private partial def scanStmts (assigned : Assigned)
    (stmts : List (TSyntax `tritonStmt)) : ScanInfo × Assigned :=
  stmts.foldl
    (fun (acc : ScanInfo × Assigned) st =>
      let (info, nextAssigned) := scanStmt acc.2 st
      (acc.1.append info, nextAssigned))
    ({}, assigned)

private partial def scanStmt (assigned : Assigned)
    (stx : TSyntax `tritonStmt) : ScanInfo × Assigned :=
  match stx with
  | `(tritonStmt| $lhs0:ident, $lhs1:ident $[, $lhsRest:ident]* = $rhs0:tritonExpr, $rhs1:tritonExpr $[, $rhsRest:tritonExpr]*) =>
      let lhsSyntax := #[lhs0, lhs1] ++ lhsRest
      let lhs := lhsSyntax.toList.map (fun i => i.getId.toString)
      let rhs := #[rhs0, rhs1] ++ rhsRest
      let nextAssigned := lhs.foldl (fun acc i => i :: acc) assigned
      (assignmentInfo assigned lhs rhs.toList, nextAssigned)
  | `(tritonStmt| $lhs0:ident, $lhs1:ident $[, $lhsRest:ident]* := $rhs0:tritonExpr, $rhs1:tritonExpr $[, $rhsRest:tritonExpr]*) =>
      let lhsSyntax := #[lhs0, lhs1] ++ lhsRest
      let lhs := lhsSyntax.toList.map (fun i => i.getId.toString)
      let rhs := #[rhs0, rhs1] ++ rhsRest
      let nextAssigned := lhs.foldl (fun acc i => i :: acc) assigned
      (assignmentInfo assigned lhs rhs.toList, nextAssigned)
  | `(tritonStmt| $_i:ident % $e:tritonExpr) =>
      ({ directPins := directPinsFromExpr assigned e
         ptrUses := []
         cmpDeps := cmpDepsFromExpr e }, assigned)
  | `(tritonStmt| $i:ident := $e:tritonExpr) =>
      (assignmentInfo assigned [i.getId.toString] [e], i.getId.toString :: assigned)
  | `(tritonStmt| $i:ident = $e:tritonExpr) =>
      (assignmentInfo assigned [i.getId.toString] [e], i.getId.toString :: assigned)
  | `(tritonStmt| $i:ident += $e:tritonExpr) =>
      (assignmentInfo assigned [i.getId.toString] [e], i.getId.toString :: assigned)
  | `(tritonStmt| $i:ident -= $e:tritonExpr) =>
      (assignmentInfo assigned [i.getId.toString] [e], i.getId.toString :: assigned)
  | `(tritonStmt| $i:ident *= $e:tritonExpr) =>
      (assignmentInfo assigned [i.getId.toString] [e], i.getId.toString :: assigned)
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr, $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++
            directPinsFromExpr assigned mask ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ cmpDepsFromExpr mask ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr, $kw0:tritonMemKwarg $[, $kwargs:tritonMemKwarg]*)) =>
      let kwargs' := #[kw0] ++ kwargs
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++ memKwargPins assigned kwargs'
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ memKwargCmpDeps kwargs' }, assigned)
  | `(tritonStmt| tl.store($p:tritonExpr, $v:tritonExpr)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v }, assigned)
  | `(tritonStmt| tl.atomic_add($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.atomic_max($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.atomic_min($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.atomic_and($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.atomic_or($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.atomic_xor($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.atomic_xchg($p:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned v ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr v ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.atomic_cas($p:tritonExpr, $cmp:tritonExpr, $v:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned p ++ directPinsFromExpr assigned cmp ++
          directPinsFromExpr assigned v ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned p
         cmpDeps := cmpDepsFromExpr cmp ++ cmpDepsFromExpr v ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.async_copy($dst:tritonExpr, $src:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      ({ directPins := pinsFromPtrExpr assigned dst ++ pinsFromPtrExpr assigned src ++
          directPinsFromExpr assigned src ++ memKwargPins assigned kwargs
         ptrUses := ptrUsesFromPtrExpr assigned dst ++ ptrUsesFromPtrExpr assigned src
         cmpDeps := cmpDepsFromExpr src ++ memKwargCmpDeps kwargs }, assigned)
  | `(tritonStmt| tl.async_wait()) => ({}, assigned)
  | `(tritonStmt| tl.debug_barrier()) => ({}, assigned)
  | `(tritonStmt| tl.static_print($_:str $[$_:tritonReads]?)) => ({}, assigned)
  | `(tritonStmt| tl.for $i:ident in $($_:term) { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      (info, assigned)
  | `(tritonStmt| tl.for $i:ident in $_:num { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      (info, assigned)
  | `(tritonStmt| for $i:ident in range($($_:term), $($_:term), $($_:term)) { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      (info, assigned)
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr) { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      let rangeInfo : ScanInfo :=
        { directPins := natExprIdents start ++ natExprIdents stop ++
            directPinsFromExpr assigned start ++ directPinsFromExpr assigned stop
          cmpDeps := cmpDepsFromExpr start ++ cmpDepsFromExpr stop }
      (rangeInfo.append info, assigned)
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $step:tritonExpr) { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      let rangeInfo : ScanInfo :=
        { directPins := natExprIdents start ++ natExprIdents stop ++ natExprIdents step ++
            directPinsFromExpr assigned start ++ directPinsFromExpr assigned stop ++
            directPinsFromExpr assigned step
          cmpDeps := cmpDepsFromExpr start ++ cmpDepsFromExpr stop ++ cmpDepsFromExpr step }
      (rangeInfo.append info, assigned)
  | `(tritonStmt| for $i:ident in tl.static_range($($_:term)) { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      (info, assigned)
  | `(tritonStmt| for $i:ident in tl.static_range($_:num) { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      (info, assigned)
  | `(tritonStmt| tl.static_range $i:ident in $($_:term) { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      (info, assigned)
  | `(tritonStmt| tl.static_range $i:ident in $_:num { $stmts:tritonStmt* }) =>
      let bodyAssigned := i.getId.toString :: assigned
      let (info, _) := scanStmts bodyAssigned stmts.toList
      (info, assigned)
  | `(tritonStmt| tl.if $cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      let (thenInfo, thenAssigned) := scanStmts assigned thenStmts.toList
      let (elseInfo, elseAssigned) := scanStmts assigned elseStmts.toList
      let condInfo : ScanInfo :=
        { directPins := directPinsFromExpr assigned cond
          cmpDeps := cmpDepsFromExpr cond }
      (condInfo.append thenInfo |>.append elseInfo,
        commonAssigned assigned thenAssigned elseAssigned ++ assigned)
  | `(tritonStmt| tl.if $cond:tritonExpr { $stmts:tritonStmt* }) =>
      let (info, _) := scanStmts assigned stmts.toList
      let condInfo : ScanInfo :=
        { directPins := directPinsFromExpr assigned cond
          cmpDeps := cmpDepsFromExpr cond }
      (condInfo.append info, assigned)
  | `(tritonStmt| if $cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      let (thenInfo, thenAssigned) := scanStmts assigned thenStmts.toList
      let (elseInfo, elseAssigned) := scanStmts assigned elseStmts.toList
      let condInfo : ScanInfo :=
        { directPins := directPinsFromExpr assigned cond
          cmpDeps := cmpDepsFromExpr cond }
      (condInfo.append thenInfo |>.append elseInfo,
        commonAssigned assigned thenAssigned elseAssigned ++ assigned)
  | `(tritonStmt| while $cond:tritonExpr { $stmts:tritonStmt* })
  | `(tritonStmt| if $cond:tritonExpr { $stmts:tritonStmt* }) =>
      let (info, _) := scanStmts assigned stmts.toList
      let condInfo : ScanInfo :=
        { directPins := directPinsFromExpr assigned cond
          cmpDeps := cmpDepsFromExpr cond }
      (condInfo.append info, assigned)
  | _ => ({}, assigned)

end

private def propagateNatDeps (natPins : List String)
    (deps : List (String × List String)) : List String :=
  deps.foldl (fun acc (lhs, rhsIds) =>
    if acc.contains lhs then addManyUnique acc rhsIds else acc) natPins

private def propagateCmpDeps (natPins : List String)
    (deps : List (List String × List String)) : List String :=
  deps.foldl (fun acc (guards, rhsIds) =>
    if anyContained guards acc then addManyUnique acc rhsIds else acc) natPins

private partial def intExprWithPins? (pins : List String) :
    TSyntax `tritonExpr → Bool := fun stx =>
  match stx with
  | `(tritonExpr| $(($_:term : Int))) => Bool.true
  | `(tritonExpr| $r:ident) => pins.contains r.getId.toString
  | `(tritonExpr| tl.program_id($_:tritonExpr).to(tl.int32)) => Bool.true
  | `(tritonExpr| tl.program_id($_:tritonExpr).to(tl.int64)) => Bool.true
  | `(tritonExpr| tl.program_id($_:tritonExpr).to(tl.int16)) => Bool.true
  | `(tritonExpr| tl.program_id($_:tritonExpr).to(tl.int8)) => Bool.true
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr).to(tl.int32)) => Bool.true
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr).to(tl.int64)) => Bool.true
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr).to(tl.int16)) => Bool.true
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr).to(tl.int8)) => Bool.true
  | `(tritonExpr| tl.load($p:tritonExpr, $_mask:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) =>
      staticPtrRootIsIntRegion? p
  | `(tritonExpr| tl.load($p:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) =>
      staticPtrRootIsIntRegion? p
  | `(tritonExpr| $a:tritonExpr +  $b:tritonExpr) => intExprWithPins? pins a || intExprWithPins? pins b
  | `(tritonExpr| $a:tritonExpr -  $b:tritonExpr) => intExprWithPins? pins a || intExprWithPins? pins b
  | `(tritonExpr| $a:tritonExpr *  $b:tritonExpr) => intExprWithPins? pins a || intExprWithPins? pins b
  | `(tritonExpr| $a:tritonExpr /  $b:tritonExpr) => intExprWithPins? pins a || intExprWithPins? pins b
  | `(tritonExpr| $a:tritonExpr // $b:tritonExpr) => intExprWithPins? pins a || intExprWithPins? pins b
  | `(tritonExpr| $a:tritonExpr %  $b:tritonExpr) => intExprWithPins? pins a || intExprWithPins? pins b
  -- The shifted value determines signedness; the nonnegative shift count
  -- must retain its Nat channel. Bit masks preserve signed word metadata.
  | `(tritonExpr| $a:tritonExpr >> $_b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr << $_b:tritonExpr) => intExprWithPins? pins a
  | `(tritonExpr| $a:tritonExpr & $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr | $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr) => intExprWithPins? pins a || intExprWithPins? pins b
  | `(tritonExpr| tl.minimum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| tl.maximum($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| max($a:tritonExpr, $b:tritonExpr))
  | `(tritonExpr| min($a:tritonExpr, $b:tritonExpr)) =>
      intExprWithPins? pins a || intExprWithPins? pins b
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, $_align:tritonExpr))
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, $_align:tritonExpr)) =>
      intExprWithPins? pins e
  | `(tritonExpr| $e:tritonExpr[$_:tritonIndex,*]) =>
      intExprWithPins? pins e
  -- A reduction or selection of signed metadata stays signed when its result
  -- is later used as an address. The condition alone does not type the values.
  | `(tritonExpr| tl.max($e:tritonExpr $[, $_kwargs:tritonReduceKwarg]*)) =>
      intExprWithPins? pins e
  | `(tritonExpr| tl.where($_c:tritonExpr, $a:tritonExpr, $b:tritonExpr)) =>
      intExprWithPins? pins a || intExprWithPins? pins b
  | `(tritonExpr| ($e:tritonExpr)) => intExprWithPins? pins e
  | `(tritonExpr| ($e:tritonExpr).to(tl.int32)) => intExprWithPins? pins e
  | `(tritonExpr| ($e:tritonExpr).to(tl.int64)) => intExprWithPins? pins e
  | `(tritonExpr| ($e:tritonExpr).to(tl.int16)) => intExprWithPins? pins e
  | `(tritonExpr| ($e:tritonExpr).to(tl.int8)) => intExprWithPins? pins e
  | _ => Bool.false

/-- Whether an integer-valued source expression needs the signed channel.
The expander includes both inferred pins and registers already known to be signed. -/
def isSignedExpr (pins : List String) (e : TSyntax `tritonExpr) : Bool :=
  intExprWithPins? pins e

/-- A negative Python number. A variable that holds one, and the index of a
loop that starts or stops at one, is signed. -/
private partial def negativeNumber? : TSyntax `tritonExpr → Bool
  | `(tritonExpr| ($e:tritonExpr)) => negativeNumber? e
  | `(tritonExpr| -$n:num) => n.getNat != 0
  | _ => Bool.false

private def addAssignedInts (pins lhs : List String)
    (rhs : List (TSyntax `tritonExpr)) : List String :=
  (lhs.zip rhs).foldl
    (fun acc (l, e) => if intExprWithPins? pins e || negativeNumber? e then addUnique acc l else acc)
    pins

private def signedRangeTerm (term : TSyntax `term) : Bool :=
  match term with
  | `(($_:term : Int)) => Bool.true
  | _ => Bool.false

mutual

private partial def scanIntStmts (pins : List String)
    (stmts : List (TSyntax `tritonStmt)) : List String :=
  stmts.foldl scanIntStmt pins

private partial def scanIntStmt (pins : List String)
    (stx : TSyntax `tritonStmt) : List String :=
  match stx with
  | `(tritonStmt| $lhs0:ident, $lhs1:ident $[, $lhsRest:ident]* = $rhs0:tritonExpr, $rhs1:tritonExpr $[, $rhsRest:tritonExpr]*) =>
      let lhs := (#[lhs0, lhs1] ++ lhsRest).toList.map (fun i => i.getId.toString)
      addAssignedInts pins lhs (#[rhs0, rhs1] ++ rhsRest).toList
  | `(tritonStmt| $lhs0:ident, $lhs1:ident $[, $lhsRest:ident]* := $rhs0:tritonExpr, $rhs1:tritonExpr $[, $rhsRest:tritonExpr]*) =>
      let lhs := (#[lhs0, lhs1] ++ lhsRest).toList.map (fun i => i.getId.toString)
      addAssignedInts pins lhs (#[rhs0, rhs1] ++ rhsRest).toList
  | `(tritonStmt| $i:ident := $e:tritonExpr) =>
      addAssignedInts pins [i.getId.toString] [e]
  | `(tritonStmt| $i:ident = $e:tritonExpr) =>
      addAssignedInts pins [i.getId.toString] [e]
  | `(tritonStmt| $i:ident += $e:tritonExpr) =>
      if pins.contains i.getId.toString || intExprWithPins? pins e then addUnique pins i.getId.toString else pins
  | `(tritonStmt| $i:ident -= $e:tritonExpr) =>
      if pins.contains i.getId.toString || intExprWithPins? pins e then addUnique pins i.getId.toString else pins
  | `(tritonStmt| $i:ident *= $e:tritonExpr) =>
      if pins.contains i.getId.toString || intExprWithPins? pins e then addUnique pins i.getId.toString else pins
  | `(tritonStmt| tl.for $i:ident in $($_:term) { $stmts:tritonStmt* }) =>
      scanIntStmts pins stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| tl.for $i:ident in $_:num { $stmts:tritonStmt* }) =>
      scanIntStmts pins stmts.toList |>.filter (fun name => name != i.getId.toString)
  -- These parser forms contain terms directly, rather than tritonExpr nodes.
  -- Propagate their signed index just as for the general range syntax below.
  | `(tritonStmt| for $i:ident in range($($start:term), $($stop:term), $($_:term)) { $stmts:tritonStmt* }) =>
      let pins' :=
        if signedRangeTerm start || signedRangeTerm stop then addUnique pins i.getId.toString else pins
      scanIntStmts pins' stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr) { $stmts:tritonStmt* }) =>
      let pins' :=
        if intExprWithPins? pins start || intExprWithPins? pins stop ||
            negativeNumber? start || negativeNumber? stop then addUnique pins i.getId.toString else pins
      scanIntStmts pins' stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| for $i:ident in range($_start:tritonExpr, -$_stop:tritonExpr, -$_step:tritonExpr) { $stmts:tritonStmt* }) =>
      scanIntStmts (addUnique pins i.getId.toString) stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| for $i:ident in range($start:tritonExpr, $stop:tritonExpr, $step:tritonExpr) { $stmts:tritonStmt* }) =>
      let pins' :=
        if intExprWithPins? pins start || intExprWithPins? pins stop || intExprWithPins? pins step ||
            negativeNumber? start || negativeNumber? stop then
          addUnique pins i.getId.toString
        else pins
      scanIntStmts pins' stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| for $i:ident in tl.static_range($($_:term)) { $stmts:tritonStmt* }) =>
      scanIntStmts pins stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| for $i:ident in tl.static_range($_:num) { $stmts:tritonStmt* }) =>
      scanIntStmts pins stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| tl.static_range $i:ident in $($_:term) { $stmts:tritonStmt* }) =>
      scanIntStmts pins stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| tl.static_range $i:ident in $_:num { $stmts:tritonStmt* }) =>
      scanIntStmts pins stmts.toList |>.filter (fun name => name != i.getId.toString)
  | `(tritonStmt| tl.if $_cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      addManyUnique (scanIntStmts pins thenStmts.toList) (scanIntStmts pins elseStmts.toList)
  | `(tritonStmt| tl.if $_cond:tritonExpr { $stmts:tritonStmt* }) =>
      scanIntStmts pins stmts.toList
  | `(tritonStmt| if $_cond:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      addManyUnique (scanIntStmts pins thenStmts.toList) (scanIntStmts pins elseStmts.toList)
  | `(tritonStmt| while $_cond:tritonExpr { $stmts:tritonStmt* })
  | `(tritonStmt| if $_cond:tritonExpr { $stmts:tritonStmt* }) =>
      scanIntStmts pins stmts.toList
  | _ => pins

end

private def propagatePtrDeps (ptrUses natPins : List String)
    (deps : List (String × List String × List String)) :
    List String × List String :=
  deps.foldl
    (fun (acc : List String × List String) (lhs, bases, offsets) =>
      if acc.1.contains lhs then
        (addManyUnique acc.1 bases, addManyUnique acc.2 offsets)
      else
        acc)
    (ptrUses, natPins)

partial def closeInfo (info : ScanInfo) (fuel : Nat := 128) :
    List String × List String :=
  let rec loop (fuel : Nat) (ptrUses natPins : List String) :
      List String × List String :=
    match fuel with
    | 0 => (ptrUses, natPins)
    | fuel + 1 =>
        let natPins1 := propagateNatDeps natPins info.natDeps
        let natPins2 := propagateCmpDeps natPins1 info.cmpDeps
        let (ptrUses1, natPins3) := propagatePtrDeps ptrUses natPins2 info.ptrDeps
        if ptrUses1.length == ptrUses.length && natPins3.length == natPins.length then
          (ptrUses1, natPins3)
        else
          loop fuel ptrUses1 natPins3
  let (ptrUses, natPins) := loop fuel
    (info.ptrUses.foldl addUnique [])
    (info.directPins.foldl addUnique [])
  (ptrUses, natPins.filter (fun name => !(info.intPins.contains name)))

/-- Set of identifier names that should be expanded as signed integers. -/
def collectIntPinned (stmts : List (TSyntax `tritonStmt)) : List String :=
  let (info, _) := scanStmts [] stmts
  let signedDeps := info.intDeps.filter (fun name => info.signedSubPins.contains name)
  addManyUnique (scanIntStmts [] stmts) signedDeps

/-- Set of identifier names that the body uses in a `.nat`-required
position. The DSL macro consults this when expanding a `name = tl.load(p)`
binding without an explicit `dtype=` kwarg: if `name` is in this set,
the load defaults to `.nat` instead of `.real`. Signed source values and
their propagated intermediates retain the signed channel even when used
in a pointer expression. -/
def collectNatPinned (stmts : List (TSyntax `tritonStmt)) : List String :=
  let (info, _) := scanStmts [] stmts
  let (_, pins) := closeInfo info
  let signed := collectIntPinned stmts
  pins.filter (fun name => !(signed.contains name))

/-- Per-region element-dtype declarations gathered from in-body
`region <name> : <dtype>` directives. Used by `expandLoad` /
`expandStore` to default the access dtype from the region's declared
element type, so kernels with non-real buffers don't need an explicit
`dtype=` kwarg on every load. -/
abbrev RegionDTypes := List (String × DInfo)

/-- Pure syntactic mapping from a `tritonDType` token to the macro-time
`DInfo` tag. Mirrors `VeriTile.Triton.DSL.expandDType` but operates
outside `MacroM` so the body scanner can run without monadic plumbing. -/
private def dtypeOfTritonDType (stx : TSyntax `tritonDType) : Option DInfo :=
  match stx with
  | `(tritonDType| tl.float64) => some .real
  | `(tritonDType| tl.float32) => some .fp32
  | `(tritonDType| tl.float16) => some .fp16
  | `(tritonDType| tl.bfloat16) => some .bf16
  | `(tritonDType| tl.float8e4nv) => some .f8e4
  | `(tritonDType| tl.float8e5) => some .f8e5
  | `(tritonDType| tl.int1) => some .bool
  | `(tritonDType| tl.int8) => some .int8
  | `(tritonDType| tl.int16) => some .int
  | `(tritonDType| tl.int32) => some .int32
  | `(tritonDType| tl.int64) => some .int
  | `(tritonDType| tl.uint8) => some .nat
  | `(tritonDType| tl.uint16) => some .nat
  | `(tritonDType| tl.uint32) => some .nat
  | `(tritonDType| tl.uint64) => some .nat
  | `(tritonDType| tl.natural_view) => some .nat
  | `(tritonDType| storage_dtype($name:ident)) => some (.floatVar name.getId.eraseMacroScopes.toString)
  | `(tritonDType| DTYPE) => some (.floatVar "dtype")
  | `(tritonDType| OUT_DTYPE) => some (.floatVar "out_dtype")
  | _ => none

/-- The key under which a region declared with an unsigned type is also recorded. The
element type of such a region is the natural-number carrier, like every
unsigned type; this second entry keeps its width. No
region can have this name, so ordinary lookups never see it. -/
def unsignedKey (width : Nat) (name : String) : String :=
  "tl.uint" ++ toString width ++ " storage: " ++ name

/-- The key under which a region declared with a signed integer type also
records its width, which the integer carrier does not keep. -/
def signedKey (width : Nat) (name : String) : String :=
  "tl.int" ++ toString width ++ " storage: " ++ name

/-- The key under which a region declared `tl.float64` is also recorded: its
element type is the real carrier, which an undeclared region also has. -/
def float64Key (name : String) : String :=
  "tl.float64 storage: " ++ name

/-- The key under which a region declared `tl.int16` is also recorded: the
signed key of width 16. -/
def int16Key (name : String) : String :=
  signedKey 16 name

private def unsigned32Entry (name : String) (dt : TSyntax `tritonDType) : RegionDTypes :=
  match unsignedDTypeWidth? dt, signedDTypeWidth? dt with
  | some width, _ => [(unsignedKey width name, .nat)]
  | none, some width => [(signedKey width name, .int)]
  | none, none =>
      match dt with
      | `(tritonDType| tl.float64) => [(float64Key name, .real)]
      | _ => []

mutual

private partial def regionDTypesFromStmts
    (stmts : List (TSyntax `tritonStmt)) : RegionDTypes :=
  stmts.foldl
    (fun acc st => acc ++ regionDTypesFromStmt st)
    []

private partial def regionDTypesFromStmt
    (stx : TSyntax `tritonStmt) : RegionDTypes :=
  match stx with
  | `(tritonStmt| tl.region $i:ident = $dt:tritonDType $[, $iRest:ident = $dtRest:tritonDType]*) =>
      let head : RegionDTypes :=
        match dtypeOfTritonDType dt with
        | some d => (i.getId.toString, d) :: unsigned32Entry i.getId.toString dt
        | none => []
      let rest : RegionDTypes :=
        (iRest.zip dtRest).foldl (fun acc (j, dt') =>
          match dtypeOfTritonDType dt' with
          | some d => acc ++ (j.getId.toString, d) :: unsigned32Entry j.getId.toString dt'
          | none => acc) []
      head ++ rest
  | `(tritonStmt| tl.for $_:ident in $($_:term) { $stmts:tritonStmt* }) =>
      regionDTypesFromStmts stmts.toList
  | `(tritonStmt| tl.for $_:ident in $_:num { $stmts:tritonStmt* }) =>
      regionDTypesFromStmts stmts.toList
  | `(tritonStmt| for $_:ident in tl.static_range($($_:term)) { $stmts:tritonStmt* }) =>
      regionDTypesFromStmts stmts.toList
  | `(tritonStmt| for $_:ident in tl.static_range($_:num) { $stmts:tritonStmt* }) =>
      regionDTypesFromStmts stmts.toList
  | `(tritonStmt| tl.static_range $_:ident in $($_:term) { $stmts:tritonStmt* }) =>
      regionDTypesFromStmts stmts.toList
  | `(tritonStmt| tl.static_range $_:ident in $_:num { $stmts:tritonStmt* }) =>
      regionDTypesFromStmts stmts.toList
  | `(tritonStmt| tl.if $_:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      regionDTypesFromStmts thenStmts.toList ++ regionDTypesFromStmts elseStmts.toList
  | `(tritonStmt| tl.if $_:tritonExpr { $stmts:tritonStmt* }) =>
      regionDTypesFromStmts stmts.toList
  | `(tritonStmt| if $_:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      regionDTypesFromStmts thenStmts.toList ++ regionDTypesFromStmts elseStmts.toList
  | `(tritonStmt| while $_:tritonExpr { $stmts:tritonStmt* })
  | `(tritonStmt| if $_:tritonExpr { $stmts:tritonStmt* }) =>
      regionDTypesFromStmts stmts.toList
  | _ => []

end

/-- Collect all `region <name> : <dtype>` directives in a kernel body.
Returns a list of `(region_name, element_dtype)` pairs. The macro
consults this map when defaulting the dtype of `tl.load` / `tl.store`
accesses that target a declared region. -/
def collectRegionDTypes (stmts : List (TSyntax `tritonStmt)) : RegionDTypes :=
  regionDTypesFromStmts stmts

/-- 16 when the region was declared `tl.int16`. -/
def regionInt16Width? (decls : RegionDTypes) (name : String) : Option Nat :=
  if decls.any (fun entry => entry.1 == int16Key name) then some 16 else none

/-- The width of the unsigned type the region was declared with. -/
def regionUnsignedWidth? (decls : RegionDTypes) (name : String) : Option Nat :=
  [8, 16, 32, 64].find? fun width => decls.any (fun entry => entry.1 == unsignedKey width name)

/-- Whether the region was declared `tl.float64`. -/
def regionIsFloat64 (decls : RegionDTypes) (name : String) : Bool :=
  decls.any (fun entry => entry.1 == float64Key name)

/-- The width of the signed integer type the region was declared with. -/
def regionSignedWidth? (decls : RegionDTypes) (name : String) : Option Nat :=
  [8, 16, 32, 64].find? fun width => decls.any (fun entry => entry.1 == signedKey width name)

/-- Look up the declared element dtype for a region by name. -/
def lookupRegionDType (decls : RegionDTypes) (name : String) : Option DInfo :=
  match List.find? (fun entry : String × DInfo => entry.1 == name) decls with
  | some entry => some entry.2
  | none => none

/-- Test whether a `tritonStmt` is a region-dtype directive (so the
expansion driver can skip emitting code for it). -/
def isRegionDirective : TSyntax `tritonStmt → Bool := fun stx =>
  match stx with
  | `(tritonStmt| tl.region $_:ident = $_:tritonDType $[, $_:ident = $_:tritonDType]*) =>
      Bool.true
  | _ => Bool.false

/-- Per-binding ptr-element-dtype propagation. When a kernel body
binds `i = R + offset` (or chains through other already-propagated
bindings), `i` denotes a pointer whose element dtype is `R`'s declared
dtype. The DSL macro consults this map at `tl.load(i)` expansion to
default the load's dtype, in addition to the static-region case. -/
abbrev PtrElems := List (String × DInfo)

private def typedRegionTermDType? (r : TSyntax `term) : Option DInfo :=
  match r with
  | `(($_:term : Region .real)) => some DInfo.real
  | `(($_:term : Region .fp32)) => some DInfo.fp32
  | `(($_:term : Region .fp16)) => some DInfo.fp16
  | `(($_:term : Region .bf16)) => some DInfo.bf16
  | `(($_:term : Region .f8e4)) => some DInfo.f8e4
  | `(($_:term : Region .f8e5)) => some DInfo.f8e5
  | `(($_:term : Region .int)) => some DInfo.int
  | `(($_:term : Region .nat)) => some DInfo.nat
  | `(($_:term : Region .bool)) => some DInfo.bool
  | `(($_:term : Region TileDType.real)) => some DInfo.real
  | `(($_:term : Region TileDType.fp32)) => some DInfo.fp32
  | `(($_:term : Region TileDType.fp16)) => some DInfo.fp16
  | `(($_:term : Region TileDType.bf16)) => some DInfo.bf16
  | `(($_:term : Region TileDType.f8e4)) => some DInfo.f8e4
  | `(($_:term : Region TileDType.f8e5)) => some DInfo.f8e5
  | `(($_:term : Region TileDType.int)) => some DInfo.int
  | `(($_:term : Region TileDType.nat)) => some DInfo.nat
  | `(($_:term : Region TileDType.bool)) => some DInfo.bool
  | _ => none

/-- Recognize concrete inline storage anywhere in the original source.
This survives rebinding and control-flow joins that discard local evidence. -/
partial def hasConcreteRegionStorage (raw : Syntax) : Bool :=
  match typedRegionTermDType? ⟨raw⟩ with
  | some .real | none => raw.getArgs.any hasConcreteRegionStorage
  | some _ => Bool.true

/-- Walk an expression and try to determine its root static-pointer
region's declared dtype. Returns `some d` only when the expression is
a static-ptr-add chain rooted in a region whose dtype is known via
`regionDTypes` or whose chained-binding name is recorded in `ptrElems`. -/
partial def rootedPtrDType (regionDTypes : RegionDTypes)
    (ptrElems : PtrElems) :
    TSyntax `tritonExpr → Option DInfo := fun stx =>
  match stx with
  | `(tritonExpr| $($r:term)) => typedRegionTermDType? r
  | `(tritonExpr| ($e:tritonExpr)) => rootedPtrDType regionDTypes ptrElems e
  -- Layout hints preserve pointer element storage, including through aliases.
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.max_constancy($e:tritonExpr, $_:tritonExpr))
  | `(tritonExpr| tl.multiple_of($e:tritonExpr, $_align:tritonExpr))
  | `(tritonExpr| tl.max_contiguous($e:tritonExpr, $_align:tritonExpr)) =>
      rootedPtrDType regionDTypes ptrElems e
  -- Advancing a block pointer changes its offsets, not its element storage.
  | `(tritonExpr| tl.advance($p:tritonExpr, [$_:tritonExpr,*]))
  | `(tritonExpr| tl.advance($p:tritonExpr, ($_:tritonExpr,*)))
  | `(tritonExpr| tl.advance($p:tritonExpr, $_:ident=($_:tritonExpr,*))) =>
      rootedPtrDType regionDTypes ptrElems p
  -- A pointer argument that the body assigns again is that variable.
  | `(tritonExpr| $r:ident) =>
      let name := r.getId.toString
      match List.find? (fun entry : String × DInfo => entry.1 == name) ptrElems with
      | some entry => some entry.2
      | none => lookupRegionDType regionDTypes name
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) =>
      rootedPtrDType regionDTypes ptrElems a <|> rootedPtrDType regionDTypes ptrElems b
  | `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) => do
      let first ← rootedPtrDType regionDTypes ptrElems a
      guard ((← rootedPtrDType regionDTypes ptrElems b) == first)
      return first
  -- Subtracting an offset keeps the pointer's element type.
  | `(tritonExpr| $a:tritonExpr - $_:tritonExpr) =>
      rootedPtrDType regionDTypes ptrElems a
  -- `tl.make_block_ptr(base=…)`: a block pointer knows its element type —
  -- it is the base region's. Recursing on the base lets `tl.load(bp, …)`
  -- through a block-ptr register default to the base's element dtype (the
  -- same inheritance plain `name = region + offset` bindings get); untyped
  -- bases resolve to `none`, keeping the historical `.real` default.
  | `(tritonExpr| tl.make_block_ptr($p:tritonExpr, $_:ident=$base:tritonExpr,
        $_:ident=[$_:tritonExpr,*], $_:ident=[$_:tritonExpr,*],
        $_:ident=[$_:tritonExpr,*], $_:ident=[$_:tritonExpr,*])) =>
      match rootedPtrDType regionDTypes ptrElems p with
      | some d => some d
      | none => rootedPtrDType regionDTypes ptrElems base
  | `(tritonExpr| tl.make_block_ptr($_:ident=$base:tritonExpr,
        $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
        $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
        $_:ident=($_:num,*))) =>
      rootedPtrDType regionDTypes ptrElems base
  | `(tritonExpr| tl.make_block_ptr($_:ident=$base:tritonExpr,
        $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
        $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*))) =>
      rootedPtrDType regionDTypes ptrElems base
  | _ => none

/-- The targets and the values of `a, b = e, f`. -/
def tupleAssignment? (stx : TSyntax `tritonStmt) : Option (List (Ident × TSyntax `tritonExpr)) :=
  match stx with
  | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*)
  | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* := $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*) =>
      if more.size == rest.size then some ((a, x) :: (b, y) :: (more.zip rest).toList) else none
  | _ => none

mutual

private partial def ptrElemsFromStmts (regionDTypes : RegionDTypes)
    (acc : PtrElems) (stmts : List (TSyntax `tritonStmt)) : PtrElems :=
  stmts.foldl (fun acc' st => ptrElemsFromStmt regionDTypes acc' st) acc

private partial def ptrElemsFromStmt (regionDTypes : RegionDTypes)
    (acc : PtrElems) (stx : TSyntax `tritonStmt) : PtrElems :=
  match stx with
  | `(tritonStmt| $i:ident := $e:tritonExpr) =>
      match rootedPtrDType regionDTypes acc e with
      | some d => (i.getId.toString, d) :: acc
      | none => acc
  | `(tritonStmt| $i:ident = $e:tritonExpr) =>
      match rootedPtrDType regionDTypes acc e with
      | some d => (i.getId.toString, d) :: acc
      | none => acc
  | `(tritonStmt| tl.for $_:ident in $($_:term) { $stmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes acc stmts.toList
  | `(tritonStmt| tl.for $_:ident in $_:num { $stmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes acc stmts.toList
  | `(tritonStmt| for $_:ident in tl.static_range($($_:term)) { $stmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes acc stmts.toList
  | `(tritonStmt| for $_:ident in tl.static_range($_:num) { $stmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes acc stmts.toList
  | `(tritonStmt| tl.static_range $_:ident in $($_:term) { $stmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes acc stmts.toList
  | `(tritonStmt| tl.static_range $_:ident in $_:num { $stmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes acc stmts.toList
  | `(tritonStmt| tl.if $_:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes
        (ptrElemsFromStmts regionDTypes acc thenStmts.toList)
        elseStmts.toList
  | `(tritonStmt| tl.if $_:tritonExpr { $stmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes acc stmts.toList
  | `(tritonStmt| if $_:tritonExpr { $thenStmts:tritonStmt* } else { $elseStmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes
        (ptrElemsFromStmts regionDTypes acc thenStmts.toList)
        elseStmts.toList
  | `(tritonStmt| while $_:tritonExpr { $stmts:tritonStmt* })
  | `(tritonStmt| if $_:tritonExpr { $stmts:tritonStmt* }) =>
      ptrElemsFromStmts regionDTypes acc stmts.toList
  | _ =>
      ((tupleAssignment? stx).getD []).filterMap (fun (i, e) =>
        (rootedPtrDType regionDTypes acc e).map (i.getId.toString, ·)) ++ acc

end

/-- The keys of the integer types of storage. -/
private def integerKeys (name : String) : List String :=
  [8, 16, 32, 64].flatMap fun width => [signedKey width name, unsignedKey width name]

private partial def identNames (raw : Syntax) : List String :=
  if raw.isIdent then [raw.getId.toString] else raw.getArgs.toList.flatMap identNames

/-- The integer type of the storage that a pointer expression points into, as
the place of its key in `integerKeys`. -/
private def integerStorage? (decls : RegionDTypes) (e : TSyntax `tritonExpr) : Option Nat := do
  let ofName (name : String) : Option Nat :=
    (integerKeys name).findIdx? fun key => decls.any (·.1 == key)
  let known := (identNames e.raw).eraseDups.filterMap fun name =>
    (ofName name).map fun index => (name, DInfo.floatVar (toString index))
  match ← rootedPtrDType [] known e with
  | .floatVar index => index.toNat?
  | _ => none

private partial def ifBranches (e : TSyntax `tritonExpr) : List (TSyntax `tritonExpr) :=
  match e with
  | `(tritonExpr| ($e:tritonExpr)) => ifBranches e
  | `(tritonExpr| ($a:tritonExpr if $_:tritonExpr else $b:tritonExpr)) => ifBranches a ++ ifBranches b
  | _ => [e]

/-- The declarations with a record of the integer type that each pointer
variable points to after `stx`, so that a variable is read as its pointer
argument is. -/
partial def pointerIntegersAfterStmt (decls : RegionDTypes) (stx : TSyntax `tritonStmt) :
    MacroM RegionDTypes := do
  let conflict {α : Type} (name : String) : MacroM α := Macro.throwErrorAt stx
    s!"`{name}` points to elements of one integer type on one path and of another type on another path; \
      the DSL needs one type. Use a variable for each"
  let assign (out : RegionDTypes) (i : Ident) (e : TSyntax `tritonExpr) : MacroM RegionDTypes := do
    let name := i.getId.toString
    let branches := (ifBranches e).map (integerStorage? decls)
    if branches.eraseDups.length > 1 then conflict name
    let kept := out.filter fun entry => !(integerKeys name).contains entry.1
    let some key := (integerStorage? decls e).bind ((integerKeys name)[·]?) | return kept
    return (key, .int) :: kept
  match stx with
  | `(tritonStmt| $i:ident = $e:tritonExpr) | `(tritonStmt| $i:ident := $e:tritonExpr) => assign decls i e
  | _ =>
      if let some parts := tupleAssignment? stx then
        return ← parts.foldlM (fun out (i, e) => assign out i e) decls
      let args := stx.raw.getArgs
      let suites := (List.range args.size).filterMap fun k =>
        if k > 0 && args[k-1]!.isAtom && args[k-1]!.getAtomVal.trimAscii.toString == "{" then
          some (args[k]!.getArgs.toList.map fun raw => (⟨raw⟩ : TSyntax `tritonStmt))
        else none
      if suites.isEmpty then return decls
      let results ← suites.mapM fun suite => suite.foldlM pointerIntegersAfterStmt decls
      let index (records : RegionDTypes) (key : String) : Bool := records.any (·.1 == key)
      let mut out := decls
      for result in results do
        for (key, dtype) in result do
          unless index out key do
            -- Another record of the same name is another type.
            let name := (key.splitOn ": ").getLastD key
            if (integerKeys name).any (index out ·) then conflict name
            out := (key, dtype) :: out
      return out

/-- Pre-pass: from the body and the declared region dtypes, propagate
element dtypes to every `name = staticRegion + offset` binding (and
chains thereof). The DSL macro consults the resulting map at
`tl.load(name)` so the chained-pointer case recovers the same dtype as
the direct `tl.load(staticRegion + offset)` case. -/
def collectPtrElems (regionDTypes : RegionDTypes)
    (stmts : List (TSyntax `tritonStmt)) : PtrElems :=
  -- A pointer argument has its declared type before the body assigns it.
  (ptrElemsFromStmts regionDTypes [] stmts).filter fun entry => (lookupRegionDType regionDTypes entry.1).isNone

/-- **Program-point update.** The element dtypes in effect *after* `stx`, given
those in effect before it. `collectPtrElems` gives the whole body's bindings as a
base (so a name bound later in a loop body still resolves); the expansion driver
prepends this per statement as it walks, so a load sees the binding in effect at
*its* program point rather than the body's last one. Without the threading, a
pointer name rebound across two regions of different element dtypes resolves to
the later binding everywhere — including before it. -/
def ptrElemsAfterStmt (regionDTypes : RegionDTypes) (acc : PtrElems)
    (stx : TSyntax `tritonStmt) : PtrElems :=
  ptrElemsFromStmt regionDTypes acc stx

/-- Look up the propagated element dtype for a bound pointer name. -/
def lookupPtrElem (ptrElems : PtrElems) (name : String) : Option DInfo :=
  match List.find? (fun entry : String × DInfo => entry.1 == name) ptrElems with
  | some entry => some entry.2
  | none => none

/-- Recover the element dtype through a pointer expression, including offsets
from a bound pointer. The caller supplies bindings at the current program point;
an offset must not cause a typed load to fall back to the real carrier. -/
def pointerElementDType? (regionDTypes : RegionDTypes) (ptrElems : PtrElems)
    (pointer : TSyntax `tritonExpr) : Option DInfo :=
  rootedPtrDType regionDTypes ptrElems pointer

end VeriTile.Triton.DSL.Inference
