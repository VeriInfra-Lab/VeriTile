/-
VeriTile.Triton.DSL.Expansion.Statement.Check

The expansion of the statements that assign and store nothing: barriers, prints
and assertions; and of the call of a tensor descriptor.
-/

import VeriTile.Triton.DSL.Typing.Accepted
import VeriTile.Triton.DSL.Expansion.Statement.Site

open Lean
open Lean.Elab
open Lean.Elab.Term
open Lean.Meta

set_option maxHeartbeats 1600000

namespace VeriTile.Triton.DSL

namespace StatementSite

/-- A generated condition without the requirements in it. `and` and `or` compute both sides, also where
only one of them has a meaning, as in `n > 0 and (1 << (n - 1)) < 8`. The condition asks for the sign of a
count and for a zero divisor by itself, and the operations have some number for these too. -/
private partial def withoutRequirements (condition : Syntax) : MacroM Syntax := do
  match (⟨condition⟩ : TSyntax `term) with
  | `(Op.natRequire $_ $value) | `(Op.intRequire $_ $value) => withoutRequirements value.raw
  | _ => return condition.setArgs (← condition.getArgs.mapM withoutRequirements)

/-- Barriers, prints, assertions, and the calls of a tensor descriptor. -/
def expandCheckStatement (site : StatementSite) (otherwise : MacroM StatementOut) : MacroM StatementOut := do
  match site.stx with
  | `(tritonStmt| tl.async_copy($dst:tritonExpr, $src:tritonExpr $[, $_kwargs:tritonMemKwarg]*)) => do
      discard <| site.expandExpr site.env dst
      discard <| site.expandExpr site.env src
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.effectMarker "tl.async_copy"), site.env, Bool.true)
  | `(tritonStmt| tl.async_wait()) =>
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.effectMarker "tl.async_wait"), site.env, Bool.true)
  | `(tritonStmt| tl.debug_barrier()) =>
      pure (← `(Stmt.ifThen (Op.constBool Bool.false) []),
        ← `(ComputeStmt.effectMarker "tl.debug_barrier"), site.env, Bool.true)
  | `(tritonStmt| tl.static_print($_:str $[$reads?:tritonReads]?)) => do
      let nothing ← `(Stmt.ifThen (Op.constBool Bool.false) [])
      let computesNothing ← `(ComputeStmt.ifThen (Op.constBool Bool.false) [])
      pure (← reading site.env #[] reads? nothing, ← reading site.env #[] reads? computesNothing, site.env, Bool.false)
  | `(tritonStmt| tl.device_assert($cond:tritonExpr, $_:str $[, mask = $mask?:tritonExpr]? $[$reads?:tritonReads]?)) => do
      -- Triton 3.7.1 emits `tt.assert` with `debug=True` only: the program
      -- stops when the condition is false on a lane of the mask. An integer
      -- result has the same modes (`IntMode`): with `debug=False` it wraps, with
      -- `debug=True` a checked result out of range stops the program. So the
      -- statement is a checked int32 result that is out of range exactly when
      -- the assertion fails, in a register that nothing reads.
      let bool (what : String) (e : TSyntax `tritonExpr) : MacroM EOut := do
        unless boolLiteralSyntax site.env e do
          let known := match e with
            | `(tritonExpr| $i:ident) => site.env.any (·.1 == i.getId.toString)
            | _ => Bool.true
          if certainPythonInteger site.env e || writtenConstant site.env e || (known && (← site.expandExpr site.env e).dtype != .bool) then
            Macro.throwErrorAt e s!"{what} is not a Bool; Triton does not compile this with `debug=True`"
        let value ← site.expandBoolCondition site.env e
        ensureAlgorithmOnly "tl.device_assert" value
        return value
      let value ← bool "the condition of an assertion" cond
      let value ← match mask? with
        | none => pure value
        | some mask => do
            let mask ← bool "the mask of an assertion" mask
            let (bc, shape) ← broadcastTerm value.shape mask.shape "tl.device_assert"
            pure {value with term := ← `(Op.boolOr $bc $value.term (Op.boolNot $mask.term)), shape}
      if literalCondition? cond == some Bool.true then
        let (stmt, compute) ← readingOnly site.env mask?.toArray reads?
        return (stmt, compute, site.env, Bool.false)
      let shape ← value.shape.term
      let check ← `(Stmt.assign .int $shape "__assertion" (Op.intFit ⟨IntType.i32, .checked⟩
        (Op.where $value.term (Op.full $shape (Op.constInt 0)) (Op.full $shape (Op.constInt 2147483648)))))
      let check ← reading site.env #[] reads? check
      pure (check, ← `(ComputeStmt.alg $check), site.env, Bool.false)
  | `(tritonStmt| $f:ident($_:tritonMethodArg,*)) =>
      Macro.throwErrorAt f (ErrorText.calleeError f.getId.eraseMacroScopes)
  | `(tritonStmt| tl.__descriptor_write($kind:str, $last:tritonExpr, $p:tritonExpr,
      $mask:tritonExpr, $v:tritonExpr $[, $rows?:tritonExpr]?)) => do
      -- A tensor-descriptor `store`, `scatter` or atomic update, as the
      -- masked statement on the block's lanes: Triton 3.7.1 skips the lanes
      -- outside the tensor.
      let method := kind.getString
      let ctx := "tensor descriptor " ++ method
      let maskId := mkIdent `mask
      let otherId := mkIdent `other
      let probe ← `(tritonExpr| tl.load($p, $maskId:ident = $mask:tritonExpr, $otherId:ident = 0))
      let probe' ← site.expandExpr site.env probe
      let realBits := if site.float64Pointer p then 64 else 32
      let element ← descriptorElement site.env ctx probe' (← site.annotate probe) last (some realBits)
      if let some rows := rows? then
        checkDescriptorRows ctx (← site.expandExpr site.env rows) element last
      let v' ← site.expandExpr site.env v
      unless v'.shape.sameLengths probe'.shape do
        Macro.throwErrorAt v (ctx ++ ": the value must have the descriptor's block shape; Triton rejects another")
      let mut v := v
      if method != "store" && method != "scatter" then
        -- Triton casts a stored value to the element type. It casts no operand of an
        -- atomic, and compares the integer types by their widths only: the bits are the
        -- operand, read with the sign of the element type.
        let annotated ← site.annotate v
        let known ← if v'.dtype == .real && v'.computeDType?.isNone then pure none
          else descriptorElement site.env ctx v' annotated (← `(tritonExpr| 1024))
        let integer (dtype : DInfo) (e : TSyntax `tritonExpr) : Option (String × Nat) :=
          match integerType? site.env e with
          | some (.tensor signed width) =>
              if [DInfo.nat, .int, .int32, .int8].contains dtype then some (if signed then "i" else "u", width) else none
          | _ => none
        let reject : MacroM Unit := Macro.throwErrorAt v (ctx ++
          ": the value must have the descriptor's element type, or be an integer of its width; Triton rejects another")
        match integer v'.dtype annotated <|> known, element <|> integer probe'.dtype (← site.annotate probe) with
        | some (cls, bits), some (elementCls, elementBits) =>
            unless bits == elementBits && (cls == "f") == (elementCls == "f") do reject
            if cls != "f" && cls != elementCls then
              let type ← integerDTypeSyntax (elementCls == "i") bits
              v ← `(tritonExpr| tl.cast($v:tritonExpr, $type:tritonDType))
            else if cls == "f" && v'.dtype != probe'.dtype then reject
        | _, _ =>
            let signed := [DInfo.int, .int32, .int8]
            unless v'.dtype == probe'.dtype || (signed.contains v'.dtype && signed.contains probe'.dtype) do reject
        if let some (cls, bits) := element then
          let allowed : Bool :=
            if method == "atomic_add" then
              [("u", 32), ("i", 32), ("u", 64), ("f", 32), ("f", 16)].contains (cls, bits)
            else cls != "f" && (bits == 32 || bits == 64)
          unless allowed do
            if method != "atomic_add" && cls == "f" && bits == 16 then
              Macro.throwError (ctx ++ ": a 16-bit floating element type needs native TMA support in Triton, which depends on the target; it is not supported")
            Macro.throwError (ctx ++ ": Unsupported dtype; Triton rejects this element type")
      let stmt ← match method with
        | "store" | "scatter" => `(tritonStmt| tl.store($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_add" => `(tritonStmt| tl.atomic_add($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_min" => `(tritonStmt| tl.atomic_min($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_max" => `(tritonStmt| tl.atomic_max($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_and" => `(tritonStmt| tl.atomic_and($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_or" => `(tritonStmt| tl.atomic_or($p, $v, $maskId:ident = $mask:tritonExpr))
        | "atomic_xor" => `(tritonStmt| tl.atomic_xor($p, $v, $maskId:ident = $mask:tritonExpr))
        | _ => Macro.throwError (ctx ++ ": internal error: unknown descriptor statement")
      site.expandStatement stmt
  | `(tritonStmt| tl.assume($cond:tritonExpr)) => do
      -- Triton 3.7.1 emits `llvm.assume`: a program that reaches it with a
      -- false condition has no defined behaviour. The statement changes no
      -- value and has no execution when the condition is false.
      let known := match cond with
        | `(tritonExpr| $i:ident) => site.env.any (·.1 == i.getId.toString)
        | _ => Bool.true
      if writtenConstant site.env cond && !boolLiteralSyntax site.env cond ||
          (known && (← site.expandExpr site.env cond).dtype != .bool) then
        Macro.throwErrorAt cond "tl.assume: the condition must be a Bool; Triton does not compile a number here"
      let cond' ← site.expandBoolCondition site.env cond
      withRef cond <| ensureDType .bool cond'.dtype "tl.assume condition"
      withRef cond <| ensureShape SInfo.scalar cond'.shape "tl.assume condition"
      ensureAlgorithmOnly "tl.assume" cond'
      let stmt ← `(Stmt.ifThen (Op.lt ComparableDType.nat Broadcast.nil
        (Op.natRequire $cond'.term (Op.constNat 1)) (Op.constNat 0)) [])
      pure (stmt, ← `(ComputeStmt.alg $stmt), site.env, Bool.false)
  | `(tritonStmt| tl.device_print($_:str $[, $args:tritonExpr]* $[, hex = $hex?:tritonExpr]? $[$reads?:tritonReads]?)) => do
      -- Printing changes no value.
      let (stmt, compute) ← readingOnly site.env (args ++ hex?.toArray) reads?
      pure (stmt, compute, site.env, Bool.false)
  | `(tritonStmt| tl.__required($cond:tritonExpr)) => do
      -- The statement of `tl.static_assert`, as a `ComputeStmt` that has a value in every
      -- semantics of a kernel. The kernel has none if the condition is false.
      let cond' ← site.expandBoolCondition site.env cond
      let condition : TSyntax `term := ⟨← withoutRequirements cond'.term.raw⟩
      let test ← `(Op.lt ComparableDType.nat Broadcast.nil (Op.natRequire $condition (Op.constNat 1)) (Op.constNat 0))
      pure (← `(Stmt.ifThen $test []), ← `(ComputeStmt.ifThen $test []), site.env, Bool.false)
  | `(tritonStmt| tl.__required_unchecked($reason:str, $cond:tritonExpr)) => do
      let (stmt, compute, env, reads) ← site.expandStatement (← `(tritonStmt| tl.__required($cond)))
      pure (stmt, ← `(conditionNotFromCheck $reason $compute), env, reads)
  | `(tritonStmt| tl.static_assert($cond:tritonExpr $[, $_msg:str]?)) => do
      -- Triton 3.7.1 rejects an assertion that is false, one that is a bare
      -- integer, and one that reads the launch. Those written with literals
      -- only are decided here.
      if literalCondition? cond == some Bool.false then
        Macro.throwErrorAt cond "tl.static_assert: the condition is false; Triton rejects this"
      if (literalInteger? cond).isSome then
        Macro.throwErrorAt cond
          "tl.static_assert: an integer is not a compile-time condition; Triton rejects this"
      let pointer := match cond with
        | `(tritonExpr| $i:ident) => site.env.any (·.1 == pointerArgumentKey i.getId.toString)
        | _ => Bool.false
      if pointer || floatConstantSyntax cond || certainPythonInteger site.env cond then
        Macro.throwErrorAt cond "tl.static_assert: a number or a pointer is not a compile-time condition; Triton rejects this"
      if let some name := runtimeName? site.env cond.raw then
        Macro.throwErrorAt cond
          s!"tl.static_assert: `{name}` has no value when the kernel is compiled; Triton rejects this"
      if readsLaunch cond.raw then
        Macro.throwErrorAt cond
          "tl.static_assert: the condition depends on the launch and cannot be decided at compile time; Triton rejects this"
      -- A condition on the constexpr arguments is a proposition about them: a
      -- kernel whose assertion fails does not compile, so it has no execution.
      let cond' ← site.expandBoolCondition site.env cond
      if literalCondition? cond == some Bool.true then
        return (← `(Stmt.ifThen (Op.constBool Bool.false) []),
          ← `(ComputeStmt.alg (Stmt.ifThen (Op.constBool Bool.false) [])), site.env, Bool.false)
      withRef cond <| ensureDType .bool cond'.dtype "tl.static_assert condition"
      withRef cond <| ensureShape SInfo.scalar cond'.shape "tl.static_assert condition"
      let stmt ← `(Stmt.ifThen (Op.lt ComparableDType.nat Broadcast.nil
        (Op.natRequire $cond'.term (Op.constNat 1)) (Op.constNat 0)) [])
      pure (stmt, ← `(ComputeStmt.alg $stmt), site.env, Bool.false)
  | _ => otherwise

end StatementSite

end VeriTile.Triton.DSL
