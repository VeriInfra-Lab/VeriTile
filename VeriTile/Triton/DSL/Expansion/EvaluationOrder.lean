import VeriTile.Triton.DSL.Expansion.Common

/-!
# The order in which a statement evaluates its atomics

A statement of the core holds one memory update. A statement of the source may
hold several: an atomic inside a larger expression, in a condition or among the
arguments of another memory call. `computeAtomicsFirst` computes every memory
call of such a statement into a variable of its own, in the order Triton 3.7.1
visits them, and the statement reads the variables.

Operands are visited from left to right, and the arguments of a call before the
call: its keyword arguments first, then the positional ones. The bound of
`range(e)` is visited twice. `and` and `or` of tensors visit both operands. A
part that runs under a condition only (`a if c else b`, and what follows an
operand that decides an `and` or an `or` when the kernel is compiled) is
computed inside an `if` statement.
-/

open Lean

namespace VeriTile.Triton.DSL.EvaluationOrder

private def memoryCalls : List String :=
  ["tl.load(", "tl.atomic_xchg(", "tl.atomic_cas(", "tl.atomic_add(", "tl.atomic_max(",
    "tl.atomic_min(", "tl.atomic_and(", "tl.atomic_or(", "tl.atomic_xor("]

private def callName (node : Syntax) : String :=
  if node.getNumArgs ≥ 1 && node[0].isAtom then node[0].getAtomVal.trimAscii.toString else ""

private def isMemoryCall (node : Syntax) : Bool := memoryCalls.contains (callName node)

private def isAtomic (node : Syntax) : Bool := isMemoryCall node && callName node != "tl.load("

private def callsAtomic (node : Syntax) : Bool := (node.find? isAtomic).isSome

private def callsMemory (node : Syntax) : Bool := (node.find? isMemoryCall).isSome

/-- The operands of a chain of `and`, in source order. -/
private partial def conjuncts : TSyntax `tritonExpr → List (TSyntax `tritonExpr)
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) => conjuncts a ++ conjuncts b
  | e => [e]

/-- The operands of a chain of `or`, in source order. -/
private partial def disjuncts : TSyntax `tritonExpr → List (TSyntax `tritonExpr)
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) => disjuncts a ++ disjuncts b
  | e => [e]

private def join (conjunction : Bool) (a b : TSyntax `tritonExpr) : MacroM (TSyntax `tritonExpr) :=
  if conjunction then `(tritonExpr| $a and $b) else `(tritonExpr| $a or $b)

/-- The condition, known when the kernel is compiled, under which `visit_BoolOp`
of Triton 3.7.1 returns the constant `value` for `e`; `none` when `e` is a
tensor for every constant. -/
private partial def constantWhen (env : Env) (value : Bool) (e : TSyntax `tritonExpr) :
    MacroM (Option (TSyntax `tritonExpr)) := do
  let any (a b : Option (TSyntax `tritonExpr)) : MacroM (Option (TSyntax `tritonExpr)) := do
    match a, b with
    | some a, some b => return some (← `(tritonExpr| ($a) or ($b)))
    | some a, none | none, some a => return some a
    | none, none => return none
  let all (a b : Option (TSyntax `tritonExpr)) : MacroM (Option (TSyntax `tritonExpr)) := do
    match a, b with
    | some a, some b => return some (← `(tritonExpr| ($a) and ($b)))
    | _, _ => return none
  if compileTimeConstant env e || boolLiteralSyntax env e then
    return some (← if value then pure e else `(tritonExpr| not ($e)))
  match e with
  | `(tritonExpr| ($a:tritonExpr)) => constantWhen env value a
  | `(tritonExpr| not $a:tritonExpr) => constantWhen env (!value) a
  | `(tritonExpr| $a:tritonExpr and $b:tritonExpr) =>
      let a ← constantWhen env value a
      let b ← constantWhen env value b
      if value then all a b else any a b
  | `(tritonExpr| $a:tritonExpr or $b:tritonExpr) =>
      let a ← constantWhen env value a
      let b ← constantWhen env value b
      if value then any a b else all a b
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr))
  | `(tritonExpr| $a:tritonExpr if $c:tritonExpr else $b:tritonExpr) =>
      any (← all (← constantWhen env Bool.true c) (← constantWhen env value a))
        (← all (← constantWhen env Bool.false c) (← constantWhen env value b))
  | _ => return none

private structure Held where
  statements : Array (TSyntax `tritonStmt) := #[]
  next : Nat

private abbrev HoldM := StateT Held MacroM

private def fresh : HoldM Ident := do
  let state ← get
  set { state with next := state.next + 1 }
  return mkIdent (Name.mkSimple ("__atomic_value_" ++ toString state.next))

private def emit (st : TSyntax `tritonStmt) : HoldM Unit :=
  modify fun state => { state with statements := state.statements.push st }

/-- Whether an atom of a call starts a keyword argument: `=`, or a token such
as `shape=(`. -/
private def startsKeyword (raw : Syntax) : Bool :=
  raw.isAtom &&
    let text := raw.getAtomVal.trimAscii.toString
    text == "=" || (text.contains '=' && text.front.isAlpha)

/-- A keyword argument that is a node of its own. -/
private def isKeywordArgument (raw : Syntax) : Bool :=
  raw.getKind != nullKind && (raw.getArgs.toList.take 2).any startsKeyword

mutual

/-- Replace the memory calls of `node` by variables that hold their values. -/
private partial def hold (env : Env) (node : Syntax) : HoldM Syntax := do
  match (⟨node⟩ : TSyntax `tritonExpr) with
  | `(tritonExpr| ($a:tritonExpr if $c:tritonExpr else $b:tritonExpr))
  | `(tritonExpr| $a:tritonExpr if $c:tritonExpr else $b:tritonExpr) =>
      let c : TSyntax `tritonExpr := ⟨← hold env c.raw⟩
      unless callsMemory a.raw || callsMemory b.raw do return (← `(tritonExpr| ($a if $c else $b))).raw
      let x ← fresh
      emit (← `(tritonStmt| if $c:tritonExpr { $x:ident = $a:tritonExpr } else { $x:ident = $b:tritonExpr }))
      return (← `(tritonExpr| $x:ident)).raw
  | e@`(tritonExpr| $_:tritonExpr and $_:tritonExpr) => holdLogical env Bool.true (conjuncts e)
  | e@`(tritonExpr| $_:tritonExpr or $_:tritonExpr) => holdLogical env Bool.false (disjuncts e)
  | _ =>
      let node ← holdArguments env node
      unless isMemoryCall node do return node
      let x ← fresh
      let call : TSyntax `tritonExpr := ⟨node⟩
      emit (← `(tritonStmt| $x:ident = $call:tritonExpr))
      return (← `(tritonExpr| $x:ident)).raw

/-- The keyword arguments of a call, then everything else. -/
private partial def holdArguments (env : Env) (node : Syntax) : HoldM Syntax := do
  if (callName node).endsWith "(" && callName node != "(" then
    holdPart env Bool.false (← holdPart env Bool.true node)
  else
    let mut args := node.getArgs
    for i in [0:args.size] do
      args := args.set! i (← hold env args[i]!)
    return node.setArgs args

/-- Of the arguments of a call, the keyword ones or the positional ones. -/
private partial def holdPart (env : Env) (keywords : Bool) (node : Syntax) : HoldM Syntax := do
  let mut args := node.getArgs
  let mut inKeyword := Bool.false
  for i in [0:args.size] do
    let arg := args[i]!
    if arg.isAtom then
      if startsKeyword arg then inKeyword := Bool.true
      else if arg.getAtomVal.trimAscii.toString == "," then inKeyword := Bool.false
    else if arg.getKind == nullKind && !inKeyword then
      args := args.set! i (← holdPart env keywords arg)
    else if (inKeyword || isKeywordArgument arg) == keywords then
      args := args.set! i (← hold env arg)
  return node.setArgs args

private partial def holdLogical (env : Env) (conjunction : Bool)
    (values : List (TSyntax `tritonExpr)) : HoldM Syntax := do
  match values with
  | [] => return Syntax.missing
  | [last] => hold env last.raw
  | first :: second :: others =>
      let decided ← constantWhen env (!conjunction) first
      let first : TSyntax `tritonExpr := ⟨← hold env first.raw⟩
      match decided with
      | some decided =>
          if (second :: others).any (callsMemory ·.raw) then
            -- Triton does not visit the others when `first` decides.
            let remaining ← others.foldlM (fun a b => liftM (join conjunction a b)) second
            let x ← fresh
            let value ← if conjunction then `(tritonExpr| false) else `(tritonExpr| true)
            emit (← `(tritonStmt| if $decided:tritonExpr { $x:ident = $value:tritonExpr }
              else { $x:ident = $remaining:tritonExpr }))
            return (← join conjunction (← `(tritonExpr| ($first))) (← `(tritonExpr| $x:ident))).raw
      | none => pure ()
      let rest : TSyntax `tritonExpr := ⟨← holdLogical env conjunction (second :: others)⟩
      return (← join conjunction (← `(tritonExpr| ($first))) (← `(tritonExpr| ($rest)))).raw

end

/-- The statements that compute the memory calls of `st` one by one, when an
atomic stands inside a larger expression of it; the last one is `st` itself
over their results. The bodies of a control statement, and the conditions of
its `elif` branches, are left as they are: they become statements of their
own. -/
def computeAtomicsFirst? (env : Env) (st : TSyntax `tritonStmt) :
    MacroM (Option (List (TSyntax `tritonStmt))) := do
  let args := st.raw.getArgs
  let head := (args.findIdx? fun arg => arg.isAtom && arg.getAtomVal.trimAscii.toString == "{").getD args.size
  -- `v = tl.atomic_add(P, x)` is a statement; its arguments are inside it.
  let direct := match st with
    | `(tritonStmt| $_:ident = $value:tritonExpr) => isMemoryCall value.raw
    | _ => Bool.false
  let inside (arg : Syntax) : Bool :=
    if direct && isMemoryCall arg then arg.getArgs.any callsAtomic else callsAtomic arg
  unless (args.extract 0 head).any inside do return none
  let next := (env.filter fun entry => entry.1.startsWith "__atomic_value_").length
  let holdHead : HoldM (Array Syntax) := do
    if let `(tritonStmt| for $_:ident in range($bound:tritonExpr) { $_:tritonStmt* }) := st then
      discard <| hold env bound.raw
    let mut args := args
    if isMemoryCall st.raw || callName st.raw == "tl.store(" then return (← holdArguments env st.raw).getArgs
    for i in [0:head] do
      let arg := args[i]!
      let arg ← if direct && isMemoryCall arg then holdArguments env arg else hold env arg
      args := args.set! i arg
    return args
  let (args, held) ← holdHead.run { next }
  return some (held.statements.toList ++ [⟨st.raw.setArgs args⟩])

end VeriTile.Triton.DSL.EvaluationOrder
