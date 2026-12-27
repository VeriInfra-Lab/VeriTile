import VeriTile.Meta.FPProve
import VeriTile.Triton.Float.BranchRewrite

/-! Optional semantic adapter for contextual program rewrites. Decomposition
only compares source statements and retains their prefixes. Numerical steps
are discharged separately by solve_fp using checked contextual lemmas. -/
namespace VeriTile.Triton.FP.RewriteTactics
open Lean Meta Elab Tactic
open VeriTile.Meta.EquivDecompose

theorem shapesValidList_cons_congr {a b : ComputeStmt} {as bs : List ComputeStmt}
    (h : a.ShapesValid ↔ b.ShapesValid)
    (t : ComputeStmt.ShapesValidList as ↔ ComputeStmt.ShapesValidList bs) :
    ComputeStmt.ShapesValidList (a :: as) ↔ ComputeStmt.ShapesValidList (b :: bs) := by
  simp only [ComputeStmt.ShapesValidList]
  exact and_congr h t

/-- Close a shape-validity goal by `simp`, unfolding the definitions outside
the library (program bodies such as `body b` or `explicitAdd b`) when the
first pass leaves a goal. Returns the goal that remains, if any. -/
private def simpShapes (goal : MVarId) : MetaM (Option MVarId) := do
  let mut extra : SimpTheorems := {}
  for n in [``and_comm, ``and_left_comm, ``and_assoc, ``and_self] do
    extra ← extra.addConst n
  let ctx ← Simp.mkContext (simpTheorems := #[← getSimpTheorems, extra])
    (congrTheorems := ← getSimpCongrTheorems)
  -- `simp` fails when it makes no progress; keep the goal for the next pass.
  let step (g : MVarId) (ctx : Simp.Context) : MetaM (Option MVarId) := do
    try
      let (result, _) ← simpGoal g ctx #[← Simp.getSimprocs]
      return result.map (·.2)
    catch _ => return some g
  let some rest ← step goal ctx | return none
  let mut goal := rest
  for _ in [:6] do
    let env ← getEnv
    let consts := (← instantiateMVars (← goal.getType)).getUsedConstants
    let mut unfold := extra
    let mut found := false
    for c in consts do
      let some (.defnInfo _) := env.find? c | continue
      let external := match env.getModuleIdxFor? c with
        | none => true
        | some idx =>
          let m := env.header.moduleNames[idx.toNat]!
          !(m.getRoot == `Init || m.getRoot == `Lean || m.getRoot == `Std ||
            m.getRoot == `Mathlib || m.getRoot == `Batteries ||
            (`VeriTile.Triton).isPrefixOf m || (`VeriTile.Meta).isPrefixOf m)
      let helper := c == `VeriTile.Triton.FP.GuardedRewrite.assignment ||
        c == `VeriTile.Triton.FP.GuardedRewrite.expression
      if external || helper then
        unfold ← unfold.addDeclToUnfold c
        found := true
    unless found do break
    let ctx ← Simp.mkContext (simpTheorems := #[← getSimpTheorems, unfold])
      (congrTheorems := ← getSimpCongrTheorems)
    match ← step goal ctx with
    | none => return none
    | some g => goal := g
  return some goal

/-- Prove `ShapesValidList as ↔ ShapesValidList bs` for aligned statement
lists statement by statement: identical statements are closed by `Iff.rfl`,
so only the rewritten statements are simplified. -/
private partial def congrLists (goal : MVarId) (as bs : List Expr) : MetaM (List MVarId) :=
    goal.withContext do
  let statement := mkConst ``ComputeStmt
  let list (l : List Expr) : MetaM Expr := do
    pure (mkApp (mkConst ``ComputeStmt.ShapesValidList) (← mkListLit statement l))
  match as, bs with
  | a :: as', b :: bs' =>
    let one (x : Expr) := mkApp (mkConst ``ComputeStmt.ShapesValid) x
    let head ← mkFreshExprSyntheticOpaqueMVar (mkIff (one a) (one b))
    let rest ← mkFreshExprSyntheticOpaqueMVar (mkIff (← list as') (← list bs'))
    let proof ← mkAppM ``shapesValidList_cons_congr #[head, rest]
    unless ← isDefEq (← goal.getType) (← inferType proof) do
      throwError "shape split: statement lists do not match"
    goal.assign proof
    let mut open_ : List MVarId := []
    if ← withReducible (isDefEq a b) then
      head.mvarId!.assign (← mkAppM ``Iff.refl #[one a])
    else
      match ← simpShapes head.mvarId! with
      | none => pure ()
      | some g => open_ := [g]
    return open_ ++ (← congrLists rest.mvarId! as' bs')
  | _, _ =>
    match ← simpShapes goal with
    | none => return []
    | some g => return [g]

/-- Split an execution equality into equal shape validity and an equal
statement-level run. The validity goal is closed statement by statement when
the rewrite keeps every tensor shape; otherwise it is returned as an obligation. -/
private def splitShapes (goal : MVarId) (lhs rhs : Expr) : MetaM (MVarId × List MVarId) :=
    goal.withContext do
  let congr ← mkConstWithFreshMVarLevels ``Structural.exec_congr_of_run
  let goals ← goal.apply congr
  let [hv, hr] := goals | throwError "shape split produced {goals.length} goals"
  hv.withContext do
    match ← listItems? lhs, ← listItems? rhs with
    | some left, some right =>
      let statement := mkConst ``ComputeStmt
      let valid (l : List Expr) : MetaM Expr := do
        pure (mkApp (mkConst ``ComputeStmt.ShapesValidList) (← mkListLit statement l))
      let hv ← hv.replaceTargetDefEq
        (mkIff (← valid left.toList) (← valid right.toList))
      return (hr, ← congrLists hv left.toList right.toList)
    | _, _ =>
      match ← simpShapes hv with
      | none => return (hr, [])
      | some g => return (hr, [g])

private def domainFacts (goal : MVarId) (domain hypothesis : Expr) : MetaM MVarId := goal.withContext do
  let some sites ← listItems? domain | return goal
  let mut goal := goal
  for i in [:sites.size] do
    goal ← goal.withContext do
      let applied := mkApp hypothesis sites[i]!
      let t ← whnf (← inferType applied)
      let membership ← mkFreshExprSyntheticOpaqueMVar t.bindingDomain!
      let facts ← #[``List.mem_cons_self, ``List.mem_cons_of_mem].mapM mkConstWithFreshMVarLevels
      unless ← VeriTile.Meta.FPProve.solveUsing membership.mvarId! facts (sites.size + 2) do
        throwError "could not retain the declared domain at rewrite site {i + 1}"
      let proof := mkApp applied membership
      let next ← goal.assert (Name.mkSimple s!"site_{i + 1}") (← inferType proof) proof
      return (← next.intro1P).2
  return goal

private def differences (goal : MVarId) (contextual : Name) (model state lhs rhs : Expr)
    (reverse : Bool := false) : MetaM (List MVarId) := goal.withContext do
  let some left ← listItems? lhs | throwError "the source statement list is symbolic"
  let some right ← listItems? rhs | throwError "the target statement list is symbolic"
  unless left.size == right.size do
    throwError "contextual decomposition requires aligned statement lists; insertion/deletion needs an execution lemma"
  let statement := mkConst ``ComputeStmt
  let mut current := left
  let mut proof : Option Expr := none
  let mut remaining := []
  for offset in [:left.size] do
    let i := if reverse then left.size - 1 - offset else offset
    if ← same current[i]! right[i]! then continue
    let before ← mkListLit statement (current.extract 0 i).toList
    let after ← mkListLit statement (current.extract (i + 1) current.size).toList
    let target ← mkAppM contextual #[model, state, before, after, current[i]!, right[i]!]
    let hole ← mkFreshExprSyntheticOpaqueMVar target
      (tag := (← goal.getTag).appendAfter s!"diff_{remaining.length + 1}")
    remaining := remaining ++ [hole.mvarId!]
    proof ← match proof with
      | none => pure (some hole)
      | some previous => pure (some (← mkAppM ``Eq.trans #[previous, hole]))
    current := current.set! i right[i]!
  match proof with
  | none => goal.refl
  | some complete => goal.assign complete
  return remaining

private def contextPlan (lhs rhs : Expr) : MetaM (Option (Name × Nat)) := do
  let left := lhs.getAppArgs
  let right := rhs.getAppArgs
  if lhs.isAppOfArity ``ComputeStmt.forRange 5 &&
      rhs.isAppOfArity ``ComputeStmt.forRange 5 then
    for i in [:4] do
      unless ← same left[i]! right[i]! do return none
    return some (``ProfiledRewrite.contextual_static_range, 4)
  if lhs.isAppOfArity ``ComputeStmt.forRangeDyn 5 &&
      rhs.isAppOfArity ``ComputeStmt.forRangeDyn 5 then
    for i in [:4] do
      unless ← same left[i]! right[i]! do return none
    return some (``ProfiledRewrite.contextual_range, 4)
  if lhs.isAppOfArity ``ComputeStmt.forRangeInt 5 &&
      rhs.isAppOfArity ``ComputeStmt.forRangeInt 5 then
    for i in [:4] do
      unless ← same left[i]! right[i]! do return none
    return some (``ProfiledRewrite.contextual_int_range, 4)
  if lhs.isAppOfArity ``ComputeStmt.whileLoop 2 &&
      rhs.isAppOfArity ``ComputeStmt.whileLoop 2 then
    unless ← same left[0]! right[0]! do return none
    return some (``ProfiledRewrite.contextual_while, 1)
  if lhs.isAppOfArity ``ComputeStmt.ifThen 2 &&
      rhs.isAppOfArity ``ComputeStmt.ifThen 2 then
    unless ← same left[0]! right[0]! do return none
    return some (``ProfiledRewrite.contextual_if_then, 1)
  if lhs.isAppOfArity ``ComputeStmt.ifThenElse 3 &&
      rhs.isAppOfArity ``ComputeStmt.ifThenElse 3 then
    unless ← same left[0]! right[0]! do return none
    if ← same left[2]! right[2]! then
      return some (``ProfiledRewrite.contextual_then, 1)
    if ← same left[1]! right[1]! then
      return some (``ProfiledRewrite.contextual_else, 2)
    -- If both arms differ, only a literal condition lets us ignore the
    -- unreachable arm. The selected arm still needs its declared guard.
    let condition ← whnf left[0]!
    if condition.isAppOfArity ``Op.constBool 1 then
      let value ← whnf condition.getAppArgs[0]!
      if value.isConstOf ``Bool.true then
        return some (``ProfiledRewrite.contextual_constant_then, 1)
      if value.isConstOf ``Bool.false then
        return some (``ProfiledRewrite.contextual_constant_else, 2)
  return none

/-- Descend through ranges and matching conditional arms only when the declared
site supplies that execution context's guard. Numerical obligations remain for
solve_fp; this traversal does not manufacture conditions or rewrite a test. -/
private partial def contexts (goal : MVarId) (reverse : Bool := false) : MetaM (List MVarId) := goal.withContext do
  let target ← instantiateMVars (← goal.getType)
  unless target.isAppOfArity ``ProfiledRewrite.Contextual 8 do return [goal]
  let args := target.getAppArgs
  let lhs ← whnf args[6]!
  let rhs ← whnf args[7]!
  let left := lhs.getAppArgs
  let right := rhs.getAppArgs
  let some (ruleName, bodyIndex) ← contextPlan lhs rhs | return [goal]
  let saved ← saveState
  try
    let children ← goal.apply (← mkConstWithFreshMVarLevels ruleName)
    -- Resolve the actual site first: it supplies the inner domain after the
    -- original prefix and only in reachable iterations/selected arms.
    for child in children do
      unless ← child.isAssigned do
        try child.assumption catch _ => pure ()
    let mut remaining := []
    for child in children do
      if ← child.isAssigned then continue
      let type ← whnf (← child.getType)
      unless type.isForall do throwError "execution-context domain was not supplied"
      let (vars, body) ← child.introNP 2
      let nested ← differences body ``ProfiledRewrite.Contextual args[2]!
        (mkFVar vars[0]!) left[bodyIndex]! right[bodyIndex]! reverse
      for difference in nested do remaining := remaining ++ (← contexts difference reverse)
    return remaining
  catch _ =>
    saved.restore
    return [goal]

private def decompose (kernelField domainField contextual : Name) (goal : MVarId)
    (reverse : Bool := false) : MetaM (List MVarId) := goal.withContext do
  let target ← whnf (← goal.getType)
  let lhs := target.getAppArgs[3]!
  let rhs := target.getAppArgs[4]!
  let left ← mkAppM ``ComputeKernel.surfaceBody #[← mkAppM kernelField #[lhs]]
  let right ← mkAppM ``ComputeKernel.surfaceBody #[← mkAppM kernelField #[rhs]]
  let domain ← mkAppM domainField #[lhs]
  let children ← goal.apply (← mkConstWithFreshMVarLevels ``Spec.FloatingPoint.ofNumerical)
  for child in children do
    unless ← child.isAssigned do discard <| trivial? child
  let mut remaining := []
  for child in children do
    if ← child.isAssigned then continue
    let t ← whnf (← child.getType)
    if !t.isForall then
      remaining := remaining ++ [child]
      continue
    -- carrier, `Inhabited`, backend, `ExactInt`, domain, `Models`, state, guards
    let (vars, body) ← child.introNP 8
    let body ← domainFacts body domain (mkFVar vars[7]!)
    let (body, shapeGoals) ← splitShapes body left right
    remaining := remaining ++ shapeGoals
    let nested ← differences body contextual (mkFVar vars[2]!) (mkFVar vars[6]!) left right reverse
    for difference in nested do remaining := remaining ++ (← contexts difference reverse)
  return remaining

/-- Prove later differences first, so each numerical guard still refers to
the original program prefix. This changes proof composition order only;
source execution order, suffixes and all domain obligations are preserved. -/
syntax "split_equiv" " (" "reverse" " := " &"true" ")" : tactic

macro "equiv_decompose" " (" "reverse" " := " &"true" ")" : tactic =>
  `(tactic| split_equiv (reverse := true))

elab_rules : tactic
  | `(tactic| split_equiv (reverse := true)) => do
    let goal ← getMainGoal
    goal.withContext do
      let target ← whnf (← goal.getType)
      unless target.isAppOfArity ``Spec.FloatingPoint 5 do throwUnsupportedSyntax
      if ← same target.getAppArgs[0]! (mkConst ``ProfiledRewrite.Program) then
        liftMetaTactic fun goal => decompose ``ProfiledRewrite.Program.kernel
          ``ProfiledRewrite.Program.domain ``ProfiledRewrite.Contextual goal Bool.true
      else if ← same target.getAppArgs[0]! (mkConst ``GuardedRewrite.Program) then
        liftMetaTactic fun goal => decompose ``GuardedRewrite.Program.kernel
          ``GuardedRewrite.Program.domain ``GuardedRewrite.Contextual goal Bool.true
      else throwUnsupportedSyntax

elab_rules : tactic
  | `(tactic| split_equiv) => do
    let goal ← getMainGoal
    goal.withContext do
      let target ← whnf (← goal.getType)
      unless target.isAppOfArity ``Spec.FloatingPoint 5 do throwUnsupportedSyntax
      if ← same target.getAppArgs[0]! (mkConst ``ProfiledRewrite.Program) then
        liftMetaTactic (decompose ``ProfiledRewrite.Program.kernel
          ``ProfiledRewrite.Program.domain ``ProfiledRewrite.Contextual)
      else if ← same target.getAppArgs[0]! (mkConst ``GuardedRewrite.Program) then
        liftMetaTactic (decompose ``GuardedRewrite.Program.kernel
          ``GuardedRewrite.Program.domain ``GuardedRewrite.Contextual)
      else throwUnsupportedSyntax

end VeriTile.Triton.FP.RewriteTactics
