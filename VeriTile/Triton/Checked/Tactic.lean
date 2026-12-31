import VeriTile.Triton.Checked.Command
import VeriTile.Triton.Checked.Short
import VeriTile.Triton.DSL
import Mathlib.Tactic.IntervalCases

/-
Proofs about the constants for which Triton compiles a kernel.

`triton_formula` puts the formula of the kernel in the place of `Accepts foo.typed (foo.consts …)`,
as a statement about the arguments of `foo`. `triton_check` also closes the goal if
linear arithmetic can do it.
-/

open Lean Meta Elab Tactic

namespace VeriTile.Triton.DSL.Checked

theorem Env.const_of {R} (cs : List (Const R)) (ds i) : (Env.of cs ds).const (.num .anonymous i) = cs.getD i (.int 0) := rfl
theorem Env.dtype_of {R} (cs : List (Const R)) (ds i) : (Env.of cs ds).dtype (.num .anonymous i) = ds.getD i .fp32 := rfl

section
variable {R : Type} [Field R] [LinearOrder R]

theorem Env.const_iteration (v : Env R) (r j k i) : (v.iteration r j k).const (.num .anonymous i) = v.const (.num .anonymous i) := by
  simp [Env.iteration, Env.bind, indexName]
theorem Env.dtype_iteration (v : Env R) (r j k p) : (v.iteration r j k).dtype p = v.dtype p := rfl
theorem Env.index_iteration (v : Env R) (r j k i) : (v.iteration r j k).const (.num (.num .anonymous 0) i) =
    if i = 2 * j + 1 then .int (indexAt v r (k - 1)) else if i = 2 * j then .int (indexAt v r k) else v.const (.num (.num .anonymous 0) i) := by
  simp [Env.iteration, Env.bind, indexName]
end

/-- The fraction of a float literal. Lean's kernel computes it. -/
dsimproc fractionValue (fraction _) := fun e => do
  if e.hasFVar then return .continue
  let part (projection : Name) : MetaM (Option Int) := do
    let value ← ofExceptKernelException (Kernel.whnf (← getEnv) (← getLCtx) (mkApp3 (mkConst projection [.zero, .zero]) (mkConst ``Int) (mkConst ``Nat) e))
    let number (e : Expr) : MetaM (Option Nat) := do
      return (← ofExceptKernelException (Kernel.whnf (← getEnv) (← getLCtx) e)).rawNatLit?
    match value.getAppFn.constName?, value.getAppArgs with
    | some ``Int.ofNat, #[n] => return (← number n).map Int.ofNat
    | some ``Int.negSucc, #[n] => return (← number n).map Int.negSucc
    | _, _ => return (← number value).map Int.ofNat
  let (some a, some b) := (← part ``Prod.fst, ← part ``Prod.snd) | return .continue
  return .done (← mkAppM ``Prod.mk #[toExpr a, toExpr b.toNat])

/-- The block sizes that Triton takes. -/
theorem eq_two_pow_log2 (n : ℕ) : ((n : ℤ) = 2 ^ n.log2) ↔ n.isPowerOfTwo := by
  constructor
  · intro h; exact ⟨n.log2, by exact_mod_cast h⟩
  · rintro ⟨k, rfl⟩; rw [Nat.log2_two_pow]; push_cast; rfl

private unsafe def formulaUnsafe (k : Expr) : TermElabM (Option Form) :=
  evalExpr (Option Form) (mkApp (mkConst ``Option [.zero]) (mkConst ``Form)) (mkApp2 (mkConst ``formula) (mkConst ``Mode.triton) k)
@[implemented_by formulaUnsafe] private opaque formulaOf (k : Expr) : TermElabM (Option Form)

/-- The formula of the kernel, as a term without `k`. -/
elab "formula% " k:term : term => do
  let k ← instantiateMVars (← Term.elabTermEnsuringType k (mkConst ``Kernel))
  let some φ ← formulaOf k | throwError "the loops of the kernel do not come to rest, or its tables get too large"
  return toExpr φ

/-- The kernel and the constants of the first `Accepts` in the goal. -/
private def accepts? (goal : Expr) : Option (Expr × Expr) :=
  (goal.find? fun e => e.isAppOfArity ``Accepts 5).map fun e => (e.getAppArgs[3]!, e.getAppArgs[4]!)

syntax "triton_formula" : tactic

elab_rules : tactic
  | `(tactic| triton_formula) => withMainContext do
      let some (k, v) := accepts? (← instantiateMVars (← getMainTarget)) | throwError "the goal has no `Accepts`"
      let unfolds ← [k, v].filterMapM fun e => do
        let some n := e.getAppFn.constName? | return none
        return some (mkCIdent n)
      let unfolds : Array Term := unfolds.toArray.map fun (n : Ident) => ⟨n.raw⟩
      let k ← Term.exprToSyntax k
      evalTactic (← `(tactic| rw [accepts_iff (k := $k) (φ := formula% $k) (by decide +kernel) (by
        simp [Kernel.Fits, List.zipIdx, Eval.constInt, Env.const_of, $[$unfolds:term],*])]))
      evalTactic (← `(tactic| simp [Form.Holds, Condition.Is, Eval.int, Eval.real, Eval.string, Eval.constInt, Eval.constReal,
        Eval.intOp, Eval.realOp, Eval.notOf, Eval.compareOf, Eval.holds, PyExpr.kind, PyInt.expr, Types.StaticRange.count,
        Env.const_of, Env.dtype_of, Env.const_iteration, Env.dtype_iteration, Env.index_iteration, indexAt, ofBits, fractionValue, eq_two_pow_log2, $[$unfolds:term],*]))

private def literals (e : Expr) : List Nat :=
  (e.find? fun e => e.isAppOfArity ``LT.lt 4 && (e.appArg!.nat?.any fun n => 0 < n && n ≤ 4096)).toList.filterMap (·.appArg!.nat?)

/-- Each `∀ k : ℕ, …` of the context, for the numbers that matter: 0, the variables, and one less. -/
elab "instances_of_loops" : tactic => withMainContext do
  let nat := mkConst ``Nat
  let mut numbers := #[mkNatLit 0]
  let mut loops := #[]
  -- The last index of a loop with a count from the text.
  for d in ← getLCtx do
    unless d.isImplementationDetail do
      for n in literals (← instantiateMVars d.type) do numbers := numbers.push (mkNatLit (n - 1))
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let type ← instantiateMVars d.type
    if type.isConstOf ``Nat then numbers := numbers ++ #[d.toExpr, ← mkAppM ``HSub.hSub #[d.toExpr, mkNatLit 1]]
    else if type.isForall && type.bindingDomain! == nat then loops := loops.push d.toExpr
  let mut goal ← getMainGoal
  for loop in loops do
    for n in numbers do
      let proof := (mkApp loop n).headBeta
      let (_, next) ← (← goal.assert `instance_ (← inferType proof) proof).intro1P
      goal := next
  replaceMainGoal [goal]

macro "triton_check" : tactic => `(tactic| (
  triton_formula
  try first
    | omega
    | (constructor <;> intros <;> first
        | (instances_of_loops; omega)
        | (rename_i k hk; interval_cases k <;> omega))
    | (intros; instances_of_loops; omega)
    | (intros; have := Nat.pos_of_isPowerOfTwo ‹_›; omega)
    | grind [Nat.pos_of_isPowerOfTwo]))

end VeriTile.Triton.DSL.Checked
