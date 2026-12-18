import VeriTile.Triton.Float.Rounded.KernelPair
import VeriTile.Triton.Float.Rounded.SingleLaunch

/-! A strict proof covers every backend and every input: the two kernels store
identical cells whatever the primitives compute. Such a proof applies in
particular to every rounded-real backend, so it proves the public statement
in the rounded-real reading without using any rule. -/
namespace VeriTile.Bench.RoundedKernelPair
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt VeriTile.Bench.SingleLaunch
open scoped VeriTile.Spec
noncomputable section

theorem mapCell_id_eq {β : Type} (c : Cell β) : mapCell id c = c := by
  cases c with
  | mk d v => cases d <;> rfl

variable {io : ProgramIO Ext Ext} {admissible : io.Inputs → Prop}

/-- The backend a kernel runs on in the rounded-real model. -/
abbrev backend (r : Rounding) (plans : Plans) : Algebra Ext :=
  FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

/-- A strict proof that needs a property of the backend (for instance that a
primitive is supported) proves the public statement once every rounded-real
backend has that property. -/
theorem of_strict_on (rules : Spec.Assumptions FP.GuardedFragment) (p q : Program io admissible)
    {kp kq : ComputeKernel} (output : p.outputPrecision = q.outputPrecision)
    (hp : p.launches = fun _ => [KernelLaunch.single kp])
    (hq : q.launches = fun _ => [KernelLaunch.single kq]) (good : Algebra Ext → Prop)
    (rounded : ∀ r plans, good (backend r plans))
    (h : ∀ M : Algebra Ext, good M → ∀ allowed : io.Inputs → Prop,
      ProgramIO.Implementation.Equivalent (single kp M fun v => admissible v ∧ allowed v)
        (single kq M fun v => admissible v ∧ allowed v)) :
    p ≡[rules] q := by
  refine (equiv_iff rules p q).mpr ⟨output, Or.inr ?_⟩
  refine Pair.equivalentFor_of_single _ kp kq (fun v => congrFun hp v) (fun v => congrFun hq v) ?_
  intro r _ plans vals adm std bounds inb s cells
  obtain ⟨sp, sq, a, b, ha, hb, out, fa, fb⟩ :=
    h (backend r plans) (rounded r plans) (StandardInputs io) vals ⟨adm, std⟩ bounds inb s cells
  refine ⟨sp, sq, a, b, ha, hb, fun o j m => ?_, fa, fb⟩
  have cell : mapCell id (a.mem io.outputs[o].buf (io.write o vals j)) =
      mapCell id (b.mem io.outputs[o].buf (io.write o vals j)) := out o j m
  rw [mapCell_id_eq, mapCell_id_eq] at cell
  exact congrArg (mapCell (io.observe o j)) cell

/-- A strict proof (all backends, all allowed inputs, no rule) proves the
public statement. -/
theorem of_strict (rules : Spec.Assumptions FP.GuardedFragment) (p q : Program io admissible)
    {kp kq : ComputeKernel} (output : p.outputPrecision = q.outputPrecision)
    (hp : p.launches = fun _ => [KernelLaunch.single kp])
    (hq : q.launches = fun _ => [KernelLaunch.single kq])
    (h : ∀ (M : Algebra Ext) (allowed : io.Inputs → Prop),
      ProgramIO.Implementation.Equivalent (single kp M fun v => admissible v ∧ allowed v)
        (single kq M fun v => admissible v ∧ allowed v)) :
    p ≡[rules] q :=
  of_strict_on rules p q output hp hq (fun _ => True) (fun _ _ => trivial) fun M _ => h M

/-- A primitive that always succeeds is a total function. -/
theorem total_of_isSome {A B C : Type} (g : A → B → Option C)
    (h : ∀ a b, (g a b).isSome = Bool.true) : ∃ f : A → B → C, ∀ a b, g a b = some (f a b) :=
  ⟨fun a b => (g a b).get (h a b), fun a b => (Option.some_get (h a b)).symm⟩

#axiomsClean of_strict_on

/-- Closes `∃ f, ∀ a b, primitive a b = some (f a b)` for a rounded-real backend. -/
macro "rounded_total" : tactic => `(tactic| (
  refine RoundedKernelPair.total_of_isSome _ (fun a b => ?_)
  simp [RoundedKernelPair.backend, FP.ScalarReduction.algebra, RoundedExt.algebraOf,
    RoundedExt.dotSpec, RoundedExt.floatOf, RoundedExt.format]))
#axiomsClean of_strict
end
end VeriTile.Bench.RoundedKernelPair
