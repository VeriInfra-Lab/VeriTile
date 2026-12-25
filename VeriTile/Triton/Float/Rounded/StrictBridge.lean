import VeriTile.Triton.Float.Rounded.KernelPair
import VeriTile.Triton.Float.Rounded.Launch

/-! From runs with mathematical integers to `p ≡[M, R] q`.

An equivalence is proved with mathematical integers, together with
`NoOverflow` for each kernel: no integer result of the run leaves its Triton
type. The public statement in every configuration `M` follows, since a run
without overflow is the same run in every integer mode. The run of a kernel may
be computed for one rounded backend or for every backend `A` at once; a proof
of the second kind uses no rule. -/
namespace VeriTile.Bench.RoundedKernelPair
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section

theorem mapCell_id_eq {β : Type} (c : Cell β) : mapCell id c = c := by
  cases c with
  | mk d v => cases d <;> rfl

/-- The backend a kernel runs on in the rounded-real model, with mathematical
integers. -/
abbrev backend (r : Rounding) (plans : Plans) : Algebra Ext := roundedBackend r plans

instance (r : Rounding) (plans : Plans) : (backend r plans).ExactInt := ⟨rfl⟩

/-- Two kernels agree from the state `s` on the backend `A`, whose integers are
mathematical: neither overflows, both are memory safe, and both end with the
same active output cells and frame. -/
structure KernelsAgree (A : Algebra Ext) (io : ProgramIO Ext Ext) (vals : io.Inputs)
    (bounds : RegionName → Nat) (kp kq : ComputeKernel) (s : State Ext) : Prop where
  noOverflow_left : NoOverflow A kp s
  noOverflow_right : NoOverflow A kq s
  safe_left : TraceSafe A bounds kp s
  safe_right : TraceSafe A bounds kq s
  outputs : ∃ a b, FP.Structural.exec A kp s = some a ∧ FP.Structural.exec A kq s = some b ∧
    (∀ o j, io.outputMask o vals j →
      a.mem io.outputs[o].buf (io.write o vals j) = b.mem io.outputs[o].buf (io.write o vals j)) ∧
    io.Frame vals s a ∧ io.Frame vals s b

theorem KernelsAgree.symm {A : Algebra Ext} {io : ProgramIO Ext Ext} {vals : io.Inputs}
    {bounds : RegionName → Nat} {kp kq : ComputeKernel} {s : State Ext}
    (h : KernelsAgree A io vals bounds kp kq s) : KernelsAgree A io vals bounds kq kp s := by
  obtain ⟨np, nq, sp, sq, a, b, ha, hb, same, fa, fb⟩ := h
  exact ⟨nq, np, sq, sp, b, a, hb, ha, fun o j m => (same o j m).symm, fb, fa⟩

variable {io : Nat → ProgramIO Ext Ext} {admissible : (pid : Nat) → (io pid).Inputs → Prop}

/-- `p ≡[M, R] q` for two kernels, each launched as the program with id `pid`
on axis 0. `sizes` and `agree` may use that the original is a standard launch;
the initial state has the program ids of the launch. -/
theorem of_kernels (M : TritonConfig) (R : Rules) {p q : Program io admissible}
    {kp kq : ComputeKernel} (output : p.outputPrecision = q.outputPrecision)
    (hp : p.launches = fun pid _ => [KernelLaunch.at kp pid])
    (hq : q.launches = fun pid _ => [KernelLaunch.at kq pid])
    (sizes : kp.StandardSizes → kq.StandardSizes)
    (agree : ∀ (r : Rounding), AdmitsTable r → ∀ (plans : Plans) (pid : Nat) (vals : (io pid).Inputs),
      admissible pid vals → StandardInputs (io pid) vals →
      StandardLaunch (io pid) vals [KernelLaunch.at kp pid] → kp.StandardSizes →
      ∀ bounds, (io pid).InBounds bounds vals → ∀ s : State Ext, s.pids = axis0 pid →
        (io pid).InputCells vals s →
        KernelsAgree (backend r plans) (io pid) vals bounds kp kq s) :
    p ≡[M, R] q := by
  refine of_equivalent M R output fun pid => ?_
  refine Pair.equivalentFor_of_schedules _ M fun r ok plans vals adm std launch => ?_
  change StandardLaunch (io pid) vals (p.launches pid vals) at launch
  rw [congrFun (congrFun hp pid) vals] at launch
  have size : kp.StandardSizes := launch.sizes _ (List.mem_singleton.mpr rfl)
  refine ⟨?_, fun bounds inb s cells xs hxs ys hys => ?_⟩
  · intro l hl
    change l ∈ q.launches pid vals at hl
    rw [congrFun (congrFun hq pid) vals] at hl
    rw [List.mem_singleton.mp hl]
    exact sizes size
  · change Serialization (p.launches pid vals) xs at hxs
    change Serialization (q.launches pid vals) ys at hys
    rw [congrFun (congrFun hp pid) vals] at hxs
    rw [congrFun (congrFun hq pid) vals] at hys
    obtain rfl := (serialization_one_program _ _ _).mp hxs
    obtain rfl := (serialization_one_program _ _ _).mp hys
    obtain ⟨np, nq, sp, sq, a, b, ha, hb, same, fa, fb⟩ :=
      agree r ok plans pid vals adm std launch size bounds inb { s with pids := axis0 pid } rfl cells
    have one (k : ComputeKernel) (A : Algebra Ext) :
        runSchedule (runsOn [(k, { pids := axis0 pid })] A) s =
          FP.Structural.exec A k { s with pids := axis0 pid } := runSchedule_singleton _ _
    have safe (k : ComputeKernel) (h : TraceSafe (backend r plans) bounds k
        { s with pids := axis0 pid }) :
        ScheduleSafe bounds (runsOn [(k, { pids := axis0 pid })] (backend r plans)) s :=
      (scheduleSafe_singleton _ _ _).mpr h
    refine ⟨(congrArg Option.isSome (one kp _)).trans np, (congrArg Option.isSome (one kq _)).trans nq,
      safe kp sp, safe kq sq, a, b, (one kp _).trans ha, (one kq _).trans hb, ?_, fa, fb⟩
    exact fun o j m => congrArg (mapCell ((io pid).observe o j)) (same o j m)

/-- A primitive that always succeeds is a total function. -/
theorem total_of_isSome {A B C : Type} (g : A → B → Option C)
    (h : ∀ a b, (g a b).isSome = Bool.true) : ∃ f : A → B → C, ∀ a b, g a b = some (f a b) :=
  ⟨fun a b => (g a b).get (h a b), fun a b => (Option.some_get (h a b)).symm⟩

/-- Closes `∃ f, ∀ a b, primitive a b = some (f a b)` for a rounded-real backend. -/
macro "rounded_total" : tactic => `(tactic| (
  refine RoundedKernelPair.total_of_isSome _ (fun a b => ?_)
  simp [RoundedKernelPair.backend, RoundedExt.roundedBackend, FP.ScalarReduction.algebra, RoundedExt.algebraOf,
    RoundedExt.dotSpec, RoundedExt.floatOf, RoundedExt.format]))

#axiomsClean of_kernels
end
end VeriTile.Bench.RoundedKernelPair
