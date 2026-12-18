import VeriTile.Triton.Float.Rounded.StrictBridge

/-! Transfer complete schedule equivalence to the public rounded-real pair.
Every launch is serialized in arbitrary order independently on each side.
The hypothesis is about the real Structural invocations, not an assumed
commutation of CTAs or a replacement kernel. -/
namespace VeriTile.Bench.RoundedKernelPair
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

variable {io : ProgramIO Ext Ext} {admissible : io.Inputs → Prop}

/-- Compare the actual invocations in *both* independently chosen
serializations. The strict proof includes trace safety, success, typed
observations and the exterior frame; it may depend on a universally
satisfied property of the interpreter. -/
theorem of_strict_launches_on (rules : Spec.Assumptions FP.GuardedFragment)
    (p q : Program io admissible) (output : p.outputPrecision = q.outputPrecision)
    (good : Algebra Ext → Prop) (rounded : ∀ r plans, good (backend r plans))
    (h : ∀ M : Algebra Ext, good M → ∀ allowed : io.Inputs → Prop,
      ∀ (xs ys : io.Inputs → List (ComputeKernel × LaunchProgram)),
      (∀ vals, Serialization (p.launches vals) (xs vals)) →
      (∀ vals, Serialization (q.launches vals) (ys vals)) →
      ProgramIO.Implementation.Equivalent
        ({ schedule := fun vals => runsOn (xs vals) M, observe := fun _ _ => id } :
          ProgramIO.Implementation io (fun v => admissible v ∧ allowed v) .exactCells)
        ({ schedule := fun vals => runsOn (ys vals) M, observe := fun _ _ => id } :
          ProgramIO.Implementation io (fun v => admissible v ∧ allowed v) .exactCells)) :
    p ≡[rules] q := by
  classical
  refine (equiv_iff rules p q).mpr ⟨output, Or.inr ?_⟩
  intro r _ plans vals adm std bounds inb s cells xs hxs ys hys
  let listed (k : List KernelLaunch) := k.flatMap fun l => l.programs.map fun g => (l.kernel, g)
  let chooseOrder (P : Program io admissible) (order : List (ComputeKernel × LaunchProgram))
      (v : io.Inputs) := if v = vals then order else listed (P.launches v)
  have serial (P : Program io admissible) (order : List (ComputeKernel × LaunchProgram))
      (hs : Serialization (P.launches vals) order) :
      ∀ v, Serialization (P.launches v) (chooseOrder P order v) := by
    intro v
    by_cases hv : v = vals
    · subst v; simpa [chooseOrder] using hs
    · simpa [chooseOrder, hv, listed] using Serialization.listed (P.launches v)
  have proof := h (backend r plans) (rounded r plans) (StandardInputs io)
    (chooseOrder p xs) (chooseOrder q ys) (serial p xs hxs) (serial q ys hys)
  obtain ⟨sp, sq, a, b, ha, hb, same, fa, fb⟩ :=
    proof vals ⟨adm, std⟩ bounds inb s cells
  have hsx : chooseOrder p xs vals = xs := by simp [chooseOrder]
  have hsy : chooseOrder q ys vals = ys := by simp [chooseOrder]
  change ScheduleSafe bounds (runsOn (chooseOrder p xs vals) (backend r plans)) s at sp
  change ScheduleSafe bounds (runsOn (chooseOrder q ys vals) (backend r plans)) s at sq
  change runSchedule (runsOn (chooseOrder p xs vals) (backend r plans)) s = some a at ha
  change runSchedule (runsOn (chooseOrder q ys vals) (backend r plans)) s = some b at hb
  rw [hsx, ← runs_eq_runsOn] at sp ha
  rw [hsy, ← runs_eq_runsOn] at sq hb
  refine ⟨sp, sq, a, b, ha, hb, fun o j active => ?_, fa, fb⟩
  have cell : mapCell id (a.mem io.outputs[o].buf (io.write o vals j)) =
      mapCell id (b.mem io.outputs[o].buf (io.write o vals j)) := same o j active
  rw [mapCell_id_eq, mapCell_id_eq] at cell
  exact congrArg (mapCell (io.observe o j)) cell

/-- All-backend version of the full-serialization bridge. -/
theorem of_strict_launches (rules : Spec.Assumptions FP.GuardedFragment)
    (p q : Program io admissible) (output : p.outputPrecision = q.outputPrecision)
    (h : ∀ M : Algebra Ext, ∀ allowed : io.Inputs → Prop,
      ∀ (xs ys : io.Inputs → List (ComputeKernel × LaunchProgram)),
      (∀ vals, Serialization (p.launches vals) (xs vals)) →
      (∀ vals, Serialization (q.launches vals) (ys vals)) →
      ProgramIO.Implementation.Equivalent
        ({ schedule := fun vals => runsOn (xs vals) M, observe := fun _ _ => id } :
          ProgramIO.Implementation io (fun v => admissible v ∧ allowed v) .exactCells)
        ({ schedule := fun vals => runsOn (ys vals) M, observe := fun _ _ => id } :
          ProgramIO.Implementation io (fun v => admissible v ∧ allowed v) .exactCells)) :
    p ≡[rules] q :=
  of_strict_launches_on rules p q output (fun _ => True) (fun _ _ => trivial) fun M _ => h M

/-- A one-program launch can carry arbitrary runtime registers, program
IDs and grid sizes. Its serialization is unique even when it is not
`KernelLaunch.single`. -/
theorem serialization_one_program (k : ComputeKernel) (g : LaunchProgram)
    (order : List (ComputeKernel × LaunchProgram)) :
    Serialization [⟨k, [g]⟩] order ↔ order = [(k,g)] := by
  rw [serialization_launch]
  constructor
  · rintro ⟨ps, perm, rfl⟩
    rw [List.perm_singleton.mp perm]
    rfl
  · rintro rfl
    exact ⟨[g], List.Perm.refl _, rfl⟩

/-- Deterministic single-program specialization, retaining all invocation data. -/
theorem of_one_program_on (rules : Spec.Assumptions FP.GuardedFragment)
    (p q : Program io admissible) (output : p.outputPrecision = q.outputPrecision)
    {kp kq : ComputeKernel} {gp gq : LaunchProgram}
    (hp : p.launches = fun _ => [⟨kp,[gp]⟩])
    (hq : q.launches = fun _ => [⟨kq,[gq]⟩])
    (good : Algebra Ext → Prop) (rounded : ∀ r plans, good (backend r plans))
    (h : ∀ M : Algebra Ext, good M → ∀ allowed : io.Inputs → Prop,
      ProgramIO.Implementation.Equivalent
        ({ schedule := fun _ => [gp.on kp M], observe := fun _ _ => id } :
          ProgramIO.Implementation io (fun v => admissible v ∧ allowed v) .exactCells)
        ({ schedule := fun _ => [gq.on kq M], observe := fun _ _ => id } :
          ProgramIO.Implementation io (fun v => admissible v ∧ allowed v) .exactCells)) :
    p ≡[rules] q := by
  apply of_strict_launches_on rules p q output good rounded
  intro M hg allowed xs ys hxs hys
  have hx : xs = fun _ => [(kp,gp)] := funext fun vals =>
    (serialization_one_program kp gp _).mp (by simpa only [hp] using hxs vals)
  have hy : ys = fun _ => [(kq,gq)] := funext fun vals =>
    (serialization_one_program kq gq _).mp (by simpa only [hq] using hys vals)
  subst xs ys
  exact h M hg allowed

theorem of_one_program (rules : Spec.Assumptions FP.GuardedFragment)
    (p q : Program io admissible) (output : p.outputPrecision = q.outputPrecision)
    {kp kq : ComputeKernel} {gp gq : LaunchProgram}
    (hp : p.launches = fun _ => [⟨kp,[gp]⟩])
    (hq : q.launches = fun _ => [⟨kq,[gq]⟩])
    (h : ∀ M : Algebra Ext, ∀ allowed : io.Inputs → Prop,
      ProgramIO.Implementation.Equivalent
        ({ schedule := fun _ => [gp.on kp M], observe := fun _ _ => id } :
          ProgramIO.Implementation io (fun v => admissible v ∧ allowed v) .exactCells)
        ({ schedule := fun _ => [gq.on kq M], observe := fun _ _ => id } :
          ProgramIO.Implementation io (fun v => admissible v ∧ allowed v) .exactCells)) :
    p ≡[rules] q :=
  of_one_program_on rules p q output hp hq (fun _ => True) (fun _ _ => trivial) fun M _ => h M

#axiomsClean of_one_program_on
#axiomsClean of_one_program
#axiomsClean of_strict_launches_on
#axiomsClean of_strict_launches
end
end VeriTile.Bench.RoundedKernelPair
