import VeriTile.Triton.Float.Rounded.Core

/-! Each side of a pair as a list of kernel launches, and what it means for
two sides to be equivalent or inequivalent in the rounded-real model. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural FP.Guarded FP.ScalarArithmetic
open Classical
noncomputable section
/-! ### Launch schedules

Each side of a pair is a list of kernel launches computed from the inputs.
Launches run in order; the programs of one launch run in no fixed order, so
every statement quantifies over the serializations the hardware may choose.
A program carries its own runtime register arguments, program ids and grid
sizes. The numerical backend is the one thing a launch does not choose: it is
fixed by the rounding and the accumulation plans. -/

/-- One program of a kernel launch: everything an `Invocation` carries except
the numerical backend. -/
structure LaunchProgram where
  arguments : List (RegisterBinding Ext) := []
  clearRegisters : Bool := false
  pids : Nat → Nat
  setPids : Nat → Bool := fun _ => true
  numPids : Option (Nat → Nat) := none

/-- One kernel launch: a kernel and its programs, which run in no fixed order. -/
structure KernelLaunch where
  kernel : ComputeKernel
  programs : List LaunchProgram

/-- A launch of one program whose program ids are all `0`. -/
def KernelLaunch.single (kernel : ComputeKernel) : KernelLaunch :=
  ⟨kernel, [{ pids := fun _ => 0 }]⟩

/-- A program of `kernel` run on the backend of rounding `r` and plans `plans`. -/
def LaunchProgram.invocation (g : LaunchProgram) (kernel : ComputeKernel) (r : Rounding)
    (plans : Plans) : Invocation Ext :=
  { kernel := kernel, backend := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums,
    arguments := g.arguments, clearRegisters := g.clearRegisters, pids := g.pids,
    setPids := g.setPids, numPids := g.numPids }

/-- The program of `KernelLaunch.single kernel`, run on the backend of `r` and `plans`. -/
def job (kernel : ComputeKernel) (r : Rounding) (plans : Plans) : Invocation Ext :=
  { kernel := kernel, backend := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums,
    pids := fun _ => 0 }

/-- `order` is one order in which the hardware may run `launches`: the
launches in sequence, the programs of each launch in any order. -/
inductive Serialization : List KernelLaunch → List (ComputeKernel × LaunchProgram) → Prop
  | nil : Serialization [] []
  | cons {launch : KernelLaunch} {rest : List KernelLaunch} {programs : List LaunchProgram}
      {tail : List (ComputeKernel × LaunchProgram)} :
      programs.Perm launch.programs → Serialization rest tail →
      Serialization (launch :: rest) (programs.map (fun g => (launch.kernel, g)) ++ tail)

/-- The invocations of a serialization on the backend of `r` and `plans`. -/
def runs (order : List (ComputeKernel × LaunchProgram)) (r : Rounding) (plans : Plans) :
    List (Invocation Ext) :=
  order.map fun x => x.2.invocation x.1 r plans

/-- A program of `kernel` run on an arbitrary backend `M`. -/
def LaunchProgram.on (g : LaunchProgram) (kernel : ComputeKernel) (M : Algebra Ext) : Invocation Ext :=
  { kernel := kernel, backend := M, arguments := g.arguments, clearRegisters := g.clearRegisters,
    pids := g.pids, setPids := g.setPids, numPids := g.numPids }

/-- The invocations of a serialization on an arbitrary backend `M`. -/
def runsOn (order : List (ComputeKernel × LaunchProgram)) (M : Algebra Ext) : List (Invocation Ext) :=
  order.map fun x => x.2.on x.1 M

/-- `runs` is `runsOn` at the backend of a rounding and its plans. -/
theorem runs_eq_runsOn (order : List (ComputeKernel × LaunchProgram)) (r : Rounding) (plans : Plans) :
    runs order r plans = runsOn order (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) := rfl

/-- Every schedule can be run in the order in which its programs are listed. -/
theorem Serialization.listed (launches : List KernelLaunch) :
    Serialization launches (launches.flatMap fun l => l.programs.map fun g => (l.kernel, g)) := by
  induction launches with
  | nil => exact .nil
  | cons l rest ih => rw [List.flatMap_cons]; exact .cons (List.Perm.refl _) ih

/-- A schedule of one single-program launch has exactly one serialization. -/
theorem serialization_single (kernel : ComputeKernel) (order : List (ComputeKernel × LaunchProgram)) :
    Serialization [KernelLaunch.single kernel] order ↔ order = [(kernel, { pids := fun _ => 0 })] := by
  constructor
  · intro h
    cases h with
    | cons hp hr =>
      cases hr
      rw [List.perm_singleton.mp hp]
      rfl
  · rintro rfl
    exact .cons (List.Perm.refl _) .nil

theorem runs_single (kernel : ComputeKernel) (r : Rounding) (plans : Plans) :
    runs [(kernel, { pids := fun _ => 0 })] r plans = [job kernel r plans] := rfl

/-! #### Serializations and their runs -/

theorem serialization_nil_iff (order : List (ComputeKernel × LaunchProgram)) :
    Serialization [] order ↔ order = [] := by
  constructor
  · intro h; cases h; rfl
  · rintro rfl; exact .nil

theorem serialization_cons_iff (launch : KernelLaunch) (rest : List KernelLaunch)
    (order : List (ComputeKernel × LaunchProgram)) :
    Serialization (launch :: rest) order ↔
      ∃ (programs : List LaunchProgram) (tail : List (ComputeKernel × LaunchProgram)),
        programs.Perm launch.programs ∧ Serialization rest tail ∧
        order = programs.map (fun g => (launch.kernel, g)) ++ tail := by
  constructor
  · intro h
    cases h with
    | cons hp hr => exact ⟨_, _, hp, hr, rfl⟩
  · rintro ⟨programs, tail, hp, hr, rfl⟩
    exact .cons hp hr

/-- The serializations of one launch are the permutations of its programs. -/
theorem serialization_launch (launch : KernelLaunch) (order : List (ComputeKernel × LaunchProgram)) :
    Serialization [launch] order ↔
      ∃ programs : List LaunchProgram, programs.Perm launch.programs ∧
        order = programs.map (fun g => (launch.kernel, g)) := by
  rw [serialization_cons_iff]
  constructor
  · rintro ⟨programs, tail, hp, hr, rfl⟩
    rw [serialization_nil_iff] at hr
    subst hr
    exact ⟨programs, hp, List.append_nil _⟩
  · rintro ⟨programs, hp, rfl⟩
    exact ⟨programs, [], hp, .nil, (List.append_nil _).symm⟩

/-- Serializations of consecutive launch lists concatenate. -/
theorem Serialization.append {xs ys : List KernelLaunch} {ox oy : List (ComputeKernel × LaunchProgram)}
    (hx : Serialization xs ox) (hy : Serialization ys oy) : Serialization (xs ++ ys) (ox ++ oy) := by
  induction hx with
  | nil => exact hy
  | cons hp _ ih => rw [List.cons_append, List.append_assoc]; exact .cons hp ih

theorem runs_append (xs ys : List (ComputeKernel × LaunchProgram)) (r : Rounding) (plans : Plans) :
    runs (xs ++ ys) r plans = runs xs r plans ++ runs ys r plans := List.map_append ..

theorem runSchedule_runs_append (xs ys : List (ComputeKernel × LaunchProgram)) (r : Rounding)
    (plans : Plans) (s : State Ext) :
    runSchedule (runs (xs ++ ys) r plans) s =
      (runSchedule (runs xs r plans) s).bind (runSchedule (runs ys r plans)) := by
  rw [runs_append, runSchedule_append]

/-! ### Smoke test: a two-program launch has exactly its two orders -/

example (k : ComputeKernel) (g₀ g₁ : LaunchProgram) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [⟨k, [g₀, g₁]⟩] order) :
    order = [(k, g₀), (k, g₁)] ∨ order = [(k, g₁), (k, g₀)] := by
  obtain ⟨programs, hp, rfl⟩ := (serialization_launch _ _).mp h
  match programs, hp.length_eq with
  | [a, b], _ =>
    have ha : a ∈ [g₀, g₁] := hp.subset (by simp)
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · have hb : List.Perm [b] [g₁] := (List.perm_cons a).mp hp
      rw [List.perm_singleton.mp hb]
      exact Or.inl rfl
    · have hb : List.Perm [b] [g₀] := (List.perm_cons a).mp (hp.trans (List.Perm.swap a g₀ []))
      rw [List.perm_singleton.mp hb]
      exact Or.inr rfl

/-- A grid of two programs of one kernel, with a runtime scalar argument `n`
and the grid size bound per program, as a TritonBench-style launch. -/
example (k : ComputeKernel) (n : Values Ext .nat []) : KernelLaunch :=
  ⟨k, (List.range 2).map fun pid =>
    { arguments := [⟨"n", .nat, [], n⟩], pids := fun ax => if ax = 0 then pid else 0,
      numPids := some fun ax => if ax = 0 then 2 else 1 }⟩

/-! ### Pairs -/

/-- Two lists of launches over the task's public IO, computed from its inputs.

Modelling assumption (shared accumulation plans): `EquivalentFor` and
`InequivalentFor` run both sides with one rounding and one `Plans`, so a sum,
matrix product or scan of a given length is accumulated in the same order in
the original and in the candidate. Triton does not guarantee this across two
compiled kernels; it holds in practice for reductions of the same shape and
launch configuration, and it was observed on the GPU (`ben_mask_add_vs_fill`,
0 differing output bits). Without it, almost every pair with a reduction on
both sides would be inequivalent through the accumulation order alone, which
says nothing about the change between the kernels. -/
structure Pair where
  io : ProgramIO Ext Ext
  admissible : io.Inputs → Prop
  original : io.Inputs → List KernelLaunch
  candidate : io.Inputs → List KernelLaunch

/-- The standard input bound used by every statement: `2^15`. It does not
exceed the largest safe magnitude of fp16, so it applies whatever floating
format the inputs are stored in, and it leaves ample headroom below the fp32
range for products and long sums. -/
def standardBound : ℝ := (2 : ℝ) ^ (15 : ℤ)

/-- A finite value within the standard bound. -/
def Bounded (x : Ext) : Prop := ∃ y : ℝ, x = .fin y ∧ |y| ≤ standardBound

/-- Floating values must be bounded; integer, boolean and pointer values are unrestricted. -/
def BoundedValue : (d : TileDType) → Value Ext d → Prop
  | .real, v | .fp32, v | .fp16, v | .bf16, v | .f8e4, v | .f8e5, v => Bounded v
  | _, _ => True

/-- Every active floating input element is finite and within the standard bound. -/
def StandardInputs (io : ProgramIO Ext Ext) (vals : io.Inputs) : Prop :=
  ∀ i j, io.inputMask i vals j → BoundedValue (io.inputs[i]).dtype (vals i j)

def outputCell (io : ProgramIO Ext Ext) (vals : io.Inputs)
    (o : Fin io.outputs.length) (j : TileIndex (io.outputs[o]).shape) (s : State Ext) : Cell Ext :=
  mapCell (io.observe o j) (s.mem io.outputs[o].buf (io.write o vals j))

/-- The two sides agree for every rounding accepted by `ok`: on admissible
inputs within the standard bound, in every order the hardware may run the
programs of each side, both sides are memory safe, both run, the observed
outputs coincide and nothing outside the outputs changes. In particular each
side's outputs do not depend on the order. -/
def Pair.EquivalentFor (P : Pair) (ok : Rounding → Prop) : Prop :=
  ∀ (r : Rounding), ok r → ∀ (plans : Plans) (vals : P.io.Inputs), P.admissible vals →
    StandardInputs P.io vals →
    ∀ bounds, P.io.InBounds bounds vals → ∀ s, P.io.InputCells vals s →
    ∀ xs, Serialization (P.original vals) xs → ∀ ys, Serialization (P.candidate vals) ys →
      ScheduleSafe bounds (runs xs r plans) s ∧
      ScheduleSafe bounds (runs ys r plans) s ∧
      ∃ a b, runSchedule (runs xs r plans) s = some a ∧
        runSchedule (runs ys r plans) s = some b ∧
        (∀ o j, P.io.outputMask o vals j → outputCell P.io vals o j a = outputCell P.io vals o j b) ∧
        P.io.Frame vals s a ∧ P.io.Frame vals s b

/-- A counterexample inside some rounding accepted by `ok`: an admissible
input within the standard bound and an order in which the original runs
safely to some result, such that in every order the candidate runs safely
and some observed output cell differs from that result. The candidate may not
reproduce the original's result in any order, so a pair whose sides are the
same is never inequivalent, even when its outputs depend on the order. -/
def Pair.InequivalentFor (P : Pair) (ok : Rounding → Prop) : Prop :=
  ∃ (r : Rounding), ok r ∧ ∃ (plans : Plans) (vals : P.io.Inputs),
    P.admissible vals ∧ StandardInputs P.io vals ∧
    ∃ bounds s, P.io.InBounds bounds vals ∧ P.io.InputCells vals s ∧
    ∃ xs, Serialization (P.original vals) xs ∧ ScheduleSafe bounds (runs xs r plans) s ∧
    ∃ a, runSchedule (runs xs r plans) s = some a ∧
    ∀ ys, Serialization (P.candidate vals) ys →
      ScheduleSafe bounds (runs ys r plans) s ∧
      ∃ b, runSchedule (runs ys r plans) s = some b ∧
      ∃ o j, P.io.outputMask o vals j ∧ outputCell P.io vals o j a ≠ outputCell P.io vals o j b

theorem Pair.exclusiveFor (P : Pair) {ok : Rounding → Prop} (h : P.InequivalentFor ok) :
    ¬ P.EquivalentFor ok := by
  intro eqv
  obtain ⟨r, admits, plans, vals, adm, std, bounds, s, inb, cells, xs, hxs, -, a, ha, rest⟩ := h
  have hys := Serialization.listed (P.candidate vals)
  obtain ⟨-, b, hb, o, j, mask, ne⟩ := rest _ hys
  obtain ⟨-, -, a', b', ha', hb', same, -, -⟩ :=
    eqv r admits plans vals adm std bounds inb s cells xs hxs _ hys
  rw [ha] at ha'; rw [hb] at hb'
  cases ha'; cases hb'
  exact ne (same o j mask)

/-- Equivalence under the whole rule table. -/
def Pair.Equivalent (P : Pair) : Prop := P.EquivalentFor AdmitsTable

/-- Inequivalence under the whole rule table. -/
def Pair.Inequivalent (P : Pair) : Prop := P.InequivalentFor AdmitsTable

theorem Pair.exclusive (P : Pair) (h : P.Inequivalent) : ¬ P.Equivalent := P.exclusiveFor h

/-! ### Pairs of single-program launches

When each side is one single-program launch of a fixed kernel, the order is
unique and the statements reduce to one run of each kernel. -/

theorem Pair.equivalentFor_of_single (P : Pair) {ok : Rounding → Prop} (k₁ k₂ : ComputeKernel)
    (h₁ : ∀ v, P.original v = [KernelLaunch.single k₁])
    (h₂ : ∀ v, P.candidate v = [KernelLaunch.single k₂])
    (h : ∀ (r : Rounding), ok r → ∀ (plans : Plans) (vals : P.io.Inputs), P.admissible vals →
      StandardInputs P.io vals →
      ∀ bounds, P.io.InBounds bounds vals → ∀ s, P.io.InputCells vals s →
        ScheduleSafe bounds [job k₁ r plans] s ∧
        ScheduleSafe bounds [job k₂ r plans] s ∧
        ∃ a b, runSchedule [job k₁ r plans] s = some a ∧
          runSchedule [job k₂ r plans] s = some b ∧
          (∀ o j, P.io.outputMask o vals j → outputCell P.io vals o j a = outputCell P.io vals o j b) ∧
          P.io.Frame vals s a ∧ P.io.Frame vals s b) :
    P.EquivalentFor ok := by
  intro r okr plans vals adm std bounds inb s cells xs hxs ys hys
  rw [h₁, serialization_single] at hxs
  rw [h₂, serialization_single] at hys
  subst hxs hys
  exact h r okr plans vals adm std bounds inb s cells

theorem Pair.inequivalentFor_of_single (P : Pair) {ok : Rounding → Prop} (k₁ k₂ : ComputeKernel)
    (h₁ : ∀ v, P.original v = [KernelLaunch.single k₁])
    (h₂ : ∀ v, P.candidate v = [KernelLaunch.single k₂])
    (h : ∃ (r : Rounding), ok r ∧ ∃ (plans : Plans) (vals : P.io.Inputs),
      P.admissible vals ∧ StandardInputs P.io vals ∧
      ∃ bounds s a b, P.io.InBounds bounds vals ∧ P.io.InputCells vals s ∧
        ScheduleSafe bounds [job k₁ r plans] s ∧
        ScheduleSafe bounds [job k₂ r plans] s ∧
        runSchedule [job k₁ r plans] s = some a ∧
        runSchedule [job k₂ r plans] s = some b ∧
        ∃ o j, P.io.outputMask o vals j ∧ outputCell P.io vals o j a ≠ outputCell P.io vals o j b) :
    P.InequivalentFor ok := by
  obtain ⟨r, okr, plans, vals, adm, std, bounds, s, a, b, inb, cells, sa, sb, ha, hb, o, j, mask, ne⟩ := h
  refine ⟨r, okr, plans, vals, adm, std, bounds, s, inb, cells, [(k₁, { pids := fun _ => 0 })],
    (h₁ vals ▸ (serialization_single k₁ _).mpr rfl), sa, a, ha, ?_⟩
  intro ys hys
  rw [h₂, serialization_single] at hys
  subst hys
  exact ⟨sb, b, hb, o, j, mask, ne⟩

#axiomsClean Pair.exclusive
end
end VeriTile.Bench.RoundedExt
