import VeriTile.Triton.Float.Rounded.Core
import VeriTile.Triton.Float.StructuralIntSteps
import VeriTile.Triton.Float.TritonSpec
import VeriTile.Triton.Semantics.ConstantsFit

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
sizes. The backend is the one thing a launch does not choose: it is fixed by
the integer configuration, the rounding and the accumulation plans. -/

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

/-- The arithmetic of rounding `r` and accumulation plans `plans`, with
mathematical integers. -/
abbrev roundedBackend (r : Rounding) (plans : Plans) : Algebra Ext :=
  FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

/-- The arithmetic of rounding `r` and accumulation plans `plans`, with Triton
3.7.1's integers in configuration `M`. -/
def machineBackend (M : TritonConfig) (r : Rounding) (plans : Plans) : Algebra Ext :=
  (roundedBackend r plans).withInt M.model.int

/-- A program of `kernel` run on the backend `A`. -/
def LaunchProgram.on (g : LaunchProgram) (kernel : ComputeKernel) (A : Algebra Ext) : Invocation Ext :=
  { kernel := kernel, backend := A, arguments := g.arguments, clearRegisters := g.clearRegisters,
    pids := g.pids, setPids := g.setPids, numPids := g.numPids }

/-- `order` is one order in which the hardware may run `launches`: the
launches in sequence, the programs of each launch in any order. -/
inductive Serialization : List KernelLaunch → List (ComputeKernel × LaunchProgram) → Prop
  | nil : Serialization [] []
  | cons {launch : KernelLaunch} {rest : List KernelLaunch} {programs : List LaunchProgram}
      {tail : List (ComputeKernel × LaunchProgram)} :
      programs.Perm launch.programs → Serialization rest tail →
      Serialization (launch :: rest) (programs.map (fun g => (launch.kernel, g)) ++ tail)

/-- The invocations of a serialization on the backend `A`. -/
def runsOn (order : List (ComputeKernel × LaunchProgram)) (A : Algebra Ext) : List (Invocation Ext) :=
  order.map fun x => x.2.on x.1 A

/-- The invocations of a serialization in configuration `M`, under rounding `r`
and plans `plans`. -/
def runs (order : List (ComputeKernel × LaunchProgram)) (M : TritonConfig) (r : Rounding)
    (plans : Plans) : List (Invocation Ext) :=
  runsOn order (machineBackend M r plans)

/-- Every schedule can be run in the order in which its programs are listed. -/
theorem Serialization.listed (launches : List KernelLaunch) :
    Serialization launches (launches.flatMap fun l => l.programs.map fun g => (l.kernel, g)) := by
  induction launches with
  | nil => exact .nil
  | cons l rest ih => rw [List.flatMap_cons]; exact .cons (List.Perm.refl _) ih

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

/-- A one-program launch has exactly one serialization, whatever runtime
arguments, program ids and grid sizes it carries. -/
theorem serialization_one_program (k : ComputeKernel) (g : LaunchProgram)
    (order : List (ComputeKernel × LaunchProgram)) :
    Serialization [⟨k, [g]⟩] order ↔ order = [(k, g)] := by
  rw [serialization_launch]
  constructor
  · rintro ⟨ps, perm, rfl⟩
    rw [List.perm_singleton.mp perm]
    rfl
  · rintro rfl
    exact ⟨[g], List.Perm.refl _, rfl⟩

theorem runsOn_append (xs ys : List (ComputeKernel × LaunchProgram)) (A : Algebra Ext) :
    runsOn (xs ++ ys) A = runsOn xs A ++ runsOn ys A := List.map_append ..

theorem runs_append (xs ys : List (ComputeKernel × LaunchProgram)) (M : TritonConfig)
    (r : Rounding) (plans : Plans) :
    runs (xs ++ ys) M r plans = runs xs M r plans ++ runs ys M r plans := List.map_append ..

theorem runSchedule_runs_append (xs ys : List (ComputeKernel × LaunchProgram)) (M : TritonConfig)
    (r : Rounding) (plans : Plans) (s : State Ext) :
    runSchedule (runs (xs ++ ys) M r plans) s =
      (runSchedule (runs xs M r plans) s).bind (runSchedule (runs ys M r plans)) := by
  rw [runs_append, runSchedule_append]

/-! #### Schedules without overflow -/

/-- A schedule that runs with every integer result inside its Triton type ends
in the same state in every integer mode. -/
theorem runSchedule_of_strict (A : Algebra Ext) (m : IntMode) :
    ∀ (order : List (ComputeKernel × LaunchProgram)) (s t : State Ext),
      runSchedule (runsOn order (A.withInt .strict)) s = some t →
        runSchedule (runsOn order (A.withInt m)) s = some t
  | [], _, _, h => h
  | (k, g) :: rest, s, t, h => by
      obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
      exact Option.bind_eq_some_iff.mpr
        ⟨u, exec_of_strict A m hu, runSchedule_of_strict A m rest u t h⟩

/-- Such a schedule is memory safe in every integer mode when it is in one. -/
theorem scheduleSafe_of_strict (A : Algebra Ext) (m n : IntMode) (bounds : RegionName → Nat) :
    ∀ (order : List (ComputeKernel × LaunchProgram)) (s t : State Ext),
      runSchedule (runsOn order (A.withInt .strict)) s = some t →
        ScheduleSafe bounds (runsOn order (A.withInt m)) s →
          ScheduleSafe bounds (runsOn order (A.withInt n)) s
  | [], _, _, _, _ => trivial
  | (k, g) :: rest, s, t, h, hs => by
      obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
      have no : NoOverflow A k ((g.on k A).initial s) := Option.isSome_iff_exists.mpr ⟨u, hu⟩
      refine ⟨no.traceSafe m n hs.1, fun v hv => ?_⟩
      obtain rfl : u = v := Option.some.inj ((exec_of_strict A n hu).symm.trans hv)
      exact scheduleSafe_of_strict A m n bounds rest u t h (hs.2 u (exec_of_strict A m hu))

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

/-- The launches of one side form a standard launch for the inputs `vals`:

* Triton 3.7.1 compiles every kernel: each tile has a shape it accepts and each
  integer constant lies in its type (`ComputeKernel.StandardSizes`);
* every offset of the public windows, scratch buffers included, is an int32
  value. A masked window counts in full: Triton computes the offset of an
  inactive lane too. -/
structure StandardLaunch (io : ProgramIO Ext Ext) (vals : io.Inputs) (launches : List KernelLaunch) :
    Prop where
  sizes : ∀ l ∈ launches, l.kernel.StandardSizes
  read : ∀ i j, io.read i vals j < 2147483648
  write : ∀ o j, io.write o vals j < 2147483648
  scratch : ∀ k j, io.scratchWrite k vals j < 2147483648

/-- The two sides agree in configuration `M` for every rounding accepted by
`ok`: on admissible inputs within the standard bound for which the original is
a standard launch, in every order the hardware may run the programs of each
side, Triton compiles the candidate, both sides are memory safe, both run, the
observed outputs coincide and nothing outside the outputs changes. In
particular each side's outputs do not depend on the order. The conditions of a
standard launch are assumed of the original alone. -/
def Pair.EquivalentFor (P : Pair) (M : TritonConfig) (ok : Rounding → Prop) : Prop :=
  ∀ (r : Rounding), ok r → ∀ (plans : Plans) (vals : P.io.Inputs), P.admissible vals →
    StandardInputs P.io vals → StandardLaunch P.io vals (P.original vals) →
    (∀ l ∈ P.candidate vals, l.kernel.StandardSizes) ∧
    ∀ bounds, P.io.InBounds bounds vals → ∀ s, P.io.InputCells vals s →
    ∀ xs, Serialization (P.original vals) xs → ∀ ys, Serialization (P.candidate vals) ys →
      ScheduleSafe bounds (runs xs M r plans) s ∧
      ScheduleSafe bounds (runs ys M r plans) s ∧
      ∃ a b, runSchedule (runs xs M r plans) s = some a ∧
        runSchedule (runs ys M r plans) s = some b ∧
        (∀ o j, P.io.outputMask o vals j → outputCell P.io vals o j a = outputCell P.io vals o j b) ∧
        P.io.Frame vals s a ∧ P.io.Frame vals s b

/-- A counterexample in configuration `M` inside some rounding accepted by
`ok`: an admissible input within the standard bound for which the original is
a standard launch, and an order in which the original runs safely to some
result, such that in every order the candidate runs safely and some observed
output cell differs from that result. The candidate may not reproduce the
original's result in any order, so a pair whose sides are the same is never
inequivalent, even when its outputs depend on the order. -/
def Pair.InequivalentFor (P : Pair) (M : TritonConfig) (ok : Rounding → Prop) : Prop :=
  ∃ (r : Rounding), ok r ∧ ∃ (plans : Plans) (vals : P.io.Inputs),
    P.admissible vals ∧ StandardInputs P.io vals ∧ StandardLaunch P.io vals (P.original vals) ∧
    ∃ bounds s, P.io.InBounds bounds vals ∧ P.io.InputCells vals s ∧
    ∃ xs, Serialization (P.original vals) xs ∧ ScheduleSafe bounds (runs xs M r plans) s ∧
    ∃ a, runSchedule (runs xs M r plans) s = some a ∧
    ∀ ys, Serialization (P.candidate vals) ys →
      ScheduleSafe bounds (runs ys M r plans) s ∧
      ∃ b, runSchedule (runs ys M r plans) s = some b ∧
      ∃ o j, P.io.outputMask o vals j ∧ outputCell P.io vals o j a ≠ outputCell P.io vals o j b

theorem Pair.exclusiveFor (P : Pair) {M : TritonConfig} {ok : Rounding → Prop}
    (h : P.InequivalentFor M ok) : ¬ P.EquivalentFor M ok := by
  intro eqv
  obtain ⟨r, admits, plans, vals, adm, std, launch, bounds, s, inb, cells, xs, hxs, -, a, ha, rest⟩ := h
  have hys := Serialization.listed (P.candidate vals)
  obtain ⟨-, b, hb, o, j, mask, ne⟩ := rest _ hys
  obtain ⟨-, -, a', b', ha', hb', same, -, -⟩ :=
    (eqv r admits plans vals adm std launch).2 bounds inb s cells xs hxs _ hys
  rw [ha] at ha'; rw [hb] at hb'
  cases ha'; cases hb'
  exact ne (same o j mask)

/-- Equivalence under the whole rule table. -/
def Pair.Equivalent (P : Pair) (M : TritonConfig) : Prop := P.EquivalentFor M AdmitsTable

/-- Inequivalence under the whole rule table. -/
def Pair.Inequivalent (P : Pair) (M : TritonConfig) : Prop := P.InequivalentFor M AdmitsTable

theorem Pair.exclusive (P : Pair) {M : TritonConfig} (h : P.Inequivalent M) : ¬ P.Equivalent M :=
  P.exclusiveFor h

/-! ### Pairs that do not overflow -/

/-- Two serializations agree on the backend `A`, whose integers are
mathematical: both run with every integer result inside its Triton type, both
are memory safe, and both end with the same output cells and frame. -/
structure SchedulesAgree (A : Algebra Ext) (io : ProgramIO Ext Ext) (vals : io.Inputs)
    (bounds : RegionName → Nat) (s : State Ext) (xs ys : List (ComputeKernel × LaunchProgram)) :
    Prop where
  noOverflow_left : (runSchedule (runsOn xs (A.withInt .strict)) s).isSome
  noOverflow_right : (runSchedule (runsOn ys (A.withInt .strict)) s).isSome
  safe_left : ScheduleSafe bounds (runsOn xs A) s
  safe_right : ScheduleSafe bounds (runsOn ys A) s
  outputs : ∃ a b, runSchedule (runsOn xs A) s = some a ∧ runSchedule (runsOn ys A) s = some b ∧
    (∀ o j, io.outputMask o vals j → outputCell io vals o j a = outputCell io vals o j b) ∧
    io.Frame vals s a ∧ io.Frame vals s b

/-- Agreement with mathematical integers and freedom from overflow give
equivalence in every configuration of Triton 3.7.1. -/
theorem Pair.equivalentFor_of_schedules (P : Pair) (M : TritonConfig) {ok : Rounding → Prop}
    (h : ∀ (r : Rounding), ok r → ∀ (plans : Plans) (vals : P.io.Inputs), P.admissible vals →
      StandardInputs P.io vals → StandardLaunch P.io vals (P.original vals) →
      (∀ l ∈ P.candidate vals, l.kernel.StandardSizes) ∧
      ∀ bounds, P.io.InBounds bounds vals → ∀ s, P.io.InputCells vals s →
      ∀ xs, Serialization (P.original vals) xs → ∀ ys, Serialization (P.candidate vals) ys →
        SchedulesAgree (roundedBackend r plans) P.io vals bounds s xs ys) :
    P.EquivalentFor M ok := by
  intro r okr plans vals adm std launch
  obtain ⟨sizes, agree⟩ := h r okr plans vals adm std launch
  refine ⟨sizes, fun bounds inb s cells xs hxs ys hys => ?_⟩
  obtain ⟨nx, ny, sx, sy, a, b, ha, hb, same, fa, fb⟩ := agree bounds inb s cells xs hxs ys hys
  obtain ⟨a', ha'⟩ := Option.isSome_iff_exists.mp nx
  obtain ⟨b', hb'⟩ := Option.isSome_iff_exists.mp ny
  have ea : a' = a := Option.some.inj ((runSchedule_of_strict _ .exact _ _ _ ha').symm.trans ha)
  have eb : b' = b := Option.some.inj ((runSchedule_of_strict _ .exact _ _ _ hb').symm.trans hb)
  subst ea eb
  exact ⟨scheduleSafe_of_strict _ .exact _ bounds _ _ _ ha' sx,
    scheduleSafe_of_strict _ .exact _ bounds _ _ _ hb' sy, a', b',
    runSchedule_of_strict _ _ _ _ _ ha', runSchedule_of_strict _ _ _ _ _ hb', same, fa, fb⟩

#axiomsClean Pair.exclusive
#axiomsClean Pair.equivalentFor_of_schedules
end
end VeriTile.Bench.RoundedExt
