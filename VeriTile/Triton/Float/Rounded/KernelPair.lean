import VeriTile.Triton.Float.Rounded.Model
import VeriTile.Triton.Float.ReportedAdmission
import VeriTile.Triton.Float.Rounded.MmaAddZeroReceipt

/-! The public floating-point equivalence of a kernel pair, read in the
rounded-real model.

Values are extended reals. Every primitive is its exact real function followed
by one rounding. A rule table constrains the rounding function: a rounding
*admits* a table when every rule of the table holds for it on guarded operands.
Integers are those of Triton 3.7.1 in a configuration `M`, as in the
correctness statement `io ⊨[M] f`.

`p ≡[M, R] q` then says that in every standard launch of `p` the kernel `q` has
the same public outputs as `p` in configuration `M`, under every rounding that
admits `R`, on every admissible input within the standard bound. A
counterexample must likewise live in a standard launch and in a rounding that
admits `R`.

The table has the eleven scalar fp32 rules, fused multiply-add contraction and
zero accumulation in tensor cores (`MMA-ADD-ZERO`). -/
namespace VeriTile.Bench.RoundedKernelPair
open VeriTile Triton FP.Structural FP.Guarded
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section

/-! ### The rule table -/

/-- `a * b + c`, rounded after the product and after the sum. -/
def fmaLhs : FP.GuardedFragment :=
  ⟨[⟨"a", .finite⟩, ⟨"b", .finite⟩, ⟨"c", .finite⟩],
    FP.ScalarArithmetic.fragment (FP.ScalarArithmetic.plus
      (FP.ScalarArithmetic.times (FP.ScalarArithmetic.ref "a") (FP.ScalarArithmetic.ref "b"))
      (FP.ScalarArithmetic.ref "c")), .real, none⟩

/-- One fused multiply-add: exact `a·b + c`, rounded once. -/
def fmaRhs : FP.GuardedFragment :=
  ⟨[⟨"a", .finite⟩, ⟨"b", .finite⟩, ⟨"c", .finite⟩],
    [.assign .real [] "out" (.fma .fp32 .nil .nil
      (.alg (FP.ScalarArithmetic.ref "a")) (.alg (FP.ScalarArithmetic.ref "b"))
      (.alg (FP.ScalarArithmetic.ref "c")))], .real, none⟩

/-- The accepted fp32 row `FMA-CONTRACT` of the published report, bound to the
two fragments above. -/
def fmaEntry : Spec.RuleEntry FP.GuardedFragment :=
  FP.ReportedAdmission.fp32_fma_contract.bind [fmaLhs] [fmaRhs]

/-- `acc = tl.dot(a, z, acc)` with `z` a tile of zeros: one more tensor-core
accumulation of zero products. -/
def mmaZeroLhs : FP.GuardedFragment :=
  ⟨[⟨"a", .finite⟩, ⟨"acc", .finite⟩],
    [.assign .real [32,32] "acc" (.compute (.alg .fp32
      (.dotAcc .fp32 .fp32 .real (batch := []) (M := 32) (K := 32) (N := 32)
        (.ref .fp32 [32,32] "a")
        (.full [32,32] (.castFloat .real .fp32 (.const 0)))
        (.ref .real [32,32] "acc"))))], .real, none⟩

/-- The accumulator left as it is. -/
def mmaZeroRhs : FP.GuardedFragment := ⟨[⟨"a", .finite⟩, ⟨"acc", .finite⟩], [], .real, none⟩

/-- The row `MMA-ADD-ZERO`, from the two-gates GPU experiment in
`experiments/floating_point/mma_add_zero/`: adding a dot of zero products to
an accumulator, and zero-padding K, against leaving it unchanged. -/
def mmaZeroRow : FP.ReportedRule where
  ruleID := "MMA-ADD-ZERO"
  format := "fp32_tf32+fp32_ieee+bf16+fp16"
  key := MmaAddZeroReceipt.key
  artifact := "experiments/floating_point/mma_add_zero/receipt.json"
  configuration := MmaAddZeroReceipt.configuration
  description := MmaAddZeroReceipt.description
  shape := [32, 32, 32]
  block := 32
  input := "fp32/bf16/fp16"
  compute := "mma"
  accumulator := "fp32"
  output := "fp32"

/-- The accepted row `MMA-ADD-ZERO`, bound to the two fragments above. -/
def mmaZeroEntry : Spec.RuleEntry FP.GuardedFragment :=
  mmaZeroRow.bind [mmaZeroLhs] [mmaZeroRhs]

/-- The public rule table: the scalar fp32 rules together with fused
multiply-add contraction and zero accumulation in tensor cores. Each empirical
row needs its external validation. -/
structure Rules where
  scalar : FP.ScalarArithmetic.Rules
  fma : Spec.EvidenceValidated fmaEntry.rule fmaEntry.evidence
  mmaZero : Spec.EvidenceValidated mmaZeroEntry.rule mmaZeroEntry.evidence

def Rules.assumptions (R : Rules) : Spec.Assumptions FP.GuardedFragment :=
  R.scalar.assumptions ++ [fmaEntry, mmaZeroEntry]

instance : CoeOut Rules (Spec.Assumptions FP.GuardedFragment) := ⟨Rules.assumptions⟩

/-- A rounding admits a list of rules: every listed scalar rule
holds on guarded operands, and if fused multiply-add contraction is
listed the fused form agrees with the separately rounded one, and if
`MMA-ADD-ZERO` is listed tensor cores accumulate zero products exactly. A shorter
list constrains the rounding less, so it leaves more roundings to quantify over. -/
def AdmitsRules (rules : Spec.Assumptions FP.GuardedFragment) (r : Rounding) : Prop :=
  (∀ atom : FP.ScalarArithmetic.Atom,
      (∃ e ∈ rules, atom.entry? = some e) →
      ∀ a b c, FP.ScalarArithmetic.Inputs (guards r) a b c atom → ∀ plans,
        FP.ScalarArithmetic.leftValue (algebraOf r plans) a b c atom =
          FP.ScalarArithmetic.rightValue (algebraOf r plans) a b c atom) ∧
  (fmaEntry ∈ rules → FmaContract r) ∧
  (mmaZeroEntry ∈ rules → MmaAddZero r)

/-- For the public table, admitting the listed rules is exactly `AdmitsTable`. -/
theorem admitsRules_iff (R : Rules) (r : Rounding) :
    AdmitsRules R.assumptions r ↔ AdmitsTable r := by
  constructor
  · rintro ⟨scalar, fused, zero⟩
    refine ⟨?_, fused (List.mem_append_right _ (by simp)), zero (List.mem_append_right _ (by simp))⟩
    intro atom available a b c inputs plans
    refine scalar atom ?_ a b c inputs plans
    have hr : atom.report?.isSome = Bool.true := available
    obtain ⟨row, he⟩ := Option.isSome_iff_exists.mp hr
    refine ⟨row.report.bind [FP.ScalarArithmetic.lhs atom] [FP.ScalarArithmetic.rhs atom], ?_, ?_⟩
    · apply List.mem_append_left
      apply List.mem_filterMap.mpr
      refine ⟨atom, ?_, ?_⟩
      · cases atom <;> simp [FP.ScalarArithmetic.candidates]
      · simp [FP.ScalarArithmetic.Atom.entry?, he]
    · simp [FP.ScalarArithmetic.Atom.entry?, he]
  · rintro ⟨scalar, fused, zero⟩
    refine ⟨?_, fun _ => fused, fun _ => zero⟩
    intro atom listed a b c inputs plans
    refine scalar atom ?_ a b c inputs plans
    obtain ⟨e, -, he⟩ := listed
    cases hrep : atom.report? with
    | none => simp [FP.ScalarArithmetic.Atom.entry?, hrep] at he
    | some row => simp [FP.ScalarArithmetic.Atom.Available, hrep]

/-! ### Programs and the meaning of `≡[M, R]` -/

/-- The kernel launches of one side, computed from the task's public inputs,
together with the storage precision of its outputs. `io i` are the public
windows at the index `i`, for a one-program kernel the program id: a program
reads and writes windows that depend on its id. A launch carries its programs
with their runtime register arguments, program ids and grid sizes; launches
run in order and the programs of a launch in any order. The IO and the input
contract are shared by both sides of a pair. -/
structure Program {ι : Type} (io : ι → ProgramIO Ext Ext)
    (admissible : (i : ι) → (io i).Inputs → Prop) where
  launches : (i : ι) → (io i).Inputs → List KernelLaunch
  outputPrecision : List TileDType

/-- The real number an extended value denotes; infinities and NaN read as `0`.
Used only by input contracts that constrain integer metadata derived from
floating inputs. -/
def decode : Ext → ℝ
  | .fin y => y
  | _ => 0

variable {ι : Type} {io : ι → ProgramIO Ext Ext} {admissible : (i : ι) → (io i).Inputs → Prop}

/-- The pair formed by two programs at the index `i`. -/
def Program.pair (p q : Program io admissible) (i : ι) : Pair :=
  ⟨io i, admissible i, p.launches i, q.launches i⟩

@[simp] theorem Program.pair_io (p q : Program io admissible) (i : ι) : (p.pair q i).io = io i := rfl

@[simp] theorem Program.pair_original (p q : Program io admissible) (i : ι) :
    (p.pair q i).original = p.launches i := rfl

@[simp] theorem Program.pair_candidate (p q : Program io admissible) (i : ι) :
    (p.pair q i).candidate = q.launches i := rfl

/-- The connection from the launches of `p` to a supplied native implementation
of the same IO, on the backend `A`: in every order the hardware may run the
launches, the lowered schedule and the native one agree on the domain, with
execution, memory safety, output cells and the exterior frame. The native
implementation must consist of actual source invocations. This is an open goal
for each task; nothing in the benchmark proves it. -/
def Program.BackendBinding (p : Program io admissible) (A : Algebra Ext) (i : ι)
    (Allowed : (io i).Inputs → Prop)
    (native : ProgramIO.Implementation (io i) (fun vals => admissible i vals ∧ Allowed vals) .exactCells) :
    Prop :=
  ∀ order : (io i).Inputs → List (ComputeKernel × LaunchProgram),
    (∀ vals, Serialization (p.launches i vals) (order vals)) →
    ProgramIO.Implementation.Equivalent
      { schedule := fun vals => runsOn (order vals) A, observe := fun _ _ => id } native

/-- What `p ≡[M, R] q` says: both sides store their outputs in the same
precisions, and at every index, in every standard launch of `p`, `q` has the
outputs of `p` under every rounding that admits the rules, with Triton 3.7.1's
integers in configuration `M`. The conditions of a standard launch are assumed
of `p`, the original; that Triton compiles `q`, that no integer of `q` breaks
its run and that `q` is memory safe are part of the claim. -/
structure Equivalent (M : TritonConfig) (rules : Spec.Assumptions FP.GuardedFragment)
    (p q : Program io admissible) : Prop where
  outputPrecision : p.outputPrecision = q.outputPrecision
  sameOutputs : ∀ i, (p.pair q i).EquivalentFor M (AdmitsRules rules)

@[inherit_doc Equivalent] scoped[VeriTile.Spec] notation:25 p " ≡[" M ", " R "] " q =>
  VeriTile.Bench.RoundedKernelPair.Equivalent M R p q

theorem Equivalent.trans {M : TritonConfig} {rules : Spec.Assumptions FP.GuardedFragment}
    {p m q : Program io admissible} (h₁ : p ≡[M, rules] m) (h₂ : m ≡[M, rules] q) :
    p ≡[M, rules] q := by
  refine ⟨h₁.outputPrecision.trans h₂.outputPrecision, fun i r ok plans vals adm std launch => ?_⟩
  obtain ⟨sizes, same₁⟩ := h₁.sameOutputs i r ok plans vals adm std launch
  obtain ⟨sizes', same₂⟩ := h₂.sameOutputs i r ok plans vals adm std
    ⟨sizes, launch.read, launch.write, launch.scratch⟩
  refine ⟨sizes', fun bounds inb s cells xs hxs zs hzs => ?_⟩
  have hys := Serialization.listed (m.launches i vals)
  obtain ⟨sp, -, a, b, ha, hb, out₁, fa, -⟩ := same₁ bounds inb s cells xs hxs _ hys
  obtain ⟨-, sq, b', c, hb', hc, out₂, -, fc⟩ := same₂ bounds inb s cells _ hys zs hzs
  have hbb : b = b' := Option.some.inj (hb.symm.trans hb')
  subst hbb
  exact ⟨sp, sq, a, c, ha, hc, fun o j mask => (out₁ o j mask).trans (out₂ o j mask), fa, fc⟩

/-- Equivalence under the public rule table, one index at a time. -/
theorem of_equivalent (M : TritonConfig) (R : Rules) {p q : Program io admissible}
    (output : p.outputPrecision = q.outputPrecision) (h : ∀ i, (p.pair q i).Equivalent M) :
    p ≡[M, R] q :=
  ⟨output, fun i r ok => h i r ((admitsRules_iff R r).mp ok)⟩

/-- A counterexample at one index, in a standard launch and in a rounding that
admits the table, refutes the public statement. -/
theorem refutes (M : TritonConfig) (R : Rules) {p q : Program io admissible} (i : ι)
    (h : (p.pair q i).Inequivalent M) : ¬ (p ≡[M, R] q) := fun eqv =>
  (p.pair q i).exclusive h fun r ok => eqv.sameOutputs i r ((admitsRules_iff R r).mpr ok)

/-- Different output storage precisions already refute the public statement. -/
theorem refutes_of_precision (M : TritonConfig) (R : Rules) {p q : Program io admissible}
    (h : p.outputPrecision ≠ q.outputPrecision) : ¬ (p ≡[M, R] q) :=
  fun eqv => h eqv.outputPrecision

#axiomsClean Equivalent.trans
#axiomsClean of_equivalent
#axiomsClean refutes
end
end VeriTile.Bench.RoundedKernelPair
