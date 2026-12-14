import VeriTile.Triton.Float.Rounded.Model
import VeriTile.Triton.Float.ReportedAdmission
import VeriTile.Triton.Float.Rounded.MmaAddZeroReceipt

/-! The public floating-point equivalence of a kernel pair, read in the
rounded-real model.

Values are extended reals. Every primitive is its exact real function followed
by one rounding. A rule table constrains the rounding function: a rounding
*admits* a table when every rule of the table holds for it on guarded operands.
`p ≡[R] q` then says that the two kernels have the same public outputs under
every rounding that admits `R`, on every admissible input within the standard
bound. A counterexample must likewise live in a rounding that admits `R`.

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

/-- A rounding admits a list of rules: every scalar rule that is strict or
listed holds on guarded operands, and if fused multiply-add contraction is
listed the fused form agrees with the separately rounded one, and if
`MMA-ADD-ZERO` is listed tensor cores accumulate zero products exactly. A shorter
list constrains the rounding less, so it leaves more roundings to quantify over. -/
def AdmitsRules (rules : Spec.Assumptions FP.GuardedFragment) (r : Rounding) : Prop :=
  (∀ atom : FP.ScalarArithmetic.Atom,
      (atom.isStrict = Bool.true ∨ ∃ e ∈ rules, atom.entry? = some e) →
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
    by_cases hs : atom.isStrict = Bool.true
    · exact Or.inl hs
    right
    have hn : atom.isStrict = Bool.false := Bool.eq_false_iff.mpr hs
    have hr : atom.report?.isSome = Bool.true := by
      simpa only [FP.ScalarArithmetic.Atom.Available, hn, Bool.false_or] using available
    obtain ⟨row, he⟩ := Option.isSome_iff_exists.mp hr
    refine ⟨row.report.bind [FP.ScalarArithmetic.lhs atom] [FP.ScalarArithmetic.rhs atom], ?_, ?_⟩
    · apply List.mem_append_left
      apply List.mem_filterMap.mpr
      refine ⟨atom, ?_, ?_⟩
      · cases atom <;> simp [FP.ScalarArithmetic.candidates]
      · simp [FP.ScalarArithmetic.Atom.entry?, he, hn]
    · simp [FP.ScalarArithmetic.Atom.entry?, he, hn]
  · rintro ⟨scalar, fused, zero⟩
    refine ⟨?_, fun _ => fused, fun _ => zero⟩
    intro atom listed a b c inputs plans
    refine scalar atom ?_ a b c inputs plans
    rcases listed with hs | ⟨e, -, he⟩
    · simp [FP.ScalarArithmetic.Atom.Available, hs]
    · by_cases hs : atom.isStrict = Bool.true
      · simp [FP.ScalarArithmetic.Atom.Available, hs]
      · have hn : atom.isStrict = Bool.false := Bool.eq_false_iff.mpr hs
        cases hrep : atom.report? with
        | none => simp [FP.ScalarArithmetic.Atom.entry?, hrep, hn] at he
        | some row => simp [FP.ScalarArithmetic.Atom.Available, hrep]

/-! ### Programs and the meaning of `≡[R]` -/

/-- The kernel launches of one side, computed from the task's public inputs,
together with the storage precision of its outputs. A launch carries its
programs with their runtime register arguments, program ids and grid sizes;
launches run in order and the programs of a launch in any order. The IO and
the input contract are shared by both sides of a pair. -/
structure Program (io : ProgramIO Ext Ext) (admissible : io.Inputs → Prop) where
  launches : io.Inputs → List KernelLaunch
  outputPrecision : List TileDType

/-- The real number an extended value denotes; infinities and NaN read as `0`.
Used only by input contracts that constrain integer metadata derived from
floating inputs. -/
def decode : Ext → ℝ
  | .fin y => y
  | _ => 0

variable {io : ProgramIO Ext Ext} {admissible : io.Inputs → Prop}

/-- The pair formed by two programs over the same IO and input contract. -/
def Program.pair (p q : Program io admissible) : Pair :=
  ⟨io, admissible, p.launches, q.launches⟩

@[simp] theorem Program.pair_io (p q : Program io admissible) : (p.pair q).io = io := rfl

@[simp] theorem Program.pair_original (p q : Program io admissible) :
    (p.pair q).original = p.launches := rfl

@[simp] theorem Program.pair_candidate (p q : Program io admissible) :
    (p.pair q).candidate = q.launches := rfl

/-- The connection from the launches of `p` to a supplied native implementation
of the same IO, on the backend `M`: in every order the hardware may run the
launches, the lowered schedule and the native one agree on the domain, with
execution, memory safety, output cells and the exterior frame. The native
implementation must consist of actual source invocations. This is an open goal
for each task; nothing in the benchmark proves it. -/
def Program.BackendBinding (p : Program io admissible) (M : Algebra Ext) (Allowed : io.Inputs → Prop)
    (native : ProgramIO.Implementation io (fun vals => admissible vals ∧ Allowed vals) .exactCells) :
    Prop :=
  ∀ order : io.Inputs → List (ComputeKernel × LaunchProgram),
    (∀ vals, Serialization (p.launches vals) (order vals)) →
    ProgramIO.Implementation.Equivalent
      { schedule := fun vals => runsOn (order vals) M, observe := fun _ _ => id } native

/-- The numerical step: same public outputs under every rounding that admits
the rules. -/
def Numerical (rules : Spec.Assumptions FP.GuardedFragment) (p q : Program io admissible) : Prop :=
  (p.pair q).EquivalentFor (AdmitsRules rules)

instance : Spec.ProgramSyntax (Program io admissible) where
  Statement := FP.GuardedFragment
  theory := FP.Guarded.fp32Theory
  Signature := List TileDType
  signature := Program.outputPrecision
  body _ := []
  sameContext := Eq
  structural := some (fun _ _ => False)
  numerical := Numerical

theorem Numerical.symm {rules : Spec.Assumptions FP.GuardedFragment} {p q : Program io admissible}
    (h : Numerical rules p q) : Numerical rules q p := by
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  obtain ⟨sp, sq, a, b, ha, hb, same, fa, fb⟩ := h r ok plans vals adm std bounds inb s cells ys hys xs hxs
  exact ⟨sq, sp, b, a, hb, ha, fun o j m => (same o j m).symm, fb, fa⟩

theorem Numerical.trans {rules : Spec.Assumptions FP.GuardedFragment} {p m q : Program io admissible}
    (h₁ : Numerical rules p m) (h₂ : Numerical rules m q) : Numerical rules p q := by
  intro r ok plans vals adm std bounds inb s cells xs hxs zs hzs
  have hys := Serialization.listed (m.launches vals)
  obtain ⟨sp, -, a, b, ha, hb, same₁, fa, -⟩ :=
    h₁ r ok plans vals adm std bounds inb s cells xs hxs _ hys
  obtain ⟨-, sq, b', c, hb', hc, same₂, -, fc⟩ :=
    h₂ r ok plans vals adm std bounds inb s cells _ hys zs hzs
  have hbb : b = b' := Option.some.inj (hb.symm.trans hb')
  subst hbb
  exact ⟨sp, sq, a, c, ha, hc, fun o j mask => (same₁ o j mask).trans (same₂ o j mask), fa, fc⟩

/-- What `p ≡[rules] q` says: the output storage precisions coincide and either
the two programs are the same or they agree under every rounding that admits
the rules. -/
theorem equiv_iff (rules : Spec.Assumptions FP.GuardedFragment) (p q : Program io admissible) :
    (p ≡[rules] q) ↔ p.outputPrecision = q.outputPrecision ∧ (p = q ∨ Numerical rules p q) := by
  constructor
  · intro h
    refine ⟨h.sameSignature, ?_⟩
    have deriv : Spec.ProgramDerivation (fun _ _ : Program io admissible => False) rules p q :=
      h.derivation
    clear h
    induction deriv with
    | refl => exact Or.inl rfl
    | «syntax» _ same _ => exact Or.inl same
    | structural _ impossible => exact impossible.elim
    | numerical _ step => exact Or.inr step
    | symm _ ih =>
      rcases ih with same | step
      · exact Or.inl same.symm
      · exact Or.inr step.symm
    | trans _ _ ih₁ ih₂ =>
      rcases ih₁ with same | step₁
      · subst same; exact ih₂
      · rcases ih₂ with same | step₂
        · subst same; exact Or.inr step₁
        · exact Or.inr (step₁.trans step₂)
  · rintro ⟨sig, same | step⟩
    · subst same; exact Spec.FloatingPoint.refl _
    · exact Spec.FloatingPoint.ofNumerical (structural := fun _ _ => False) rfl sig step

/-- Equivalence in the rounded-real model proves the public statement. -/
theorem of_equivalent (R : Rules) {p q : Program io admissible}
    (output : p.outputPrecision = q.outputPrecision) (h : (p.pair q).Equivalent) :
    p ≡[R] q :=
  (equiv_iff R.assumptions p q).mpr ⟨output, Or.inr fun r ok =>
    h r ((admitsRules_iff R r).mp ok)⟩

/-- A counterexample in a rounding that admits the table refutes the public
statement. -/
theorem refutes (R : Rules) {p q : Program io admissible} (h : (p.pair q).Inequivalent) :
    ¬ (p ≡[R] q) := by
  intro eqv
  rcases ((equiv_iff R.assumptions p q).mp eqv).2 with same | step
  · subst same
    obtain ⟨r, -, plans, vals, -, -, bounds, s, -, -, xs, hxs, -, a, ha, rest⟩ := h
    obtain ⟨-, b, hb, o, j, -, ne⟩ := rest xs hxs
    have hab : a = b := Option.some.inj (ha.symm.trans hb)
    exact ne (by rw [hab])
  · exact (p.pair q).exclusive h fun r ok => step r ((admitsRules_iff R r).mpr ok)

/-- Different output storage precisions already refute the public statement. -/
theorem refutes_of_precision (R : Rules) {p q : Program io admissible}
    (h : p.outputPrecision ≠ q.outputPrecision) : ¬ (p ≡[R] q) :=
  fun eqv => h eqv.sameSignature

#axiomsClean equiv_iff
#axiomsClean of_equivalent
#axiomsClean refutes
end
end VeriTile.Bench.RoundedKernelPair
