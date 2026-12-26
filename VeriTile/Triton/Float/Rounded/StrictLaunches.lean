import VeriTile.Triton.Float.Rounded.StrictBridge

/-! `p ≡[M, R] q` for programs of several launches. Every launch is serialized
in arbitrary order independently on each side, and the hypothesis is about the
actual invocations of both serializations. -/
namespace VeriTile.Bench.RoundedKernelPair
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

variable {ι : Type} {io : ι → ProgramIO Ext Ext} {admissible : (i : ι) → (io i).Inputs → Prop}

/-- Compare the invocations of both independently chosen serializations, with
mathematical integers and without overflow. -/
theorem of_schedules (M : TritonConfig) (R : Rules) {p q : Program io admissible}
    (output : p.outputPrecision = q.outputPrecision)
    (h : ∀ (r : Rounding), AdmitsTable r → ∀ (plans : Plans) (i : ι) (vals : (io i).Inputs),
      admissible i vals → StandardInputs (io i) vals →
      StandardLaunch (io i) vals (p.launches i vals) →
      (∀ l ∈ q.launches i vals, l.kernel.StandardSizes) ∧
      ∀ bounds, (io i).InBounds bounds vals → ∀ s, (io i).InputCells vals s →
      ∀ xs, Serialization (p.launches i vals) xs → ∀ ys, Serialization (q.launches i vals) ys →
        SchedulesAgree (backend r plans) (io i) vals bounds s xs ys) :
    p ≡[M, R] q :=
  of_equivalent M R output fun i => Pair.equivalentFor_of_schedules _ M fun r ok plans vals =>
    h r ok plans i vals

#axiomsClean of_schedules
end
end VeriTile.Bench.RoundedKernelPair
