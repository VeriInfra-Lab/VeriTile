/-
VeriTile.Triton.Float.Refine

Rounding-invariant correctness surfaces (#447, the `ComputeRefine.*R` family).

Taxonomy (user decision on #447):
* `ComputeCorrect.*` — the erased/ideal pathway: correctness against an ℝ
  closed form, casts collapse. Unchanged; all existing bench theorems live
  there.
* `ComputeRefine.*R` — the rounding-model pathway: the kernel *refines* an
  `R`-annotated closed form, universally over all `RoundingModel`s. All
  structural information (how many rounding events, where) lives in where
  `R.round` occurs inside the spec term.

The two families meet in exactly one theorem: `ComputeRefine.Realizes.toRealizes_without_Rounding`
("refinement implies ideal correctness"), which instantiates `R := .triv` and
rides the Phase-A degeneration chain (`execR_triv`).

Note on the `R` suffix: the enclosing `ComputeRefine` namespace also hosts
the exact two-kernel surfaces (`ComputeRefine.Refines_without_Rounding`);
the rounding-parametric single-kernel members carry an `R` suffix to coexist
with them. Kernel-pair equivalence is stated with `VeriTile.Spec.Equiv`
(`original ≡[R] candidate` over a numerical rule table), not here.
-/

import VeriTile.Triton.Float.StepR
import VeriTile.Triton.Correctness

namespace VeriTile.Triton

/-! ## Fixed points of a rounding model -/

namespace RoundingModel

/-- `x` is representable for `dtype` under `R` iff rounding fixes it. This is
the *derived* notion of representability — no grids, no mantissas. -/
def Representable (R : RoundingModel) (dtype : FloatDType) (x : ℝ) : Prop :=
  R.round dtype x = x

@[simp] theorem representable_triv (dtype : FloatDType) (x : ℝ) :
    triv.Representable dtype x := rfl

@[simp] theorem representable_real (R : RoundingModel) (x : ℝ) :
    R.Representable .real x := R.round_real_apply x

/-- Every rounded value is representable (rounding is idempotent by definition
of `RoundingModel`). -/
theorem representable_round (R : RoundingModel)
    (dtype : FloatDType) (x : ℝ) :
    R.Representable dtype (R.round dtype x) :=
  R.round_idem dtype x

end RoundingModel

/-! ## Kernel-level correctness under a rounding model -/

namespace Kernel

/-- Postcondition-style correctness under a rounding model: `Kernel.Correct_without_Rounding`
with execution replaced by `execR R`. -/
def Correct (R : RoundingModel) (k : Kernel)
    (post : BlockState → BlockState → Prop) : Prop :=
  ∀ s s', execR R k s = some s' → post s s'

/-- Degeneration: at the trivial model, `Correct` *is* `Correct_without_Rounding`. -/
theorem correctR_triv_iff (k : Kernel) (post : BlockState → BlockState → Prop) :
    Correct .triv k post ↔ Correct_without_Rounding k post := by
  unfold Correct Correct_without_Rounding
  simp only [execR_triv]

end Kernel

/-! ## Compute-kernel surfaces under a rounding model -/

namespace ComputeKernel

/-- Compute-kernel execution under a rounding model. The algorithm projection
`toAlgorithm?` preserves `castFloat` nodes (it does not erase dtypes), so the
projected kernel exposes every cast event to `execR`. -/
noncomputable def evalR (R : RoundingModel) (ck : ComputeKernel)
    (s : BlockState) : Option BlockState :=
  match ck.toAlgorithm? with
  | Except.ok ak => execR R ak s
  | Except.error _ => none

@[simp] theorem evalR_triv (ck : ComputeKernel) (s : BlockState) :
    evalR .triv ck s = eval ck s := by
  unfold evalR eval
  cases ck.toAlgorithm? <;> simp [execR_triv]

/-- `AlgorithmCorrect_without_Rounding` under a rounding model. -/
def AlgorithmCorrect (R : RoundingModel) (ck : ComputeKernel)
    (post : AlgSpec) : Prop :=
  match ck.toAlgorithm? with
  | Except.ok ak => Kernel.Correct R ak post
  | Except.error _ => False

theorem algorithmCorrectR_triv_iff (ck : ComputeKernel) (post : AlgSpec) :
    AlgorithmCorrect .triv ck post ↔ AlgorithmCorrect_without_Rounding ck post := by
  unfold AlgorithmCorrect AlgorithmCorrect_without_Rounding
  cases ck.toAlgorithm?
  · exact Iff.rfl
  · exact Kernel.correctR_triv_iff _ _

/-- `ComputeCorrect` under a rounding model (same `GapPolicy` plumbing). -/
def ComputeCorrectR (R : RoundingModel) (ck : ComputeKernel) (post : AlgSpec)
    (gap : GapPolicy := .ignore) : Prop :=
  GapPolicy.Holds gap ∧ AlgorithmCorrect R ck post

/-- One-run compute-facing correctness under a rounding model. -/
def ExecCorrectR (R : RoundingModel) (ck : ComputeKernel) (s : BlockState)
    (post : BlockState → Prop) : Prop :=
  ComputeCorrectR R ck (fun s0 s' => s0 = s → post s')

theorem execCorrectR_triv_iff (ck : ComputeKernel) (s : BlockState)
    (post : BlockState → Prop) :
    ExecCorrectR .triv ck s post ↔ ExecCorrect ck s post := by
  unfold ExecCorrectR ComputeCorrectR ExecCorrect ComputeCorrect ProjectedCorrect
  exact and_congr_right fun _ => algorithmCorrectR_triv_iff ck _

/-- Bridge for projected algorithm kernels using `ck.toAlgKernel` as the
canonical projection — the `R`-parametric mirror of
`computeCorrect_of_toAlgKernel`. -/
theorem computeCorrectR_of_toAlgKernel {R : RoundingModel} {ck : ComputeKernel}
    {post : AlgSpec}
    (h : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    (hc : Kernel.Correct R ck.toAlgKernel post) :
    ComputeCorrectR R ck post := by
  refine ⟨trivial, ?_⟩
  unfold AlgorithmCorrect
  rw [h]
  exact hc

/-- Unpack a fixed-`R` `ExecCorrectR` at one successful execution of the
projected kernel: the raw post-condition on the final state. Kernel-agnostic. -/
theorem ExecCorrectR.out {R : RoundingModel} {ck : ComputeKernel} {s : BlockState}
    {post : BlockState → Prop}
    (h : ExecCorrectR R ck s post)
    (hAlg : ck.toAlgorithm? = Except.ok ck.toAlgKernel)
    {s' : BlockState} (hExec : execR R ck.toAlgKernel s = some s') : post s' := by
  have h' := h.2
  unfold AlgorithmCorrect at h'
  rw [hAlg] at h'
  exact h' s s' hExec rfl

end ComputeKernel

/-! ## The rounding-invariant realization surface -/

namespace ComputeRefine

/--
Rounding-invariant realization: for **every** rounding model `R`, executing
the kernel writes `expected R` at the mapped output cells.

This is the `ComputeRefine`-family analogue of `ComputeCorrect.Realizes_without_Rounding`,
with the spec upgraded from an ℝ closed form to a function of the model. A
kernel satisfying this exposes its complete rounding-event structure in the
shape of `expected`:
* `expected R i = core i` (no `R`) — the observed path is rounding-free;
* `expected R i = R.round dt (core i)` — exactly one final quantization;
* nested/iterated `R.round` — one event per occurrence.
-/
def Realizes {ι : Type} {α : Type} [ComputeCorrect.OutputReadable α]
    (kernel : ComputeKernel) (initialState : BlockState)
    (write : ComputeCorrect.WriteMap ι)
    (expected : RoundingModel → ι → α) : Prop :=
  ∀ R : RoundingModel,
    ComputeKernel.ExecCorrectR R kernel initialState (fun s' =>
      ∀ i : ι, match write i with
        | some addr => ComputeCorrect.OutputReadable.read (α := α) s' addr = ComputeCorrect.OutputReadable.embed (expected R i)
        | none => True)

/-- `writeIf` unpacking for `Realizes` — the `R`-parametric mirror of
`ComputeCorrect.realizes_writeIf_iff`. -/
theorem realizes_writeIf_iff {ι : Type} {α : Type}
    [ComputeCorrect.OutputReadable α]
    (kernel : ComputeKernel) (initialState : BlockState)
    (mask : ι → Prop) [DecidablePred mask]
    (addr : ι → MemCellAddr) (expected : RoundingModel → ι → α) :
    Realizes kernel initialState
        (ComputeCorrect.WriteMap.writeIf mask addr) expected ↔
      ∀ R : RoundingModel,
        ComputeKernel.ExecCorrectR R kernel initialState (fun s' =>
          ∀ i : ι, mask i →
            ComputeCorrect.OutputReadable.read (α := α) s' (addr i) = ComputeCorrect.OutputReadable.embed (expected R i)) := by
  unfold Realizes
  refine forall_congr' fun R => ?_
  unfold ComputeCorrect.WriteMap.writeIf ComputeKernel.ExecCorrectR
    ComputeKernel.ComputeCorrectR ComputeKernel.AlgorithmCorrect
    Kernel.Correct
  cases hAlg : kernel.toAlgorithm? with
  | error e => simp
  | ok ak =>
      simp only [and_congr_right_iff]
      intro _
      constructor
      · intro h s0 s' hExec hs0 i hi
        have hout := h s0 s' hExec hs0 i
        simpa [hi] using hout
      · intro h s0 s' hExec hs0 i
        by_cases hi : mask i
        · simpa [hi] using h s0 s' hExec hs0 i hi
        · simp [hi]

/-- **Refinement implies ideal correctness** — the single theorem connecting
the `ComputeRefine` family to the `ComputeCorrect` family. Instantiates the
universal statement at the trivial model, where the parametric semantics is
the exact semantics (Phase-A degeneration chain). -/
theorem Realizes.toRealizes_without_Rounding {ι : Type} {α : Type}
    [ComputeCorrect.OutputReadable α]
    {kernel : ComputeKernel} {initialState : BlockState}
    {write : ComputeCorrect.WriteMap ι}
    {expected : RoundingModel → ι → α}
    (h : Realizes kernel initialState write expected) :
    ComputeCorrect.Realizes_without_Rounding kernel initialState write (expected .triv) := by
  have := h .triv
  rw [ComputeKernel.execCorrectR_triv_iff] at this
  exact this

/-! ### Named invariant shapes -/

/-- The spec is independent of the rounding model: the observed dataflow
contains **no** rounding events, so the kernel's outputs equal the ℝ closed
form exactly, for every rounding behavior. This is the gating-GEMM shape. -/
def RoundFree {ι : Type} {α : Type}
    (expected : RoundingModel → ι → α) : Prop :=
  ∀ R : RoundingModel, expected R = expected .triv

/-- The spec is exactly one final quantization of an ℝ core: the strongest
statement a kernel with a narrow output channel can satisfy. This is the
fused-SwiGLU shape. -/
def SingleRounding {ι : Type}
    (expected : RoundingModel → ι → ℝ) (dtype : FloatDType)
    (core : ι → ℝ) : Prop :=
  ∀ (R : RoundingModel) (i : ι), expected R i = R.round dtype (core i)

/-- A `RoundFree` realization yields the exact ℝ statement for every model,
not only the trivial one. -/
theorem Realizes.exact_of_roundFree {ι : Type} {α : Type}
    [ComputeCorrect.OutputReadable α]
    {kernel : ComputeKernel} {initialState : BlockState}
    {write : ComputeCorrect.WriteMap ι}
    {expected : RoundingModel → ι → α}
    (h : Realizes kernel initialState write expected)
    (hfree : RoundFree expected) (R : RoundingModel) :
    ComputeKernel.ExecCorrectR R kernel initialState (fun s' =>
      ∀ i : ι, match write i with
        | some addr =>
            ComputeCorrect.OutputReadable.read (α := α) s' addr = ComputeCorrect.OutputReadable.embed (expected .triv i)
        | none => True) := by
  have := h R
  rwa [hfree R] at this

/-- Unpack a `Realizes` statement at one model and one successful execution of
the projected kernel: the raw per-lane output clause. Kernel-agnostic — usable
by any `Realizes` consumer that needs the per-write conclusion at a concrete
execution. -/
theorem Realizes.out {ι : Type} {α : Type}
    [ComputeCorrect.OutputReadable α]
    {k : ComputeKernel} {st : BlockState}
    {write : ComputeCorrect.WriteMap ι} {expected : RoundingModel → ι → α}
    (h : Realizes k st write expected) (R : RoundingModel)
    (hAlg : k.toAlgorithm? = Except.ok k.toAlgKernel)
    {s' : BlockState}
    (hExec : execR R k.toAlgKernel st = some s') :
    ∀ i : ι, match write i with
      | some addr => ComputeCorrect.OutputReadable.read (α := α) s' addr = ComputeCorrect.OutputReadable.embed (expected R i)
      | none => True := by
  have h' := (h R).2
  unfold ComputeKernel.AlgorithmCorrect at h'
  rw [hAlg] at h'
  exact h' st s' hExec rfl

end ComputeRefine

end VeriTile.Triton
