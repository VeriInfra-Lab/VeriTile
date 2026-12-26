import bench.examples.SoftmaxReciprocal.Proofs.FPProblem
import bench.examples.SoftmaxReciprocal.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.ReciprocalExceptional
import bench.examples.SoftmaxReciprocal.Proofs.RoundedGuards
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open SoftmaxReciprocalFPEquiv
open VeriTile.Bench.Examples.SoftmaxReciprocal.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem no_overflow (M : Algebra Ext) (B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576)
    (s : State Ext) (hw : s.pids 0 * B + B ≤ 2147483648) :
    NoOverflow M (originalKernel "x" "y" B) s ∧ NoOverflow M (reciprocalKernel "x" "y" B) s := by
  obtain ⟨w1, w2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hB
  constructor <;>
    structural_no_overflow [originalKernel, reciprocalKernel, stable_softmaxKernel, reciprocal_softmaxKernel, ComputeKernel.surfaceBody, hB, hB', pos]

private theorem both_safe (M : Algebra Ext) [M.ExactInt] (B : Nat) (hB : 0 < B) (s : State Ext)
    (bounds : RegionName → Nat)
    (h0 : ∀ j : Fin B, s.pids 0 * B + j.val < bounds "x")
    (h1 : ∀ j : Fin B, s.pids 0 * B + j.val < bounds "y") :
    TraceSafe M bounds (originalKernel "x" "y" B) s ∧ TraceSafe M bounds (reciprocalKernel "x" "y" B) s := by
  constructor <;>
    simp [TraceSafe, originalKernel, reciprocalKernel, stable_softmaxKernel, reciprocal_softmaxKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
      Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
      Safety.maskActive_unfold, run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
      numeric, numericLt, bop, natLt, natLe, store, Region.cast, ComputeDType.eraseDType,
      TileShape.axisDim, TileShape.eraseAxis, Broadcast.leftIndex, Broadcast.rightIndex, hB, h0, h1]
  all_goals first
    | assumption
    | (repeat' apply And.intro) <;> assumption

/-- Triton compiles the original only for these sizes, and then compiles the candidate. -/
theorem sizes (B : Nat) (h : (originalKernel "x" "y" B).StandardSizes) :
    (reciprocalKernel "x" "y" B).StandardSizes ∧ BlockSize B := by
  obtain ⟨h, c⟩ := h
  have hB : B.isPowerOfTwo ∧ B ≤ 1048576 := by
    simp [originalKernel, reciprocalKernel, stable_softmaxKernel, reciprocal_softmaxKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis] at h
    tauto
  refine ⟨⟨?_, ?_⟩, ⟨hB.1, hB.2⟩⟩
  · simp [originalKernel, reciprocalKernel, stable_softmaxKernel, reciprocal_softmaxKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis, hB]
  · simp [originalKernel, reciprocalKernel, stable_softmaxKernel, reciprocal_softmaxKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, NumericDType.sub] at c ⊢
    try omega

/-- The original has a standard launch, for every block length Triton accepts. -/
theorem legal_inputs (B : Nat) (hB : BlockSize B) : (original B).HasStandardLaunch := by
  have hB' := hB.le
  have pos := hB.pos
  refine (original B).hasStandardLaunch_of_zero 0 B (by omega) ?_ (fun _ => pos) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 1 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, originalKernel, reciprocalKernel, stable_softmaxKernel, reciprocal_softmaxKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, hB.pow, hB.le]
    all_goals omega
  · intro k _ j; change Fin 1 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 1 at k; fin_cases k <;> exact flat_lt j
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

/-- The public result handles all denominator constructors, rather than
requiring every valid reduction tree to have a finite nonzero sum. -/
theorem equivalence_proof (B : Nat) (M : TritonConfig) (R : Rules) : original B ≡[M, R] candidate B := by
  refine of_kernels M R rfl rfl rfl (fun h => (sizes B h).1) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have sz := sizes B size
  have hB := sz.2
  have hw : s.pids 0 * B + B ≤ 2147483648 := window_end hB.pos fun i => by
    rw [← linearIndex_flat (i, ())]
    exact launch.read (0 : Fin 1) (i, ())
  have h0 (j : Fin B) : s.pids 0 * B + j.val < bounds "x" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.1 (0 : Fin 1) (j, ()) trivial
  have h1 (j : Fin B) : s.pids 0 * B + j.val < bounds "y" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.2.1 (0 : Fin 1) (j, ()) trivial
  let A := backend r plans
  have no := no_overflow A B hB.pow hB.le s hw
  have safe := both_safe A B hB.pos s bounds h0 h1
  let x : Fin B → Ext := fun i => (s.mem "x" (s.pids 0 * B + i.val)).read .real
  have input_bounded (i : Fin B) : Bounded (x i) := by
    have c := cells (0 : Fin 1) (i, ()) trivial
    change s.mem "x" (s.pids 0 * B + TileShape.linearIndex [B] (i, ())) =
      Cell.mk .real (mapValue id .real (vals (0 : Fin 1) (i, ()))) at c
    rw [linearIndex_flat] at c
    have e : x i = vals (0 : Fin 1) (i, ()) := congrArg (fun c : Cell Ext => c.read .real) c
    rw [e]
    exact std (0 : Fin 1) (i, ()) trivial
  have hn := numerator_finite r plans B adm x input_bounded
  have hd := denominator_grid r plans B x
  obtain ⟨a, ra, va, fa⟩ := original_run (hBlock := hB.pow) (hBlock' := hB.le) A B adm s x (fun _ => rfl)
  obtain ⟨b, rb, vb, fb⟩ := reciprocal_run (hBlock := hB.pow) (hBlock' := hB.le) A B adm s x (fun _ => rfl)
  refine ⟨no.1, no.2, safe.1, safe.2, a, b, ra, rb, ?_, ?_, ?_⟩
  · intro o j _
    change Fin 1 at o
    fin_cases o
    obtain ⟨i, ⟨⟩⟩ := j
    change a.mem "y" (s.pids 0 * B + TileShape.linearIndex [B] (i, ())) =
      b.mem "y" (s.pids 0 * B + TileShape.linearIndex [B] (i, ()))
    rw [linearIndex_flat]
    have same : FP.Reciprocal.quotient .fp32 A (exponentials A B x i) (denominator A B x) =
        FP.Reciprocal.reciprocal .fp32 A (exponentials A B x i) (denominator A B x) :=
      reciprocal_all_denominators r plans ok (exponentials A B x i) (denominator A B x) (hn i) hd
    exact (va i).trans ((congrArg (fun v => Cell.mk .bf16 (output A v)) same).trans (vb i).symm)
  · intro rg off outside
    apply fa
    by_cases hr : rg = "y"
    · right
      intro j
      rw [← linearIndex_flat (j, ())]
      exact (outside.1 (0 : Fin 1) (j, ()) trivial).resolve_left (not_not_intro hr)
    · exact Or.inl hr
  · intro rg off outside
    apply fb
    by_cases hr : rg = "y"
    · right
      intro j
      rw [← linearIndex_flat (j, ())]
      exact (outside.1 (0 : Fin 1) (j, ()) trivial).resolve_left (not_not_intro hr)
    · exact Or.inl hr

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.SoftmaxReciprocal.RoundedFP
