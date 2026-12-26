import bench.examples.FusedSwiglu.Proofs.FPProblem
import bench.examples.FusedSwiglu.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.FusedSwiglu.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem no_overflow (M : Algebra Ext) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (hn : n < 2147483648)
    (s : State Ext) (hw : s.pids 0 * B + B ≤ 2147483648) :
    NoOverflow M (swiglu_unfused "X" "Y" "S" "OUT" n B) s ∧ NoOverflow M (swiglu_fusedKernel "X" "Y" "OUT" n B) s := by
  obtain ⟨w1, w2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hB
  constructor
  · refine noOverflow_seq M _ _ _ s fun k hk t ht => ?_
    rw [← ht] at w1 w2 ⊢
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl
    · structural_no_overflow [silu_stepKernel, hB, hB', pos]
    · structural_no_overflow [mul_stepKernel, hB, hB', pos]
  · structural_no_overflow [swiglu_fusedKernel, hB, hB', pos]

private theorem both_safe (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : 0 < B) (s : State Ext)
    (bounds : RegionName → Nat)
    (h0 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "X")
    (h1 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "Y")
    (h2 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "OUT")
    (h3 : ∀ j : Fin B, s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "S") :
    TraceSafe M bounds (swiglu_unfused "X" "Y" "S" "OUT" n B) s ∧ TraceSafe M bounds (swiglu_fusedKernel "X" "Y" "OUT" n B) s := by
  constructor <;>
    simp [TraceSafe, swiglu_unfused, silu_stepKernel, mul_stepKernel, swiglu_fusedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
      Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
      Safety.maskActive_unfold, run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
      numeric, numericLt, bop, natLt, natLe, store, Region.cast, ComputeDType.eraseDType,
      TileShape.axisDim, TileShape.eraseAxis, Broadcast.leftIndex, Broadcast.rightIndex, hB, h0, h1, h2, h3]
  all_goals first
    | assumption
    | (repeat' apply And.intro) <;> assumption

/-- Triton compiles the original only for these sizes, and then compiles the candidate. -/
theorem sizes (n B : Nat) (h : (swiglu_unfused "X" "Y" "S" "OUT" n B).StandardSizes) :
    (swiglu_fusedKernel "X" "Y" "OUT" n B).StandardSizes ∧ BlockSize B ∧ n < 2147483648 := by
  obtain ⟨h, c⟩ := h
  have hB : B.isPowerOfTwo ∧ B ≤ 1048576 := by
    simp [swiglu_unfused, silu_stepKernel, mul_stepKernel, swiglu_fusedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis] at h
    tauto
  refine ⟨⟨?_, ?_⟩, ⟨hB.1, hB.2⟩, ?_⟩
  · simp [swiglu_unfused, silu_stepKernel, mul_stepKernel, swiglu_fusedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis, hB]
  · simp [swiglu_unfused, silu_stepKernel, mul_stepKernel, swiglu_fusedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, NumericDType.sub] at c ⊢
    try omega
  · simp [swiglu_unfused, silu_stepKernel, mul_stepKernel, swiglu_fusedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq] at c
    omega

/-- The original has a standard launch, for every block length Triton accepts. -/
theorem legal_inputs (n B : Nat) (hB : BlockSize B) (hn : n < 2147483648) : (original n B).HasStandardLaunch := by
  have hB' := hB.le
  have pos := hB.pos
  refine (original n B).hasStandardLaunch_of_zero 0 B (by omega) ?_ (fun _ => trivial) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 2 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, swiglu_unfused, silu_stepKernel, mul_stepKernel, swiglu_fusedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, hB.pow, hB.le]
    all_goals omega
  · intro k _ j; change Fin 2 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 1 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 1 at k; fin_cases k <;> exact flat_lt j
  · simp [IO.FP.io, Fin.forall_fin_succ]

theorem equivalence_proof (n B : Nat) (M : TritonConfig) (R : Rules) : original n B ≡[M, R] candidate n B := by
  refine of_kernels M R rfl rfl rfl (fun h => (sizes n B h).1) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have sz := sizes n B size
  have hB := sz.2.1
  have hw : s.pids 0 * B + B ≤ 2147483648 := window_end hB.pos fun i => by
    rw [← linearIndex_flat (i, ())]
    exact launch.read (0 : Fin 2) (i, ())
  have h0 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "X" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.1 (0 : Fin 2) (j, ()) hj
  have h1 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "Y" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.1 (1 : Fin 2) (j, ()) hj
  have h2 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "OUT" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.2.1 (0 : Fin 1) (j, ()) hj
  have h3 (j : Fin B) : s.pids 0 * B + j.val < n → s.pids 0 * B + j.val < bounds "S" := by
    intro hj
    rw [← linearIndex_flat (j, ())] at hj ⊢
    exact inb.2.2.2 (0 : Fin 1) (j, ()) hj
  let A := backend r plans
  have no := no_overflow A n B hB.pow hB.le sz.2.2 s hw
  have safe := both_safe A n B hB.pos s bounds h0 h1 h2 h3
  let mem (b : RegionName) (j : Fin B) : Ext := (s.mem b (s.pids 0 * B + j.val)).read .real
  obtain ⟨a, ra, va, fa⟩ := FusedSwigluFPEquiv.unfused_run (hBlock := hB.pow) (hBlock' := hB.le) A n B s
    (mem "X") (mem "Y") (fun _ _ => rfl) (fun _ _ => rfl)
  obtain ⟨b, rb, vb, _, fb⟩ := FusedSwigluFPEquiv.fused_run (hBlock := hB.pow) (hBlock' := hB.le) A n B s
    (mem "X") (mem "Y") (fun _ _ => rfl) (fun _ _ => rfl)
  refine ⟨no.1, no.2, safe.1, safe.2, a, b, ra, rb, ?_, ?_, ?_⟩
  · intro o j act
    change Fin 1 at o
    fin_cases o
    obtain ⟨j, ⟨⟩⟩ := j
    change s.pids 0 * B + TileShape.linearIndex [B] (j, ()) < n at act
    change a.mem "OUT" (s.pids 0 * B + TileShape.linearIndex [B] (j, ())) =
      b.mem "OUT" (s.pids 0 * B + TileShape.linearIndex [B] (j, ()))
    rw [linearIndex_flat] at act ⊢
    exact (va j act).trans (vb j act).symm
  · intro rg off outside
    apply fa
    · by_cases hr : rg = "OUT"
      · right
        intro j hj
        have hh := outside.1 (0 : Fin 1) (j, ()) (by rw [← linearIndex_flat (j, ())] at hj; exact hj)
        rw [← linearIndex_flat (j, ())]
        exact hh.resolve_left (not_not_intro hr)
      · exact Or.inl hr
    · by_cases hr : rg = "S"
      · right
        intro j hj
        have hh := outside.2 (0 : Fin 1) (j, ()) (by rw [← linearIndex_flat (j, ())] at hj; exact hj)
        rw [← linearIndex_flat (j, ())]
        exact hh.resolve_left (not_not_intro hr)
      · exact Or.inl hr
  · intro rg off outside
    apply fb
    · by_cases hr : rg = "OUT"
      · right
        intro j hj
        have hh := outside.1 (0 : Fin 1) (j, ()) (by rw [← linearIndex_flat (j, ())] at hj; exact hj)
        rw [← linearIndex_flat (j, ())]
        exact hh.resolve_left (not_not_intro hr)
      · exact Or.inl hr

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.FusedSwiglu.RoundedFP
