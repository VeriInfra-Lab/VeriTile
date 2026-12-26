import bench.examples.FusedSiLU.Proofs.FPProblem
import bench.examples.FusedSiLU.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.FusedSiLU.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.FusedSiLU.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem no_overflow (M : Algebra Ext) (B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576)
    (s : State Ext) (hw : s.pids 0 * B + B ≤ 2147483648) :
    NoOverflow M (unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B) s ∧ NoOverflow M (fused_siluKernel "x" "gate" "residual" "out" B) s := by
  obtain ⟨w1, w2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hB
  constructor
  · refine noOverflow_seq M _ _ _ s fun k hk t ht => ?_
    rw [← ht] at w1 w2 ⊢
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl | rfl
    · structural_no_overflow [silu_gateKernel, hB, hB', pos]
    · structural_no_overflow [silu_activationKernel, hB, hB', pos]
    · structural_no_overflow [silu_residualKernel, hB, hB', pos]
  · structural_no_overflow [fused_siluKernel, hB, hB', pos]

private theorem both_safe (M : Algebra Ext) [M.ExactInt] (B : Nat) (hB : 0 < B) (s : State Ext)
    (bounds : RegionName → Nat)
    (h0 : ∀ j : Fin B, s.pids 0 * B + j.val < bounds "x")
    (h1 : ∀ j : Fin B, s.pids 0 * B + j.val < bounds "gate")
    (h2 : ∀ j : Fin B, s.pids 0 * B + j.val < bounds "residual")
    (h3 : ∀ j : Fin B, s.pids 0 * B + j.val < bounds "out")
    (h4 : ∀ j : Fin B, s.pids 0 * B + j.val < bounds "z")
    (h5 : ∀ j : Fin B, s.pids 0 * B + j.val < bounds "silu") :
    TraceSafe M bounds (unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B) s ∧ TraceSafe M bounds (fused_siluKernel "x" "gate" "residual" "out" B) s := by
  constructor <;>
    simp [TraceSafe, unfusedSiLUKernel, silu_gateKernel, silu_activationKernel, silu_residualKernel, fused_siluKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
      Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
      Safety.maskActive_unfold, run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
      numeric, numericLt, bop, natLt, natLe, store, Region.cast, ComputeDType.eraseDType,
      TileShape.axisDim, TileShape.eraseAxis, Broadcast.leftIndex, Broadcast.rightIndex, hB, h0, h1, h2, h3, h4, h5]
  all_goals first
    | assumption
    | (repeat' apply And.intro) <;> assumption

/-- Triton compiles the original only for these sizes, and then compiles the candidate. -/
theorem sizes (B : Nat) (h : (unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B).StandardSizes) :
    (fused_siluKernel "x" "gate" "residual" "out" B).StandardSizes ∧ BlockSize B := by
  obtain ⟨h, c⟩ := h
  have hB : B.isPowerOfTwo ∧ B ≤ 1048576 := by
    simp [unfusedSiLUKernel, silu_gateKernel, silu_activationKernel, silu_residualKernel, fused_siluKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis] at h
    tauto
  refine ⟨⟨?_, ?_⟩, ⟨hB.1, hB.2⟩⟩
  · simp [unfusedSiLUKernel, silu_gateKernel, silu_activationKernel, silu_residualKernel, fused_siluKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis, hB]
  · simp [unfusedSiLUKernel, silu_gateKernel, silu_activationKernel, silu_residualKernel, fused_siluKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, NumericDType.sub] at c ⊢
    try omega

/-- The original has a standard launch, for every block length Triton accepts. -/
theorem legal_inputs (B : Nat) (hB : BlockSize B) : (original B).HasStandardLaunch := by
  have hB' := hB.le
  have pos := hB.pos
  refine (original B).hasStandardLaunch_of_zero 0 B (by omega) ?_ (fun _ => trivial) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 3 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, unfusedSiLUKernel, silu_gateKernel, silu_activationKernel, silu_residualKernel, fused_siluKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, hB.pow, hB.le]
    all_goals omega
  · intro k _ j; change Fin 3 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 1 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 2 at k; fin_cases k <;> exact flat_lt j
  · simp [IO.FP.io, Fin.forall_fin_succ]

theorem equivalence_proof (B : Nat) (M : TritonConfig) (R : Rules) : original B ≡[M, R] candidate B := by
  refine of_kernels M R rfl rfl rfl (fun h => (sizes B h).1) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have sz := sizes B size
  have hB := sz.2
  have hw : s.pids 0 * B + B ≤ 2147483648 := window_end hB.pos fun i => by
    rw [← linearIndex_flat (i, ())]
    exact launch.read (0 : Fin 3) (i, ())
  have h0 (j : Fin B) : s.pids 0 * B + j.val < bounds "x" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.1 (0 : Fin 3) (j, ()) trivial
  have h1 (j : Fin B) : s.pids 0 * B + j.val < bounds "gate" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.1 (1 : Fin 3) (j, ()) trivial
  have h2 (j : Fin B) : s.pids 0 * B + j.val < bounds "residual" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.1 (2 : Fin 3) (j, ()) trivial
  have h3 (j : Fin B) : s.pids 0 * B + j.val < bounds "out" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.2.1 (0 : Fin 1) (j, ()) trivial
  have h4 (j : Fin B) : s.pids 0 * B + j.val < bounds "z" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.2.2 (0 : Fin 2) (j, ()) trivial
  have h5 (j : Fin B) : s.pids 0 * B + j.val < bounds "silu" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.2.2 (1 : Fin 2) (j, ()) trivial
  let A := backend r plans
  have no := no_overflow A B hB.pow hB.le s hw
  have safe := both_safe A B hB.pos s bounds h0 h1 h2 h3 h4 h5
  let mem (b : RegionName) (j : Fin B) : Ext := (s.mem b (s.pids 0 * B + j.val)).read .real
  obtain ⟨a, ra, va, fa⟩ := FusedSiLUFPEquiv.unfused_run (hBlock := hB.pow) (hBlock' := hB.le) A B s
    (mem "x") (mem "gate") (mem "residual") (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  obtain ⟨b, rb, vb, _, fb⟩ := FusedSiLUFPEquiv.fused_run (hBlock := hB.pow) (hBlock' := hB.le) A B s
    (mem "x") (mem "gate") (mem "residual") (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  refine ⟨no.1, no.2, safe.1, safe.2, a, b, ra, rb, ?_, ?_, ?_⟩
  · intro o j _
    change Fin 1 at o
    fin_cases o
    obtain ⟨j, ⟨⟩⟩ := j
    change a.mem "out" (s.pids 0 * B + TileShape.linearIndex [B] (j, ())) =
      b.mem "out" (s.pids 0 * B + TileShape.linearIndex [B] (j, ()))
    rw [linearIndex_flat]
    exact (va j).trans (vb j).symm
  · intro rg off outside
    apply fa
    · by_cases hr : rg = "out"
      · right
        intro j
        rw [← linearIndex_flat (j, ())]
        exact (outside.1 (0 : Fin 1) (j, ()) trivial).resolve_left (not_not_intro hr)
      · exact Or.inl hr
    · by_cases hr : rg = "z"
      · right
        intro j
        rw [← linearIndex_flat (j, ())]
        exact (outside.2 (0 : Fin 2) (j, ()) trivial).resolve_left (not_not_intro hr)
      · exact Or.inl hr
    · by_cases hr : rg = "silu"
      · right
        intro j
        rw [← linearIndex_flat (j, ())]
        exact (outside.2 (1 : Fin 2) (j, ()) trivial).resolve_left (not_not_intro hr)
      · exact Or.inl hr
  · intro rg off outside
    apply fb
    · by_cases hr : rg = "out"
      · right
        intro j
        rw [← linearIndex_flat (j, ())]
        exact (outside.1 (0 : Fin 1) (j, ()) trivial).resolve_left (not_not_intro hr)
      · exact Or.inl hr

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.FusedSiLU.RoundedFP
