import bench.examples.RowWiseMax.Proofs.FPProblem
import bench.examples.RowWiseMax.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.RowWiseMax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.RowWiseMax.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem no_overflow (M : Algebra Ext) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (hn : n < 2147483648)
    (s : State Ext) (hw : s.pids 0 * n + B ≤ 2147483648) :
    NoOverflow M (row_wise_maxKernel "x" "y" n B) s ∧ NoOverflow M (row_wise_max_inlinedKernel "x" "y" n B) s := by
  obtain ⟨w1, w2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hB
  constructor <;>
    structural_no_overflow [row_wise_maxKernel, row_wise_max_inlinedKernel, ComputeKernel.surfaceBody, hB, hB', pos]

private theorem both_safe (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : 0 < B) (s : State Ext)
    (bounds : RegionName → Nat)
    (h0 : ∀ j : Fin B, s.pids 0 * n + j.val < bounds "x")
    (h1 : s.pids 0 < bounds "y") :
    TraceSafe M bounds (row_wise_maxKernel "x" "y" n B) s ∧ TraceSafe M bounds (row_wise_max_inlinedKernel "x" "y" n B) s := by
  constructor <;>
    simp [TraceSafe, row_wise_maxKernel, row_wise_max_inlinedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
      Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
      Safety.maskActive_unfold, run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
      numeric, numericLt, bop, natLt, natLe, store, Region.cast, ComputeDType.eraseDType,
      TileShape.axisDim, TileShape.eraseAxis, Broadcast.leftIndex, Broadcast.rightIndex, hB, h0, h1]
  all_goals first
    | assumption
    | (repeat' apply And.intro) <;> assumption

/-- Triton compiles the original only for these sizes, and then compiles the candidate. -/
theorem sizes (n B : Nat) (h : (row_wise_maxKernel "x" "y" n B).StandardSizes) :
    (row_wise_max_inlinedKernel "x" "y" n B).StandardSizes ∧ BlockSize B ∧ n < 2147483648 := by
  obtain ⟨h, c⟩ := h
  have hB : B.isPowerOfTwo ∧ B ≤ 1048576 := by
    simp [row_wise_maxKernel, row_wise_max_inlinedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis] at h
    tauto
  refine ⟨⟨?_, ?_⟩, ⟨hB.1, hB.2⟩, ?_⟩
  · simp [row_wise_maxKernel, row_wise_max_inlinedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis, hB]
  · simp [row_wise_maxKernel, row_wise_max_inlinedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, NumericDType.sub] at c ⊢
    try omega
  · simp [row_wise_maxKernel, row_wise_max_inlinedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq] at c
    omega

/-- The original has a standard launch, for every block length Triton accepts. -/
theorem legal_inputs (n B : Nat) (hB : BlockSize B) (hn : n < 2147483648) : (original n B).HasStandardLaunch := by
  have hB' := hB.le
  have pos := hB.pos
  refine (original n B).hasStandardLaunch_of_zero 0 B (by omega) ?_ (fun _ => pos) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 1 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, row_wise_maxKernel, row_wise_max_inlinedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, hB.pow, hB.le]
    all_goals omega
  · intro k _ j; change Fin 1 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 1 at k; fin_cases k
    change TileIndex [1] at j
    obtain rfl : j = (0, ()) := Subsingleton.elim _ _
    exact pos
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

theorem equivalence_proof (n B : Nat) (M : TritonConfig) (R : Rules) : original n B ≡[M, R] candidate n B := by
  refine of_kernels M R rfl rfl rfl (fun h => (sizes n B h).1) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have sz := sizes n B size
  have hB := sz.2.1
  have hw : s.pids 0 * n + B ≤ 2147483648 := window_end hB.pos fun i => by
    rw [← linearIndex_flat (i, ())]
    exact launch.read (0 : Fin 1) (i, ())
  have h0 (j : Fin B) : s.pids 0 * n + j.val < bounds "x" := by
    rw [← linearIndex_flat (j, ())]
    exact inb.2.1 (0 : Fin 1) (j, ()) trivial
  have h1 : s.pids 0 < bounds "y" := inb.2.2.1 (0 : Fin 1) (0, ()) trivial
  let A := backend r plans
  have no := no_overflow A n B hB.pow hB.le sz.2.2 s hw
  have safe := both_safe A n B hB.pos s bounds h0 h1
  let xs : Fin B → Ext := fun i => (s.mem "x" (s.pids 0 * n + i.val)).read .real
  obtain ⟨a, ra, va, fa⟩ := RowWiseMaxFPEquiv.original_run (hBlock := hB.pow) (hBlock' := hB.le) A n B hB.pos s xs (fun _ => rfl)
  obtain ⟨b, rb, vb, fb⟩ := RowWiseMaxFPEquiv.inlined_run (hBlock := hB.pow) (hBlock' := hB.le) A n B hB.pos s xs (fun _ => rfl)
  refine ⟨no.1, no.2, safe.1, safe.2, a, b, ra, rb, ?_, ?_, ?_⟩
  · intro o j _
    change Fin 1 at o
    fin_cases o
    change TileIndex [1] at j
    obtain rfl : j = (0, ()) := Subsingleton.elim _ _
    change a.mem "y" (s.pids 0) = b.mem "y" (s.pids 0)
    exact va.trans vb.symm
  · exact fun rg off outside => fa rg off (outside.1 (0 : Fin 1) (0, ()) trivial)
  · exact fun rg off outside => fb rg off (outside.1 (0 : Fin 1) (0, ()) trivial)

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.RowWiseMax.RoundedFP
