import bench.examples.RowWiseSum.Proofs.FPProblem
import bench.examples.RowWiseSum.Proofs.LegacyFPEquiv
import VeriTile.Triton.Float.Rounded.AdmittedWelfordStats
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.RowWiseSum.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open FP.Equational FP.ReductionSchedule FP.ScalarReduction
open RowWiseSumFPEquiv
open VeriTile.Bench.Examples.RowWiseSum.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem no_overflow (M : Algebra Ext) (n B : Nat) (hB : B.isPowerOfTwo) (hB' : B ≤ 1048576) (hn : n < 2147483648)
    (s : State Ext) (hw : s.pids 0 * n + B ≤ 2147483648) :
    NoOverflow M (row_wise_sumKernel "x" "y" n B) s ∧ NoOverflow M (row_wise_sum_reversedKernel "x" "y" n B) s := by
  obtain ⟨w1, w2⟩ := int_window hw
  have pos := Nat.pos_of_isPowerOfTwo hB
  have nonneg : ∀ a : Fin B, (0 : Int) ≤ (s.pids 0 : Int) * (n : Int) + ((B : Int) - 1 - ((a.val : Nat) : Int)) := by
    intro a
    omega
  constructor <;>
    structural_no_overflow [row_wise_sumKernel, row_wise_sum_reversedKernel, ComputeKernel.surfaceBody, hB, hB', pos, nonneg]

private theorem both_safe (M : Algebra Ext) [M.ExactInt] (n B : Nat) (hB : 0 < B) (s : State Ext)
    (bounds : RegionName → Nat)
    (h0 : ∀ j : Fin B, s.pids 0 * n + j.val < bounds "x")
    (h1 : s.pids 0 < bounds "y") :
    TraceSafe M bounds (row_wise_sumKernel "x" "y" n B) s ∧ TraceSafe M bounds (row_wise_sum_reversedKernel "x" "y" n B) s := by
  have hB1 : 1 ≤ B := hB
  have hlanes : ∀ x : Fin B, x.val ≤ B - 1 := fun x => by omega
  have nonneg : ∀ a : Fin B, (0 : Int) ≤ (s.pids 0 : Int) * (n : Int) + ((B : Int) - 1 - ((a.val : Nat) : Int)) := by
    intro a
    have := Int.mul_nonneg (Int.natCast_nonneg (s.pids 0)) (Int.natCast_nonneg n)
    omega
  have haddr : ∀ a : Fin B, Int.toNat ((s.pids 0 : Int) * (n : Int) + ((B : Int) - 1 - ((a.val : Nat) : Int))) =
      s.pids 0 * n + (B - 1 - a.val) := by
    intro a
    have : (s.pids 0 : Int) * (n : Int) = ((s.pids 0 * n : Nat) : Int) := by push_cast; rfl
    omega
  have hrev : ∀ i : Fin B, s.pids 0 * n + (B - 1 - i.val) < bounds "x" := fun i => by
    have h := h0 i.rev
    rwa [show i.rev.val = B - 1 - i.val by rw [Fin.val_rev]; omega] at h
  constructor <;>
    simp [TraceSafe, row_wise_sumKernel, row_wise_sum_reversedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
      Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
      Safety.maskActive_unfold, run, step, evalExpr, evalComputeOp, evalOp_unfold, Option.bind,
      numeric, numericLt, bop, natLt, natLe, store, Region.cast, ComputeDType.eraseDType,
      TileShape.axisDim, TileShape.eraseAxis, Broadcast.leftIndex, Broadcast.rightIndex, hB, h0, h1, hB1, hlanes, hrev, haddr, nonneg]
  all_goals first
    | assumption
    | (repeat' apply And.intro) <;> assumption

/-- Triton compiles the original only for these sizes, and then compiles the candidate. -/
theorem sizes (n B : Nat) (h : (row_wise_sumKernel "x" "y" n B).StandardSizes) :
    (row_wise_sum_reversedKernel "x" "y" n B).StandardSizes ∧ BlockSize B ∧ n < 2147483648 := by
  obtain ⟨h, c⟩ := h
  have hB : B.isPowerOfTwo ∧ B ≤ 1048576 := by
    simp [row_wise_sumKernel, row_wise_sum_reversedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis] at h
    tauto
  refine ⟨⟨?_, ?_⟩, ⟨hB.1, hB.2⟩, ?_⟩
  · simp [row_wise_sumKernel, row_wise_sum_reversedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, TileShape.eraseAxis, hB]
  · simp [row_wise_sumKernel, row_wise_sum_reversedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq, NumericDType.sub] at c ⊢
    try omega
  · simp [row_wise_sumKernel, row_wise_sum_reversedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq] at c
    omega

/-- The original has a standard launch, for every block length Triton accepts. -/
theorem legal_inputs (n B : Nat) (hB : BlockSize B) (hn : n < 2147483648) : (original n B).HasStandardLaunch := by
  have hB' := hB.le
  have pos := hB.pos
  refine (original n B).hasStandardLaunch_of_zero 0 B (by omega) ?_ (fun _ => trivial) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 1 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, row_wise_sumKernel, row_wise_sum_reversedKernel, ComputeKernel.surfaceBody, ComputeKernel.seq,
      TileShape.eraseAxis, hB.pow, hB.le]
    all_goals omega
  · intro k _ j; change Fin 1 at k; fin_cases k <;> exact flat_lt j
  · intro k _ j; change Fin 1 at k; fin_cases k
    change TileIndex [1] at j
    obtain rfl : j = (0, ()) := Subsingleton.elim _ _
    exact pos
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

/-- Both lane orders give the same sum. The loaded values are finite, and fp32
addition is exact under every rounding that admits the rule table, so each
order gives the real sum of the loaded values. -/
theorem reduction_agrees (r : Rounding) (ok : AdmitsTable r) (plans : Plans)
    (B : Nat) (xs : Fin B → Ext) (std : ∀ i, Bounded (xs i)) :
    reducedValue (RoundedKernelPair.backend r plans) B xs =
      reducedValue (RoundedKernelPair.backend r plans) B (fun j => xs j.rev) := by
  have load (i : Fin B) : ∃ b : ℝ, (RoundedKernelPair.backend r plans).fp32Load (xs i) = .fin b := by
    obtain ⟨a, ha, hb⟩ := std i
    rw [ha]
    exact Admitted.standard_load_finite r plans a hb
  choose f hf using load
  let p := plan B plans.sums
  let x : Fin B → Ext := fun j => (RoundedKernelPair.backend r plans).fp32Load (xs j)
  have a := Admitted.tree_exact r ok plans x f hf p.tree
  have b := Admitted.tree_exact r ok plans x f hf (reindex p Fin.revPerm).tree
  have leaves : (p.tree.leaves.map fun o => o.elim 0 f).sum =
      ((reindex p Fin.revPerm).tree.leaves.map fun o => o.elim 0 f).sum :=
    ((p.valid.trans (reindex p Fin.revPerm).valid.symm).map _).sum_eq
  have e := a.trans ((congrArg Ext.fin leaves).trans b.symm)
  change value (algebraOf r plans) x _ p.tree =
    value (algebraOf r plans) x _ (reindexTree Fin.revPerm p.tree) at e
  rw [value_reindex] at e
  exact e

/-- The public statement, for every program id, size and standard launch. -/
theorem equivalence_proof (n B : Nat) (M : TritonConfig) (R : Rules) :
    original n B ≡[M, R] candidate n B := by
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
  obtain ⟨a, ra, va, fa⟩ := original_run (hBlock := hB.pow) (hBlock' := hB.le) A n B s xs (fun _ => rfl)
  obtain ⟨b, rb, vb, fb⟩ := reversed_run (hBlock := hB.pow) (hBlock' := hB.le) A n B hB.pos s xs (fun _ => rfl)
  have bounded (i : Fin B) : Bounded (xs i) := by
    have h := cells (0 : Fin 1) (i, ()) trivial
    change s.mem "x" (s.pids 0 * n + TileShape.linearIndex [B] (i, ())) =
      Cell.mk .real (vals (0 : Fin 1) (i, ())) at h
    rw [linearIndex_flat] at h
    change Bounded ((s.mem "x" (s.pids 0 * n + i.val)).read .real)
    rw [h]
    exact std (0 : Fin 1) (i, ()) trivial
  have same : reducedValue A B xs = reducedValue A B (fun j => xs j.rev) :=
    reduction_agrees r ok plans B xs bounded
  refine ⟨no.1, no.2, safe.1, safe.2, a, b, ra, rb, ?_, ?_, ?_⟩
  · intro o j _
    change Fin 1 at o
    fin_cases o
    change TileIndex [1] at j
    obtain rfl : j = (0, ()) := Subsingleton.elim _ _
    change a.mem "y" (s.pids 0) = b.mem "y" (s.pids 0)
    exact va.trans ((congrArg (Cell.mk .real) same).trans vb.symm)
  · exact fun rg off outside => fa rg off (outside.1 (0 : Fin 1) (0, ()) trivial)
  · exact fun rg off outside => fb rg off (outside.1 (0 : Fin 1) (0, ()) trivial)

#axiomsClean legal_inputs
#axiomsClean reduction_agrees
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.RowWiseSum.RoundedFP
