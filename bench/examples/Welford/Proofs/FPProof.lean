import bench.examples.Welford.Proofs.FPProblem
import bench.examples.Welford.IO
import bench.examples.Welford.Contract
import bench.examples.Welford.Proofs.FP
import VeriTile.Triton.Float.CountConversionLaws
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import bench.examples.Welford.Proofs.BoundedExactSingle
import bench.examples.Welford.Proofs.AdmittedExecution
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.Welford.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.Welford.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

/-- Triton compiles the original only for these sizes, and then compiles the candidate. -/
theorem sizes (N stride : Nat) (h : (twopassWelfordKernel "x" "mean" "variance" N stride).StandardSizes) :
    (onlineWelfordKernel "x" "mean" "variance" N stride).StandardSizes ∧ BlockSize N := by
  obtain ⟨h, c⟩ := h
  have hN : N.isPowerOfTwo ∧ N ≤ 1048576 := by
    simp [twopassWelfordKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis] at h
    tauto
  refine ⟨⟨?_, ?_⟩, ⟨hN.1, hN.2⟩⟩
  · simp [onlineWelfordKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis, hN]
  · simp [twopassWelfordKernel, onlineWelfordKernel, ComputeKernel.surfaceBody] at c ⊢
    try omega

/-- The original has a standard launch, for every block length Triton accepts
and every row stride of 64 bits. -/
theorem legal_inputs (N stride : Nat) (hN : BlockSize N)
    (hs : stride ≤ 18446744073709551615) : (original N stride).HasStandardLaunch := by
  have hN' := hN.le
  have pos := hN.pos
  refine (original N stride).hasStandardLaunch_of_zero 0 N (by omega) ?_ (fun _ => pos) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 1 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, twopassWelfordKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis, hN.pow, hN.le]
    all_goals omega
  · intro k _ j; change Fin 1 at k; fin_cases k; exact flat_lt j
  · intro k _ j; change Fin 2 at k; fin_cases k <;>
      (obtain rfl : j = ((0 : Fin 1), ()) := Subsingleton.elim (α := TileIndex [1]) _ _
       exact pos)
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

theorem equivalence_proof (N stride : Nat) (M : TritonConfig) (R : Rules) :
    original N stride ≡[M, R] candidate N stride := by
  refine of_kernels M R rfl rfl rfl (fun h => (sizes N stride h).1) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have hN := (sizes N stride size).2
  have word : N < 2 ^ 64 := hN.le.trans_lt (by norm_num)
  have hw : s.pids 0 * stride + N ≤ 2147483648 := window_end hN.pos fun i => by
    rw [← linearIndex_flat (i, ())]
    exact launch.read (0 : Fin 1) (i, ())
  have len : s.pids 0 * stride + N ≤ bounds "x" := by
    have last : s.pids 0 * stride + (N - 1) < bounds "x" := by
      have h := inb.2.1 (0 : Fin 1) (⟨N - 1, Nat.sub_one_lt hN.pos.ne'⟩, ()) trivial
      change s.pids 0 * stride + TileShape.linearIndex [N] _ < bounds "x" at h
      rwa [linearIndex_flat] at h
    have := hN.pos
    omega
  let A := backend r plans
  have finite (i : Fin N) : ∃ a : ℝ, A.fp32Load
      ((s.mem "x" (s.pids 0 * stride + i.val)).read .real) = .fin a := by
    have c := cells (0 : Fin 1) (i, ()) trivial
    change s.mem "x" (s.pids 0 * stride + TileShape.linearIndex [N] (i, ())) =
      Cell.mk .real (mapValue id .real (vals (0 : Fin 1) (i, ()))) at c
    rw [linearIndex_flat] at c
    have e : (s.mem "x" (s.pids 0 * stride + i.val)).read .real = vals (0 : Fin 1) (i, ()) :=
      congrArg (fun c : Cell Ext => c.read .real) c
    obtain ⟨v, hv, bv⟩ := std (0 : Fin 1) (i, ()) trivial
    change vals (0 : Fin 1) (i, ()) = .fin v at hv
    rw [e, hv]
    exact Admitted.standard_load_finite r plans v bv
  choose x hx using finite
  have bm : 0 < bounds "mean" := inb.2.2.1 (0 : Fin 2) ((0 : Fin 1), ()) trivial
  have bv : 0 < bounds "variance" := inb.2.2.1 (1 : Fin 2) ((0 : Fin 1), ()) trivial
  obtain ⟨a, b, ra, rb, same, fa⟩ := admitted_outputs (hBlock := hN.pow) (hBlock' := hN.le) r ok plans
    "mean" "variance" stride x s hN.pos word (by decide) hx
  have no := no_overflow A N stride hN.pow hN.le s hw
  have safe := both_safe (hBlock := hN.pow) (hBlock' := hN.le) A N stride s bounds len bm bv
  have frame : (IO.FP.io Ext N stride (s.pids 0)).Frame vals s a := fun rg off outside =>
    fa rg off (outside.1 (0 : Fin 2) ((0 : Fin 1), ()) trivial) (outside.1 (1 : Fin 2) ((0 : Fin 1), ()) trivial)
  refine ⟨no.1, no.2, safe.1, safe.2, a, b, ra, rb, ?_, frame, ?_⟩
  · intro o j _; rw [same]
  · intro rg off outside; rw [← same]; exact frame rg off outside

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.Welford.RoundedFP
