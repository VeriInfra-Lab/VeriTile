import bench.examples.FusedLayerNorm.Proofs.FPProblem
import bench.examples.FusedLayerNorm.IO
import bench.examples.FusedLayerNorm.Contract
import bench.examples.FusedLayerNorm.Proofs.FP
import VeriTile.Triton.Float.CountConversionLaws
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
import bench.examples.FusedLayerNorm.Proofs.BoundedExactSingle
import bench.examples.FusedLayerNorm.Proofs.AdmittedExecution
import VeriTile.Triton.Float.Rounded.KernelRun

namespace VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt RoundedKernelPair
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

/-- Triton compiles the original only for these sizes, and then compiles the candidate. -/
theorem sizes (N stride : Nat) (ε : ℝ) (h : (twoPassLayerNormKernel "x" "gamma" "beta" "y" N stride ε).StandardSizes) :
    (fusedLayerNormKernel "x" "gamma" "beta" "y" N stride ε).StandardSizes ∧ BlockSize N := by
  obtain ⟨h, c⟩ := h
  have hN : N.isPowerOfTwo ∧ N ≤ 1048576 := by
    simp [twoPassLayerNormKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis] at h
    tauto
  refine ⟨⟨?_, ?_⟩, ⟨hN.1, hN.2⟩⟩
  · simp [fusedLayerNormKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis, hN]
  · simp [twoPassLayerNormKernel, fusedLayerNormKernel, ComputeKernel.surfaceBody] at c ⊢
    try omega

/-- The original has a standard launch, for every block length Triton accepts
and every row stride of 64 bits. -/
theorem legal_inputs (N stride : Nat) (ε : ℝ) (hN : BlockSize N)
    (hs : stride ≤ 18446744073709551615) : (original N stride ε).HasStandardLaunch := by
  have hN' := hN.le
  have pos := hN.pos
  refine (original N stride ε).hasStandardLaunch_of_zero 0 N (by omega) ?_ (fun _ => pos) ?_ ?_ ?_ ?_ ?_
  · intro k; change Fin 3 at k; fin_cases k <;> rfl
  · intro _ l hl
    rw [List.mem_singleton.mp hl]
    constructor <;> simp [KernelLaunch.at, twoPassLayerNormKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis, hN.pow, hN.le]
    all_goals omega
  · intro k _ j; change Fin 3 at k; fin_cases k
    · exact flat_lt j
    all_goals exact flat_lt (base := 0) j
  · intro k _ j; change Fin 1 at k; fin_cases k; exact flat_lt j
  · intro k; exact k.elim0
  · simp [IO.FP.io, Fin.forall_fin_succ]

theorem equivalence_proof (N stride : Nat) (ε : ℝ) (M : TritonConfig) (R : Rules) :
    original N stride ε ≡[M, R] candidate N stride ε := by
  refine of_kernels M R rfl rfl rfl (fun h => (sizes N stride ε h).1) ?_
  intro r ok plans pid vals adm std launch size bounds inb s hs cells
  obtain rfl : s.pids 0 = pid := by rw [hs]; rfl
  have hN := (sizes N stride ε size).2
  have word : N < 2 ^ 64 := hN.le.trans_lt (by norm_num)
  have hw : s.pids 0 * stride + N ≤ 2147483648 := window_end hN.pos fun i => by
    rw [← linearIndex_flat (i, ())]
    exact launch.read (0 : Fin 3) (i, ())
  have len : s.pids 0 * stride + N ≤ bounds "x" := by
    have last : s.pids 0 * stride + (N - 1) < bounds "x" := by
      have h := inb.2.1 (0 : Fin 3) (⟨N - 1, Nat.sub_one_lt hN.pos.ne'⟩, ()) trivial
      change s.pids 0 * stride + TileShape.linearIndex [N] _ < bounds "x" at h
      rwa [linearIndex_flat] at h
    have := hN.pos
    omega
  let A := backend r plans
  have finite (i : Fin N) : ∃ a : ℝ, A.fp32Load
      ((s.mem "x" (s.pids 0 * stride + i.val)).read .real) = .fin a := by
    have c := cells (0 : Fin 3) (i, ()) trivial
    change s.mem "x" (s.pids 0 * stride + TileShape.linearIndex [N] (i, ())) =
      Cell.mk .real (mapValue id .real (vals (0 : Fin 3) (i, ()))) at c
    rw [linearIndex_flat] at c
    have e : (s.mem "x" (s.pids 0 * stride + i.val)).read .real = vals (0 : Fin 3) (i, ()) :=
      congrArg (fun c : Cell Ext => c.read .real) c
    obtain ⟨v, hv, bv⟩ := std (0 : Fin 3) (i, ()) trivial
    change vals (0 : Fin 3) (i, ()) = .fin v at hv
    rw [e, hv]
    exact Admitted.standard_load_finite r plans v bv
  choose x hx using finite
  have bg (i : Fin N) : i.val < bounds "gamma" := by
    have h := inb.2.1 (1 : Fin 3) (i, ()) trivial
    change 0 + TileShape.linearIndex [N] (i, ()) < bounds "gamma" at h
    rwa [linearIndex_flat, Nat.zero_add] at h
  have bb (i : Fin N) : i.val < bounds "beta" := by
    have h := inb.2.1 (2 : Fin 3) (i, ()) trivial
    change 0 + TileShape.linearIndex [N] (i, ()) < bounds "beta" at h
    rwa [linearIndex_flat, Nat.zero_add] at h
  have out (i : Fin N) : s.pids 0 * stride + i.val < bounds "y" := by
    rw [← linearIndex_flat (i, ())]
    exact inb.2.2.1 (0 : Fin 1) (i, ()) trivial
  let gs : Fin N → Ext := fun i => A.fp32Load ((s.mem "gamma" i.val).read .real)
  let bs : Fin N → Ext := fun i => A.fp32Load ((s.mem "beta" i.val).read .real)
  obtain ⟨a, b, ra, rb, same, fa⟩ := admitted_outputs r ok plans "gamma" "beta" "y" stride ε x gs bs s
    hN.pow hN.le hN.pos word hx (fun _ => rfl) (fun _ => rfl)
  have no := no_overflow A N stride ε hN.pow hN.le s hw
  have safe := both_safe A N stride ε s bounds len bg bb out
  have frame : (IO.FP.io Ext N stride ε (s.pids 0)).Frame vals s a := by
    intro rg off outside
    apply fa
    by_cases hr : rg = "y"
    · right
      intro i
      rw [← linearIndex_flat (i, ())]
      exact (outside.1 (0 : Fin 1) (i, ()) trivial).resolve_left (not_not_intro hr)
    · exact Or.inl hr
  refine ⟨no.1, no.2, safe.1, safe.2, a, b, ra, rb, ?_, frame, ?_⟩
  · intro o j _; rw [same]
  · intro rg off outside; rw [← same]; exact frame rg off outside

#axiomsClean legal_inputs
#axiomsClean equivalence_proof
end
end VeriTile.Bench.Examples.FusedLayerNorm.RoundedFP
