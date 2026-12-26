import bench.examples.FusedSiLU.IO
import bench.examples.FusedSiLU.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! FusedSiLU computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` in int32. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.FusedSiLUCorrect
open VeriTile.Bench.Examples.FusedSiLU.Kernels
open VeriTile Triton

theorem fused_standard {B : Nat} {pid : Nat}
    (h : (fusedIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [fusedIO, fusedMathKernel, fused_siluKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem fused_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (fusedMathKernel "x" "gate" "residual" "out" B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [fusedMathKernel, fused_siluKernel, hB.pow, hle, hpos]

theorem fused_noOverflow (B : Nat) : (fusedIO B).NoOverflow := by
  refine .intro _ (by exact fused_flattenOk "x" "gate" "residual" "out" B) (fun b s hP h1 h2 h3 h4 h5 => ?_) fun _ _ _ s hP _ _ _ => ?_
  · obtain ⟨hB, -⟩ := fused_standard hP
    exact fused_traceSafe "x" "gate" "residual" "out" B b s h1 h2 h3 h4
  · obtain ⟨hB, hw⟩ := fused_standard hP
    exact fused_kernel_noOverflow B s hB hw

theorem unfused_standard {B : Nat} {pid : Nat}
    (h : (unfusedIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [unfusedIO, unfusedMathKernel, unfusedSiLUKernel, silu_gateKernel, silu_activationKernel,
    silu_residualKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem unfused_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (unfusedMathKernel "x" "gate" "residual" "z" "silu" "out" B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [unfusedMathKernel, unfusedSiLUKernel, silu_gateKernel, silu_activationKernel,
    silu_residualKernel, hB.pow, hle, hpos]

theorem unfused_noOverflow (B : Nat) : (unfusedIO B).NoOverflow := by
  refine .intro _ (by exact unfused_flattenOk "x" "gate" "residual" "z" "silu" "out" B) (fun b s hP h1 h2 h3 h4 h5 => ?_) fun _ _ _ s hP _ _ _ => ?_
  · obtain ⟨hB, -⟩ := unfused_standard hP
    exact unfused_traceSafe "x" "gate" "residual" "z" "silu" "out" B b s h1 h2 h3
      (h5 ⟨"z", fun pid => pid * B, B⟩ (by simp [unfusedIO]))
      (h5 ⟨"silu", fun pid => pid * B, B⟩ (by simp [unfusedIO])) h4
  · obtain ⟨hB, hw⟩ := unfused_standard hP
    exact unfused_kernel_noOverflow B s hB hw

end VeriTile.Bench.Examples.FusedSiLUCorrect
