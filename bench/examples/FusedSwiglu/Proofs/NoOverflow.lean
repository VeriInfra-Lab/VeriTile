import bench.examples.FusedSwiglu.IO
import bench.examples.FusedSwiglu.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! FusedSwiglu computes no integer outside its Triton type.

Triton computes `offsets = pid * B + tl.arange(0, B)` in int32 for every
lane, before the mask `offsets < n`. The program's window ends by 2^31 in a
standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.FusedSwigluCorrect
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
open VeriTile Triton
set_option maxHeartbeats 1600000

theorem fused_standard {n B : Nat} {pid : Nat}
    (h : (fusedIO n B).StandardLaunch pid) :
    BlockSize B ∧ n ≤ 2147483647 ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [fusedIO, swiglu_fused_math, swiglu_fusedKernel]
  exact ⟨⟨h1.1, h1.2⟩, by omega, h3⟩

theorem fused_kernel_noOverflow (n B : Nat) (s : BlockState) (hB : BlockSize B) (hn : n ≤ 2147483647)
    (hw : s.pid * B + B ≤ 2147483648) :
    (swiglu_fused_math "x" "y" "out" n B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [swiglu_fused_math, swiglu_fusedKernel, hB.pow, hle, hpos]

theorem fused_noOverflow (n B : Nat) : (fusedIO n B).NoOverflow := by
  refine .intro _ (by exact fused_flattenOk "x" "y" "out" n B) (fun b s hP h1 h2 h3 h4 => ?_) fun _ _ s hP _ _ => ?_
  · obtain ⟨hB, -⟩ := fused_standard hP
    exact fused_traceSafe "x" "y" "out" n B b s h1 h2 h3
  · obtain ⟨hB, hn, hw⟩ := fused_standard hP
    exact fused_kernel_noOverflow n B s hB hn hw

theorem unfused_standard {n B : Nat} {pid : Nat}
    (h : (unfusedIO n B).StandardLaunch pid) :
    BlockSize B ∧ n ≤ 2147483647 ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [unfusedIO, swiglu_unfused_math, swiglu_unfused, silu_stepKernel, mul_stepKernel]
  exact ⟨⟨h1.1, h1.2⟩, by omega, h3⟩

theorem unfused_kernel_noOverflow (n B : Nat) (s : BlockState) (hB : BlockSize B) (hn : n ≤ 2147483647)
    (hw : s.pid * B + B ≤ 2147483648) :
    (swiglu_unfused_math "x" "y" "s" "out" n B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [swiglu_unfused_math, swiglu_unfused, silu_stepKernel, mul_stepKernel, hB.pow, hle, hpos, BlockState.foldl_writeMem_prop_masked_pids]

theorem unfused_noOverflow (n B : Nat) : (unfusedIO n B).NoOverflow := by
  refine .intro _ (by exact unfused_flattenOk "x" "y" "s" "out" n B) (fun b s hP h1 h2 h3 h4 => ?_) fun _ _ s hP _ _ => ?_
  · obtain ⟨hB, -⟩ := unfused_standard hP
    exact unfused_traceSafe "x" "y" "s" "out" n B b s h1 h2 (h4 ("s", fun pid => pid * B) (by simp [unfusedIO])) h3
  · obtain ⟨hB, hn, hw⟩ := unfused_standard hP
    exact unfused_kernel_noOverflow n B s hB hn hw

end VeriTile.Bench.Examples.FusedSwigluCorrect
