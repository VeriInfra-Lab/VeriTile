import bench.examples.StableLogSumExp.IO
import bench.examples.StableLogSumExp.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! StableLogSumExp computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` in int32. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.StableLogSumExpCorrect
open VeriTile.Bench.Examples.StableLogSumExp.Kernels
open VeriTile Triton
set_option maxHeartbeats 1600000

theorem direct_standard {B : Nat} {pid : Nat}
    (h : (directIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [directIO, directMathKernel, direct_log_sum_expKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3.1⟩

theorem direct_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (directMathKernel "x" "y" B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [directMathKernel, direct_log_sum_expKernel, hB.pow, hle, hpos]

theorem direct_noOverflow (B : Nat) : (directIO B).NoOverflow := by
  refine .intro _ (by exact direct_flattenOk "x" "y" B) (fun b s hP h1 h2 h3 => ?_) fun _ s hP _ => ?_
  · obtain ⟨hB, -⟩ := direct_standard hP
    exact direct_traceSafe "x" "y" B hB.pos b s h1 h2
  · obtain ⟨hB, hw⟩ := direct_standard hP
    exact direct_kernel_noOverflow B s hB hw

theorem optimized_standard {B : Nat} {pid : Nat}
    (h : (optimizedIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [optimizedIO, guarded_log_sum_expKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3.1⟩

theorem optimized_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    ((guarded_log_sum_expKernel "x" "y" B).eraseDType).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [guarded_log_sum_expKernel, hB.pow, hle, hpos]

theorem optimized_noOverflow (B : Nat) : (optimizedIO B).NoOverflow := by
  refine .intro _ (by exact candidate_flattenOk "x" "y" B) (fun b s hP h1 h2 h3 => ?_) fun _ s hP _ => ?_
  · obtain ⟨hB, -⟩ := optimized_standard hP
    exact candidate_traceSafe "x" "y" B hB.pos b s h1 h2
  · obtain ⟨hB, hw⟩ := optimized_standard hP
    exact optimized_kernel_noOverflow B s hB hw

end VeriTile.Bench.Examples.StableLogSumExpCorrect
