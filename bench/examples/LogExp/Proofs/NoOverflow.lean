import bench.examples.LogExp.IO
import bench.examples.LogExp.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! LogExp computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` in int32. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.LogExp.Correct
open VeriTile Triton

theorem original_standard {xReg yReg : RegionName} {B : Nat} {pid : Nat}
    (h : (originalIO xReg yReg B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [originalIO, log_expKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem original_kernel_noOverflow (xReg yReg : RegionName) (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (log_expKernel xReg yReg B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [log_expKernel, hB.pow, hle, hpos]

theorem original_noOverflow (xReg yReg : RegionName) (B : Nat) : (originalIO xReg yReg B).NoOverflow := by
  refine .intro _ (by exact original_flattenOk xReg yReg B) (fun b s hP h1 h2 h3 => ?_) fun _ s hP _ => ?_
  · obtain ⟨hB, -⟩ := original_standard hP
    exact original_traceSafe xReg yReg B b s h1 h2
  · obtain ⟨hB, hw⟩ := original_standard hP
    exact original_kernel_noOverflow xReg yReg B s hB hw

theorem optimized_standard {xReg yReg : RegionName} {B : Nat} {pid : Nat}
    (h : (optimizedIO xReg yReg B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [optimizedIO, originalIO, log_exp_guardedKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem optimized_kernel_noOverflow (xReg yReg : RegionName) (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (log_exp_guardedKernel xReg yReg B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [log_exp_guardedKernel, hB.pow, hle, hpos]

theorem optimized_noOverflow (xReg yReg : RegionName) (B : Nat) : (optimizedIO xReg yReg B).NoOverflow := by
  refine .intro _ (by exact optimized_flattenOk xReg yReg B) (fun b s hP h1 h2 h3 => ?_) fun _ s hP _ => ?_
  · obtain ⟨hB, -⟩ := optimized_standard hP
    exact optimized_traceSafe xReg yReg B b s h1 h2
  · obtain ⟨hB, hw⟩ := optimized_standard hP
    exact optimized_kernel_noOverflow xReg yReg B s hB hw

end VeriTile.Bench.Examples.LogExp.Correct
