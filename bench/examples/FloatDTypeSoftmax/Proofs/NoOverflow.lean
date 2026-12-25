import bench.examples.FloatDTypeSoftmax.IO
import bench.examples.FloatDTypeSoftmax.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! FloatDTypeSoftmax computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` in int32. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect
open VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels
open VeriTile Triton Triton.TiledSoftmax

theorem div_standard {B : Nat} {pid : Nat}
    (h : (divIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [divIO, stable_softmax_fp64Kernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem div_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    ((stable_softmax_fp64Kernel "x" "y" B).eraseDType).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [stable_softmax_fp64Kernel, hB.pow, hle, hpos]

theorem div_noOverflow (B : Nat) : (divIO B).NoOverflow := by
  refine .intro _ (by exact div_flattenOk "x" "y" B) (fun b s hP h1 h2 h3 => ?_) fun _ s hP _ => ?_
  · obtain ⟨hB, -⟩ := div_standard hP
    exact div_traceSafe "x" "y" B hB.pos b s h1 h2
  · obtain ⟨hB, hw⟩ := div_standard hP
    exact div_kernel_noOverflow B s hB hw

theorem recip_standard {B : Nat} {pid : Nat}
    (h : (recipIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [recipIO, reciprocal_softmax_fp64Kernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem recip_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    ((reciprocal_softmax_fp64Kernel "x" "y" B).eraseDType).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [reciprocal_softmax_fp64Kernel, hB.pow, hle, hpos]

theorem recip_noOverflow (B : Nat) : (recipIO B).NoOverflow := by
  refine .intro _ (by exact recip_flattenOk "x" "y" B) (fun b s hP h1 h2 h3 => ?_) fun _ s hP _ => ?_
  · obtain ⟨hB, -⟩ := recip_standard hP
    exact recip_traceSafe "x" "y" B hB.pos b s h1 h2
  · obtain ⟨hB, hw⟩ := recip_standard hP
    exact recip_kernel_noOverflow B s hB hw

end VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect
