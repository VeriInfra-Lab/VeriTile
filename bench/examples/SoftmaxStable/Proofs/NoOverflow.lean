import bench.examples.SoftmaxStable.IO
import bench.examples.SoftmaxStable.Proofs.Real
import bench.examples.OnlineSoftmax.Proofs.NoOverflow

/-! SoftmaxStable computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` in int32. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.SoftmaxStableCorrect
open VeriTile.Bench.Examples.SoftmaxStable.Kernels
open VeriTile Triton

theorem naive_standard {B pid : Nat} (h : (naiveIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [naiveIO, naive_softmaxKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem naive_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (naiveMathKernel "x" "y" B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [naiveMathKernel, naive_softmaxKernel, hB.pow, hle, hpos]

theorem naive_noOverflow (B : Nat) : (naiveIO B).NoOverflow := by
  refine .intro _ (naive_flattenOk "x" "y" B)
    (fun b s hP h1 h2 _ => naive_traceSafe "x" "y" B (naive_standard hP).1.pos b s h1 h2)
    fun _ s hP _ => ?_
  obtain ⟨hB, hw⟩ := naive_standard hP
  exact naive_kernel_noOverflow B s hB hw

theorem stable_standard {B pid : Nat} (h : (stableIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [stableIO, stable_softmaxKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

private theorem stable_projected (B : Nat) :
    (stableIO B).kernel.toAlgKernel =
      (OnlineSoftmax.RealSource.batchSoftmaxKernel "x" "y" B).toAlgKernel := by
  simp [stableIO, ComputeKernel.toAlgKernel, stable_projection]

theorem stable_noOverflow (B : Nat) : (stableIO B).NoOverflow := by
  refine .intro _ (by rw [stable_projected]; exact OnlineSoftmax.batchSoftmax_flattenOk "x" "y" B)
    (fun b s _ h1 h2 _ => by
      rw [stable_projected]; exact OnlineSoftmax.batchSoftmax_traceSafe "x" "y" B b s h1 h2)
    fun _ s hP _ => ?_
  obtain ⟨hB, hw⟩ := stable_standard hP
  rw [stable_projected]
  exact OnlineSoftmax.batch_kernel_noOverflow B s hB hw

end VeriTile.Bench.Examples.SoftmaxStableCorrect
