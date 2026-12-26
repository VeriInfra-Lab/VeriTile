import bench.examples.FloatDTypeAdd.IO
import bench.examples.FloatDTypeAdd.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow
import bench.examples.VectorAdd.Proofs.NoOverflow

/-! FloatDTypeAdd computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` in int32. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.FloatDTypeAddCorrect
open VeriTile.Bench.Examples.FloatDTypeAdd.Kernels
open VeriTile Triton

private theorem float_add_projected (B : Nat) :
    (floatAddIO B).kernel.toAlgKernel = (VectorAdd.Kernels.add_kernel "x" "y" "out" B).toAlgKernel := by
  simp [floatAddIO, ComputeKernel.toAlgKernel, real_projection]

theorem float_add_standard {B : Nat} {pid : Nat}
    (h : (floatAddIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h via float_add_projected => h1 h2 h3 [floatAddIO, VectorAdd.Kernels.add_kernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem float_add_noOverflow (B : Nat) : (floatAddIO B).NoOverflow := by
  refine .intro _ (by rw [float_add_projected]; exact VectorAdd.addKernel_flattenOk "x" "y" "out" B) (fun b s hP h1 h2 h3 => ?_) fun _ _ s hP _ _ => ?_
  · obtain ⟨hB, -⟩ := float_add_standard hP
    rw [float_add_projected]; exact VectorAdd.addKernel_traceSafe "x" "y" "out" B b s h1 h2 h3
  · obtain ⟨hB, hw⟩ := float_add_standard hP
    rw [float_add_projected]; exact VectorAdd.add_kernel_noOverflow B s hB hw

private theorem optimized_projected (B : Nat) :
    (optimizedIO B).kernel.toAlgKernel = (VectorAdd.Kernels.optimizedKernel B).toAlgKernel := by
  simp [optimizedIO, ComputeKernel.toAlgKernel, optimized_projection]

theorem optimized_standard {B : Nat} {pid : Nat}
    (h : (optimizedIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h via optimized_projected => h1 h2 h3 [optimizedIO, floatAddIO, VectorAdd.Kernels.optimizedKernel, VectorAdd.Kernels.add_commuted_kernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem optimized_noOverflow (B : Nat) : (optimizedIO B).NoOverflow := by
  refine .intro _ (by rw [optimized_projected]; exact VectorAdd.optimized_flattenOk B) (fun b s hP h1 h2 h3 => ?_) fun _ _ s hP _ _ => ?_
  · obtain ⟨hB, -⟩ := optimized_standard hP
    rw [optimized_projected]; exact VectorAdd.optimized_traceSafe B b s h1 h2 h3
  · obtain ⟨hB, hw⟩ := optimized_standard hP
    rw [optimized_projected]; exact VectorAdd.optimized_kernel_noOverflow B s hB hw

end VeriTile.Bench.Examples.FloatDTypeAddCorrect
