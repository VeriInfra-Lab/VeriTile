import bench.examples.VectorAdd.IO
import bench.examples.VectorAdd.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! VectorAdd computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` in int32. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.VectorAdd
open VeriTile.Bench.Examples.VectorAdd.Kernels
open VeriTile Triton

theorem add_standard {B : Nat} {pid : Nat}
    (h : (addIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [addIO, add_kernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem add_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (add_kernel "x" "y" "out" B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [add_kernel, hB.pow, hle, hpos]

theorem add_noOverflow (B : Nat) : (addIO B).NoOverflow := by
  refine .intro _ (by exact addKernel_flattenOk "x" "y" "out" B) (fun b s hP h1 h2 h3 => ?_) fun _ _ s hP _ _ => ?_
  · obtain ⟨hB, -⟩ := add_standard hP
    exact addKernel_traceSafe "x" "y" "out" B b s h1 h2 h3
  · obtain ⟨hB, hw⟩ := add_standard hP
    exact add_kernel_noOverflow B s hB hw

theorem optimized_standard {B : Nat} {pid : Nat}
    (h : (optimizedIO B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [optimizedIO, addIO, optimizedKernel, add_commuted_kernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem optimized_kernel_noOverflow (B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (optimizedKernel B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [optimizedKernel, add_commuted_kernel, hB.pow, hle, hpos]

theorem optimized_noOverflow (B : Nat) : (optimizedIO B).NoOverflow := by
  refine .intro _ (by exact optimized_flattenOk B) (fun b s hP h1 h2 h3 => ?_) fun _ _ s hP _ _ => ?_
  · obtain ⟨hB, -⟩ := optimized_standard hP
    exact optimized_traceSafe B b s h1 h2 h3
  · obtain ⟨hB, hw⟩ := optimized_standard hP
    exact optimized_kernel_noOverflow B s hB hw

end VeriTile.Bench.Examples.VectorAdd
