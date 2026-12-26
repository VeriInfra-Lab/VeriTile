import bench.examples.RowWiseMax.IO
import bench.examples.RowWiseMax.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! RowWiseMax computes no integer outside its Triton type.

The load `x + row * nCol + cols` adds `row * nCol` and `cols` to the pointer
one at a time, so `row * nCol` is the only int32 result computed from the
program index. It lies below the end of the program's row window. -/

namespace VeriTile.Bench.Examples.RowWiseMax
open VeriTile.Bench.Examples.RowWiseMax.Kernels
open VeriTile Triton

theorem rowWiseMax_standard {nCol B : Nat} {pid : Nat}
    (h : (rowWiseMaxIO nCol B).StandardLaunch pid) :
    BlockSize B ∧ nCol ≤ 2147483647 ∧ pid * nCol + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [rowWiseMaxIO, row_wise_maxKernel]
  exact ⟨⟨h1.1, h1.2⟩, by omega, h3.1⟩

theorem rowWiseMax_kernel_noOverflow (nCol B : Nat) (s : BlockState) (hB : BlockSize B) (hn : nCol ≤ 2147483647)
    (hw : s.pid * nCol + B ≤ 2147483648) :
    (row_wise_maxKernel "x" "y" nCol B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [row_wise_maxKernel, hB.pow, hle, hpos]

theorem rowWiseMax_noOverflow (nCol B : Nat) : (rowWiseMaxIO nCol B).NoOverflow := by
  refine .intro _ (by exact rowWiseMax_flattenOk "x" "y" nCol B) (fun b s hP h1 h2 h3 => ?_) fun _ s hP _ => ?_
  · obtain ⟨hB, -⟩ := rowWiseMax_standard hP
    exact rowWiseMax_traceSafe "x" "y" nCol B b s h1 h2
  · obtain ⟨hB, hn, hw⟩ := rowWiseMax_standard hP
    exact rowWiseMax_kernel_noOverflow nCol B s hB hn hw

theorem inlined_standard {nCol B : Nat} {pid : Nat}
    (h : (inlinedIO nCol B).StandardLaunch pid) :
    BlockSize B ∧ nCol ≤ 2147483647 ∧ pid * nCol + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [inlinedIO, rowWiseMaxIO, row_wise_max_inlinedKernel]
  exact ⟨⟨h1.1, h1.2⟩, by omega, h3.1⟩

theorem inlined_kernel_noOverflow (nCol B : Nat) (s : BlockState) (hB : BlockSize B) (hn : nCol ≤ 2147483647)
    (hw : s.pid * nCol + B ≤ 2147483648) :
    (row_wise_max_inlinedKernel "x" "y" nCol B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [row_wise_max_inlinedKernel, hB.pow, hle, hpos]

theorem inlined_noOverflow (nCol B : Nat) : (inlinedIO nCol B).NoOverflow := by
  refine .intro _ (by exact inlined_flattenOk nCol B) (fun b s hP h1 h2 h3 => ?_) fun _ s hP _ => ?_
  · obtain ⟨hB, -⟩ := inlined_standard hP
    exact inlined_traceSafe nCol B hB b s h1 h2
  · obtain ⟨hB, hn, hw⟩ := inlined_standard hP
    exact inlined_kernel_noOverflow nCol B s hB hn hw

end VeriTile.Bench.Examples.RowWiseMax
