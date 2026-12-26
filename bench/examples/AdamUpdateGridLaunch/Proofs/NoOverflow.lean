import bench.examples.AdamUpdateGridLaunch.IO
import bench.examples.AdamUpdateGridLaunch.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! AdamUpdateGridLaunch computes no integer outside its Triton type.

Triton computes `pid * B + tl.arange(0, B)` in int32. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch
open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels
open VeriTile Triton
set_option maxHeartbeats 1600000

theorem adam_standard {lr wd beta1 beta2 : ℝ} {n B : Nat} {pid : Nat}
    (h : (adamIO lr wd beta1 beta2 n B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [adamIO, update_fn_kernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem adam_kernel_noOverflow (lr wd beta1 beta2 : ℝ) (n B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (update_fn_kernel "p" "grad" "exp_avg" lr wd beta1 beta2 n B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [update_fn_kernel, hB.pow, hle, hpos, Tile.ptrAdd, Tile.ptrLanesValid_iff,
    Tile.select, ComparableDType.gt, ComparableDType.ne]

theorem adam_noOverflow (lr wd beta1 beta2 : ℝ) (n B : Nat) : (adamIO lr wd beta1 beta2 n B).NoOverflow := by
  refine .intro _ (by exact update_fn_kernel_flattenOk "p" "grad" "exp_avg" lr wd beta1 beta2 n B) (fun b s hP h1 h2 h3 h4 h5 => ?_) fun _ _ _ s hP _ _ _ => ?_
  · obtain ⟨hB, -⟩ := adam_standard hP
    exact update_fn_kernel_traceSafe "p" "grad" "exp_avg" lr wd beta1 beta2 n B b s h1 h2 h3
  · obtain ⟨hB, hw⟩ := adam_standard hP
    exact adam_kernel_noOverflow lr wd beta1 beta2 n B s hB hw

theorem optimized_standard {lr wd beta1 beta2 : ℝ} {n B : Nat} {pid : Nat}
    (h : (optimizedIO lr wd beta1 beta2 n B).StandardLaunch pid) :
    BlockSize B ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [optimizedIO, adamIO, optimizedKernel, commuted_updateKernel]
  exact ⟨⟨h1.1, h1.2⟩, h3⟩

theorem optimized_kernel_noOverflow (lr wd beta1 beta2 : ℝ) (n B : Nat) (s : BlockState) (hB : BlockSize B)
    (hw : s.pid * B + B ≤ 2147483648) :
    (optimizedKernel lr wd beta1 beta2 n B).toAlgKernel.NoOverflow s := by
  simp only [BlockState.pid_eq] at hw
  obtain ⟨h1, h2⟩ := int_window hw
  have hpos := hB.pos
  have hle := hB.le
  no_overflow [optimizedKernel, commuted_updateKernel, hB.pow, hle, hpos, Tile.ptrAdd, Tile.ptrLanesValid_iff,
    Tile.select, ComparableDType.gt, ComparableDType.ne]

theorem optimized_noOverflow (lr wd beta1 beta2 : ℝ) (n B : Nat) : (optimizedIO lr wd beta1 beta2 n B).NoOverflow := by
  refine .intro _ (by exact optimized_flattenOk lr wd beta1 beta2 n B) (fun b s hP h1 h2 h3 h4 h5 => ?_) fun _ _ _ s hP _ _ _ => ?_
  · obtain ⟨hB, -⟩ := optimized_standard hP
    exact optimized_traceSafe lr wd beta1 beta2 n B b s h1 h2 h3
  · obtain ⟨hB, hw⟩ := optimized_standard hP
    exact optimized_kernel_noOverflow lr wd beta1 beta2 n B s hB hw

end VeriTile.Bench.Examples.AdamUpdateGridLaunch
