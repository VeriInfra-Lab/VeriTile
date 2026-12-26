import bench.examples.RowWiseSum.IO
import bench.examples.RowWiseSum.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! RowWiseSum computes no integer outside its Triton type.

The load `x + row * nCol + cols` adds `row * nCol` and `cols` to the pointer
one at a time, so `row * nCol` is the only int32 result computed from the
program index. It lies below the end of the program's row window. -/

namespace VeriTile.Bench.Examples.RowWiseSum
open VeriTile.Bench.Examples.RowWiseSum.Kernels
open VeriTile Triton

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.ok_bind_eq

theorem standard_facts {nCol B pid : Nat} (h : (rowWiseSumIO nCol B).StandardLaunch pid) :
    BlockSize B ∧ nCol ≤ 2147483647 ∧ pid * nCol + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [rowWiseSumIO, row_wise_sumKernel]
  exact ⟨⟨h1.1, h1.2⟩, by omega, h3.1⟩

theorem reversed_standard_facts {nCol B pid : Nat} (h : (reversedIO nCol B).StandardLaunch pid) :
    BlockSize B ∧ nCol ≤ 2147483647 ∧ pid * nCol + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [reversedIO, rowWiseSumIO, row_wise_sum_reversedKernel]
  exact ⟨⟨h1.1, h1.2⟩, by omega, h3.1⟩

theorem rowWiseSum_noOverflow (nCol B : Nat) : (rowWiseSumIO nCol B).NoOverflow := by
  refine .intro _ (rowWiseSum_flattenOk "x" "y" nCol B)
    (fun b s _ h1 h2 _ => rowWiseSum_traceSafe "x" "y" nCol B b s h1 h2) fun _ s hP _ => ?_
  obtain ⟨⟨hB, hB'⟩, hn, hw⟩ := standard_facts hP
  have h1 : (s.pids 0 : Int) * nCol + B ≤ 2147483648 := by exact_mod_cast hw
  have h2 : (0 : Int) ≤ (s.pids 0 : Int) * nCol := by positivity
  have := Nat.pos_of_isPowerOfTwo hB
  no_overflow [BlockState.writeMemTypedR, Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim,
    TileShape.eraseAxis, rowWiseSumIO, row_wise_sumKernel, hB, hB']

theorem reversed_noOverflow (nCol B : Nat) : (reversedIO nCol B).NoOverflow := by
  refine .intro _ (reversed_flattenOk nCol B) (fun b s hP h1 h2 _ =>
    reversed_traceSafe nCol B (reversed_standard_facts hP).1.pos b s h1 h2) fun _ s hP _ => ?_
  obtain ⟨⟨hB, hB'⟩, hn, hw⟩ := reversed_standard_facts hP
  have h1 : (s.pids 0 : Int) * nCol + B ≤ 2147483648 := by exact_mod_cast hw
  have h2 : (0 : Int) ≤ (s.pids 0 : Int) * nCol := by positivity
  have hB1 : 1 ≤ B := Nat.pos_of_isPowerOfTwo hB
  have hnonneg (x : Fin B) :
      (0 : Int) ≤ (s.pids 0 : Int) * (nCol : Int) + ((B : Int) - 1 - ((x.val : Nat) : Int)) := by
    have := x.isLt
    omega
  no_overflow [NumericDType.sub, BlockState.writeMemTypedR, Tile.reduceSum, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, reversedIO, rowWiseSumIO,
    row_wise_sum_reversedKernel, hB, hB', hB1, hnonneg]

end VeriTile.Bench.Examples.RowWiseSum
