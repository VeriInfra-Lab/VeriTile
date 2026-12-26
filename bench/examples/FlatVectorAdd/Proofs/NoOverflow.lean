import bench.examples.FlatVectorAdd.IO
import bench.examples.FlatVectorAdd.Proofs.Real
import VeriTile.Triton.Memory.NoOverflow

/-! FlatVectorAdd computes no integer outside its Triton type.

Triton computes `offsets = pid * blockSize + tl.arange(0, blockSize)` in int32
for every lane, before the mask `offsets < nElements`. The program's window
ends by 2^31 in a standard launch, so every offset is an int32 value. -/

namespace VeriTile.Bench.Examples.FlatVectorAdd
open VeriTile.Bench.Examples.FlatVectorAdd.Kernels
open VeriTile Triton

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.ok_bind_eq

theorem standard_facts {B n pid : Nat} (h : (addMaskedIO B n).StandardLaunch pid) :
    BlockSize B ∧ n ≤ 2147483647 ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [addMaskedIO, flat_vector_addKernel]
  exact ⟨⟨h1.1, h1.2⟩, by omega, h3⟩

theorem optimized_standard_facts {B n pid : Nat} (h : (optimizedIO B n).StandardLaunch pid) :
    BlockSize B ∧ n ≤ 2147483647 ∧ pid * B + B ≤ 2147483648 := by
  standard_facts h => h1 h2 h3 [optimizedIO, addMaskedIO, optimizedKernel, flat_vector_add_commutedKernel]
  exact ⟨⟨h1.1, h1.2⟩, by omega, h3⟩

theorem add_noOverflow (B n : Nat) : (addMaskedIO B n).NoOverflow := by
  refine .intro _ (addKernelMasked_flattenOk "x" "y" "out" B n)
    (fun b s _ h1 h2 h3 _ => addKernelMasked_traceSafe "x" "y" "out" B n b s h1 h2 h3)
    fun _ _ s hP _ _ => ?_
  obtain ⟨⟨hB, hB'⟩, hn, hw⟩ := standard_facts hP
  have h1 : (s.pids 0 : Int) * B + B ≤ 2147483648 := by exact_mod_cast hw
  have h2 : (0 : Int) ≤ (s.pids 0 : Int) * B := by positivity
  have := Nat.pos_of_isPowerOfTwo hB
  no_overflow [Tile.uop, Tile.cop, ComparableDType.lt, BlockState.writeMemTypedR, addMaskedIO,
    flat_vector_addKernel, hB, hB']

theorem optimized_noOverflow (B n : Nat) : (optimizedIO B n).NoOverflow := by
  refine .intro _ (optimized_flattenOk B n)
    (fun b s _ h1 h2 h3 _ => optimized_traceSafe B n b s h1 h2 h3) fun _ _ s hP _ _ => ?_
  obtain ⟨⟨hB, hB'⟩, hn, hw⟩ := optimized_standard_facts hP
  have h1 : (s.pids 0 : Int) * B + B ≤ 2147483648 := by exact_mod_cast hw
  have h2 : (0 : Int) ≤ (s.pids 0 : Int) * B := by positivity
  have := Nat.pos_of_isPowerOfTwo hB
  no_overflow [Tile.uop, Tile.cop, ComparableDType.lt, BlockState.writeMemTypedR, optimizedIO,
    optimizedKernel, flat_vector_add_commutedKernel, hB, hB']

end VeriTile.Bench.Examples.FlatVectorAdd
