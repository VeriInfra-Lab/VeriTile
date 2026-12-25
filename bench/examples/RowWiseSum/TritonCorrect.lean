import bench.examples.RowWiseSum.IO
import bench.examples.RowWiseSum.Proofs.TritonInt
import VeriTile.Examples.ErasedProjection
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! RowWiseSum's correctness in Triton 3.7.1's integer semantics.

Program `row` loads `x + row * nCol + cols`. Triton computes `row * nCol` in
int32 and adds it and `cols` to the pointer one at a time, so `row * nCol` is
the only int32 result that can overflow; with `debug=False` it wraps and with
`debug=True` it traps. The contracts below fix a launch grid `g` with
`(g - 1) * nCol < 2^31` and state the result under `debug=False`
and `debug=True`. They are about the
type-erased kernels, with the output read as reals; the fp32 rounding of the
sum is not part of them.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

namespace VeriTile.Bench.Examples.RowWiseSum
open VeriTile.Bench.Examples.RowWiseSum.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- `rowWiseSumIO` on the type-erased kernel, launched on `g` programs. -/
def rowWiseSumGridIO (nCol B g : Nat) : KernelIO₁ :=
  { rowWiseSumIO nCol B with
    kernel := (row_wise_sumKernel ⟨"x"⟩ ⟨"y"⟩ nCol B).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

/-- `reversedIO` on the type-erased kernel, launched on `g` programs. -/
def reversedGridIO (nCol B g : Nat) : KernelIO₁ :=
  { rowWiseSumIO nCol B with
    kernel := (row_wise_sum_reversedKernel "x" "y" nCol B).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

private theorem row_bound (nCol g p : Nat) (hgrid : (g - 1) * nCol < 2147483648)
    (hp : p < g) : p * nCol < 2147483648 :=
  lt_of_le_of_lt (Nat.mul_le_mul_right _ (by omega)) hgrid

private theorem sum_strict (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648) (R : RoundingModel) :
    (rowWiseSumGridIO nCol B g).ImplementsR (MachineModel.strict R) .real
      (fun xs _ => ∑ k, xs k) := by
  refine KernelIO₁.ImplementsR.intro _ (rowWiseSum_erased_flattenOk nCol B) ?_ ?_
  · intro bounds s hg hx hy _
    exact rowWiseSum_traceSafe_strict nCol B R bounds s
      hCol (row_bound nCol g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := rowWiseSum_strict_run nCol B hBlock hBlock' R s xs
      hCol (row_bound nCol g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [rowWiseSumGridIO, rowWiseSumIO, BlockState.readMemAs_real,
      FloatDType.real_ofReal, MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

private theorem reversed_strict (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648)
    (R : RoundingModel) :
    (reversedGridIO nCol B g).ImplementsR (MachineModel.strict R) .real
      (fun xs _ => ∑ k, xs k) := by
  refine KernelIO₁.ImplementsR.intro _ (reversed_erased_flattenOk nCol B) ?_ ?_
  · intro bounds s hg hx hy _
    exact reversed_traceSafe_strict nCol B hB hBlock' R bounds s
      hCol (row_bound nCol g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := reversed_strict_run nCol B hBlock hBlock' hB R s xs
      hCol (row_bound nCol g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [reversedGridIO, rowWiseSumIO, BlockState.readMemAs_real,
      FloatDType.real_ofReal, MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- The row-wise sum under Triton 3.7.1's default integer semantics. -/
private theorem rowWiseSum_triton_default (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648) (R : RoundingModel) :
    rowWiseSumGridIO nCol B g ⊨[triton R, .real] fun xs _ => ∑ k, xs k :=
  (sum_strict nCol B g hBlock hBlock' hgrid hCol R).triton_of_strict

/-- The row-wise sum with `debug=True`. -/
private theorem rowWiseSum_triton_debug (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648) (R : RoundingModel) :
    rowWiseSumGridIO nCol B g ⊨[MachineModel.tritonDebug R, .real] fun xs _ => ∑ k, xs k :=
  KernelIO₁.ImplementsR.of_strict _ (sum_strict nCol B g hBlock hBlock' hgrid hCol R) IntMode.trap

/-- The row-wise sum: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification rowWiseSum_triton (nCol B g : Nat)
    (M : TritonConfig) (h : Int32Indexable (max ((g - 1) * nCol) nCol + 1) [B]) :
    rowWiseSumGridIO nCol B g ⊨[M] fun xs _ => ∑ k, xs k :=
  match M with
  | .default => rowWiseSum_triton_default nCol B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.lt_of_lt (by omega)) (h.lt_of_lt (by omega)) .triv
  | .debug => rowWiseSum_triton_debug nCol B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.lt_of_lt (by omega)) (h.lt_of_lt (by omega)) .triv

/-- The reversed row-wise sum under Triton 3.7.1's default integer semantics. -/
private theorem rowWiseSum_reversed_triton_default (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648)
    (R : RoundingModel) :
    reversedGridIO nCol B g ⊨[triton R, .real] fun xs _ => ∑ k, xs k :=
  (reversed_strict nCol B g hBlock hBlock' hB hgrid hCol R).triton_of_strict

/-- The reversed row-wise sum with `debug=True`. -/
private theorem rowWiseSum_reversed_triton_debug (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648)
    (R : RoundingModel) :
    reversedGridIO nCol B g ⊨[MachineModel.tritonDebug R, .real] fun xs _ => ∑ k, xs k :=
  KernelIO₁.ImplementsR.of_strict _ (reversed_strict nCol B g hBlock hBlock' hB hgrid hCol R)
    IntMode.trap

/-- The reversed row-wise sum: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification rowWiseSum_reversed_triton (nCol B g : Nat)
    (M : TritonConfig) (h : Int32Indexable (max ((g - 1) * nCol) nCol + 1) [B]) :
    reversedGridIO nCol B g ⊨[M] fun xs _ => ∑ k, xs k :=
  match M with
  | .default => rowWiseSum_reversed_triton_default nCol B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.lt_of_lt (by omega)) (h.lt_of_lt (by omega)) .triv
  | .debug => rowWiseSum_reversed_triton_debug nCol B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.lt_of_lt (by omega)) (h.lt_of_lt (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.RowWiseSum
