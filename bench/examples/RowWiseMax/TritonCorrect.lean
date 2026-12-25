import bench.examples.RowWiseMax.IO
import bench.examples.RowWiseMax.Proofs.TritonInt
import VeriTile.Examples.ErasedProjection
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! RowWiseMax's correctness in Triton 3.7.1's integer semantics.

Program `row` loads `x + row * nCol + cols`. Triton computes `row * nCol` in
int32 and adds it and `cols` to the pointer one at a time, so `row * nCol` is
the only int32 result that can overflow; with `debug=False` it wraps and with
`debug=True` it traps. The contracts below fix a launch grid `g` with
`(g - 1) * nCol < 2^31` and state the result under `debug=False`
and `debug=True`. They are about the
type-erased kernels, with the output read as reals.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

namespace VeriTile.Bench.Examples.RowWiseMax
open VeriTile.Bench.Examples.RowWiseMax.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- `rowWiseMaxIO` on the type-erased kernel, launched on `g` programs. -/
def rowWiseMaxGridIO (nCol B g : Nat) : KernelIO₁ :=
  { rowWiseMaxIO nCol B with
    kernel := (row_wise_maxKernel ⟨"x"⟩ ⟨"y"⟩ nCol B).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

/-- `inlinedIO` on the type-erased kernel, launched on `g` programs. -/
def inlinedGridIO (nCol B g : Nat) : KernelIO₁ :=
  { rowWiseMaxIO nCol B with
    kernel := (row_wise_max_inlinedKernel "x" "y" nCol B).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

private theorem row_bound (nCol g p : Nat) (hgrid : (g - 1) * nCol < 2147483648)
    (hp : p < g) : p * nCol < 2147483648 :=
  lt_of_le_of_lt (Nat.mul_le_mul_right _ (by omega)) hgrid

private theorem max_strict (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648) (R : RoundingModel) :
    (rowWiseMaxGridIO nCol B g).ImplementsR (MachineModel.strict R) .real
      (fun xs _ => TiledReduction.tileMax hB xs) := by
  refine KernelIO₁.ImplementsR.intro _ (rowWiseMax_erased_flattenOk nCol B) ?_ ?_
  · intro bounds s hg hx hy _
    exact rowWiseMax_traceSafe_strict nCol B hB R bounds s
      hCol (row_bound nCol g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := rowWiseMax_strict_run nCol B hBlock hBlock' hB R s xs
      hCol (row_bound nCol g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [rowWiseMaxGridIO, rowWiseMaxIO, BlockState.readMemAs_real,
      FloatDType.real_ofReal, MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

private theorem inlined_strict (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648)
    (R : RoundingModel) :
    (inlinedGridIO nCol B g).ImplementsR (MachineModel.strict R) .real
      (fun xs _ => TiledReduction.tileMax hB xs) := by
  refine KernelIO₁.ImplementsR.intro _ (inlined_erased_flattenOk nCol B) ?_ ?_
  · intro bounds s hg hx hy _
    exact inlined_traceSafe_strict nCol B hB R bounds s
      hCol (row_bound nCol g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := inlined_strict_run nCol B hBlock hBlock' hB R s xs
      hCol (row_bound nCol g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [inlinedGridIO, rowWiseMaxIO, BlockState.readMemAs_real,
      FloatDType.real_ofReal, MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- The row-wise max under Triton 3.7.1's default integer semantics. -/
private theorem rowWiseMax_triton_default (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648) (R : RoundingModel) :
    rowWiseMaxGridIO nCol B g ⊨[triton R, .real] fun xs _ => TiledReduction.tileMax hB xs :=
  (max_strict nCol B g hBlock hBlock' hB hgrid hCol R).triton_of_strict

/-- The row-wise max with `debug=True`. -/
private theorem rowWiseMax_triton_debug (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648) (R : RoundingModel) :
    rowWiseMaxGridIO nCol B g ⊨[MachineModel.tritonDebug R, .real] fun xs _ =>
      TiledReduction.tileMax hB xs :=
  KernelIO₁.ImplementsR.of_strict _ (max_strict nCol B g hBlock hBlock' hB hgrid hCol R) IntMode.trap

/-- The row-wise max: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification rowWiseMax_triton (nCol B g : Nat)
    (M : TritonConfig) (h : Int32Indexable (max ((g - 1) * nCol) nCol + 1) [B]) :
    rowWiseMaxGridIO nCol B g ⊨[M] fun xs _ => TiledReduction.tileMax (h.block_pos (List.mem_singleton.mpr rfl)) xs :=
  match M with
  | .default => rowWiseMax_triton_default nCol B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.lt_of_lt (by omega)) (h.lt_of_lt (by omega)) .triv
  | .debug => rowWiseMax_triton_debug nCol B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.lt_of_lt (by omega)) (h.lt_of_lt (by omega)) .triv

/-- The inlined row-wise max under Triton 3.7.1's default integer semantics. -/
private theorem rowWiseMax_inlined_triton_default (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648)
    (R : RoundingModel) :
    inlinedGridIO nCol B g ⊨[triton R, .real] fun xs _ => TiledReduction.tileMax hB xs :=
  (inlined_strict nCol B g hBlock hBlock' hB hgrid hCol R).triton_of_strict

/-- The inlined row-wise max with `debug=True`. -/
private theorem rowWiseMax_inlined_triton_debug (nCol B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : (g - 1) * nCol < 2147483648)
    (hCol : nCol < 2147483648)
    (R : RoundingModel) :
    inlinedGridIO nCol B g ⊨[MachineModel.tritonDebug R, .real] fun xs _ => TiledReduction.tileMax hB xs :=
  KernelIO₁.ImplementsR.of_strict _ (inlined_strict nCol B g hBlock hBlock' hB hgrid hCol R)
    IntMode.trap

/-- The inlined row-wise max: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification rowWiseMax_inlined_triton (nCol B g : Nat)
    (M : TritonConfig) (h : Int32Indexable (max ((g - 1) * nCol) nCol + 1) [B]) :
    inlinedGridIO nCol B g ⊨[M] fun xs _ => TiledReduction.tileMax (h.block_pos (List.mem_singleton.mpr rfl)) xs :=
  match M with
  | .default => rowWiseMax_inlined_triton_default nCol B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.lt_of_lt (by omega)) (h.lt_of_lt (by omega)) .triv
  | .debug => rowWiseMax_inlined_triton_debug nCol B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.lt_of_lt (by omega)) (h.lt_of_lt (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.RowWiseMax
