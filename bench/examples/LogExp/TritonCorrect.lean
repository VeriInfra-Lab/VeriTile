import bench.examples.LogExp.IO
import bench.examples.LogExp.Proofs.TritonInt
import VeriTile.Examples.ErasedProjection
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! LogExp's correctness in Triton 3.7.1's integer semantics.

Both kernels read and write `pid * blockSize + j`, which Triton computes in
int32; with `debug=False` an overflow wraps and with `debug=True` it traps.
The contracts below fix a launch grid `g` with `g * B ≤ 2^31`, so every
offset is an int32 value, and state the result under `debug=False`
and `debug=True`. They are about the
type-erased kernels, with the output read as reals; the fp32 rounding and the
approximate `exp`/`log` routines are not part of them.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

noncomputable section

namespace VeriTile.Bench.Examples.LogExp.Correct
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

/-- `originalIO` on the type-erased kernel, launched on a grid of `g`
programs. -/
def originalGridIO (xReg yReg : RegionName) (B g : Nat) : KernelIO₁ :=
  { originalIO xReg yReg B with
    kernel := (log_expKernel xReg yReg B).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

/-- `optimizedIO` on the type-erased kernel, launched on a grid of `g`
programs. -/
def optimizedGridIO (xReg yReg : RegionName) (B g : Nat) : KernelIO₁ :=
  { originalIO xReg yReg B with
    kernel := (log_exp_guardedKernel xReg yReg B).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

private theorem grid_bound (B g p : Nat) (hgrid : g * B ≤ 2147483648) (hp : p < g) :
    p * B + B ≤ 2147483648 :=
  calc p * B + B = (p + 1) * B := by ring
    _ ≤ g * B := Nat.mul_le_mul_right _ hp
    _ ≤ 2147483648 := hgrid

private theorem original_strict (xReg yReg : RegionName) (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (originalGridIO xReg yReg B g).ImplementsR (MachineModel.strict R) .real
      (fun xs i => xs i) := by
  refine KernelIO₁.ImplementsR.intro _ (original_erased_flattenOk xReg yReg B) ?_ ?_
  · intro bounds s hg hx hy _
    exact original_traceSafe_strict xReg yReg B R bounds s (by omega)
      (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := original_strict_run xReg yReg B hBlock hBlock' R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [originalGridIO, originalIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

private theorem optimized_strict (xReg yReg : RegionName) (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (optimizedGridIO xReg yReg B g).ImplementsR (MachineModel.strict R) .real
      (fun xs i => xs i) := by
  refine KernelIO₁.ImplementsR.intro _ (optimized_erased_flattenOk xReg yReg B) ?_ ?_
  · intro bounds s hg hx hy _
    exact optimized_traceSafe_strict xReg yReg B R bounds s (by omega)
      (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := optimized_strict_run xReg yReg B hBlock hBlock' R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [optimizedGridIO, originalIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- The original kernel under Triton 3.7.1's default integer semantics. -/
private theorem original_triton_default (xReg yReg : RegionName) (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    originalGridIO xReg yReg B g ⊨[triton R, .real] fun xs i => xs i :=
  (original_strict xReg yReg B g hBlock hBlock' hgrid R).triton_of_strict

/-- The original kernel with `debug=True`. -/
private theorem original_triton_debug (xReg yReg : RegionName) (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    originalGridIO xReg yReg B g ⊨[MachineModel.tritonDebug R, .real] fun xs i => xs i :=
  KernelIO₁.ImplementsR.of_strict _ (original_strict xReg yReg B g hBlock hBlock' hgrid R)
    IntMode.trap

/-- The original kernel: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification original_triton (xReg yReg : RegionName) (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    originalGridIO xReg yReg B g ⊨[M] fun xs i => xs i :=
  match M with
  | .default => original_triton_default xReg yReg B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => original_triton_debug xReg yReg B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

/-- The guarded kernel under Triton 3.7.1's default integer semantics. -/
private theorem optimized_triton_default (xReg yReg : RegionName) (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO xReg yReg B g ⊨[triton R, .real] fun xs i => xs i :=
  (optimized_strict xReg yReg B g hBlock hBlock' hgrid R).triton_of_strict

/-- The guarded kernel with `debug=True`. -/
private theorem optimized_triton_debug (xReg yReg : RegionName) (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO xReg yReg B g ⊨[MachineModel.tritonDebug R, .real] fun xs i => xs i :=
  KernelIO₁.ImplementsR.of_strict _ (optimized_strict xReg yReg B g hBlock hBlock' hgrid R)
    IntMode.trap

/-- The guarded kernel: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification optimized_triton (xReg yReg : RegionName) (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    optimizedGridIO xReg yReg B g ⊨[M] fun xs i => xs i :=
  match M with
  | .default => optimized_triton_default xReg yReg B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => optimized_triton_debug xReg yReg B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.LogExp.Correct
