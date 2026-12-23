import bench.examples.VectorAdd.IO
import bench.examples.VectorAdd.Proofs.TritonInt
import VeriTile.Examples.ErasedProjection
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! VectorAdd's correctness in Triton 3.7.1's integer semantics.

`add_kernel` and the commuted `add_commuted_kernel` read and write
`pid * BLOCK_SIZE + j`. Triton computes that offset in int32; with
`debug=False` an overflow wraps and with `debug=True` it traps. The contracts
below fix a launch grid `g` with `g * B ≤ 2^31`, so every offset is an int32
value, and state the same result under `debug=False` and
`debug=True`. Like FusedSiLU's, the statements are about
the type-erased kernels, with the output read as reals; the fp32 rounding of
the loads, the sum and the store is not part of them.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

namespace VeriTile.Bench.Examples.VectorAdd
open VeriTile.Bench.Examples.VectorAdd.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₂

/-- `addIO` on the type-erased kernel, launched on a grid of `g` programs. -/
def addGridIO (B g : Nat) : KernelIO₂ :=
  { addIO B with
    kernel := (add_kernel "x" "y" "out" B).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

private theorem add_kernel_strict (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (addGridIO B g).ImplementsR (MachineModel.strict R) (fun xs ys i => xs i + ys i) := by
  have hpid : ∀ p, (∀ g', (addGridIO B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine KernelIO₂.ImplementsR.intro _ ?_ ?_ ?_
  · exact add_erased_flattenOk B
  · intro bounds s hg hx hy ho
    exact add_traceSafe_strict B R bounds s (by omega) (by simpa using hpid _ hg) hx hy ho
  · intro s xs ys hg hx hy
    obtain ⟨s1, he, hv, hf⟩ := add_strict_run B hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hx hy
    refine ⟨s1, he, fun j => ?_, fun r o hmiss => hf r o hmiss⟩
    simp only [addGridIO, addIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- VectorAdd under Triton 3.7.1's default integer semantics (`debug=False`). -/
private theorem add_kernel_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    addGridIO B g ⊨[triton R] fun xs ys i => xs i + ys i :=
  (add_kernel_strict B g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`, where an int32 overflow would trap. -/
private theorem add_kernel_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    addGridIO B g ⊨[MachineModel.tritonDebug R] fun xs ys i => xs i + ys i :=
  KernelIO₂.ImplementsR.of_strict _ (add_kernel_strict B g hBlock hBlock' hgrid R) IntMode.trap

/-- VectorAdd (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification add_kernel_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    addGridIO B g ⊨[M] fun xs ys i => xs i + ys i :=
  match M with
  | .default => add_kernel_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => add_kernel_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

/-- `optimizedIO` on the type-erased commuted kernel, launched on a grid of `g` programs. -/
def optimizedGridIO (B g : Nat) : KernelIO₂ :=
  { addIO B with
    kernel := (add_commuted_kernel "x" "y" "out" B).eraseDType
    projection := ComputeKernel.eraseDType_projectable _ (by rfl)
    grid := some g }

private theorem optimized_strict (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (optimizedGridIO B g).ImplementsR (MachineModel.strict R) (fun xs ys i => xs i + ys i) := by
  have hpid : ∀ p, (∀ g', (optimizedGridIO B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine KernelIO₂.ImplementsR.intro _ ?_ ?_ ?_
  · exact commuted_erased_flattenOk B
  · intro bounds s hg hx hy ho
    exact commuted_traceSafe_strict B R bounds s (by omega) (by simpa using hpid _ hg) hx hy ho
  · intro s xs ys hg hx hy
    obtain ⟨s1, he, hv, hf⟩ := commuted_strict_run B hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hx hy
    refine ⟨s1, he, fun j => ?_, fun r o hmiss => hf r o hmiss⟩
    simp only [optimizedGridIO, addIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- The commuted VectorAdd (`y + x`) under Triton 3.7.1's default integer
semantics (`debug=False`). -/
private theorem add_kernel_optimized_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO B g ⊨[triton R] fun xs ys i => xs i + ys i :=
  (optimized_strict B g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`, where an int32 overflow would trap. -/
private theorem add_kernel_optimized_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO B g ⊨[MachineModel.tritonDebug R] fun xs ys i => xs i + ys i :=
  KernelIO₂.ImplementsR.of_strict _ (optimized_strict B g hBlock hBlock' hgrid R) IntMode.trap

/-- The commuted VectorAdd (`y + x`) under Triton 3.7.1's default integer
semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification add_kernel_optimized_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    optimizedGridIO B g ⊨[M] fun xs ys i => xs i + ys i :=
  match M with
  | .default => add_kernel_optimized_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => add_kernel_optimized_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.VectorAdd
