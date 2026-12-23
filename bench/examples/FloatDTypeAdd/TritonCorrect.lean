import bench.examples.FloatDTypeAdd.IO
import bench.examples.FloatDTypeAdd.Proofs.Real
import bench.examples.VectorAdd.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! FloatDTypeAdd's correctness in Triton 3.7.1's integer semantics.

Both kernels read and write `pid * BLOCK_SIZE + j`, computed in int32; with
`debug=False` an overflow wraps and with `debug=True` it traps. Their
type-erased forms are VectorAdd's, so the contracts reuse VectorAdd's strict
runs and safety walks. They fix a launch grid `g` with `g * B ≤ 2^31` and
state the sum under `debug=False` and `debug=True`, about the type-erased
kernels with the output read as reals.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

namespace VeriTile.Bench.Examples.FloatDTypeAddCorrect
open VeriTile.Bench.Examples.FloatDTypeAdd.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₂

@[simp] private theorem except_ok_bind_int {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- `floatAddIO` launched on a grid of `g` programs. -/
def floatAddGridIO (B g : Nat) : KernelIO₂ := { floatAddIO B with grid := some g }

private theorem float_add_strict (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (floatAddGridIO B g).ImplementsR (MachineModel.strict R) (fun xs ys i => xs i + ys i) := by
  have halg : (floatAddGridIO B g).kernel.toAlgKernel =
      (VectorAdd.Kernels.add_kernel "x" "y" "out" B).eraseDType.toAlgKernel := by
    simp [floatAddGridIO, floatAddIO, float_addKernel, ComputeKernel.toAlgKernel,
      ComputeKernel.eraseDType, VectorAdd.Kernels.add_kernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, ComputeKernel.fromKernelBody, Kernel.eraseDType,
      Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
      NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType,
      ComputeDType.eraseDType]
  have hpid : ∀ p, (∀ g', (floatAddGridIO B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine KernelIO₂.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact VectorAdd.add_erased_flattenOk B
  · intro bounds s hg hx hy ho
    rw [halg]
    exact VectorAdd.add_traceSafe_strict B R bounds s (by omega) (by simpa using hpid _ hg) hx hy ho
  · intro s xs ys hg hx hy
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := VectorAdd.add_strict_run B hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hx hy
    refine ⟨s1, he, fun j => ?_, fun r o hmiss => hf r o hmiss⟩
    simp only [floatAddGridIO, floatAddIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- FloatDTypeAdd under Triton 3.7.1's default integer semantics
(`debug=False`). -/
private theorem float_add_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    floatAddGridIO B g ⊨[triton R] fun xs ys i => xs i + ys i :=
  (float_add_strict B g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
private theorem float_add_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    floatAddGridIO B g ⊨[MachineModel.tritonDebug R] fun xs ys i => xs i + ys i :=
  KernelIO₂.ImplementsR.of_strict _ (float_add_strict B g hBlock hBlock' hgrid R) IntMode.trap

/-- FloatDTypeAdd
(`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification float_add_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    floatAddGridIO B g ⊨[M] fun xs ys i => xs i + ys i :=
  match M with
  | .default => float_add_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => float_add_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

/-- `optimizedIO` launched on a grid of `g` programs. -/
def optimizedGridIO (B g : Nat) : KernelIO₂ := { optimizedIO B with grid := some g }

private theorem float_add_optimized_strict (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (optimizedGridIO B g).ImplementsR (MachineModel.strict R) (fun xs ys i => xs i + ys i) := by
  have halg : (optimizedGridIO B g).kernel.toAlgKernel =
      (VectorAdd.Kernels.add_commuted_kernel "x" "y" "out" B).eraseDType.toAlgKernel := by
    simp [optimizedGridIO, optimizedIO, floatAddIO, optimizedKernel, float_add_commutedKernel, ComputeKernel.toAlgKernel,
      ComputeKernel.eraseDType, VectorAdd.Kernels.add_commuted_kernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, ComputeKernel.fromKernelBody, Kernel.eraseDType,
      Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
      NumericDType.eraseDType, ComparableDType.eraseDType, IntegralDType.eraseDType,
      ComputeDType.eraseDType]
  have hpid : ∀ p, (∀ g', (optimizedGridIO B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine KernelIO₂.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact VectorAdd.commuted_erased_flattenOk B
  · intro bounds s hg hx hy ho
    rw [halg]
    exact VectorAdd.commuted_traceSafe_strict B R bounds s (by omega) (by simpa using hpid _ hg) hx hy ho
  · intro s xs ys hg hx hy
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := VectorAdd.commuted_strict_run B hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hx hy
    refine ⟨s1, he, fun j => ?_, fun r o hmiss => hf r o hmiss⟩
    simp only [optimizedGridIO, optimizedIO, floatAddIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- The commuted FloatDTypeAdd (`y + x`) under Triton 3.7.1's default integer semantics
(`debug=False`). -/
private theorem float_add_optimized_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO B g ⊨[triton R] fun xs ys i => xs i + ys i :=
  (float_add_optimized_strict B g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
private theorem float_add_optimized_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO B g ⊨[MachineModel.tritonDebug R] fun xs ys i => xs i + ys i :=
  KernelIO₂.ImplementsR.of_strict _ (float_add_optimized_strict B g hBlock hBlock' hgrid R) IntMode.trap

/-- The commuted FloatDTypeAdd (`y + x`)
(`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification float_add_optimized_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    optimizedGridIO B g ⊨[M] fun xs ys i => xs i + ys i :=
  match M with
  | .default => float_add_optimized_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => float_add_optimized_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FloatDTypeAddCorrect
