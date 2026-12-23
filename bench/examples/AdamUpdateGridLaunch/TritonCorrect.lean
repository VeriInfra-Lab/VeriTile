import bench.examples.AdamUpdateGridLaunch.IO
import bench.examples.AdamUpdateGridLaunch.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! The Adam (Lion) update's correctness in Triton 3.7.1's integer semantics.

Program `pid` addresses `pid * B + j` for every lane, computed in int32, before
the mask `offsets < n` selects the active lanes; with `debug=False` an overflow
wraps and with `debug=True` it traps. The contracts below fix a launch grid
`g` with `g * B ≤ 2^31`, so every offset is an int32 value, and state the
in-place update of both kernels (the optimized one adds `grad + diff * beta2`)
under `debug=False` and `debug=True`. They are
about the type-erased kernels, with both outputs read as reals.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

noncomputable section

namespace VeriTile.Bench.Examples.AdamUpdateGridLaunch
open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.MaskedKernelIO₃ₓ₂

/-- `adamIO` with the type-erased kernel, launched on a grid of `g` programs. -/
def adamGridIO (lr wd beta1 beta2 : ℝ) (n B g : Nat) : MaskedKernelIO₃ₓ₂ :=
  { adamIO lr wd beta1 beta2 n B with
    kernel := (update_fn_kernel ⟨"p"⟩ ⟨"grad"⟩ ⟨"exp_avg"⟩ lr wd beta1 beta2 n B).eraseDType
    projection := by
      simp [update_fn_kernel, ComputeKernel.eraseDType, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
        MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
        NumericDType.eraseDType, ComparableDType.eraseDType, ComputeDType.eraseDType,
        Except.bind, bind]
    grid := some g }

private theorem adam_strict (lr wd beta1 beta2 : ℝ) (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    MaskedKernelIO₃ₓ₂.ImplementsR (adamGridIO lr wd beta1 beta2 n B g)
      (MachineModel.strict R) .real .real fun p grad expAvg =>
        (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
         fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) := by
  have hpid : ∀ p, (∀ g', (adamGridIO lr wd beta1 beta2 n B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine MaskedKernelIO₃ₓ₂.ImplementsR.intro_grid _
    (by simp [adamGridIO, adamIO]) (by simp [adamGridIO, adamIO]) ?_ ?_ ?_
  · exact adam_erased_flattenOk lr wd beta1 beta2 n B
  · intro bounds s hg h1 h2 h3 _ _
    exact adam_traceSafe_strict lr wd beta1 beta2 n B (Nat.pos_of_isPowerOfTwo hBlock) R
      bounds s (by omega) (hpid _ hg) h1 h2 h3
  · intro s xs ys zs hg _ hx hy hz
    obtain ⟨s1, he, hv1, hv2, hf⟩ :=
      adam_strict_run lr wd beta1 beta2 n B hBlock hBlock' R s xs ys zs (hpid _ hg) hx hy hz
    refine ⟨s1, he, fun j hj => ?_, fun j hj => ?_, hf⟩
    · simp only [adamGridIO, adamIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply]
      first | exact hv1 j hj | simpa using hv1 j hj
    · simp only [adamGridIO, adamIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply]
      first | exact hv2 j hj | simpa using hv2 j hj

/-- The in-place Lion update under Triton 3.7.1's default integer semantics
(`debug=False`). -/
private theorem adam_update_triton_default (lr wd beta1 beta2 : ℝ) (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    adamGridIO lr wd beta1 beta2 n B g ⊨[triton R, .real, .real] fun p grad expAvg =>
      (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
       fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) :=
  (adam_strict lr wd beta1 beta2 n B g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
private theorem adam_update_triton_debug (lr wd beta1 beta2 : ℝ) (n B g : Nat)
    (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648)
    (R : RoundingModel) :
    adamGridIO lr wd beta1 beta2 n B g ⊨[MachineModel.tritonDebug R, .real, .real]
      fun p grad expAvg =>
        (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
         fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) :=
  MaskedKernelIO₃ₓ₂.ImplementsR.of_strict _
    (adam_strict lr wd beta1 beta2 n B g hBlock hBlock' hgrid R) IntMode.trap

/-- The in-place Lion update
(`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification adam_update_triton (lr wd beta1 beta2 : ℝ) (n B g : Nat)
    (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    adamGridIO lr wd beta1 beta2 n B g ⊨[M] fun p grad expAvg =>
      (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
       fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) :=
  match M with
  | .default => adam_update_triton_default lr wd beta1 beta2 n B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => adam_update_triton_debug lr wd beta1 beta2 n B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

/-- `optimizedIO` with the type-erased kernel, launched on a grid of `g`
programs. -/
def optimizedGridIO (lr wd beta1 beta2 : ℝ) (n B g : Nat) : MaskedKernelIO₃ₓ₂ :=
  { adamIO lr wd beta1 beta2 n B with
    kernel := (optimizedKernel lr wd beta1 beta2 n B).eraseDType
    projection := by
      simp [optimizedKernel, commuted_updateKernel, ComputeKernel.eraseDType, ComputeKernel.toAlgKernel,
        ComputeKernel.toAlgorithm?, ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
        MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
        NumericDType.eraseDType, ComparableDType.eraseDType, ComputeDType.eraseDType,
        Except.bind, bind]
    grid := some g }

private theorem optimized_strict (lr wd beta1 beta2 : ℝ) (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    MaskedKernelIO₃ₓ₂.ImplementsR (optimizedGridIO lr wd beta1 beta2 n B g)
      (MachineModel.strict R) .real .real fun p grad expAvg =>
        (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
         fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) := by
  have hpid : ∀ p, (∀ g', (optimizedGridIO lr wd beta1 beta2 n B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  have hB := Nat.pos_of_isPowerOfTwo hBlock
  refine MaskedKernelIO₃ₓ₂.ImplementsR.intro_grid _
    (by simp [optimizedGridIO, adamIO]) (by simp [optimizedGridIO, adamIO]) ?_ ?_ ?_
  · exact optimized_erased_flattenOk lr wd beta1 beta2 n B
  · intro bounds s hg h1 h2 h3 _ _
    exact optimized_traceSafe_strict lr wd beta1 beta2 n B hB R bounds s (by omega) (hpid _ hg) h1 h2 h3
  · intro s xs ys zs hg _ hx hy hz
    obtain ⟨s1, he, hv1, hv2, hf⟩ :=
      adam_strict_run lr wd beta1 beta2 n B hBlock hBlock' R s xs ys zs (hpid _ hg) hx hy hz
    refine ⟨s1, (optimized_strict_exec lr wd beta1 beta2 n B hB R s (by omega) (hpid _ hg)).trans he,
      fun j hj => ?_, fun j hj => ?_, hf⟩
    · simp only [optimizedGridIO, adamIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply]
      first | exact hv1 j hj | simpa using hv1 j hj
    · simp only [optimizedGridIO, adamIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply]
      first | exact hv2 j hj | simpa using hv2 j hj

/-- The optimized kernel under Triton 3.7.1's default integer semantics
(`debug=False`). -/
private theorem adam_update_optimized_triton_default (lr wd beta1 beta2 : ℝ) (n B g : Nat)
    (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648)
    (R : RoundingModel) :
    optimizedGridIO lr wd beta1 beta2 n B g ⊨[triton R, .real, .real] fun p grad expAvg =>
      (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
       fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) :=
  (optimized_strict lr wd beta1 beta2 n B g hBlock hBlock' hgrid R).triton_of_strict

/-- The optimized kernel with `debug=True`. -/
private theorem adam_update_optimized_triton_debug (lr wd beta1 beta2 : ℝ) (n B g : Nat)
    (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648)
    (R : RoundingModel) :
    optimizedGridIO lr wd beta1 beta2 n B g ⊨[MachineModel.tritonDebug R, .real, .real]
      fun p grad expAvg =>
        (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
         fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) :=
  MaskedKernelIO₃ₓ₂.ImplementsR.of_strict _
    (optimized_strict lr wd beta1 beta2 n B g hBlock hBlock' hgrid R) IntMode.trap

/-- The optimized kernel
(`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification adam_update_optimized_triton (lr wd beta1 beta2 : ℝ) (n B g : Nat)
    (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    optimizedGridIO lr wd beta1 beta2 n B g ⊨[M] fun p grad expAvg =>
      (fun i => TiledOptimizer.lionParam (p i) (expAvg i) (grad i) lr wd beta1,
       fun i => TiledOptimizer.lionMomentum (expAvg i) (grad i) beta2) :=
  match M with
  | .default => adam_update_optimized_triton_default lr wd beta1 beta2 n B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => adam_update_optimized_triton_debug lr wd beta1 beta2 n B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.AdamUpdateGridLaunch
