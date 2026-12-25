import bench.examples.SoftmaxReciprocal.IO
import bench.examples.SoftmaxReciprocal.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! SoftmaxReciprocal's correctness in Triton 3.7.1's integer semantics.

Both kernels read and write `pid * blockSize + j`, computed in int32. The
contracts below fix a launch grid `g` with `g * B ≤ 2^31`, so every int32
offset is in range (with `debug=False` an overflow would wrap and with
`debug=True` it would trap), and state the real result under `debug=False` and
`debug=True`. They are about the type-erased kernels, with the output read
as reals; the floating-point arithmetic and narrow stores are not part of
them.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

noncomputable section

namespace VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
open VeriTile.Bench.Examples.SoftmaxReciprocal.Kernels
open VeriTile Triton Triton.TiledSoftmax
open scoped VeriTile.Triton.KernelIO₁

private theorem grid_bound (B g p : Nat) (hgrid : g * B ≤ 2147483648) (hp : p < g) :
    p * B + B ≤ 2147483648 :=
  calc p * B + B = (p + 1) * B := by ring
    _ ≤ g * B := Nat.mul_le_mul_right _ hp
    _ ≤ 2147483648 := hgrid

/-- `divIO` launched on a grid of `g` programs. -/
def divGridIO (B g : Nat) : KernelIO₁ := { divIO B with grid := some g }

private theorem softmax_div_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (divGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  have halg : (divGridIO B g).kernel.toAlgKernel = (divMathKernel "x" "y" B).toAlgKernel := by
    simp [divGridIO, divIO, ComputeKernel.toAlgKernel, div_projection]
  refine KernelIO₁.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact div_flattenOk "x" "y" B
  · intro bounds s hg hx hy _
    rw [halg]; exact div_traceSafe_strict "x" "y" B hB R bounds s
      (by omega) (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := div_strict_run B hBlock hBlock' hB R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨s1, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [divGridIO, divIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- `softmax_div_correct` under Triton 3.7.1's default integer
semantics (`debug=False`). -/
private theorem softmax_div_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    divGridIO B g ⊨[triton R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  (softmax_div_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- `softmax_div_correct` with `debug=True`. -/
private theorem softmax_div_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    divGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.ImplementsR.of_strict _ (softmax_div_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

/-- `softmax_div_correct` under Triton 3.7.1's default integer
semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification softmax_div_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    divGridIO B g ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  match M with
  | .default => softmax_div_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv
  | .debug => softmax_div_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv

/-- `recipIO` launched on a grid of `g` programs. -/
def recipGridIO (B g : Nat) : KernelIO₁ := { recipIO B with grid := some g }

private theorem softmax_reciprocal_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (recipGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  have halg : (recipGridIO B g).kernel.toAlgKernel = (recipMathKernel "x" "y" B).toAlgKernel := by
    simp [recipGridIO, recipIO, ComputeKernel.toAlgKernel, recip_projection]
  refine KernelIO₁.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact recip_flattenOk "x" "y" B
  · intro bounds s hg hx hy _
    rw [halg]; exact recip_traceSafe_strict "x" "y" B hB R bounds s
      (by omega) (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := recip_strict_run B hBlock hBlock' hB R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨s1, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [recipGridIO, recipIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- `softmax_reciprocal_correct` under Triton 3.7.1's default integer
semantics (`debug=False`). -/
private theorem softmax_reciprocal_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    recipGridIO B g ⊨[triton R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  (softmax_reciprocal_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- `softmax_reciprocal_correct` with `debug=True`. -/
private theorem softmax_reciprocal_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    recipGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.ImplementsR.of_strict _ (softmax_reciprocal_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

/-- `softmax_reciprocal_correct` under Triton 3.7.1's default integer
semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification softmax_reciprocal_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    recipGridIO B g ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  match M with
  | .default => softmax_reciprocal_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv
  | .debug => softmax_reciprocal_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.SoftmaxReciprocalCorrect
