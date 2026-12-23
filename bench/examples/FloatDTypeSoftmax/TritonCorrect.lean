import bench.examples.FloatDTypeSoftmax.IO
import bench.examples.FloatDTypeSoftmax.Proofs.TritonInt
import VeriTile.Meta.StatementAudit

/-! FloatDTypeSoftmax's correctness in Triton 3.7.1's integer semantics.

Both kernels read and write `pid * blockSize + j`, computed in int32; the fp64
compute casts are erased. The contracts below fix a launch grid `g` with `g *
B ≤ 2^31`, so every int32 offset is in range (with `debug=False` an overflow
would wrap and with `debug=True` it would trap), and state the real result
under `triton R` and `tritonDebug R`. They are about the type-erased kernels,
with the output read as reals; the floating-point arithmetic and narrow stores
are not part of them. -/

noncomputable section

namespace VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect
open VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels
open VeriTile Triton Triton.TiledSoftmax
open scoped VeriTile.Triton.KernelIO₁

private theorem grid_bound (B g p : Nat) (hgrid : g * B ≤ 2147483648) (hp : p < g) :
    p * B + B ≤ 2147483648 :=
  calc p * B + B = (p + 1) * B := by ring
    _ ≤ g * B := Nat.mul_le_mul_right _ hp
    _ ≤ 2147483648 := hgrid

/-- `divIO` launched on a grid of `g` programs. -/
def divGridIO (B g : Nat) : KernelIO₁ := { divIO B with grid := some g }

private theorem float_softmax_div_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (divGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  refine KernelIO₁.ImplementsR.intro _ ?_ ?_ ?_
  · exact div_flattenOk "x" "y" B
  · intro bounds s hg hx hy _
    exact div_traceSafe_strict "x" "y" B hB R bounds s
      (by omega) (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨s1, he, hv, hf⟩ := div_strict_run B hBlock hBlock' hB R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨s1, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [divGridIO, divIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- `float_softmax_div_correct` under Triton 3.7.1's default integer
semantics (`debug=False`). -/
theorem float_softmax_div_triton (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    divGridIO B g ⊨[triton R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  (float_softmax_div_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- `float_softmax_div_correct` with `debug=True`. -/
theorem float_softmax_div_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    divGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.ImplementsR.of_strict _ (float_softmax_div_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

/-- `recipIO` launched on a grid of `g` programs. -/
def recipGridIO (B g : Nat) : KernelIO₁ := { recipIO B with grid := some g }

private theorem float_softmax_recip_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (recipGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  refine KernelIO₁.ImplementsR.intro _ ?_ ?_ ?_
  · exact recip_flattenOk "x" "y" B
  · intro bounds s hg hx hy _
    exact recip_traceSafe_strict "x" "y" B hB R bounds s
      (by omega) (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨s1, he, hv, hf⟩ := recip_strict_run B hBlock hBlock' hB R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨s1, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [recipGridIO, recipIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- `float_softmax_recip_correct` under Triton 3.7.1's default integer
semantics (`debug=False`). -/
theorem float_softmax_recip_triton (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    recipGridIO B g ⊨[triton R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  (float_softmax_recip_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- `float_softmax_recip_correct` with `debug=True`. -/
theorem float_softmax_recip_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    recipGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.ImplementsR.of_strict _ (float_softmax_recip_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect
