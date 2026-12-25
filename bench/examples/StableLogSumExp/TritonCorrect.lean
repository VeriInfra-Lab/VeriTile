import bench.examples.StableLogSumExp.IO
import bench.examples.StableLogSumExp.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! StableLogSumExp's correctness in Triton 3.7.1's integer semantics.

Both kernels read `pid * blockSize + j`, computed in int32, and write `pid`.
The contracts below fix a launch grid `g` with `g * B ≤ 2^31`, so every int32
offset is in range (with `debug=False` an overflow would wrap and with
`debug=True` it would trap), and state the real result under `debug=False` and
`debug=True`. They are about the type-erased kernels, with the output read
as reals; the floating-point arithmetic and narrow stores are not part of
them.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

noncomputable section

namespace VeriTile.Bench.Examples.StableLogSumExpCorrect
open VeriTile.Bench.Examples.StableLogSumExp.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₁

private theorem grid_bound (B g p : Nat) (hgrid : g * B ≤ 2147483648) (hp : p < g) :
    p * B + B ≤ 2147483648 :=
  calc p * B + B = (p + 1) * B := by ring
    _ ≤ g * B := Nat.mul_le_mul_right _ hp
    _ ≤ 2147483648 := hgrid

/-- `directIO` launched on a grid of `g` programs. -/
def directGridIO (B g : Nat) : KernelIO₁ := { directIO B with grid := some g }

private theorem direct_logsumexp_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (directGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs _ => Real.log (∑ i, Real.exp (xs i))) := by
  have halg : (directGridIO B g).kernel.toAlgKernel = (directMathKernel "x" "y" B).toAlgKernel := by
    simp [directGridIO, directIO, ComputeKernel.toAlgKernel, direct_projection]
  refine KernelIO₁.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact direct_flattenOk "x" "y" B
  · intro bounds s hg hx hy _
    rw [halg]; exact direct_traceSafe_strict "x" "y" B hB R bounds s
      (by omega) (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := direct_strict_run B hBlock hBlock' hB R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨s1, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [directGridIO, directIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- `direct_logsumexp_correct` under Triton 3.7.1's default integer
semantics (`debug=False`). -/
private theorem direct_logsumexp_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    directGridIO B g ⊨[triton R, .real] fun xs _ => Real.log (∑ i, Real.exp (xs i)) :=
  (direct_logsumexp_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- `direct_logsumexp_correct` with `debug=True`. -/
private theorem direct_logsumexp_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    directGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs _ => Real.log (∑ i, Real.exp (xs i)) :=
  KernelIO₁.ImplementsR.of_strict _ (direct_logsumexp_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

/-- `direct_logsumexp_correct` under Triton 3.7.1's default integer
semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification direct_logsumexp_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    directGridIO B g ⊨[M] fun xs _ => Real.log (∑ i, Real.exp (xs i)) :=
  match M with
  | .default => direct_logsumexp_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv
  | .debug => direct_logsumexp_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv

/-- `optimizedIO` launched on a grid of `g` programs. -/
def optimizedGridIO (B g : Nat) : KernelIO₁ := { optimizedIO B with grid := some g }

private theorem optimized_logsumexp_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (optimizedGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs _ => Real.log (∑ i, Real.exp (xs i))) := by
  refine KernelIO₁.ImplementsR.intro _ (candidate_flattenOk "x" "y" B) ?_ ?_
  · intro bounds s hg hx hy _
    exact candidate_traceSafe_strict "x" "y" B hB R bounds s
      (by omega) (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := candidate_strict_run B hBlock hBlock' hB R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [optimizedGridIO, optimizedIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- `optimized_logsumexp_correct` under Triton 3.7.1's default integer
semantics (`debug=False`). -/
private theorem optimized_logsumexp_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO B g ⊨[triton R, .real] fun xs _ => Real.log (∑ i, Real.exp (xs i)) :=
  (optimized_logsumexp_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- `optimized_logsumexp_correct` with `debug=True`. -/
private theorem optimized_logsumexp_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    optimizedGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs _ => Real.log (∑ i, Real.exp (xs i)) :=
  KernelIO₁.ImplementsR.of_strict _ (optimized_logsumexp_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

/-- `optimized_logsumexp_correct` under Triton 3.7.1's default integer
semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification optimized_logsumexp_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    optimizedGridIO B g ⊨[M] fun xs _ => Real.log (∑ i, Real.exp (xs i)) :=
  match M with
  | .default => optimized_logsumexp_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv
  | .debug => optimized_logsumexp_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.StableLogSumExpCorrect
