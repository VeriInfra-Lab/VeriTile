import bench.examples.FusedSwiglu.IO
import bench.examples.FusedSwiglu.Proofs.TritonInt
import VeriTile.Meta.StatementAudit

/-! The fused SwiGLU kernel's correctness in Triton 3.7.1's integer semantics.

The kernel computes `cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)`
in int32 for every lane, then masks the lanes with `cols < ncols`. With
`debug=False` an overflow wraps and with `debug=True` it traps. The contract
below fixes a launch grid `g` with `g * B ≤ 2^31`, so every offset is an
int32 value, and states the same result under `triton R` (`debug=False`) and
`tritonDebug R` (`debug=True`). Like `fusedIO`, it is about the type-erased
kernel, with the output read as reals; the bf16 casts are not part of it. -/

namespace VeriTile.Bench.Examples.FusedSwigluCorrect
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.MaskedKernelIO₂

/-- `fusedIO` launched on a grid of `g` programs. -/
def fusedGridIO (n B g : Nat) : MaskedKernelIO₂ := { fusedIO n B with grid := some g }

private theorem fused_swiglu_strict (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (fusedGridIO n B g).ImplementsR (MachineModel.strict R) .real
      (fun xs ys i => (xs i * Real.sigmoid (xs i)) * ys i) := by
  have halg : (fusedGridIO n B g).kernel.toAlgKernel =
      (swiglu_fused_math "x" "y" "out" n B).toAlgKernel := by
    simp [fusedGridIO, fusedIO, ComputeKernel.toAlgKernel, fused_projection]
  have hpid : ∀ p, (∀ g', (fusedGridIO n B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine MaskedKernelIO₂.ImplementsR.intro_grid _ ?_ ?_ ?_
  · rw [halg]; exact fused_flattenOk "x" "y" "out" n B
  · intro bounds s hg hx hy ho _
    rw [halg]
    exact fused_traceSafe_strict n B R bounds s (by simpa using hpid _ hg) hx hy ho
  · intro s xs ys hg _ hx hy
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := fused_strict_run n B hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hx hy
    refine ⟨s1, he, fun j hj => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [fusedGridIO, fusedIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    exact congrArg some (hv j hj)

/-- Fused SwiGLU under Triton 3.7.1's default integer semantics
(`debug=False`). -/
theorem fused_swiglu_triton (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    fusedGridIO n B g ⊨[triton R, .real] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  (fused_swiglu_strict n B g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`, where an int32 overflow would trap. -/
theorem fused_swiglu_triton_debug (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    fusedGridIO n B g ⊨[MachineModel.tritonDebug R, .real] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  MaskedKernelIO₂.ImplementsR.of_strict _ (fused_swiglu_strict n B g hBlock hBlock' hgrid R)
    IntMode.trap

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedSwigluCorrect
