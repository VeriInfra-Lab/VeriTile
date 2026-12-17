import bench.examples.OnlineSoftmax.IO
import bench.examples.OnlineSoftmax.Proofs.TritonInt
import VeriTile.Meta.StatementAudit

/-! OnlineSoftmax's batch kernel in Triton 3.7.1's integer semantics.

`batchSoftmaxIO` reads and writes `pid * B + j`. Triton computes that offset
in int32; with `debug=False` an overflow wraps and with `debug=True` it traps.
The contracts below fix a launch grid `g` with `g * B ≤ 2^31`, so every
offset is an int32 value, and state the online-recurrence normalization under
`triton R` and `tritonDebug R`. They are about the type-erased kernel, with
the output read as reals. The two-pass online kernel (with its loop) is not
covered yet. -/

noncomputable section

namespace VeriTile.Bench.Examples.OnlineSoftmax
open VeriTile.Bench.Examples.OnlineSoftmax.Kernels
open VeriTile Triton VeriTile.Triton.TiledSoftmax
open VeriTile.Examples
open scoped VeriTile.Triton.KernelIO₁

/-- `batchSoftmaxIO` launched on a grid of `g` programs. -/
def batchGridIO (B g : Nat) : KernelIO₁ := { batchSoftmaxIO B with grid := some g }

private theorem batch_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (batchGridIO B g).ImplementsR (MachineModel.strict R) .real fun xs i =>
      Real.exp (xs i - (onlineSoftmaxM xs B).unbotD 0) / (onlineSoftmaxL xs B).unbotD 0 := by
  have hpid : ∀ p, (∀ g', (batchGridIO B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine KernelIO₁.ImplementsR.intro _ ?_ ?_ ?_
  · exact batch_erased_flattenOk B
  · intro bounds s hg hx hy _
    exact batch_traceSafe_strict B hB R bounds s (hpid _ hg) hx hy
  · intro s (xs : Fin B → ℝ) hg _ hx
    obtain ⟨s1, he, hv, hf⟩ := batch_strict_run B hBlock hBlock' hB R s xs (hpid _ hg) hx
    have hM : (onlineSoftmaxM xs B).unbotD 0 = TiledSoftmax.tileMax hB xs := by
      rw [(online_softmax_recurrence_eq_batch hB xs).1]
      exact WithBot.unbotD_coe 0 _
    have hL : (onlineSoftmaxL xs B).unbotD 0
        = ∑ k, Real.exp (xs k - TiledSoftmax.tileMax hB xs) := by
      rw [(online_softmax_recurrence_eq_batch hB xs).2]
      exact WithBot.unbotD_coe 0 _
    refine ⟨s1, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [batchGridIO, batchSoftmaxIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply, hM, hL]
    exact congrArg some (hv j)

/-- The batch softmax under Triton 3.7.1's default integer semantics
(`debug=False`). -/
theorem online_softmax_triton (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    batchGridIO B g ⊨[triton R, .real] fun xs i =>
      Real.exp (xs i - (onlineSoftmaxM xs B).unbotD 0) / (onlineSoftmaxL xs B).unbotD 0 :=
  (batch_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
theorem online_softmax_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    batchGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs i =>
      Real.exp (xs i - (onlineSoftmaxM xs B).unbotD 0) / (onlineSoftmaxL xs B).unbotD 0 :=
  KernelIO₁.ImplementsR.of_strict _ (batch_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.OnlineSoftmax
