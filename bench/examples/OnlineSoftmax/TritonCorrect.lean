import bench.examples.OnlineSoftmax.IO
import bench.examples.OnlineSoftmax.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! OnlineSoftmax in Triton 3.7.1's integer semantics.

`batchSoftmaxIO` and `onlineSoftmaxIO` read and write `pid * B + j` (the
online kernel's loop also reads `pid * N + i`). Triton computes that offset
in int32; with `debug=False` an overflow wraps and with `debug=True` it traps.
The contracts below fix a launch grid `g` with `g * B ≤ 2^31`, so every
offset is an int32 value, and state softmax under `debug=False` and
`debug=True`. They are about the type-erased kernels, with the output read
as reals. The online kernel runs to the same state in the strict mode as in
the exact semantics (`online_strict_eq`).

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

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
    exact batch_traceSafe_strict B hB R bounds s (by omega) (hpid _ hg) hx hy
  · intro s (xs : Fin B → ℝ) hg _ hx
    obtain ⟨s1, he, hv, hf⟩ := batch_strict_run B hBlock hBlock' hB R s xs (hpid _ hg) hx
    have hM : (onlineSoftmaxM xs B).unbotD 0 = TiledSoftmax.tileMax hB xs := by
      rw [(online_softmax_recurrence_eq_batch hB xs).1]
      exact Ext.unbotD_coe 0 _
    have hL : (onlineSoftmaxL xs B).unbotD 0
        = ∑ k, Real.exp (xs k - TiledSoftmax.tileMax hB xs) := by
      rw [(online_softmax_recurrence_eq_batch hB xs).2]
      exact Ext.unbotD_coe 0 _
    refine ⟨s1, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [batchGridIO, batchSoftmaxIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply, hM, hL]
    first | exact hv j | simpa using hv j

/-- The batch softmax under Triton 3.7.1's default integer semantics
(`debug=False`). -/
private theorem online_softmax_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    batchGridIO B g ⊨[triton R, .real] fun xs i =>
      Real.exp (xs i - (onlineSoftmaxM xs B).unbotD 0) / (onlineSoftmaxL xs B).unbotD 0 :=
  (batch_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
private theorem online_softmax_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    batchGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs i =>
      Real.exp (xs i - (onlineSoftmaxM xs B).unbotD 0) / (onlineSoftmaxL xs B).unbotD 0 :=
  KernelIO₁.ImplementsR.of_strict _ (batch_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

/-- The batch softmax
(`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification online_softmax_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    batchGridIO B g ⊨[M] fun xs i =>
      Real.exp (xs i - (onlineSoftmaxM xs B).unbotD 0) / (onlineSoftmaxL xs B).unbotD 0 :=
  match M with
  | .default => online_softmax_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv
  | .debug => online_softmax_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv

/-- `onlineSoftmaxIO` launched on a grid of `g` programs. -/
def onlineGridIO (N g : Nat) : KernelIO₁ := { onlineSoftmaxIO N with grid := some g }

private theorem online_strict (N g : Nat) (hBlock : N.isPowerOfTwo) (hBlock' : N ≤ 1048576)
    (hN : 0 < N) (hgrid : g * N ≤ 2147483648) (R : RoundingModel) :
    (onlineGridIO N g).ImplementsR (MachineModel.strict R) .real fun xs i =>
      Real.exp (xs i - tileMax hN xs) / ∑ j, Real.exp (xs j - tileMax hN xs) := by
  have hpid : ∀ p, (∀ g', (onlineGridIO N g).grid = some g' → p < g') →
      p * N + N ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * N + N = (p + 1) * N := by ring
      _ ≤ g * N := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  have halg : (onlineGridIO N g).kernel.toAlgKernel =
      (RealSource.onlineSoftmaxKernel "x" "y" N).toAlgKernel :=
    congrArg ComputeKernel.toAlgKernel (RealSource.online_projection "x" "y" N)
  refine KernelIO₁.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact Memory.flattenOk "x" "y" N
  · intro bounds s hg hx hy _
    rw [halg]
    exact online_traceSafe_strict N R bounds s (by omega) (hpid _ hg) hx hy
  · intro s (xs : Fin N → ℝ) hg _ hx
    rw [halg]
    obtain ⟨t, ht, hv, hf⟩ := online_output_run (hBlock := hBlock) (hBlock' := hBlock') N hN s xs hx
    refine ⟨t, ?_, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    · unfold execR
      rw [online_strict_eq N R s (by omega) (hpid _ hg)]
      exact ht
    · simp only [onlineGridIO, onlineSoftmaxIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply]
      first | exact hv j | simpa using hv j

/-- The online (loop) softmax under Triton 3.7.1's default integer semantics
(`debug=False`). Its loop reads `pid * N + i` one element at a time and its
second pass reads `pid * N + tl.arange(0, N)`. -/
private theorem online_softmax_flat_triton_default (N g : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hN : 0 < N) (hgrid : g * N ≤ 2147483648) (R : RoundingModel) :
    onlineGridIO N g ⊨[triton R, .real] fun xs i =>
      Real.exp (xs i - tileMax hN xs) / ∑ j, Real.exp (xs j - tileMax hN xs) :=
  (online_strict N g hBlock hBlock' hN hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
private theorem online_softmax_flat_triton_debug (N g : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hN : 0 < N) (hgrid : g * N ≤ 2147483648) (R : RoundingModel) :
    onlineGridIO N g ⊨[MachineModel.tritonDebug R, .real] fun xs i =>
      Real.exp (xs i - tileMax hN xs) / ∑ j, Real.exp (xs j - tileMax hN xs) :=
  KernelIO₁.ImplementsR.of_strict _ (online_strict N g hBlock hBlock' hN hgrid R) IntMode.trap

/-- The online (loop) softmax
(`debug=False`). Its loop reads `pid * N + i` one element at a time and its
second pass reads `pid * N + tl.arange(0, N)`: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification online_softmax_flat_triton (N g : Nat) (M : TritonConfig) (h : Int32Indexable (g * N) [N]) :
    onlineGridIO N g ⊨[M] fun xs i =>
      Real.exp (xs i - tileMax (h.block_pos (List.mem_singleton.mpr rfl)) xs) / ∑ j, Real.exp (xs j - tileMax (h.block_pos (List.mem_singleton.mpr rfl)) xs) :=
  match M with
  | .default => online_softmax_flat_triton_default N g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv
  | .debug => online_softmax_flat_triton_debug N g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.OnlineSoftmax
