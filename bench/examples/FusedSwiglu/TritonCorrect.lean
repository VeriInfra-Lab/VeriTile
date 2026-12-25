import bench.examples.FusedSwiglu.IO
import bench.examples.FusedSwiglu.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! The SwiGLU kernels' correctness in Triton 3.7.1's integer semantics.

Each kernel computes `cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)`
in int32 for every lane, then masks the lanes with `cols < ncols`; the unfused
kernel does this in both of its stages. With `debug=False` an overflow wraps
and with `debug=True` it traps. The contracts below fix a launch grid `g` with
`g * B ≤ 2^31`, so every offset is an int32 value, and state the same result
under `debug=False` and `debug=True`. Like
`fusedIO` and `unfusedIO`, they are about the type-erased kernels, with the
output read as reals; the bf16 casts are not part of them.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

namespace VeriTile.Bench.Examples.FusedSwigluCorrect
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.MaskedKernelIO₂

/-- `fusedIO` launched on a grid of `g` programs. -/
def fusedGridIO (n B g : Nat) : MaskedKernelIO₂ := { fusedIO n B with grid := some g }

private theorem fused_swiglu_strict (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (hn : n ≤ 2147483647)
    (R : RoundingModel) :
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
    exact fused_traceSafe_strict n B R bounds s (by omega) (by simpa using hpid _ hg) hn hx hy ho
  · intro s xs ys hg _ hx hy
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := fused_strict_run n B hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hn hx hy
    refine ⟨s1, he, fun j hj => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [fusedGridIO, fusedIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j hj | simpa using hv j hj

/-- Fused SwiGLU under Triton 3.7.1's default integer semantics
(`debug=False`). -/
private theorem fused_swiglu_triton_default (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (hn : n ≤ 2147483647)
    (R : RoundingModel) :
    fusedGridIO n B g ⊨[triton R, .real] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  (fused_swiglu_strict n B g hBlock hBlock' hgrid hn R).triton_of_strict

/-- The same result with `debug=True`, where an int32 overflow would trap. -/
private theorem fused_swiglu_triton_debug (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (hn : n ≤ 2147483647)
    (R : RoundingModel) :
    fusedGridIO n B g ⊨[MachineModel.tritonDebug R, .real] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  MaskedKernelIO₂.ImplementsR.of_strict _ (fused_swiglu_strict n B g hBlock hBlock' hgrid hn R)
    IntMode.trap

/-- Fused SwiGLU
(`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification fused_swiglu_triton (n B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B] [n]) :
    fusedGridIO n B g ⊨[M] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  match M with
  | .default => fused_swiglu_triton_default n B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) (h.constant_le (by simp)) .triv
  | .debug => fused_swiglu_triton_debug n B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) (h.constant_le (by simp)) .triv

/-- `unfusedIO` launched on a grid of `g` programs. -/
def unfusedGridIO (n B g : Nat) : MaskedKernelIO₂ := { unfusedIO n B with grid := some g }

private theorem unfused_swiglu_strict (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (hn : n ≤ 2147483647)
    (R : RoundingModel) :
    (unfusedGridIO n B g).ImplementsR (MachineModel.strict R) .real
      (fun xs ys i => (xs i * Real.sigmoid (xs i)) * ys i) := by
  have halg : (unfusedGridIO n B g).kernel.toAlgKernel =
      (swiglu_unfused_math "x" "y" "s" "out" n B).toAlgKernel := by
    simp [unfusedGridIO, unfusedIO, ComputeKernel.toAlgKernel, unfused_projection]
  have hpid : ∀ p, (∀ g', (unfusedGridIO n B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine MaskedKernelIO₂.ImplementsR.intro_grid _ ?_ ?_ ?_
  · rw [halg]; exact unfused_flattenOk "x" "y" "s" "out" n B
  · intro bounds s hg hx hy ho hsc
    rw [halg]
    exact unfused_traceSafe_strict n B R bounds s (by omega) (by simpa using hpid _ hg) hn hx hy
      (hsc ("s", fun pid => pid * B) (by simp [unfusedGridIO, unfusedIO])) ho
  · intro s xs ys hg _ hx hy
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := unfused_strict_run n B hBlock hBlock' R s xs ys
      (by simpa using hpid _ hg) hn hx hy
    refine ⟨s1, he, fun j hj => ?_, fun r o hmiss hsc => ?_⟩
    · simp only [unfusedGridIO, unfusedIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply]
      first | exact hv j hj | simpa using hv j hj
    · apply hf r o hmiss
      by_cases hr : r = "s"
      · exact Or.inr (hsc ("s", fun pid => pid * B) (by simp [unfusedGridIO, unfusedIO]) hr)
      · exact Or.inl hr

/-- Unfused SwiGLU (SiLU staged through the scratch buffer `s`) under
Triton 3.7.1's default integer semantics (`debug=False`). -/
private theorem unfused_swiglu_triton_default (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (hn : n ≤ 2147483647)
    (R : RoundingModel) :
    unfusedGridIO n B g ⊨[triton R, .real] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  (unfused_swiglu_strict n B g hBlock hBlock' hgrid hn R).triton_of_strict

/-- The same result with `debug=True`. -/
private theorem unfused_swiglu_triton_debug (n B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (hn : n ≤ 2147483647)
    (R : RoundingModel) :
    unfusedGridIO n B g ⊨[MachineModel.tritonDebug R, .real] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  MaskedKernelIO₂.ImplementsR.of_strict _ (unfused_swiglu_strict n B g hBlock hBlock' hgrid hn R)
    IntMode.trap

/-- Unfused SwiGLU (SiLU staged through the scratch buffer `s`) under
Triton 3.7.1's default integer semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification unfused_swiglu_triton (n B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B] [n]) :
    unfusedGridIO n B g ⊨[M] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  match M with
  | .default => unfused_swiglu_triton_default n B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) (h.constant_le (by simp)) .triv
  | .debug => unfused_swiglu_triton_debug n B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) (h.constant_le (by simp)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedSwigluCorrect
