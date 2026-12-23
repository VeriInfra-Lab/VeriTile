import bench.examples.FusedSiLU.IO
import bench.examples.FusedSiLU.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! FusedSiLU's correctness in Triton 3.7.1's integer semantics.

`fusedIO` and `unfusedIO` (whose three stages each recompute the offsets)
read and write `pid * B + j`. Triton computes that offset in int32; with
`debug=False` an overflow wraps and with `debug=True` it traps. The contracts
below fix a launch grid `g` with `g * B ≤ 2^31`, so every offset is an int32
value, and state the same result under `debug=False` and
`debug=True`. Like `fusedIO` and `unfusedIO`, they are about
the type-erased kernels, with the output read as reals.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

namespace VeriTile.Bench.Examples.FusedSiLUCorrect
open VeriTile.Bench.Examples.FusedSiLU.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₃

/-- `fusedIO` launched on a grid of `g` programs. -/
def fusedGridIO (B g : Nat) : KernelIO₃ := { fusedIO B with grid := some g }

private theorem fused_silu_strict (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (fusedGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs gs rs i => rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i)) := by
  have halg : (fusedGridIO B g).kernel.toAlgKernel =
      (fusedMathKernel "x" "gate" "residual" "out" B).toAlgKernel := by
    simp [fusedGridIO, fusedIO, ComputeKernel.toAlgKernel, fused_projection]
  have hpid : ∀ p, (∀ g', (fusedGridIO B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine KernelIO₃.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact fused_flattenOk "x" "gate" "residual" "out" B
  · intro bounds s hg hx hgt hr ho _
    rw [halg]
    exact fused_traceSafe_strict B R bounds s (by omega) (by simpa using hpid _ hg) hx hgt hr ho
  · intro s xs gs rs hg _ hx hgt hr
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := fused_strict_run B hBlock hBlock' R s xs gs rs
      (by simpa using hpid _ hg) hx hgt hr
    refine ⟨s1, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

/-- FusedSiLU under Triton 3.7.1's default integer semantics (`debug=False`). -/
private theorem fused_silu_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    fusedGridIO B g ⊨[triton R, .real] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  (fused_silu_strict B g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`, where an int32 overflow would trap. -/
private theorem fused_silu_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    fusedGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  KernelIO₃.ImplementsR.of_strict _ (fused_silu_strict B g hBlock hBlock' hgrid R) IntMode.trap

/-- FusedSiLU (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification fused_silu_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    fusedGridIO B g ⊨[M] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  match M with
  | .default => fused_silu_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => fused_silu_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

/-- `unfusedIO` launched on a grid of `g` programs. -/
def unfusedGridIO (B g : Nat) : KernelIO₃ := { unfusedIO B with grid := some g }

private theorem unfused_silu_strict (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (unfusedGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs gs rs i => rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i)) := by
  have halg : (unfusedGridIO B g).kernel.toAlgKernel =
      (unfusedMathKernel "x" "gate" "residual" "z" "silu" "out" B).toAlgKernel := by
    simp [unfusedGridIO, unfusedIO, ComputeKernel.toAlgKernel, unfused_projection]
  have hpid : ∀ p, (∀ g', (unfusedGridIO B g).grid = some g' → p < g') →
      p * B + B ≤ 2147483648 := by
    intro p hp
    have hp := hp g rfl
    calc p * B + B = (p + 1) * B := by ring
      _ ≤ g * B := Nat.mul_le_mul_right _ hp
      _ ≤ 2147483648 := hgrid
  refine KernelIO₃.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact unfused_flattenOk "x" "gate" "residual" "z" "silu" "out" B
  · intro bounds s hg hx hgt hr ho hsc
    rw [halg]
    exact unfused_traceSafe_strict B R bounds s (by omega) (by simpa using hpid _ hg) hx hgt hr
      (hsc ⟨"z", fun pid => pid * B, B⟩ (by simp [unfusedGridIO, unfusedIO]))
      (hsc ⟨"silu", fun pid => pid * B, B⟩ (by simp [unfusedGridIO, unfusedIO])) ho
  · intro s xs gs rs hg _ hx hgt hr
    rw [halg]
    obtain ⟨s1, he, hv, hf⟩ := unfused_strict_run B hBlock hBlock' R s xs gs rs
      (by simpa using hpid _ hg) hx hgt hr
    refine ⟨s1, he, fun j => ?_, fun r o hmiss hsc => ?_⟩
    · simp only [BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply]
      first | exact hv j | simpa using hv j
    · apply hf r o hmiss
      · by_cases hr : r = "z"
        · exact Or.inr (hsc ⟨"z", fun pid => pid * B, B⟩
            (by simp [unfusedGridIO, unfusedIO]) hr)
        · exact Or.inl hr
      · by_cases hr : r = "silu"
        · exact Or.inr (hsc ⟨"silu", fun pid => pid * B, B⟩
            (by simp [unfusedGridIO, unfusedIO]) hr)
        · exact Or.inl hr

/-- Unfused SiLU (gate product and SiLU staged through `z` and `silu`) under
Triton 3.7.1's default integer semantics (`debug=False`). -/
private theorem unfused_silu_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    unfusedGridIO B g ⊨[triton R, .real] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  (unfused_silu_strict B g hBlock hBlock' hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
private theorem unfused_silu_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    unfusedGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  KernelIO₃.ImplementsR.of_strict _ (unfused_silu_strict B g hBlock hBlock' hgrid R)
    IntMode.trap

/-- Unfused SiLU (gate product and SiLU staged through `z` and `silu`) under
Triton 3.7.1's default integer semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification unfused_silu_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    unfusedGridIO B g ⊨[M] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  match M with
  | .default => unfused_silu_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv
  | .debug => unfused_silu_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedSiLUCorrect
