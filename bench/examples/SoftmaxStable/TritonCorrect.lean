import bench.examples.SoftmaxStable.IO
import bench.examples.SoftmaxStable.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! SoftmaxStable's correctness in Triton 3.7.1's integer semantics.

Both kernels read and write `pid * B + j`, which Triton computes in int32;
with `debug=False` an overflow wraps and with `debug=True` it traps. The
contracts below fix a launch grid `g` with `g * B ≤ 2^31`, so every offset is
an int32 value, and state the softmax under `debug=False` and
`debug=True`. Like `naiveIO` and `stableIO`, they are about
the type-erased kernels, with the output read as reals; the fp32 arithmetic
and the bf16 store are not part of them.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

noncomputable section

namespace VeriTile.Bench.Examples.SoftmaxStableCorrect
open VeriTile.Bench.Examples.SoftmaxStable.Kernels
open VeriTile Triton Triton.TiledSoftmax
open scoped VeriTile.Triton.KernelIO₁

/-- `naiveIO` launched on a grid of `g` programs. -/
def naiveGridIO (B g : Nat) : KernelIO₁ := { naiveIO B with grid := some g }

/-- `stableIO` launched on a grid of `g` programs. -/
def stableGridIO (B g : Nat) : KernelIO₁ := { stableIO B with grid := some g }

private theorem grid_bound (B g p : Nat) (hgrid : g * B ≤ 2147483648) (hp : p < g) :
    p * B + B ≤ 2147483648 :=
  calc p * B + B = (p + 1) * B := by ring
    _ ≤ g * B := Nat.mul_le_mul_right _ hp
    _ ≤ 2147483648 := hgrid

private theorem naive_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (naiveGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  refine KernelIO₁.ImplementsR.intro _ (naive_erased_flattenOk B) ?_ ?_
  · intro bounds s hg hx hy _
    exact naive_traceSafe_strict B hB R bounds s (by omega) (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := naive_strict_run B hBlock hBlock' hB R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [naiveGridIO, naiveIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    first | exact hv j | simpa using hv j

private theorem stable_strict (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    (stableGridIO B g).ImplementsR (MachineModel.strict R) .real
      (fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j)) := by
  refine KernelIO₁.ImplementsR.intro _ (stable_erased_flattenOk B) ?_ ?_
  · intro bounds s hg hx hy _
    exact stable_traceSafe_strict B hB R bounds s (by omega) (grid_bound B g _ hgrid (hg g rfl)) hx hy
  · intro s xs hg _ hx
    obtain ⟨t, ht, hv, hf⟩ := stable_strict_run B hBlock hBlock' hB R s xs
      (grid_bound B g _ hgrid (hg g rfl)) hx
    refine ⟨t, ht, fun j => ?_, fun r o ho _ => hf r o ho⟩
    simp only [stableGridIO, stableIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    refine (hv j).trans (congrArg Ext.fin ?_)
    change stableSoftmaxMath xs (TiledReduction.tileMax hB xs) j = naiveSoftmaxMath xs j
    exact (congrFun (naive_eq_stable xs (TiledReduction.tileMax hB xs)) j).symm

/-- The naive softmax under Triton 3.7.1's default integer semantics. -/
private theorem naive_softmax_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    naiveGridIO B g ⊨[triton R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  (naive_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- The naive softmax with `debug=True`. -/
private theorem naive_softmax_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    naiveGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs i =>
      Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.ImplementsR.of_strict _ (naive_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

/-- The naive softmax: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification naive_softmax_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    naiveGridIO B g ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  match M with
  | .default => naive_softmax_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv
  | .debug => naive_softmax_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv

/-- The max-subtracted softmax under Triton 3.7.1's default integer
semantics. -/
private theorem stable_softmax_triton_default (B g : Nat) (hBlock : B.isPowerOfTwo) (hBlock' : B ≤ 1048576)
    (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    stableGridIO B g ⊨[triton R, .real] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  (stable_strict B g hBlock hBlock' hB hgrid R).triton_of_strict

/-- The max-subtracted softmax with `debug=True`. -/
private theorem stable_softmax_triton_debug (B g : Nat) (hBlock : B.isPowerOfTwo)
    (hBlock' : B ≤ 1048576) (hB : 0 < B) (hgrid : g * B ≤ 2147483648) (R : RoundingModel) :
    stableGridIO B g ⊨[MachineModel.tritonDebug R, .real] fun xs i =>
      Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  KernelIO₁.ImplementsR.of_strict _ (stable_strict B g hBlock hBlock' hB hgrid R) IntMode.trap

/-- The max-subtracted softmax under Triton 3.7.1's default integer
semantics: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification stable_softmax_triton (B g : Nat) (M : TritonConfig) (h : Int32Indexable (g * B) [B]) :
    stableGridIO B g ⊨[M] fun xs i => Real.exp (xs i) / ∑ j, Real.exp (xs j) :=
  match M with
  | .default => stable_softmax_triton_default B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv
  | .debug => stable_softmax_triton_debug B g
      (h.block_pow (by simp)) (h.block_le (by simp)) (h.block_pos (List.mem_singleton.mpr rfl)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.SoftmaxStableCorrect
