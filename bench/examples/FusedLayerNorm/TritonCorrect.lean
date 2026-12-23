import bench.examples.FusedLayerNorm.IO
import bench.examples.FusedLayerNorm.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! LayerNorm's correctness in Triton 3.7.1's integer semantics.

Program `pid` reads and writes `pid * rowStride + j` (the fused kernel's
Welford loop also reads `pid * rowStride + i`), computed in int32; with
`debug=False` an overflow wraps and with `debug=True` it traps. The contracts
below fix a launch grid `g` with `(g - 1) * stride + N ≤ 2^31`, so every
offset is an int32 value, and state LayerNorm under `debug=False` and
`debug=True`. They are about the type-erased kernels, with the output read
as reals.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

noncomputable section

namespace VeriTile.Bench.Examples.FusedLayerNormCorrect
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open scoped VeriTile.Triton.KernelIO₃

/-- `twoPassIO` launched on a grid of `g` programs. -/
def twoPassGridIO (N stride : Nat) (ε : ℝ) (g : Nat) : KernelIO₃ :=
  { twoPassIO N stride ε with grid := some g }

private theorem row_bound (N stride g p : Nat) (hgrid : (g - 1) * stride + N ≤ 2147483648)
    (hp : p < g) : p * stride + N ≤ 2147483648 :=
  le_trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ (by omega)) _) hgrid

private theorem two_pass_strict (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (hε : 0 < ε) (g : Nat)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    (twoPassGridIO N stride ε g).ImplementsR (MachineModel.strict R) .real
      (fun xs gs bs i =>
        let μ := (∑ j, xs j) / N
        let variance := (∑ j, (xs j - μ) ^ 2) / N
        (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i) := by
  have halg : (twoPassGridIO N stride ε g).kernel.toAlgKernel =
      (twoPassMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel := by
    rfl
  refine KernelIO₃.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact twoPass_flattenOk "x" "gamma" "beta" "y" N stride ε
  · intro bounds s hgr hx hg hb hy _
    rw [halg]
    simp only [twoPassGridIO, twoPassIO, Nat.zero_add] at hg hb
    exact twoPass_traceSafe_strict N stride (Nat.pos_of_isPowerOfTwo hBlock) ε R bounds s
      (row_bound N stride g _ hgrid (hgr g rfl)) hx hg hb hy
  · intro s xs gs bs hgr _ hx hg hb
    rw [halg]
    simp only [twoPassGridIO, twoPassIO, Nat.zero_add] at hg hb
    obtain ⟨t, he, hv, hf⟩ := twoPass_strict_run N stride hBlock hBlock' hWord ε hε R s xs gs bs
      (row_bound N stride g _ hgrid (hgr g rfl)) hx hg hb
    refine ⟨t, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [twoPassGridIO, twoPassIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    refine (hv j).trans (congrArg Ext.fin ?_)
    simp [twoPassMean, twoPassS]
    exact Or.inl rfl

/-- The two-pass LayerNorm under Triton 3.7.1's default integer semantics
(`debug=False`). -/
private theorem two_pass_layernorm_triton_default (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (hε : 0 < ε) (g : Nat)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    twoPassGridIO N stride ε g ⊨[triton R, .real] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  (two_pass_strict N stride hBlock hBlock' hWord ε hε g hgrid R).triton_of_strict

/-- The two-pass LayerNorm with `debug=True`. -/
private theorem two_pass_layernorm_triton_debug (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (hε : 0 < ε) (g : Nat)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    twoPassGridIO N stride ε g ⊨[MachineModel.tritonDebug R, .real] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  KernelIO₃.ImplementsR.of_strict _ (two_pass_strict N stride hBlock hBlock' hWord ε hε g hgrid R)
    IntMode.trap

/-- The two-pass LayerNorm
(`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification two_pass_layernorm_triton (N stride : Nat) (g : Nat) (ε : ℝ) (hε : 0 < ε)
    (M : TritonConfig) (h : Int32Indexable ((g - 1) * stride + N) [N]) :
    twoPassGridIO N stride ε g ⊨[M] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  match M with
  | .default => two_pass_layernorm_triton_default N stride
      (h.block_pow (by simp)) (h.block_le (by simp)) (Nat.lt_of_le_of_lt (h.le_of_le (by omega)) (by norm_num)) ε hε g (h.le_of_le (by omega)) .triv
  | .debug => two_pass_layernorm_triton_debug N stride
      (h.block_pow (by simp)) (h.block_le (by simp)) (Nat.lt_of_le_of_lt (h.le_of_le (by omega)) (by norm_num)) ε hε g (h.le_of_le (by omega)) .triv

/-- `fusedIO` launched on a grid of `g` programs. -/
def fusedGridIO (N stride : Nat) (ε : ℝ) (g : Nat) : KernelIO₃ :=
  { fusedIO N stride ε with grid := some g }

private theorem fused_strict (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (hε : 0 < ε) (g : Nat)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    (fusedGridIO N stride ε g).ImplementsR (MachineModel.strict R) .real
      (fun xs gs bs i =>
        let μ := (∑ j, xs j) / N
        let variance := (∑ j, (xs j - μ) ^ 2) / N
        (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i) := by
  have halg : (fusedGridIO N stride ε g).kernel.toAlgKernel =
      (fusedMathKernel "x" "gamma" "beta" "y" N stride ε).toAlgKernel := by
    rfl
  refine KernelIO₃.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact fused_flattenOk "x" "gamma" "beta" "y" N stride ε
  · intro bounds s hgr hx hg hb hy _
    rw [halg]
    simp only [fusedGridIO, fusedIO, Nat.zero_add] at hg hb
    exact fused_traceSafe_strict N stride (Nat.pos_of_isPowerOfTwo hBlock) ε R bounds s
      (row_bound N stride g _ hgrid (hgr g rfl)) hx hg hb hy
  · intro s xs gs bs hgr _ hx hg hb
    rw [halg]
    simp only [fusedGridIO, fusedIO, Nat.zero_add] at hg hb
    obtain ⟨t, he, hv, hf⟩ := fused_strict_run N stride hBlock hBlock' hWord ε hε R s xs gs bs
      (row_bound N stride g _ hgrid (hgr g rfl)) hx hg hb
    refine ⟨t, he, fun j => ?_, fun r o hmiss _ => hf r o hmiss⟩
    simp only [fusedGridIO, fusedIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
      MachineModel.strict_round, RoundingModel.round_real_apply]
    refine (hv j).trans (congrArg Ext.fin ?_)
    simp [twoPassMean, twoPassS]
    exact Or.inl rfl

/-- The fused (Welford-loop) LayerNorm under Triton 3.7.1's default integer
semantics (`debug=False`). -/
private theorem fused_layernorm_triton_default (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (hε : 0 < ε) (g : Nat)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    fusedGridIO N stride ε g ⊨[triton R, .real] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  (fused_strict N stride hBlock hBlock' hWord ε hε g hgrid R).triton_of_strict

/-- The fused LayerNorm with `debug=True`. -/
private theorem fused_layernorm_triton_debug (N stride : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64) (ε : ℝ) (hε : 0 < ε) (g : Nat)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    fusedGridIO N stride ε g ⊨[MachineModel.tritonDebug R, .real] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  KernelIO₃.ImplementsR.of_strict _ (fused_strict N stride hBlock hBlock' hWord ε hε g hgrid R)
    IntMode.trap

/-- The fused (Welford-loop) LayerNorm under Triton 3.7.1's default integer
semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification fused_layernorm_triton (N stride : Nat) (g : Nat) (ε : ℝ) (hε : 0 < ε)
    (M : TritonConfig) (h : Int32Indexable ((g - 1) * stride + N) [N]) :
    fusedGridIO N stride ε g ⊨[M] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  match M with
  | .default => fused_layernorm_triton_default N stride
      (h.block_pow (by simp)) (h.block_le (by simp)) (Nat.lt_of_le_of_lt (h.le_of_le (by omega)) (by norm_num)) ε hε g (h.le_of_le (by omega)) .triv
  | .debug => fused_layernorm_triton_debug N stride
      (h.block_pow (by simp)) (h.block_le (by simp)) (Nat.lt_of_le_of_lt (h.le_of_le (by omega)) (by norm_num)) ε hε g (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.FusedLayerNormCorrect
