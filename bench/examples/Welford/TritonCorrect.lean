import bench.examples.Welford.IO
import bench.examples.Welford.Proofs.TritonInt
import VeriTile.Meta.StatementAudit

/-! Welford's correctness in Triton 3.7.1's integer semantics.

The two-pass kernel reads `pid * rowStride + j` and the online kernel reads
`pid * rowStride + i` one element per loop iteration, computed in int32; with
`debug=False` an overflow wraps and with `debug=True` it traps. The contracts
below fix a launch grid `g` with `(g - 1) * stride + N ≤ 2^31`, so every
offset is an int32 value, and state the population mean and variance under
`triton R` and `tritonDebug R`. They are about the type-erased kernels, with
both outputs read as reals. -/

noncomputable section

namespace VeriTile.Bench.Examples.WelfordCorrect
open VeriTile.Bench.Examples.Welford.Kernels
open VeriTile Triton
open VeriTile.Triton.TiledReduction.WelfordRec
open scoped VeriTile.Triton.KernelIO₁ₓ₂

/-- `twopassIO` launched on a grid of `g` programs. -/
def twopassGridIO (N stride g : Nat) : KernelIO₁ₓ₂ :=
  { twopassIO N stride with grid := some g }

private theorem row_bound (N stride g p : Nat) (hgrid : (g - 1) * stride + N ≤ 2147483648)
    (hp : p < g) : p * stride + N ≤ 2147483648 :=
  le_trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ (by omega)) _) hgrid

private theorem twopass_strict (N stride g : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    (twopassGridIO N stride g).ImplementsR (MachineModel.strict R) .real .real fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) := by
  have halg : (twopassGridIO N stride g).kernel.toAlgKernel =
      (twopassMathKernel "x" "mean" "var" N stride).toAlgKernel := rfl
  refine KernelIO₁ₓ₂.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact twopass_flattenOk "x" "mean" "var" N stride
  · intro bounds s hg hx hm hv _
    rw [halg]
    exact twopass_traceSafe_strict N stride (Nat.pos_of_isPowerOfTwo hBlock) R bounds s
      (row_bound N stride g _ hgrid (hg g rfl)) hx hm hv
  · intro s xs hg _ hx
    rw [halg]
    obtain ⟨t, he, hm, hv, hf⟩ :=
      twopass_strict_run N stride hBlock hBlock' hWord R s xs
        (row_bound N stride g _ hgrid (hg g rfl)) hx
    refine ⟨t, he, fun i => ?_, fun i => ?_, fun r o hm' hv' _ => ?_⟩
    · have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simp only [twopassGridIO, twopassIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply, hi, Nat.zero_add]
      refine congrArg Ext.fin (hm.trans ?_)
      simp [twoPassMean]
      rfl
    · have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simp only [twopassGridIO, twopassIO, BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply, hi, Nat.zero_add]
      refine congrArg Ext.fin (hv.trans ?_)
      simp [twoPassS, twoPassMean]
      rfl
    · apply hf r o
      · rcases hm' with h | h
        · exact Or.inl h
        · exact Or.inr (h ⟨0, Nat.zero_lt_one⟩)
      · rcases hv' with h | h
        · exact Or.inl h
        · exact Or.inr (h ⟨0, Nat.zero_lt_one⟩)

/-- The two-pass mean and variance under Triton 3.7.1's default integer
semantics (`debug=False`). -/
theorem twopass_welford_triton (N stride g : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    twopassGridIO N stride g ⊨[triton R, .real, .real] fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) :=
  (twopass_strict N stride g hBlock hBlock' hWord hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
theorem twopass_welford_triton_debug (N stride g : Nat) (hBlock : N.isPowerOfTwo)
    (hBlock' : N ≤ 1048576) (hWord : N < 2^64)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    twopassGridIO N stride g ⊨[MachineModel.tritonDebug R, .real, .real] fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) :=
  KernelIO₁ₓ₂.ImplementsR.of_strict _ (twopass_strict N stride g hBlock hBlock' hWord hgrid R)
    IntMode.trap

/-- `onlineIO` launched on a grid of `g` programs. -/
def onlineGridIO (N stride g : Nat) : KernelIO₁ₓ₂ :=
  { onlineIO N stride with grid := some g }

private theorem online_strict (N stride g : Nat) (hWord : N < 2^64) (hN : 0 < N)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    (onlineGridIO N stride g).ImplementsR (MachineModel.strict R) .real .real fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) := by
  have halg : (onlineGridIO N stride g).kernel.toAlgKernel =
      (onlineMathKernel "x" "mean" "var" N stride).toAlgKernel := rfl
  refine KernelIO₁ₓ₂.ImplementsR.intro _ ?_ ?_ ?_
  · rw [halg]; exact online_flattenOk "x" "mean" "var" N stride
  · intro bounds s hg hx hm hv _
    rw [halg]
    exact online_traceSafe_strict N stride R bounds s
      (row_bound N stride g _ hgrid (hg g rfl)) hx hm hv
  · intro s xs hg _ hx
    rw [halg]
    obtain ⟨t, he, hm, hv, hf⟩ :=
      online_strict_run N stride hWord hN R s xs (row_bound N stride g _ hgrid (hg g rfl)) hx
    refine ⟨t, he, fun i => ?_, fun i => ?_, fun r o hm' hv' _ => ?_⟩
    · have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simp only [onlineGridIO, onlineIO, twopassIO, KernelIO₁ₓ₂.withKernel,
        BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply, hi, Nat.zero_add]
      refine congrArg Ext.fin (hm.trans ?_)
      simp [twoPassMean]
      rfl
    · have hi : i.val = 0 := Nat.lt_one_iff.mp i.isLt
      simp only [onlineGridIO, onlineIO, twopassIO, KernelIO₁ₓ₂.withKernel,
        BlockState.readMemAs_real, FloatDType.real_ofReal,
        MachineModel.strict_round, RoundingModel.round_real_apply, hi, Nat.zero_add]
      refine congrArg Ext.fin (hv.trans ?_)
      simp [twoPassS, twoPassMean]
      rfl
    · apply hf r o
      · rcases hm' with h | h
        · exact Or.inl h
        · exact Or.inr (h ⟨0, Nat.zero_lt_one⟩)
      · rcases hv' with h | h
        · exact Or.inl h
        · exact Or.inr (h ⟨0, Nat.zero_lt_one⟩)

/-- The online (loop) mean and variance under Triton 3.7.1's default integer
semantics (`debug=False`). The loop reads `pid * stride + i` one element at a
time; every such offset is an int32 value under the launch condition. -/
theorem online_welford_triton (N stride g : Nat) (hWord : N < 2^64) (hN : 0 < N)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    onlineGridIO N stride g ⊨[triton R, .real, .real] fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) :=
  (online_strict N stride g hWord hN hgrid R).triton_of_strict

/-- The same result with `debug=True`. -/
theorem online_welford_triton_debug (N stride g : Nat) (hWord : N < 2^64) (hN : 0 < N)
    (hgrid : (g - 1) * stride + N ≤ 2147483648) (R : RoundingModel) :
    onlineGridIO N stride g ⊨[MachineModel.tritonDebug R, .real, .real] fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) :=
  KernelIO₁ₓ₂.ImplementsR.of_strict _ (online_strict N stride g hWord hN hgrid R) IntMode.trap

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.WelfordCorrect
