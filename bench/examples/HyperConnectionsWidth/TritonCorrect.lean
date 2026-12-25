import bench.examples.HyperConnectionsWidth.RealCorrect
import bench.examples.HyperConnectionsWidth.Proofs.TritonInt
import VeriTile.Triton.Memory.KernelSpec.TritonIntegers
import VeriTile.Meta.StatementAudit

/-! HyperConnectionsWidth's correctness in Triton 3.7.1's integer semantics.

The scalar kernels address `pid` and `0` and compute no integer, so their
statements hold under `debug=False` and `debug=True` for every launch. The
matrix kernels compute `pid * (S * D) + s * D + d`,
`pid * (T * D) + t * D + d`, `s * S + s'` and `s * T + t` in int32; with
`debug=False` an overflow wraps and with `debug=True` it traps. Their
contracts fix a launch grid `g` with `g * (S * D) ≤ 2^31` and
`g * (T * D) ≤ 2^31`, so every offset is an int32 value. The statements are
about the type-erased kernels, with the outputs read as reals.

Each kernel has one headline, named `…_triton`. `io ⊨[M] f` states `f`
over the reals with Triton's integers in configuration `M`, `debug` off or on;
`Int32Indexable` is the condition on the launch, where there is one. -/

noncomputable section

namespace VeriTile.Bench.Examples.HyperConnectionsWidth
open VeriTile Triton
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels
open scoped VeriTile.Triton.KernelIO₃ₓ₂

attribute [local simp] VeriTile.Triton.ComputeExpr.toAlgorithm?
  VeriTile.Triton.ComputeOp.toAlgorithm? VeriTile.Triton.ComputeDType.eraseDType
  VeriTile.Triton.ComputeKernel.toAlgorithm? VeriTile.Triton.ComputeStmt.toAlgorithm?
  VeriTile.Triton.ComputeStmt.listToAlgorithm?

@[simp] private theorem except_ok_bind' {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

private theorem scalar_strict (tau : ℝ) (hτ : tau ≠ 0) (R : RoundingModel) :
    (mhcWidthIO tau).ImplementsR (MachineModel.strict R) .real .real fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) := by
  have _domain := scalar_domain hτ
  refine KernelIO₃ₓ₂.ImplementsR.intro _ (mhcWidth_flattenOk tau) ?_ ?_
  · intro bounds s _ h1 h2 h3 h4 h5
    simp only [mhcWidthIO, Nat.zero_add] at h1 h2 h3 h4 h5
    exact scalar_traceSafe_strict Bool.false tau R bounds s h1 h2 h3 h4 h5
  · intro s xs ys zs _ _ hx hy hz
    obtain ⟨t, he, hv1, hv2, hf⟩ := mhcWidth_region_run tau hτ s xs ys zs hx hy hz
    refine ⟨t, ?_, fun j => ?_, fun j => ?_, hf⟩
    · unfold execR
      unfold exec at he
      have h := scalar_strict_eq Bool.false tau R s
      simp only [Bool.false_eq_true, ↓reduceIte] at h
      rw [h]
      exact he
    · rw [BlockState.readMemAs_real, FloatDType.real_ofReal, MachineModel.strict_round,
        RoundingModel.round_real_apply]
      first | exact hv1 j | simpa using hv1 j
    · rw [BlockState.readMemAs_real, FloatDType.real_ofReal, MachineModel.strict_round,
        RoundingModel.round_real_apply]
      first | exact hv2 j | simpa using hv2 j

private theorem optimized_strict (tau : ℝ) (hτ : tau ≠ 0) (R : RoundingModel) :
    (optimizedIO tau).ImplementsR (MachineModel.strict R) .real .real fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) := by
  have _domain := scalar_domain hτ
  refine KernelIO₃ₓ₂.ImplementsR.intro _ ?_ ?_ ?_
  · simp [optimizedIO, optimizedKernel, Kernel.FlattenOk,
      StmtList.FlattenOk, Stmt.FlattenOk, Op.FlattenOk.eq_def]
  · intro bounds s _ h1 h2 h3 h4 h5
    simp only [optimizedIO, mhcWidthIO, Nat.zero_add] at h1 h2 h3 h4 h5
    exact scalar_traceSafe_strict Bool.true tau R bounds s h1 h2 h3 h4 h5
  · intro s xs ys zs _ _ hx hy hz
    obtain ⟨t, he, hv1, hv2, hf⟩ := mhcWidth_region_run tau hτ s xs ys zs hx hy hz
    refine ⟨t, ?_, fun j => ?_, fun j => ?_, hf⟩
    · rw [← optimized_exec _ hτ] at he
      unfold execR
      unfold exec at he
      have h := scalar_strict_eq Bool.true tau R s
      simp only [Bool.false_eq_true, ↓reduceIte] at h
      rw [h]
      exact he
    · rw [BlockState.readMemAs_real, FloatDType.real_ofReal, MachineModel.strict_round,
        RoundingModel.round_real_apply]
      first | exact hv1 j | simpa using hv1 j
    · rw [BlockState.readMemAs_real, FloatDType.real_ofReal, MachineModel.strict_round,
        RoundingModel.round_real_apply]
      first | exact hv2 j | simpa using hv2 j

/-- The scalar width kernel under Triton 3.7.1's default integer semantics
(`debug=False`), for every launch. -/
private theorem mhc_width_triton_default (tau : ℝ) (hτ : tau ≠ 0) (R : RoundingModel) :
    mhcWidthIO tau ⊨[triton R, .real, .real] fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) :=
  (scalar_strict tau hτ R).triton_of_strict

/-- The scalar width kernel with `debug=True`. -/
private theorem mhc_width_triton_debug (tau : ℝ) (hτ : tau ≠ 0) (R : RoundingModel) :
    mhcWidthIO tau ⊨[MachineModel.tritonDebug R, .real, .real] fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) :=
  KernelIO₃ₓ₂.ImplementsR.of_strict _ (scalar_strict tau hτ R) IntMode.trap

/-- The scalar width kernel
(`debug=False`), for every launch: correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification mhc_width_triton (tau : ℝ) (hτ : tau ≠ 0) (M : TritonConfig) :
    mhcWidthIO tau ⊨[M] fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) :=
  match M with
  | .default => mhc_width_triton_default tau hτ .triv
  | .debug => mhc_width_triton_debug tau hτ .triv

/-- The optimized scalar kernel under Triton 3.7.1's default integer
semantics (`debug=False`). -/
private theorem mhc_width_optimized_triton_default (tau : ℝ) (hτ : tau ≠ 0) (R : RoundingModel) :
    optimizedIO tau ⊨[triton R, .real, .real] fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) :=
  (optimized_strict tau hτ R).triton_of_strict

/-- The optimized scalar kernel with `debug=True`. -/
private theorem mhc_width_optimized_triton_debug (tau : ℝ) (hτ : tau ≠ 0) (R : RoundingModel) :
    optimizedIO tau ⊨[MachineModel.tritonDebug R, .real, .real] fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) :=
  KernelIO₃ₓ₂.ImplementsR.of_strict _ (optimized_strict tau hτ R) IntMode.trap

/-- The optimized scalar kernel under Triton 3.7.1's default integer
semantics (`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification mhc_width_optimized_triton (tau : ℝ) (hτ : tau ≠ 0) (M : TritonConfig) :
    optimizedIO tau ⊨[M] fun res hRes hPre =>
      (fun _ => Real.exp (hRes 0 / tau) * res 0, fun _ => Real.exp (hPre 0 / tau) * res 0) :=
  match M with
  | .default => mhc_width_optimized_triton_default tau hτ .triv
  | .debug => mhc_width_optimized_triton_debug tau hτ .triv

end VeriTile.Bench.Examples.HyperConnectionsWidth

namespace VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
open VeriTile Triton LogSinkhorn
open VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels
open scoped VeriTile.Triton.KernelIO₃ₓ₂

/-- `matrixIO` launched on a grid of `g` programs. -/
def matrixGridIO (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (g : Nat) : KernelIO₃ₓ₂ :=
  { matrixIO optimized S T D iters tau with grid := some g }

private theorem window_bound (B g p : Nat) (hgrid : g * B ≤ 2147483648) (hp : p < g) :
    p * B + B ≤ 2147483648 :=
  calc p * B + B = (p + 1) * B := by ring
    _ ≤ g * B := Nat.mul_le_mul_right _ hp
    _ ≤ 2147483648 := hgrid

private theorem matrix_strict (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (g : Nat)
    (hShape : MatrixShapes S T D) (hS : 0 < S) (hT : 0 < T) (hτ : tau ≠ 0)
    (hgS : g * (S * D) ≤ 2147483648) (hgT : g * (T * D) ≤ 2147483648) (R : RoundingModel) :
    (matrixGridIO optimized S T D iters tau g).ImplementsR (MachineModel.strict R) .real .real
      fun res hres hpre =>
        (fun i => ((residualFormula (matrixTile res) (matrixTile hres) tau iters).data
          (matrixIndex i)).unbotD 0,
         fun i => ((branchFormula (matrixTile res) (matrixTile hpre) tau iters).data
          (matrixIndex i)).unbotD 0) := by
  have _residual := residual_domain hS hτ iters
  have _branch := branch_domain hS hT hτ iters
  have hk : (matrixGridIO optimized S T D iters tau g).kernel.toAlgKernel =
      (if optimized then
        (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).toAlgKernel
       else (matrixOriginal S T D iters tau).toAlgKernel) := by
    cases optimized <;> rfl
  refine KernelIO₃ₓ₂.ImplementsR.intro _ ?_ ?_ ?_
  · rw [hk]; exact Memory.flattenOk optimized S T D iters tau
  · intro bounds s hg h1 h2 h3 h4 h5
    rw [hk]
    simp only [matrixGridIO, matrixIO, Nat.zero_add] at h1 h2 h3 h4 h5
    unfold Kernel.TraceSafeR
    exact (matrix_strict_agree optimized S T D iters tau R bounds s hShape
      (window_bound _ g _ hgS (hg g rfl)) (window_bound _ g _ hgT (hg g rfl)) h1 h2 h3 h4 h5).2
  · intro s xs ys zs hg _ hx hy hz
    simp only [matrixGridIO, matrixIO] at hx hy hz
    obtain ⟨t, he, hv1, hv2, hf⟩ := matrix_region_run optimized S T D iters tau hShape hS hT hτ s xs ys zs hx hy hz
    refine ⟨t, ?_, fun j => ?_, fun j => ?_, hf⟩
    · rw [hk]
      have he' : exec (if optimized then
          (matrixOptimizedKernel "res" "h_res" "h_pre" "res_mix" "branch_in" S T D iters tau).toAlgKernel
          else (matrixOriginal S T D iters tau).toAlgKernel) s = some t := by
        cases optimized <;> exact he
      unfold execR
      unfold exec at he'
      obtain ⟨-, -, -, hSS, hST, -, -, -, -, -, -, -, -⟩ := hShape.facts
      have hwS := window_bound _ g _ hgS (hg g rfl)
      have hwT := window_bound _ g _ hgT (hg g rfl)
      rw [(matrix_strict_agree optimized S T D iters tau R (fun _ => 2147483648) s hShape
        hwS hwT hwS (show S * S ≤ 2147483648 by omega) (show S * T ≤ 2147483648 by omega) hwS hwT).1]
      exact he'
    · rw [BlockState.readMemAs_real, FloatDType.real_ofReal, MachineModel.strict_round,
        RoundingModel.round_real_apply]
      simpa only [residualFormula] using hv1 j
    · rw [BlockState.readMemAs_real, FloatDType.real_ofReal, MachineModel.strict_round,
        RoundingModel.round_real_apply]
      simpa only [branchFormula] using hv2 j

/-- Both matrix kernels under Triton 3.7.1's default integer semantics
(`debug=False`). -/
private theorem mhc_width_matrix_triton_default (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (g : Nat)
    (hShape : MatrixShapes S T D) (hS : 0 < S) (hT : 0 < T) (hτ : tau ≠ 0)
    (hgS : g * (S * D) ≤ 2147483648) (hgT : g * (T * D) ≤ 2147483648) (R : RoundingModel) :
    matrixGridIO optimized S T D iters tau g ⊨[triton R, .real, .real] fun res hres hpre =>
      (fun i => ((residualFormula (matrixTile res) (matrixTile hres) tau iters).data
        (matrixIndex i)).unbotD 0,
       fun i => ((branchFormula (matrixTile res) (matrixTile hpre) tau iters).data
        (matrixIndex i)).unbotD 0) :=
  (matrix_strict optimized S T D iters tau g hShape hS hT hτ hgS hgT R).triton_of_strict

/-- Both matrix kernels with `debug=True`. -/
private theorem mhc_width_matrix_triton_debug (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (g : Nat)
    (hShape : MatrixShapes S T D) (hS : 0 < S) (hT : 0 < T) (hτ : tau ≠ 0)
    (hgS : g * (S * D) ≤ 2147483648) (hgT : g * (T * D) ≤ 2147483648) (R : RoundingModel) :
    matrixGridIO optimized S T D iters tau g ⊨[MachineModel.tritonDebug R, .real, .real]
      fun res hres hpre =>
        (fun i => ((residualFormula (matrixTile res) (matrixTile hres) tau iters).data
          (matrixIndex i)).unbotD 0,
         fun i => ((branchFormula (matrixTile res) (matrixTile hpre) tau iters).data
          (matrixIndex i)).unbotD 0) :=
  KernelIO₃ₓ₂.ImplementsR.of_strict _
    (matrix_strict optimized S T D iters tau g hShape hS hT hτ hgS hgT R) IntMode.trap

/-- Both matrix kernels
(`debug=False`): correct over the reals with Triton 3.7.1's integers, with `debug`
off and on. -/
specification mhc_width_matrix_triton (optimized : Bool) (S T D iters : Nat) (tau : ℝ) (g : Nat)
    (hShape : MatrixShapes S T D) (hτ : tau ≠ 0)
    (M : TritonConfig) (h : Int32Indexable (max (g * (S * D)) (g * (T * D)))) :
    matrixGridIO optimized S T D iters tau g ⊨[M] fun res hres hpre =>
      (fun i => ((residualFormula (matrixTile res) (matrixTile hres) tau iters).data
        (matrixIndex i)).unbotD 0,
       fun i => ((branchFormula (matrixTile res) (matrixTile hpre) tau iters).data
        (matrixIndex i)).unbotD 0) :=
  match M with
  | .default => mhc_width_matrix_triton_default optimized S T D iters tau g hShape (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.1) hτ (h.le_of_le (by omega)) (h.le_of_le (by omega)) .triv
  | .debug => mhc_width_matrix_triton_debug optimized S T D iters tau g hShape (Nat.pos_of_isPowerOfTwo hShape.1) (Nat.pos_of_isPowerOfTwo hShape.2.1) hτ (h.le_of_le (by omega)) (h.le_of_le (by omega)) .triv

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect
