import bench.examples.AdamUpdateGridLaunch.Proofs.NoOverflow
import bench.examples.FlatVectorAdd.Proofs.NoOverflow
import bench.examples.FloatDTypeAdd.Proofs.NoOverflow
import bench.examples.FloatDTypeSoftmax.Proofs.NoOverflow
import bench.examples.FusedLayerNorm.Proofs.NoOverflow
import bench.examples.FusedSiLU.Proofs.NoOverflow
import bench.examples.FusedSwiglu.Proofs.NoOverflow
import bench.examples.HyperConnectionsDepth.Proofs.NoOverflow
import bench.examples.HyperConnectionsWidth.Proofs.NoOverflow
import bench.examples.LogExp.Proofs.NoOverflow
import bench.examples.OnlineSoftmax.Proofs.NoOverflow
import bench.examples.RowWiseMax.Proofs.NoOverflow
import bench.examples.RowWiseSum.Proofs.NoOverflow
import bench.examples.SoftmaxReciprocal.Proofs.NoOverflow
import bench.examples.SoftmaxStable.Proofs.NoOverflow
import bench.examples.StableLogSumExp.Proofs.NoOverflow
import bench.examples.VectorAdd.Proofs.NoOverflow
import bench.examples.Welford.Proofs.NoOverflow
/-! Every correctness headline `io ⊨[M] f` of `bench/examples` speaks about
standard launches. Each kernel has one: program 3 at ordinary sizes. So no
headline holds for want of a launch. The last examples are launches that are
not standard. -/

namespace VeriTile.Tests.StandardLaunches
open VeriTile Triton

private theorem pow_64 : Nat.isPowerOfTwo 64 := ⟨6, rfl⟩
private theorem pow_8 : Nat.isPowerOfTwo 8 := ⟨3, rfl⟩
private theorem pow_4 : Nat.isPowerOfTwo 4 := ⟨2, rfl⟩
private theorem pow_2 : Nat.isPowerOfTwo 1 := ⟨0, rfl⟩

local macro "standard_launch " "[" ls:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic| (
  refine ⟨⟨?_, ?_⟩, ?_⟩
  all_goals
    simp [Kernel.ConstantsFit,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      ComputeKernel.eraseDType, ComputeKernel.surfaceBody, ComputeKernel.seq,
      ComputeKernel.fromKernelBody, Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
      Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
      VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType,
      IntegralDType.eraseDType, ComputeDType.eraseDType, Except.ok_bind_eq, TileShape.eraseAxis,
      IntType.i32, IntType.hi, IntType.lo, NumericDType.add, NumericDType.mul,
      NumericDType.sub, Tile.bop, pow_64, pow_8, pow_4, pow_2, $ls,*]))

open VeriTile.Bench.Examples.VectorAdd.Kernels VeriTile.Bench.Examples.VectorAdd in
example : (VeriTile.Bench.Examples.VectorAdd.addIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.VectorAdd.addIO, VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel]

open VeriTile.Bench.Examples.VectorAdd.Kernels VeriTile.Bench.Examples.VectorAdd in
example : (VeriTile.Bench.Examples.VectorAdd.optimizedIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.VectorAdd.optimizedIO, VeriTile.Bench.Examples.VectorAdd.addIO, VeriTile.Bench.Examples.VectorAdd.Kernels.optimizedKernel, VeriTile.Bench.Examples.VectorAdd.Kernels.add_commuted_kernel]

open VeriTile.Bench.Examples.FlatVectorAdd.Kernels VeriTile.Bench.Examples.FlatVectorAdd in
example : (VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO 64 1000).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO, VeriTile.Bench.Examples.FlatVectorAdd.Kernels.flat_vector_addKernel]

open VeriTile.Bench.Examples.FlatVectorAdd.Kernels VeriTile.Bench.Examples.FlatVectorAdd in
example : (VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO 64 1000).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FlatVectorAdd.optimizedIO, VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO, VeriTile.Bench.Examples.FlatVectorAdd.Kernels.optimizedKernel, VeriTile.Bench.Examples.FlatVectorAdd.Kernels.flat_vector_add_commutedKernel]

open VeriTile.Bench.Examples.FloatDTypeAdd.Kernels VeriTile.Bench.Examples.FloatDTypeAddCorrect in
example : (VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO, VeriTile.Bench.Examples.FloatDTypeAdd.Kernels.float_addKernel]

open VeriTile.Bench.Examples.FloatDTypeAdd.Kernels VeriTile.Bench.Examples.FloatDTypeAddCorrect in
example : (VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimizedIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FloatDTypeAddCorrect.optimizedIO, VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO, VeriTile.Bench.Examples.FloatDTypeAdd.Kernels.optimizedKernel, VeriTile.Bench.Examples.FloatDTypeAdd.Kernels.float_add_commutedKernel]

open VeriTile.Bench.Examples.LogExp VeriTile.Bench.Examples.LogExp.Correct in
example : (VeriTile.Bench.Examples.LogExp.Correct.originalIO "x" "y" 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.LogExp.Correct.originalIO, log_expKernel]

open VeriTile.Bench.Examples.LogExp VeriTile.Bench.Examples.LogExp.Correct in
example : (VeriTile.Bench.Examples.LogExp.Correct.optimizedIO "x" "y" 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.LogExp.Correct.optimizedIO, VeriTile.Bench.Examples.LogExp.Correct.originalIO, log_exp_guardedKernel]

open VeriTile.Bench.Examples.RowWiseSum.Kernels VeriTile.Bench.Examples.RowWiseSum in
example : (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 100 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO, VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel]

open VeriTile.Bench.Examples.RowWiseSum.Kernels VeriTile.Bench.Examples.RowWiseSum in
example : (VeriTile.Bench.Examples.RowWiseSum.reversedIO 100 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.RowWiseSum.reversedIO, VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO, VeriTile.Bench.Examples.RowWiseSum.Kernels.row_wise_sum_reversedKernel]

open VeriTile.Bench.Examples.RowWiseMax.Kernels VeriTile.Bench.Examples.RowWiseMax in
example : (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 100 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO, VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_maxKernel]

open VeriTile.Bench.Examples.RowWiseMax.Kernels VeriTile.Bench.Examples.RowWiseMax in
example : (VeriTile.Bench.Examples.RowWiseMax.inlinedIO 100 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.RowWiseMax.inlinedIO, VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO, VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_max_inlinedKernel]

open VeriTile.Bench.Examples.FusedSwiglu.Kernels VeriTile.Bench.Examples.FusedSwigluCorrect in
example : (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 1000 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO, VeriTile.Bench.Examples.FusedSwiglu.Kernels.swiglu_fusedKernel]

open VeriTile.Bench.Examples.FusedSwiglu.Kernels VeriTile.Bench.Examples.FusedSwigluCorrect in
example : (VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO 1000 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO, VeriTile.Bench.Examples.FusedSwiglu.Kernels.swiglu_unfused, VeriTile.Bench.Examples.FusedSwiglu.Kernels.silu_stepKernel, VeriTile.Bench.Examples.FusedSwiglu.Kernels.mul_stepKernel]

open VeriTile.Bench.Examples.FusedSiLU.Kernels VeriTile.Bench.Examples.FusedSiLUCorrect in
example : (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO, VeriTile.Bench.Examples.FusedSiLU.Kernels.fused_siluKernel]

open VeriTile.Bench.Examples.FusedSiLU.Kernels VeriTile.Bench.Examples.FusedSiLUCorrect in
example : (VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO, VeriTile.Bench.Examples.FusedSiLU.Kernels.unfusedSiLUKernel, VeriTile.Bench.Examples.FusedSiLU.Kernels.silu_gateKernel, VeriTile.Bench.Examples.FusedSiLU.Kernels.silu_activationKernel, VeriTile.Bench.Examples.FusedSiLU.Kernels.silu_residualKernel]

open VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect in
example : (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO, stable_softmax_fp64Kernel]

open VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect in
example : (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO, reciprocal_softmax_fp64Kernel]

open VeriTile.Bench.Examples.SoftmaxReciprocal.Kernels VeriTile.Bench.Examples.SoftmaxReciprocalCorrect in
example : (VeriTile.Bench.Examples.SoftmaxReciprocalCorrect.divIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.SoftmaxReciprocalCorrect.divIO, divMathKernel, stable_softmaxKernel]

open VeriTile.Bench.Examples.SoftmaxReciprocal.Kernels VeriTile.Bench.Examples.SoftmaxReciprocalCorrect in
example : (VeriTile.Bench.Examples.SoftmaxReciprocalCorrect.recipIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.SoftmaxReciprocalCorrect.recipIO, recipMathKernel, reciprocal_softmaxKernel]

open VeriTile.Bench.Examples.StableLogSumExp.Kernels VeriTile.Bench.Examples.StableLogSumExpCorrect in
example : (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO, directMathKernel, direct_log_sum_expKernel]

open VeriTile.Bench.Examples.StableLogSumExp.Kernels VeriTile.Bench.Examples.StableLogSumExpCorrect in
example : (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO, guarded_log_sum_expKernel]

open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels VeriTile.Bench.Examples.AdamUpdateGridLaunch in
example : (VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO 1 1 1 1 1000 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO, VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.update_fn_kernel]

open VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels VeriTile.Bench.Examples.AdamUpdateGridLaunch in
example : (VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO 1 1 1 1 1000 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.AdamUpdateGridLaunch.optimizedIO, VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO, VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.optimizedKernel, VeriTile.Bench.Examples.AdamUpdateGridLaunch.Kernels.commuted_updateKernel]

open VeriTile.Bench.Examples.OnlineSoftmax.Kernels VeriTile.Bench.Examples.OnlineSoftmax in
example : (VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxIO, VeriTile.Bench.Examples.OnlineSoftmax.Kernels.batchSoftmaxKernel, VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel]

open VeriTile.Bench.Examples.OnlineSoftmax.Kernels VeriTile.Bench.Examples.OnlineSoftmax in
example : (VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO, VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel]

open VeriTile.Bench.Examples.SoftmaxStable.Kernels VeriTile.Bench.Examples.SoftmaxStableCorrect in
example : (VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveIO, VeriTile.Bench.Examples.SoftmaxStable.Kernels.naive_softmaxKernel]

open VeriTile.Bench.Examples.SoftmaxStable.Kernels VeriTile.Bench.Examples.SoftmaxStableCorrect in
example : (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 64).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO, VeriTile.Bench.Examples.SoftmaxStable.Kernels.stable_softmaxKernel]

open VeriTile.Bench.Examples.Welford.Kernels VeriTile.Bench.Examples.WelfordCorrect in
example : (VeriTile.Bench.Examples.WelfordCorrect.twopassIO 64 100).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.WelfordCorrect.twopassIO, VeriTile.Bench.Examples.Welford.Kernels.twopassWelfordKernel]

open VeriTile.Bench.Examples.Welford.Kernels VeriTile.Bench.Examples.WelfordCorrect in
example : (VeriTile.Bench.Examples.WelfordCorrect.onlineIO 64 100).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.WelfordCorrect.onlineIO, VeriTile.Bench.Examples.WelfordCorrect.twopassIO, KernelIO₁ₓ₂.withKernel, VeriTile.Bench.Examples.Welford.Kernels.onlineWelfordKernel]

open VeriTile.Bench.Examples.FusedLayerNorm.Kernels VeriTile.Bench.Examples.FusedLayerNormCorrect in
example : (VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassIO 64 100 1).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassIO, VeriTile.Bench.Examples.FusedLayerNorm.Kernels.twoPassLayerNormKernel]

open VeriTile.Bench.Examples.FusedLayerNorm.Kernels VeriTile.Bench.Examples.FusedLayerNormCorrect in
example : (VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedIO 64 100 1).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedIO, VeriTile.Bench.Examples.FusedLayerNorm.Kernels.fusedLayerNormKernel]

example : (VeriTile.Bench.Examples.HyperConnectionsWidth.mhcWidthIO 1).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.HyperConnectionsWidth.mhcWidthIO, VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels.mhcWidthConnectionKernel,
    VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels.scalarKernel]

example : (VeriTile.Bench.Examples.HyperConnectionsWidth.optimizedIO 1).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.HyperConnectionsWidth.optimizedIO, VeriTile.Bench.Examples.HyperConnectionsWidth.mhcWidthIO,
    VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels.optimizedKernel, VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels.scalarKernel, VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels.mhcWidthConnectionKernel]

example (optimized : Bool) :
    (VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect.matrixIO optimized 4 8 64 5 1).StandardLaunch 3 := by
  cases optimized <;>
  standard_launch [VeriTile.Bench.Examples.HyperConnectionsWidth.MatrixCorrect.matrixIO,
    VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels.matrixOriginal, VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels.matrixKernel, VeriTile.Bench.Examples.HyperConnectionsWidth.Kernels.matrixOptimizedKernel]

example : (VeriTile.Bench.Examples.HyperConnectionsDepth.mhcDepthIO 1).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.HyperConnectionsDepth.mhcDepthIO, VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels.mhcDepthConnectionKernel,
    VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels.scalarKernel]

example : (VeriTile.Bench.Examples.HyperConnectionsDepth.optimizedIO 1).StandardLaunch 3 := by
  standard_launch [VeriTile.Bench.Examples.HyperConnectionsDepth.optimizedIO, VeriTile.Bench.Examples.HyperConnectionsDepth.mhcDepthIO,
    VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels.optimizedKernel, VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels.scalarKernel, VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels.mhcDepthConnectionKernel]

example (optimized : Bool) :
    (VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect.matrixIO optimized 4 8 64 5 1).StandardLaunch 3 := by
  cases optimized <;>
  standard_launch [VeriTile.Bench.Examples.HyperConnectionsDepth.MatrixCorrect.matrixIO,
    VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels.matrixOriginal, VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels.matrixKernel, VeriTile.Bench.Examples.HyperConnectionsDepth.Kernels.matrixOptimizedKernel]

/-- A tile of 1000 elements: Triton compiles no such kernel. -/
example (pid : Nat) : ¬ (VeriTile.Bench.Examples.VectorAdd.addIO 1000).StandardLaunch pid := fun h =>
  absurd (VeriTile.Bench.Examples.VectorAdd.add_standard h).1.pow (by
    rintro ⟨k, hk⟩
    have h1 : k < 10 := (Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp (by omega)
    interval_cases k <;> omega)

/-- A program whose window passes 2^31. -/
example : ¬ (VeriTile.Bench.Examples.VectorAdd.addIO 64).StandardLaunch 33554432 := fun h =>
  absurd (VeriTile.Bench.Examples.VectorAdd.add_standard h).2 (by decide)

end VeriTile.Tests.StandardLaunches
