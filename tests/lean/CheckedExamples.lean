import VeriTile.Triton.Checked.Tactic
import bench.examples.FlatVectorAdd.Kernels
import bench.examples.FlatVectorAdd.Proofs.FPProof
import bench.examples.VectorAdd.Kernels
import bench.examples.VectorAdd.Proofs.FPProof
import bench.examples.RowWiseSum.Kernels
import bench.examples.RowWiseSum.Proofs.FPProof
import bench.examples.FusedSwiglu.Kernels
import bench.examples.FusedSwiglu.Proofs.FPProof
import bench.examples.OnlineSoftmax.Kernels
import bench.examples.OnlineSoftmax.Proofs.FPProof
import bench.examples.FusedLayerNorm.Kernels
import bench.examples.FusedLayerNorm.Proofs.FPProof
import bench.examples.Welford.Kernels
import bench.examples.Welford.Proofs.FPProof

/-! Triton compiles the kernels of `bench/examples` for the standard sizes. Each text here is a
copy of that of the example, and Lean checks that both are the same kernel. -/

namespace VeriTile.Tests.CheckedExamples
open VeriTile VeriTile.Triton VeriTile.Triton.DSL.Checked
noncomputable section
namespace FlatVectorAdd
open VeriTile.Bench.Examples.FlatVectorAdd.Kernels
namespace Data
typed_kernel flat_vector_addKernel (xReg yReg outReg : RegionName) (blockSize nElements : Nat) :=
  with_triton_signature callSignature in triton {
    pid = tl.program_id(0)
    offsets = pid * blockSize + tl.arange(0, blockSize)
    mask = offsets < nElements
    x = tl.load(xReg + offsets, mask=mask)
    y = tl.load(yReg + offsets, mask=mask)
    output = x + y
    tl.store(outReg + offsets, output, mask=mask)
  }
end Data
end FlatVectorAdd

namespace VectorAdd
open VeriTile.Bench.Examples.VectorAdd.Kernels
namespace Data
typed_kernel add_kernel (xReg yReg outReg : RegionName) (blockSize : Nat) :=
  let x_ptr := xReg
  let y_ptr := yReg
  let out_ptr := outReg
  let BLOCK_SIZE := blockSize
  with_triton_signature callSignature in triton {
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    output = x + y
    tl.store(out_ptr + offsets, output)
  }
end Data
end VectorAdd

namespace RowWiseSum
open VeriTile.Bench.Examples.RowWiseSum.Kernels
namespace Data
typed_kernel row_wise_sumKernel (xReg yReg : RegionName) (nCol blockSize : Nat) :=
  with_triton_signature callSignature in triton {
    row = tl.program_id(0)
    cols = tl.arange(0, blockSize)
    values = tl.load(xReg + row * nCol + cols)
    result = tl.sum(values, axis=0)
    tl.store(yReg + row, result)
  }
end Data
end RowWiseSum

namespace FusedSwiglu
open VeriTile.Bench.Examples.FusedSwiglu.Kernels
namespace Data
typed_kernel swiglu_fusedKernel (X Y OUT : RegionName) (ncols BLOCK_N : Nat) :=
  with_triton_signature swiglu_fusedSignature in
  triton {
    start_col = tl.program_id(0) * BLOCK_N
    cols = start_col + tl.arange(0, BLOCK_N)
    x = tl.load(X + cols, mask=cols < ncols, other=0.0)
    y = tl.load(Y + cols, mask=cols < ncols, other=0.0)
    sil = (x * tl.sigmoid(x)).to(tl.bfloat16)
    out = sil * y
    tl.store(OUT + cols, out.to(tl.bfloat16), mask=cols < ncols)
  }
end Data
end FusedSwiglu

namespace OnlineSoftmax
open VeriTile.Bench.Examples.OnlineSoftmax.Kernels
namespace Data
typed_kernel onlineSoftmaxKernel (xReg yReg : RegionName) (N : Nat) :=
  with_triton_signature onlineSignature in
  triton {
    pid = tl.program_id(0)
    m = tl.full((), float("-inf"), tl.float32)
    l = tl.full((), 0, tl.float32)
    for i in range(N):
        xi = tl.load(xReg + (pid * N + i))
        m_new = tl.maximum(m, xi)
        l = libdevice.exp(m - m_new) * l + libdevice.exp(xi - m_new)
        m = m_new
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, N)
    x = tl.load(xReg + offs)
    e = libdevice.exp(x - m)
    y = e / l
    tl.store(yReg + offs, y)
  }

end Data
end OnlineSoftmax

namespace FusedLayerNorm
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
namespace Data
typed_kernel fusedLayerNormKernel (xReg γReg βReg yReg : RegionName) (N rowStride : Nat) (ε : ℝ) :=
  with_triton_call callSignature call_args [rowStride := rowStride] in
  triton {
    pid = tl.program_id(0)
    M = 0.0
    S = 0.0
    for i in range(N):
        xi = tl.load(xReg + (pid * rowStride + i))
        delta = xi - M
        M = M + delta / (i.to(tl.float32) + 1)
        delta2 = xi - M
        S = S + delta * delta2
    μ = M
    count = tl.full((), N, tl.uint64).to(tl.float32)
    v = S / count
    σ_inv = 1 / tl.sqrt(v + ε)
    # Read x again to compute every affine output using the shared statistics.
    offs = pid * rowStride + tl.arange(0, N)
    x = tl.load(xReg + offs)
    γ = tl.load(γReg + tl.arange(0, N))
    β = tl.load(βReg + tl.arange(0, N))
    y = (x - μ) * σ_inv * γ + β
    tl.store(yReg + offs, y.to(tl.bfloat16))
  }

end Data
end FusedLayerNorm

namespace FusedLayerNorm
open VeriTile.Bench.Examples.FusedLayerNorm.Kernels
namespace Data
typed_kernel twoPassLayerNormKernel (xReg γReg βReg yReg : RegionName) (N rowStride : Nat) (ε : ℝ) :=
  with_triton_call callSignature call_args [rowStride := rowStride] in
  triton {
    pid = tl.program_id(0)
    offs = pid * rowStride + tl.arange(0, N)
    x = tl.load(xReg + offs)
    count = tl.full((), N, tl.uint64).to(tl.float32)
    s_x = tl.sum(x, axis=0)
    μ = s_x / count
    d = x - μ
    s_d2 = tl.sum(d * d, axis=0)
    v = s_d2 / count
    γ = tl.load(γReg + tl.arange(0, N))
    β = tl.load(βReg + tl.arange(0, N))
    σ_inv = 1 / tl.sqrt(v + ε)
    y = (x - μ) * σ_inv * γ + β
    tl.store(yReg + offs, y.to(tl.bfloat16))
  }
end Data
end FusedLayerNorm

namespace Welford
open VeriTile.Bench.Examples.Welford.Kernels
namespace Data
typed_kernel onlineWelfordKernel (xReg meanReg varReg : RegionName) (blockSize rowStride : Nat) :=
  with_triton_call callSignature call_args [rowStride := rowStride] in
  triton {
    pid = tl.program_id(0)
    M = 0.0
    S = 0.0
    for i in range(blockSize):
        xi = tl.load(xReg + (pid * rowStride + i))
        delta = xi - M
        M = M + delta / (i.to(tl.float32) + 1)
        delta2 = xi - M
        S = S + delta * delta2
    count = tl.full((), blockSize, tl.uint64).to(tl.float32)
    tl.store(meanReg, M.to(tl.bfloat16))
    tl.store(varReg, (S / count).to(tl.bfloat16))
  }

end Data
end Welford


example (x y o B n) : FlatVectorAdd.Data.flat_vector_addKernel x y o B n = Bench.Examples.FlatVectorAdd.Kernels.flat_vector_addKernel x y o B n := rfl
theorem flat_ok (x y o B n) : Accepts FlatVectorAdd.Data.flat_vector_addKernel.typed (FlatVectorAdd.Data.flat_vector_addKernel.consts x y o B n) ↔
    B.isPowerOfTwo ∧ B ≤ 1048576 ∧ n < 2 ^ 64 := by triton_check
theorem flat_standard (B n) (h : (Bench.Examples.FlatVectorAdd.Kernels.originalKernel n B).StandardSizes) :
    Accepts FlatVectorAdd.Data.flat_vector_addKernel.typed (FlatVectorAdd.Data.flat_vector_addKernel.consts "x" "y" "out" B n) := by
  obtain ⟨-, hB, hn⟩ := Bench.Examples.FlatVectorAdd.RoundedFP.sizes n B h
  exact (flat_ok ..).mpr ⟨hB.1, hB.2, by omega⟩

example (x y o B) : VectorAdd.Data.add_kernel x y o B = Bench.Examples.VectorAdd.Kernels.add_kernel x y o B := rfl
theorem add_ok (x y o B) : Accepts VectorAdd.Data.add_kernel.typed (VectorAdd.Data.add_kernel.consts x y o B) ↔ B.isPowerOfTwo ∧ B ≤ 1048576 := by triton_check
theorem add_standard (B) (h : (Bench.Examples.VectorAdd.Kernels.originalKernel B).StandardSizes) :
    Accepts VectorAdd.Data.add_kernel.typed (VectorAdd.Data.add_kernel.consts "x" "y" "out" B) := by
  obtain ⟨-, hB⟩ := Bench.Examples.VectorAdd.RoundedFP.sizes B h
  exact (add_ok ..).mpr ⟨hB.1, hB.2⟩

example (x y n B) : RowWiseSum.Data.row_wise_sumKernel x y n B = Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel x y n B := rfl
theorem sum_ok (x y n B) : Accepts RowWiseSum.Data.row_wise_sumKernel.typed (RowWiseSum.Data.row_wise_sumKernel.consts x y n B) ↔
    B.isPowerOfTwo ∧ B ≤ 1048576 ∧ n < 2 ^ 31 := by triton_check
theorem sum_standard (n B) (h : (Bench.Examples.RowWiseSum.Kernels.row_wise_sumKernel "x" "y" n B).StandardSizes) :
    Accepts RowWiseSum.Data.row_wise_sumKernel.typed (RowWiseSum.Data.row_wise_sumKernel.consts "x" "y" n B) := by
  obtain ⟨-, hB, hn⟩ := Bench.Examples.RowWiseSum.RoundedFP.sizes n B h
  exact (sum_ok ..).mpr ⟨hB.1, hB.2, by omega⟩

example (x y o n B) : FusedSwiglu.Data.swiglu_fusedKernel x y o n B = Bench.Examples.FusedSwiglu.Kernels.swiglu_fusedKernel x y o n B := rfl
theorem swiglu_ok (x y o n B) : Accepts FusedSwiglu.Data.swiglu_fusedKernel.typed (FusedSwiglu.Data.swiglu_fusedKernel.consts x y o n B) ↔
    B.isPowerOfTwo ∧ B ≤ 1048576 ∧ n < 2 ^ 64 := by triton_check
theorem swiglu_standard (n B) (h : (Bench.Examples.FusedSwiglu.Kernels.swiglu_unfused "X" "Y" "S" "OUT" n B).StandardSizes) :
    Accepts FusedSwiglu.Data.swiglu_fusedKernel.typed (FusedSwiglu.Data.swiglu_fusedKernel.consts "X" "Y" "OUT" n B) := by
  obtain ⟨-, hB, hn⟩ := Bench.Examples.FusedSwiglu.RoundedFP.sizes n B h
  exact (swiglu_ok ..).mpr ⟨hB.1, hB.2, by omega⟩

example (x y N) : OnlineSoftmax.Data.onlineSoftmaxKernel x y N = Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel x y N := rfl
theorem softmax_ok (x y N) : Accepts OnlineSoftmax.Data.onlineSoftmaxKernel.typed (OnlineSoftmax.Data.onlineSoftmaxKernel.consts x y N) ↔
    N.isPowerOfTwo ∧ N ≤ 1048576 := by triton_check

example (x g b y N s ε) : FusedLayerNorm.Data.fusedLayerNormKernel x g b y N s ε = Bench.Examples.FusedLayerNorm.Kernels.fusedLayerNormKernel x g b y N s ε := rfl
theorem layernorm_ok (x g b y N s ε) : Accepts FusedLayerNorm.Data.fusedLayerNormKernel.typed (FusedLayerNorm.Data.fusedLayerNormKernel.consts x g b y N s ε) ↔
    N.isPowerOfTwo ∧ N ≤ 1048576 := by triton_check
theorem layernorm_standard (N s ε) (h : (Bench.Examples.FusedLayerNorm.Kernels.twoPassLayerNormKernel "x" "gamma" "beta" "y" N s ε).StandardSizes) :
    Accepts FusedLayerNorm.Data.fusedLayerNormKernel.typed (FusedLayerNorm.Data.fusedLayerNormKernel.consts "x" "gamma" "beta" "y" N s ε) := by
  obtain ⟨-, hB⟩ := Bench.Examples.FusedLayerNorm.RoundedFP.sizes N s ε h
  exact (layernorm_ok ..).mpr ⟨hB.1, hB.2⟩

example (x m v B s) : Welford.Data.onlineWelfordKernel x m v B s = Bench.Examples.Welford.Kernels.onlineWelfordKernel x m v B s := rfl
theorem welford_ok (x m v B s) : Accepts Welford.Data.onlineWelfordKernel.typed (Welford.Data.onlineWelfordKernel.consts x m v B s) ↔
    B < 2 ^ 64 := by triton_check
theorem welford_standard (N s) (h : (Bench.Examples.Welford.Kernels.twopassWelfordKernel "x" "mean" "variance" N s).StandardSizes) :
    Accepts Welford.Data.onlineWelfordKernel.typed (Welford.Data.onlineWelfordKernel.consts "x" "mean" "variance" N s) := by
  have hB := (Bench.Examples.Welford.RoundedFP.sizes N s h).2.le
  exact (welford_ok ..).mpr (by omega)
theorem softmax_standard (N) (h : (Bench.Examples.OnlineSoftmax.Kernels.batchSoftmaxKernel "x" "y" N).StandardSizes) :
    Accepts OnlineSoftmax.Data.onlineSoftmaxKernel.typed (OnlineSoftmax.Data.onlineSoftmaxKernel.consts "x" "y" N) := by
  have h' : N.isPowerOfTwo ∧ N ≤ 1048576 := by
    have h := h.1
    simp [Bench.Examples.OnlineSoftmax.Kernels.batchSoftmaxKernel, Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel, ComputeKernel.surfaceBody, TileShape.eraseAxis] at h
    tauto
  exact (softmax_ok ..).mpr h'

/-- info: 'VeriTile.Tests.CheckedExamples.softmax_standard' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms softmax_standard

end

end VeriTile.Tests.CheckedExamples
