import VeriTile.Triton.DSL

/-! Triton math intrinsics accept fp32 and fp64 operands only. The source
language rejects a bf16, fp16 or fp8 operand as Triton does, and accepts the
same source once the operand is widened. Reductions keep accepting narrow
tiles. The Triton behaviour is recorded in
`experiments/floating_point/narrow_float_lowering/report.txt`. -/
namespace VeriTile.Tests.NarrowMathOperandReject
open VeriTile.Triton

/-- error: Triton rejects tl.math.rsqrt on bf16: it needs fp32 or fp64 -/
#guard_msgs in
def rsqrtBf16 (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *bf16) {
  x = tl.load(X)
  tl.store(Y, tl.rsqrt(x).to(tl.bfloat16))
}

/-- error: Triton rejects tl.math.exp on fp16: it needs fp32 or fp64 -/
#guard_msgs in
def expFp16 (X Y : RegionName) : ComputeKernel := triton (X : *fp16, Y : *fp16) {
  x = tl.load(X)
  tl.store(Y, tl.exp(x).to(tl.float16))
}

/-- error: Triton rejects libdevice.exp on bf16: it needs fp32 or fp64 -/
#guard_msgs in
def libdeviceExpBf16 (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *bf16) {
  x = tl.load(X)
  tl.store(Y, libdevice.exp(x).to(tl.bfloat16))
}

/-- The widened spelling is accepted. -/
def rsqrtWidened (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *bf16) {
  x = tl.load(X)
  tl.store(Y, tl.rsqrt(x.to(tl.float32)).to(tl.bfloat16))
}

/-- A reduction over a narrow tile is accepted, as in Triton. -/
def maxBf16 (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *bf16) {
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  tl.store(Y, tl.max(x, axis=0).to(tl.bfloat16))
}

end VeriTile.Tests.NarrowMathOperandReject
