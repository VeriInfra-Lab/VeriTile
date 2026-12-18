import VeriTile.Triton.DSL

/-! Triton 3.7.1 `tl.cumsum` and `tl.cumprod` widen a bf16 operand to fp32,
but keep an fp16 operand and accumulate in fp16 (`arith.addf`/`arith.mulf` on
f16); `tl.associative_scan` keeps both. A scan of an 8-bit floating operand does
not compile. Checked by offline compilation for `sm_90`. Only scans at fp32 or
wider are modeled, so a scan Triton keeps narrow is rejected. -/
namespace VeriTile.Tests.NarrowScanPrecision
open VeriTile.Triton

/-- error: tl.cumsum: Triton 3.7.1 accumulates this operand in its own narrow type, which is not modeled; convert it with .to(tl.float32) to scan in fp32 -/
#guard_msgs in
def fp16Cumsum (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  o = tl.arange(0, 4)
  c = tl.cumsum(tl.load(X + o), axis=0)
}

/-- error: tl.cumprod: Triton 3.7.1 accumulates this operand in its own narrow type, which is not modeled; convert it with .to(tl.float32) to scan in fp32 -/
#guard_msgs in
def fp16Cumprod (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  o = tl.arange(0, 4)
  c = tl.cumprod(tl.load(X + o), axis=0)
}

/-- error: tl.associative_scan: Triton takes `(input, axis, combine_fn)` with a @triton.jit combine function and rejects `tl.associative_scan(x, op, axis=N)`; combine functions are not modelled. Use tl.cumsum or tl.cumprod -/
#guard_msgs in
def bf16Scan (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  o = tl.arange(0, 4)
  c = tl.associative_scan(tl.load(X + o), sum, axis = 0)
}

/-- error: tl.cumsum: Triton 3.7.1 does not compile a scan of an 8-bit floating operand -/
#guard_msgs in
def fp8Cumsum (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float8e5
  o = tl.arange(0, 4)
  c = tl.cumsum(tl.load(X + o), axis=0)
}

/-- An explicit widening gives the fp32 scan. -/
def fp16CumsumWidened (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  o = tl.arange(0, 4)
  c = tl.cumsum(tl.load(X + o).to(tl.float32), axis=0)
}

example (X : RegionName) : ∃ e, (fp16CumsumWidened X).surfaceBody[1]? =
    some (.assign .real [4] "c" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

/-- A bf16 prefix sum is still widened and accumulated in fp32. -/
def bf16Cumsum (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  o = tl.arange(0, 4)
  c = tl.cumsum(tl.load(X + o), axis=0)
}

example (X : RegionName) : ∃ e, (bf16Cumsum X).surfaceBody[1]? =
    some (.assign .real [4] "c" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

end VeriTile.Tests.NarrowScanPrecision
