import VeriTile.Triton.DSL

/-! Triton 3.7.1 takes `tl.associative_scan(input, axis, combine_fn)` with a
`@triton.jit` combine function and rejects `tl.associative_scan(x, max,
axis=0)`, which passes the axis twice. Combine functions are not modelled, so
every form is rejected. -/
namespace VeriTile.Tests.AssociativeScanForm
open VeriTile.Triton

/-- error: tl.associative_scan: Triton takes `(input, axis, combine_fn)` with a @triton.jit combine function and rejects `tl.associative_scan(x, op, axis=N)`; combine functions are not modelled. Use tl.cumsum or tl.cumprod -/
#guard_msgs in
def namedMax (X O : RegionName) : ComputeKernel := triton (X : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(X + o)
  tl.store(O + o, tl.associative_scan(x, max, axis=0))
}

end VeriTile.Tests.AssociativeScanForm
