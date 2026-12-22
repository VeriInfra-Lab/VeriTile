import VeriTile.Triton.DSL

/-! A tuple assignment from a call the DSL does not expand is an error. It
used to lower to an empty statement, which left the targets with their
previous values: the kernel `keptOldValue` below then stored the old `w`. -/
namespace VeriTile.Tests.UnknownTupleCall
open VeriTile.Triton

/-- error: tuple assignment: `tl.bogus_fn(…)` is not a call the DSL expands; a helper function must be defined in the same `triton` block, and a `tl` function must be one the library supports with tuple results -/
#guard_msgs in
def keptOldValue (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  u = tl.zeros([4], dtype=tl.float32)
  w = u + 1.0
  u, w = tl.bogus_fn(u, w)
  tl.store(X + tl.arange(0, 4), w)
}

/-- error: tuple assignment: `helper(…)` is not a call the DSL expands; a helper function must be defined in the same `triton` block, and a `tl` function must be one the library supports with tuple results -/
#guard_msgs in
def threeTargets : ComputeKernel := triton {
  u = tl.zeros([4], dtype=tl.float32)
  a, b, c = helper(u)
}

/-- error: tuple assignment: `helper(…)` is not a call the DSL expands; a helper function must be defined in the same `triton` block, and a `tl` function must be one the library supports with tuple results -/
#guard_msgs in
def discardedThird : ComputeKernel := triton {
  u = tl.zeros([4], dtype=tl.float32)
  a, b, _ = helper(u)
}

end VeriTile.Tests.UnknownTupleCall
