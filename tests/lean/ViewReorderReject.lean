import VeriTile.Triton.DSL

/-! Triton 3.7.1 `tl.view(x, shape)` is `reshape(x, shape, can_reorder=True)`
(`language/core.py`): the element order of the result is chosen by the
compiler, so it is not the row-major reshape. The source language rejects it;
`tl.reshape` keeps the order. -/
namespace VeriTile.Tests.ViewReorderReject
open VeriTile.Triton

/-- error: tl.view: Triton 3.7.1 lowers this to reshape with can_reorder=True, which does not preserve the element order; use tl.reshape -/
#guard_msgs in
def view (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  a = tl.view(v, [4, 4])
}

def reshape (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  a = tl.reshape(v, [4, 4])
}

example (X : RegionName) : ∃ e, (reshape X).surfaceBody[1]? = some (.assign .real [4, 4] "a" e) := ⟨_, rfl⟩

end VeriTile.Tests.ViewReorderReject
