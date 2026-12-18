import VeriTile.Triton.DSL

/-! Triton 3.7.1 `tl.reshape(x, *shape, can_reorder=False)` takes the shape as
a list, a tuple, separate arguments or one number. Compiled offline for
sm_90 on a 4×4 fp32 tile, all of `tl.reshape(m, [2, 8])`, `(2, 8)`, `2, 8`,
`(16,)`, `16` and the list and tuple forms with `can_reorder=False` are
accepted. Each lowers exactly like the list form. `can_reorder=True` stays
rejected, as does `tl.view`. -/
namespace VeriTile.Tests.ReshapeForms
open VeriTile.Triton

def listForm (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, [2, 8])
}

def tupleForm (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, (2, 8))
}

def argumentForm (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, 2, 8)
}

def listKeep (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, [2, 8], can_reorder=False)
}

def tupleKeep (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, (2, 8), can_reorder=False)
}

example (X : RegionName) : (tupleForm X).surfaceBody = (listForm X).surfaceBody := rfl
example (X : RegionName) : (argumentForm X).surfaceBody = (listForm X).surfaceBody := rfl
example (X : RegionName) : (listKeep X).surfaceBody = (listForm X).surfaceBody := rfl
example (X : RegionName) : (tupleKeep X).surfaceBody = (listForm X).surfaceBody := rfl

def flatList (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, [16])
}

def flatTuple (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, (16,))
}

def flatNumber (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, 16)
}

example (X : RegionName) : (flatTuple X).surfaceBody = (flatList X).surfaceBody := rfl
example (X : RegionName) : (flatNumber X).surfaceBody = (flatList X).surfaceBody := rfl

/-- error: tl.reshape: only can_reorder=False is modeled; with can_reorder=True Triton 3.7.1 does not preserve the element order -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.reshape(m, [2, 8], can_reorder=True)
}

end VeriTile.Tests.ReshapeForms
