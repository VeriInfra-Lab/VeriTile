import VeriTile.Triton.DSL

/-! Triton 3.7.1 inserts a unit axis at the position of `None` at every rank.
`m[:, None]` of shape `[2, 4]` has shape `[2, 1, 4]` and `m[None, :]` has
shape `[1, 2, 4]`. -/
namespace VeriTile.Tests.NoneIndexRank
open VeriTile.Triton

private def lastShape (kernel : ComputeKernel) : Option (List Nat) :=
  kernel.surfaceBody.getLast?.map fun statement =>
    match statement with
    | .assign _ shape _ _ => shape
    | _ => []

def middle (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  y = m[:, None]
}

def leading (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X + tl.arange(0, 8))
  m = tl.reshape(x, [2, 4])
  y = m[None, :]
}

def vector (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X + tl.arange(0, 8))
  y = x[:, None]
}

example : lastShape (middle "X") = some [2, 1, 4] := rfl
example : lastShape (leading "X") = some [1, 2, 4] := rfl
example : lastShape (vector "X") = some [8, 1] := rfl

end VeriTile.Tests.NoneIndexRank
