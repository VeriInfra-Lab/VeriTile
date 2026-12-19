import VeriTile.Triton

/-!
`tl.broadcast_to` in Triton 3.7.1 takes a scalar tensor to any shape and any
other tensor only to a shape of its own rank.
-/

namespace VeriTile.Tests.BroadcastToRank

open VeriTile.Triton

def accepted (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  s = tl.load(X)
  a = tl.broadcast_to(s, [4, 4])
  b = tl.broadcast_to(x[None, :], [4, 4])
  c = tl.broadcast_to(x, [4])
}

/-- error: tl.broadcast_to: rank mismatch: a tensor of rank 1 to a shape of rank 2; Triton rejects this (index with `None` first) -/
#guard_msgs (error) in
def rank (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  r = tl.broadcast_to(x, [4, 4])
}

/-- error: tl.broadcast_to: a Python number is not a tensor: Triton rejects this -/
#guard_msgs (error) in
def number (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = tl.broadcast_to(1.5, [4, 4])
}

/-- error: tl.broadcast_to: a Python bool is not a tensor: Triton rejects this (use tl.full) -/
#guard_msgs (error) in
def boolean (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  m = tl.broadcast_to(false, [4])
  x = tl.load(X + o, mask=m, other=0.0)
}

/-- A bool tile of the same shape is written with `tl.full`. -/
def booleanFull (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  m = tl.full([4], false, dtype=tl.int1)
  x = tl.load(X + o, mask=m, other=0.0)
}
end VeriTile.Tests.BroadcastToRank
