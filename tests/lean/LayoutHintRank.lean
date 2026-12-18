import VeriTile.Triton.DSL

/-! Triton 3.7.1 takes one alignment value per axis of the hinted tensor. With
a single value, `tl.multiple_of` compiles for a scalar or a rank-1 tensor and
`tl.max_contiguous` for a rank-1 tensor only. The source language rejects the
other ranks as well. -/
namespace VeriTile.Tests.LayoutHintRank
open VeriTile.Triton

def accepted (X : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region X = tl.int32
  o = tl.arange(0, 8)
  s = tl.multiple_of($(n), 4)
  p = tl.max_contiguous(tl.multiple_of(X + o, 4), 8)
  x = tl.load(p)
  tl.store(p, x + s)
}

/-- error: tl.multiple_of: one alignment value for a tensor of rank 2; Triton rejects this -/
#guard_msgs in
def multipleOfMatrix (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(X + o)
  y = tl.multiple_of(x[None, :], 4)
}

/-- error: tl.max_contiguous: one contiguity value for a tensor of rank 2; Triton rejects this -/
#guard_msgs in
def contiguousMatrix (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(X + o)
  y = tl.max_contiguous(x[None, :], 4)
}

/-- error: tl.max_contiguous: one contiguity value for a tensor of rank 0; Triton rejects this -/
#guard_msgs in
def contiguousScalar (X : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region X = tl.int32
  s = tl.max_contiguous($(n), 4)
  tl.store(X, s)
}

def fullSlice (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X + tl.arange(0, 8))
  y = x[:]
  tl.store(X + tl.arange(0, 8), y)
}

/-- error: [:]: a scalar has no axis to slice; Triton rejects this -/
#guard_msgs in
def scalarFullSlice (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  s = tl.load(X)
  y = s[:]
}

end VeriTile.Tests.LayoutHintRank
