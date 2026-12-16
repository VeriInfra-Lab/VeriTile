import VeriTile.Triton.DSL

/-! Triton 3.7.1 reads the second positional argument of `tl.max` as the
reduction axis (`tl.max(input, axis=None, ...)`). An integer constant there is
a reduction; a tensor or a float fails to compile. The element-wise maximum is
`tl.maximum`. -/

open VeriTile.Triton

def positionalAxis (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  m = tl.max(a, 1)
}

def keywordAxis (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  m = tl.max(a, axis=1)
}

/-- An integer constant in the second position is the reduction axis. -/
example (X : RegionName) : positionalAxis X = keywordAxis X := rfl

def elementwise (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  b = tl.load(X + 4 + tl.arange(0, 4))
  m = tl.maximum(a, b)
}

/--
error: tl.max: Triton 3.7.1 reads the second positional argument as the reduction axis, which must be an integer constant; the element-wise maximum of two tensors is tl.maximum(a, b)
-/
#guard_msgs in
def twoTensors (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  b = tl.load(X + 4 + tl.arange(0, 4))
  m = tl.max(a, b)
}

/--
error: tl.max: Triton 3.7.1 reads the second positional argument as the reduction axis, which must be an integer constant; the element-wise maximum of two tensors is tl.maximum(a, b)
-/
#guard_msgs in
def floatAxis (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  m = tl.max(a, 0.5)
}
