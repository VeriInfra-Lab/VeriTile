import VeriTile.Triton.DSL

/-! `keep_dims=True` and `keep_dims=False`, Python's spelling in Triton
3.7.1 sources, are the lowercase `keep_dims=true` and `keep_dims=false`. -/
namespace VeriTile.Tests.KeepDimsPythonBool
open VeriTile.Triton

def pythonSpelling (M N : Nat) : ComputeKernel := triton {
  x = tl.zeros([$(M), $(N)], dtype=tl.float32)
  a = tl.sum(x, axis=1, keep_dims=True)
  b = tl.max(x, axis=0, keep_dims=True)
  c = tl.min(x, keep_dims=True)
  d = tl.sum(x, axis=1, keep_dims=False)
  e = tl.max(x, keep_dims=False)
}

def lowercaseSpelling (M N : Nat) : ComputeKernel := triton {
  x = tl.zeros([$(M), $(N)], dtype=tl.float32)
  a = tl.sum(x, axis=1, keep_dims=True)
  b = tl.max(x, axis=0, keep_dims=True)
  c = tl.min(x, keep_dims=True)
  d = tl.sum(x, axis=1, keep_dims=False)
  e = tl.max(x, keep_dims=False)
}

example (M N : Nat) :
    (pythonSpelling M N).surfaceBody = (lowercaseSpelling M N).surfaceBody := rfl

/-- `True` is still an ordinary name elsewhere. -/
def otherTrue : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float32)
  y = tl.cumsum(x, axis=0, reverse=True)
}

/-- error: tl.cumsum: `keep_dims` is not meaningful for prefix scans -/
#guard_msgs in
def scanKeepDims : ComputeKernel := triton {
  x = tl.zeros([4], dtype=tl.float32)
  y = tl.cumsum(x, axis=0, keep_dims=True)
}

end VeriTile.Tests.KeepDimsPythonBool
