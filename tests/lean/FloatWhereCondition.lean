import VeriTile.Triton.DSL

/-! A floating `tl.where` condition. Triton 3.7.1 casts it to int1 with
`arith.cmpf une` against zero (offline compilation for `sm_90`), the same
comparison `c != 0.0` lowers to, so the condition is the source comparison
`c != 0.0`. -/
namespace VeriTile.Tests.FloatWhereCondition
open VeriTile.Triton

def implicit (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  a = tl.where(x, 1.0, 2.0)
}

def explicit (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  a = tl.where(x != 0.0, 1.0, 2.0)
}

example (X : RegionName) : (implicit X).surfaceBody = (explicit X).surfaceBody := rfl

def implicitHalf (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  a = tl.where(x, x, 0.0)
}

def explicitHalf (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  a = tl.where(x != 0.0, x, 0.0)
}

example (X : RegionName) : (implicitHalf X).surfaceBody = (explicitHalf X).surfaceBody := rfl

end VeriTile.Tests.FloatWhereCondition
