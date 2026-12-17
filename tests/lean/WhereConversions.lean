import VeriTile.Triton

/-!
Conversions Triton 3.7.1 applies in `tl.where` and `tl.fma`:

* a floating condition becomes Bool by `value != 0.0`;
* a Bool branch beside a branch of another type is converted to that type;
* an integer or Bool operand of `tl.fma` beside an fp32 operand becomes fp32.
-/

namespace VeriTile.Tests.WhereConversions

open VeriTile.Triton

def floatCondition (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  r = tl.where(x, x, 0.0)
}

def floatConditionWritten (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  r = tl.where(x != 0.0, x, 0.0)
}

example : floatCondition = floatConditionWritten := rfl

def boolBranches (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  i = tl.load(I + o)
  a = tl.where(x > 0, True, 0)
  b = tl.where(x > 0, True, x)
  c = tl.where(x > 0, True, i)
  d = tl.where(x > 0, x > 1, 0)
  e = tl.where(x > 0, x > 1, i)
  f = tl.where(x > 0, True, False)
}

def boolBranchesWritten (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  i = tl.load(I + o)
  a = tl.where(x > 0, 1, 0)
  b = tl.where(x > 0, 1, x)
  c = tl.where(x > 0, 1, i)
  d = tl.where(x > 0, (x > 1).to(tl.int32), 0)
  e = tl.where(x > 0, (x > 1).to(tl.int32), i)
  f = tl.where(x > 0, True, False)
}

example : boolBranches = boolBranchesWritten := rfl

def fmaOperands (X I U : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32, U = tl.uint8
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  i = tl.load(I + o)
  u = tl.load(U + o)
  a = tl.fma(x, i, x)
  b = tl.fma(i, x, x)
  c = tl.fma(x, x, u)
  d = tl.fma(x, x > 0, x)
}

def fmaOperandsWritten (X I U : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32, U = tl.uint8
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  i = tl.load(I + o)
  u = tl.load(U + o)
  a = tl.fma(x, i.to(tl.float32), x)
  b = tl.fma(i.to(tl.float32), x, x)
  c = tl.fma(x, x, u.to(tl.float32))
  d = tl.fma(x, (x > 0).to(tl.float32), x)
}

example : fmaOperands = fmaOperandsWritten := rfl

/-- error: tl.fma: operands must have explicit fp32/fp64 floating interpretation: dtype mismatch -/
#guard_msgs (error) in
def integersOnly (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  r = tl.fma(i, i, i)
}

end VeriTile.Tests.WhereConversions
