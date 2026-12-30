import VeriTile.Triton

/-!
Python evaluates arithmetic on integer literals before Triton sees it, and a
float assigned to a variable must lie in the normal fp32 range.
-/

namespace VeriTile.Tests.IntegerLiteralArithmetic

open VeriTile.Triton

def folded (H : RegionName) : ComputeKernel := triton (H : *bf16) {
  o = tl.arange(0, 4)
  h = tl.load(H + o)
  q = h * (1 + 2)
  r = 2 * 3
  s = -7 // 2
  t = 7 % 4
  u = h * (1 << 3)
  v = (6 & 3) | (8 >> 1)
  w = 6 ^ 3
}

def written (H : RegionName) : ComputeKernel := triton (H : *bf16) {
  o = tl.arange(0, 4)
  h = tl.load(H + o)
  q = h * 3
  r = 6
  s = -4
  t = 3
  u = h * 8
  v = 6
  w = 5
}

/-- `h * (1 + 2)` is the bf16 product `h * 3`; `-7 // 2` is `-4`. -/
example (H : RegionName) : (folded H).surfaceBody = (written H).surfaceBody := rfl

def unrolled (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  for j in tl.static_range(2):
    r = j * 0.1
    q = x * r
}

/-- A float computed from a `tl.static_range` index and assigned to a
variable holds the fp32 value of the double. -/
example (X : RegionName) : (unrolled X).surfaceBody[6]? =
    some (.assign .real [] "r" (.alg (.const 0.100000001490116119384765625))) := rfl

/-- A float outside the normal fp32 range is an fp64 tensor in Triton, and arithmetic beside
it is fp64 arithmetic. -/
def tiny (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = 1e-45
  q = x * r
}

def huge (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = 1e40
  q = x * r
}

example (X : RegionName) : (tiny X).surfaceBody.drop 1 = (triton (X : *fp32) {
    x = tl.load(X)
    r = tl.full([], 1e-45, tl.float64)
    q = x * r
  }).surfaceBody.drop 1 := rfl

example (X : RegionName) : (huge X).surfaceBody.drop 1 = (triton (X : *fp32) {
    x = tl.load(X)
    r = tl.full([], 1e40, tl.float64)
    q = x * r
  }).surfaceBody.drop 1 := rfl

def largest (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = 2e38
  z = 0.0
}

/-- A float between 2^127 and the largest fp32 number is rounded to fp32. -/
example (X : RegionName) : (largest X).surfaceBody[1]? =
    some (.assign .real [] "r" (.alg (.const 199999993605713849301312521538346418176.0))) := rfl

end VeriTile.Tests.IntegerLiteralArithmetic
