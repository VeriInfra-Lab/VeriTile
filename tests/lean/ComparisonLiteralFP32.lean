import VeriTile.Triton.DSL

/-! A Python float compared with a floating tensor. Triton 3.7.1 makes the
float an fp32 constant: `y <= 0.3` on an fp32 tensor compares with the fp32
value of `0.3`, and so does a bf16 tensor after it is widened. Beside an fp64
tensor the same fp32 value is widened, in a comparison and in `tl.maximum`
and `tl.minimum`; arithmetic and a `tl.where` branch take the double ("Python
float beside an fp64 tensor" in
`experiments/floating_point/triton_source_facts/report.txt`). The constant
carries its fp32 rounding in the term, so a comparison assigned to a variable
is the same comparison. A literal that is an fp32 value is left as written. -/
namespace VeriTile.Tests.ComparisonLiteralFP32
open VeriTile.Triton

/-- The fp32 constant Triton makes of a Python float. -/
abbrev c32 (v : ℝ) : Op .real [] := .castFloat .fp32 .real (.constFloat .fp32 v)

def assigned (X Y Z : RegionName) (c : ℝ) : ComputeKernel := triton {
  tl.region X = tl.float64, Y = tl.float32, Z = tl.bfloat16
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  m = x <= 0.1
  n = y <= 0.3
  o = y > 0.5
  p = z <= 0.3
  r = y < $(c)
  s = 0.3 == y
  t = y > -0.3
}

example (X Y Z : RegionName) (c : ℝ) :
    (assigned X Y Z c).surfaceBody.drop 3 =
      [.assign .bool [] "m" (.alg (.le .real .nil (.ref .real [] "x") (c32 0.1))),
       .assign .bool [] "n" (.alg (.le .real .nil (.ref .real [] "y") (c32 0.3))),
       .assign .bool [] "o" (.alg (.gt .real .nil (.ref .real [] "y") (.const 0.5))),
       .assign .bool [] "p" (.alg (.le .real .nil
          (.castFloat .bf16 .real (.ref .bf16 [] "z")) (c32 0.3))),
       .assign .bool [] "r" (.alg (.lt .real .nil (.ref .real [] "y") (c32 c))),
       .assign .bool [] "s" (.alg (.eq .real .nil (c32 0.3) (.ref .real [] "y"))),
       .assign .bool [] "t" (.alg (.gt .real .nil (.ref .real [] "y") (c32 (-0.3))))] := rfl

def beside64 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float64
  x = tl.load(X)
  a = tl.where(x > 0.1, x, 0.1)
  b = tl.maximum(x, 0.1)
  c = tl.minimum(0.1, x)
  d = x * 0.1
}

example (X : RegionName) :
    (beside64 X).surfaceBody.drop 1 =
      [.assign .real [] "a" (.compute (.alg .fp64
          (.where (.gt .real .nil (.ref .real [] "x") (c32 0.1)) (.ref .real [] "x") (.const 0.1)))),
       .assign .real [] "b" (.compute (.alg .fp64
          (.maximumFloat .real .nil (.ref .real [] "x") (.withPrecision .real .fp32 (c32 0.1))))),
       .assign .real [] "c" (.compute (.alg .fp64
          (.minimumFloat .real .nil (.withPrecision .real .fp32 (c32 0.1)) (.ref .real [] "x")))),
       .assign .real [] "d" (.compute (.alg .fp64
          (.mul .real .nil (.ref .real [] "x") (.const 0.1))))] := rfl

/-- Inside `tl.where` on an fp32 tensor the bound is the same fp32 constant;
the branch is a literal of the fp32 arithmetic around it. -/
def inWhere (Y : RegionName) : ComputeKernel := triton {
  tl.region Y = tl.float32
  y = tl.load(Y)
  q = tl.where(y > 0.3, y, 0.3)
}

example (Y : RegionName) :
    (inWhere Y).surfaceBody[1]? = some (.assign .real [] "q" (.compute (.alg .fp32
      (.where (.gt .real .nil (.ref .real [] "y") (c32 0.3)) (.ref .real [] "y") (.const 0.3))))) := rfl

end VeriTile.Tests.ComparisonLiteralFP32
