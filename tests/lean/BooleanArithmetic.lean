import VeriTile.Triton

/-!
Bool values in arithmetic, as Triton 3.7.1 compiles them: one-bit arithmetic
between two Bool values, and conversion to the other operand's type otherwise.
-/

namespace VeriTile.Tests.BooleanArithmetic

open VeriTile.Triton

def booleans (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  x = tl.load(X)
  i = tl.load(I)
  c = i > 0
  d = i > 1
  sum = c + d
  product = c * d
  count = c + 1
  masked = c * x
  flag = i.to(tl.int1)
  quotient = c / d
}

/-- One-bit addition is exclusive or. -/
example (X I : RegionName) : (booleans X I).surfaceBody[4]? = some (.assign .bool [] "sum" (.alg
    (.boolOr .nil (.boolAnd .nil (.ref .bool [] "c") (.boolNot (.ref .bool [] "d")))
      (.boolAnd .nil (.boolNot (.ref .bool [] "c")) (.ref .bool [] "d"))))) := rfl

/-- One-bit multiplication is conjunction. -/
example (X I : RegionName) : (booleans X I).surfaceBody[5]? = some (.assign .bool [] "product" (.alg
    (.boolAnd .nil (.ref .bool [] "c") (.ref .bool [] "d")))) := rfl

/-- Beside an integer the Bool is 0 or 1. -/
example (X I : RegionName) : (booleans X I).surfaceBody[6]? = some (.assign .int [] "count" (.alg
    (.intFit IntType.i32 (.add .int .nil (.boolToInt (.ref .bool [] "c")) (.constInt 1))))) := rfl

/-- A mask times a float is an fp32 product of the converted mask, not a
selection: false times infinity is NaN. -/
example (X I : RegionName) : (booleans X I).surfaceBody[7]? = some (.assign .real [] "masked"
    (.compute (.alg .fp32 (.mul .real .nil
      (.intToReal (.boolToInt (.ref .bool [] "c")))
      (.ref .real [] "x"))))) := rfl

/-- Conversion to Bool compares with zero. -/
example (X I : RegionName) : (booleans X I).surfaceBody[8]? = some (.assign .bool [] "flag" (.alg
    (.ne .int .nil (.ref .int [] "i") (.constInt 0)))) := rfl

/-- True division converts both Bool operands to fp32. -/
example (X I : RegionName) : (booleans X I).surfaceBody[9]? = some (.assign .real [] "quotient"
    (.compute (.alg .fp32 (.div .real .nil
      (.intToReal (.boolToInt (.ref .bool [] "c")))
      (.intToReal (.boolToInt (.ref .bool [] "d"))))))) := rfl

end VeriTile.Tests.BooleanArithmetic
