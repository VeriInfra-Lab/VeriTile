import VeriTile.Triton.DSL

/-! Shifts by a literal count and `~` on int32 values. Triton 3.7.1 emits
`shl.b32`, `shr.s32` (arithmetic) and `not.b32`. -/
namespace VeriTile.Tests.SignedShiftAndComplement
open VeriTile.Triton

def shiftLeft (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X)
  r = x << 1
}

/-- The product is reduced to the signed 32-bit range. -/
example (X : RegionName) :
    (shiftLeft X).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.intToSigned 32 (.mul .int .nil (.ref .int [] "x")
        (.castNatToInt (.shiftLeft (IntegerExpr.sameShape []) (.full [] (.constNat 1)) (.constNat 1))))))) := rfl

def shiftRight (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X)
  r = x >> 1
}

example (X : RegionName) :
    (shiftRight X).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.intShiftRight .nil (.ref .int [] "x") (.constNat 1)))) := rfl

def complement (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X)
  r = ~x
}

/-- The complement of a signed integer is `-x - 1`. -/
example (X : RegionName) :
    (complement X).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.sub .int .nil (.sub .int .nil (.constInt 0) (.ref .int [] "x")) (.constInt 1)))) := rfl

def shiftRightByTensor (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, Y = tl.int32
  x = tl.load(X)
  y = tl.load(Y)
  r = x >> y
}

/-- A signed count is read as a natural number. A negative count, like a count
of 32 or more, is undefined in Triton: the count exists only inside
`[0, 32)`. -/
example (X Y : RegionName) :
    (shiftRightByTensor X Y).surfaceBody[2]? = some (.assign .int [] "r"
      (.alg (.intShiftRight .nil (.ref .int [] "x")
        (.natRequire
          (.boolAnd .nil (.ge .int .nil (.ref .int [] "y") (.constInt 0))
            (.lt .nat .nil (.castIntToNat (.ref .int [] "y")) (.constNat 32)))
          (.castIntToNat (.ref .int [] "y")))))) := rfl

end VeriTile.Tests.SignedShiftAndComplement
