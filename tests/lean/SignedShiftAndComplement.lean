import VeriTile.Triton.DSL

/-! Shifts by a literal count and `~` on int32 values. Triton 3.7.1 emits
`shl.b32`, `shr.s32` (arithmetic) and `not.b32`. -/
namespace VeriTile.Tests.SignedShiftAndComplement
open VeriTile.Triton

def shiftLeft (X : RegionName) : ComputeKernel := triton (X : *i32) {
  x = tl.load(X)
  r = x << 1
}

/-- The product is reduced to the signed 32-bit range. -/
example (X : RegionName) :
    (shiftLeft X).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.intToSigned 32 (.mul .int .nil (.ref .int [] "x")
        (.castNatToInt (.shiftLeft (IntegerExpr.sameShape []) (.full [] (.constNat 1)) (.constNat 1))))))) := rfl

def shiftRight (X : RegionName) : ComputeKernel := triton (X : *i32) {
  x = tl.load(X)
  r = x >> 1
}

example (X : RegionName) :
    (shiftRight X).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.intShiftRight .nil (.ref .int [] "x") (.constNat 1)))) := rfl

def complement (X : RegionName) : ComputeKernel := triton (X : *i32) {
  x = tl.load(X)
  r = ~x
}

/-- The complement of a signed integer is `-x - 1`. -/
example (X : RegionName) :
    (complement X).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.sub .int .nil (.sub .int .nil (.constInt 0) (.ref .int [] "x")) (.constInt 1)))) := rfl

def shiftRightByTensor (X Y : RegionName) : ComputeKernel := triton (X : *i32, Y : *i32) {
  x = tl.load(X)
  y = tl.load(Y)
  r = x >> y
}

/-- A lane with a negative count, or with one of 32 or more, is poison in Triton:
the shift leaves it unspecified. -/
example (X Y : RegionName) :
    (shiftRightByTensor X Y).surfaceBody[2]? = some (.assign .int [] "r"
      (.alg (.shiftIn .i32 Bool.false .nil (.ref .int [] "x") (.ref .int [] "y")))) := rfl

/-- Triton chooses the shift of a Python integer by the sign of the count, and a
Bool has none: the bits of the integer are shifted without its sign. -/
def negativeByBool (T Y : RegionName) : ComputeKernel := triton (T : *i1, Y : *i32) {
  t = tl.load(T)
  r = -2 >> t
}

example (T Y : RegionName) : (negativeByBool T Y).surfaceBody[1]? = (triton (T : *i1) {
    t = tl.load(T)
    r = (tl.full([], -2, tl.int32).to(tl.uint32) >> t.to(tl.uint32)).to(tl.int32)
  }).surfaceBody[1]? := rfl

/-- One outside int32 has its own type there. -/
example (T : RegionName) : (triton (T : *i1) {
    t = tl.load(T)
    r = 3000000000 >> t
    s = 5000000000 << t
  }).surfaceBody = (triton (T : *i1) {
    t = tl.load(T)
    r = tl.to_tensor(3000000000) >> t
    s = tl.to_tensor(5000000000) << t
  }).surfaceBody := rfl

end VeriTile.Tests.SignedShiftAndComplement
