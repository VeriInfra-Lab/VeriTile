import VeriTile.Triton.DSL

/-! `&`, `|` and `^` on int64 values and on signed values computed in the
kernel. Triton 3.7.1 widens both operands to the wider type and combines the
two's-complement bits. The operands are read modulo `2^width`, combined, and
the result is read back as signed; a value with no recorded type is int32. -/
namespace VeriTile.Tests.SignedWideBitwise
open VeriTile.Triton

def wide (I L : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, L = tl.int64
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  l = tl.load(L + o)
  r1 = l ^ l
  r2 = l & i
  r3 = l | 1
  r4 = (i - 100) & 7
  r5 = l & o
  tl.store(I + o, l ^ i)
}

/-- Two int64 values at 64 bits. -/
example (I L : RegionName) : (wide I L).surfaceBody[3]? = some
    (.assign .int [4] "r1" (.alg (.unsignedToInt 64 (.bitXor Broadcast.nil.consSame
      (.intToUnsigned 64 (.ref .int [4] "l")) (.intToUnsigned 64 (.ref .int [4] "l")))))) := rfl

/-- An int32 value beside an int64 one is widened: 64 bits. -/
example (I L : RegionName) : (wide I L).surfaceBody[4]? = some
    (.assign .int [4] "r2" (.alg (.unsignedToInt 64 (.bitAnd Broadcast.nil.consSame
      (.intToUnsigned 64 (.ref .int [4] "l")) (.intToUnsigned 64 (.ref .int [4] "i")))))) := rfl

/-- A Python integer takes the other operand's type. -/
example (I L : RegionName) : (wide I L).surfaceBody[5]? = some
    (.assign .int [4] "r3" (.alg (.unsignedToInt 64 (.bitOr .scalarR
      (.intToUnsigned 64 (.ref .int [4] "l")) (.intToUnsigned 64 (.constInt 1)))))) := rfl

/-- A computed int32 value stays at 32 bits. -/
example (I L : RegionName) : (wide I L).surfaceBody[6]? = some
    (.assign .int [4] "r4" (.alg (.unsignedToInt 32 (.bitAnd .scalarR
      (.intToUnsigned 32 (.intFit { ty := .i32 }
        (.sub .int .scalarR (.ref .int [4] "i") (.constInt 100))))
      (.intToUnsigned 32 (.constInt 7)))))) := rfl

/-- `tl.arange` is int32 in Triton and a natural number here. -/
example (I L : RegionName) : (wide I L).surfaceBody[7]? = some
    (.assign .int [4] "r5" (.alg (.unsignedToInt 64 (.bitAnd Broadcast.nil.consSame
      (.intToUnsigned 64 (.ref .int [4] "l"))
      (.intToUnsigned 64 (.castNatToInt (.ref .nat [4] "o"))))))) := rfl

/-- Stored into int32, the 64-bit result keeps its low 32 bits. -/
example (I L : RegionName) : (wide I L).surfaceBody[8]? = some
    (.store .int [4] (.region (Region.cast I) (.ref .nat [4] "o"))
      (.alg (.intToSigned 32 (.unsignedToInt 64 (.bitXor Broadcast.nil.consSame
        (.intToUnsigned 64 (.ref .int [4] "l")) (.intToUnsigned 64 (.ref .int [4] "i"))))))
      .none) := rfl

/-- error: `&`: Triton rejects this operator on a floating operand -/
#guard_msgs in
def floating (X L : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, L = tl.int64
  o = tl.arange(0, 4)
  r = tl.load(L + o) & tl.load(X + o)
}

end VeriTile.Tests.SignedWideBitwise
