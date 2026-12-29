import VeriTile.Triton

/-!
`tl.full` with an integer type: Triton 3.7.1 builds the constant from the low
bits of the fill value, and arithmetic on the result wraps at the type's width.
The fill value passes through an int64 for a signed type and a uint64 for an
unsigned one, so a value outside that range is rejected.
-/

namespace VeriTile.Tests.IntegerFillRange

open VeriTile.Triton

def fills : ComputeKernel := triton {
  byte = tl.full([], 300, dtype=tl.uint8)
  word = tl.full([4], 70000, dtype=tl.uint16)
  top = tl.full([], 250, dtype=tl.uint8)
  sum = top + 10
}

/-- 300 in uint8 is 44. -/
example : fills.surfaceBody[0]? = some (.assign .nat [] "byte"
    (.alg (.full [] (.constNat 44)))) := rfl

/-- 70000 in uint16 is 4464. -/
example : fills.surfaceBody[1]? = some (.assign .nat [4] "word"
    (.alg (.full [4] (.constNat 4464)))) := rfl

/-- A filled uint8 value is unsigned: its sum is checked against 2^8. -/
example : fills.surfaceBody[3]? = some (.assign .nat [] "sum" (.alg
    (.natFit IntType.u8 (.add .nat .nil (.ref .nat [] "top") (.constNat 10))))) := rfl

/-- error: Triton rejects tl.full with the Python integer -1 as uint8: the number must lie between 0 and 18446744073709551615 -/
#guard_msgs (error) in
def negative : ComputeKernel := triton {
  byte = tl.full([], -1, dtype=tl.uint8)
}

/-- A negative fill value of a signed type is that value; -200 in int8 is 56. -/
def signedFills : ComputeKernel := triton {
  minus = tl.full([4], -1, dtype=tl.int32)
  byte = tl.full([], -200, dtype=tl.int8)
  low = tl.full([], -9223372036854775808, dtype=tl.int64)
  wrapped = tl.full([], 200, dtype=tl.int8)
}

example : signedFills.surfaceBody[0]? =
    some (.assign .int [4] "minus" (.alg (.full [4] (.constInt (-1))))) := rfl

example : signedFills.surfaceBody[1]? =
    some (.assign .int [] "byte" (.alg (.full [] (.constInt 56)))) := rfl

/-- 200 in int8 is -56. -/
example : signedFills.surfaceBody[3]? =
    some (.assign .int [] "wrapped" (.alg (.full [] (.constInt (-56))))) := rfl

/-- error: Triton rejects tl.full with the Python integer 9223372036854775808 as int32: the number must lie between -9223372036854775808 and 9223372036854775807 -/
#guard_msgs (error) in
def wideSigned : ComputeKernel := triton {
  word = tl.full([], 9223372036854775808, dtype=tl.int32)
}

/-- error: Triton rejects tl.full with the Python integer 18446744073709551616 as uint8: the number must lie between 0 and 18446744073709551615 -/
#guard_msgs (error) in
def wideUnsigned : ComputeKernel := triton {
  byte = tl.full([], 18446744073709551616, dtype=tl.uint8)
}

end VeriTile.Tests.IntegerFillRange
