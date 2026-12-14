import VeriTile.Triton

/-!
`tl.full` with an integer type: Triton 3.7.1 builds the constant from the low
bits of the fill value, and arithmetic on the result wraps at the type's width.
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

/-- A filled uint8 value is unsigned: its sum wraps at 2^8. -/
example : fills.surfaceBody[3]? = some (.assign .nat [] "sum" (.alg
    (.mod .nat .nil (.add .nat .nil (.ref .nat [] "top") (.constNat 10)) (.constNat 256)))) := rfl

/-- error: tl.full: a negative fill value with an unsigned type: Triton rejects this -/
#guard_msgs (error) in
def negative : ComputeKernel := triton {
  byte = tl.full([], -1, dtype=tl.uint8)
}

end VeriTile.Tests.IntegerFillRange
