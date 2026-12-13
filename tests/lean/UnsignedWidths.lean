import VeriTile.Triton

/-!
uint8, uint16 and uint64 values wrap at their own width, as uint32 values do,
and the width of a result follows Triton 3.7.1's integer promotion.
-/

namespace VeriTile.Tests.UnsignedWidths

open VeriTile.Triton

def widths (W U B H : RegionName) : ComputeKernel := triton {
  tl.region W = tl.uint64, U = tl.uint32, B = tl.uint8, H = tl.uint16
  offs = tl.arange(0, 4)
  w = tl.load(W + offs)
  u = tl.load(U + offs)
  b = tl.load(B + offs)
  h = tl.load(H + offs)
  byte = b + 1
  short = h + b
  mixed = b + u
  wide = w + u
  signed = b + offs
  largest = tl.max(b, axis=0)
  beyond = largest + 1
  total = tl.sum(b, axis=0)
  after = total + 1
}

/-- uint8 arithmetic wraps at 2^8. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[5]? = some (.assign .nat [4] "byte"
    (.alg (.mod .nat .scalarR (.add .nat .scalarR (.ref .nat [4] "b") (.constNat 1))
      (.constNat 256)))) := rfl

/-- uint16 beside uint8 is uint16. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[6]? = some (.assign .nat [4] "short"
    (.alg (.mod .nat .scalarR (.add .nat (.consSame .nil) (.ref .nat [4] "h") (.ref .nat [4] "b"))
      (.constNat 65536)))) := rfl

/-- uint8 beside uint32 is uint32. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[7]? = some (.assign .nat [4] "mixed"
    (.alg (.mod .nat .scalarR (.add .nat (.consSame .nil) (.ref .nat [4] "b") (.ref .nat [4] "u"))
      (.constNat 4294967296)))) := rfl

/-- uint64 arithmetic wraps at 2^64. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[8]? = some (.assign .nat [4] "wide"
    (.alg (.mod .nat .scalarR (.add .nat (.consSame .nil) (.ref .nat [4] "w") (.ref .nat [4] "u"))
      (.constNat 18446744073709551616)))) := rfl

/-- uint8 beside an int32 tensor is int32: nothing wraps at 2^8. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[9]? = some (.assign .nat [4] "signed"
    (.alg (.add .nat (.consSame .nil) (.ref .nat [4] "b") (.ref .nat [4] "offs")))) := rfl

/-- The maximum of uint8 values is int32. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[11]? = some (.assign .nat [] "beyond"
    (.alg (.add .nat .nil (.ref .nat [] "largest") (.constNat 1)))) := rfl

/-- The sum of uint8 values is uint32. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[13]? = some (.assign .nat [] "after"
    (.alg (.mod .nat .nil (.add .nat .nil (.ref .nat [] "total") (.constNat 1))
      (.constNat 4294967296)))) := rfl

/-- error: arithmetic: a signed integer beside a uint64 value is converted to uint64 in Triton and wraps when negative; this conversion is not modeled -/
#guard_msgs (error) in
def signedBesideWide (W I : RegionName) : ComputeKernel := triton {
  tl.region W = tl.uint64, I = tl.int32
  offs = tl.arange(0, 4)
  w = tl.load(W + offs)
  i = tl.load(I + offs)
  a = w + i
}

end VeriTile.Tests.UnsignedWidths
