import VeriTile.Triton

/-!
uint8, uint16 and uint32 results of `+`, `-` and `*` are checked against
their own width under `debug=True`; uint64 results wrap modulo 2^64. The width
of a result follows Triton 3.7.1's integer promotion.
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

/-- uint8 arithmetic is checked against 2^8. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[5]? = some (.assign .nat [4] "byte"
    (.alg (.natFit IntType.u8 (.add .nat .scalarR (.ref .nat [4] "b") (.constNat 1))))) := rfl

/-- uint16 beside uint8 is uint16. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[6]? = some (.assign .nat [4] "short"
    (.alg (.natFit IntType.u16 (.add .nat (.consSame .nil) (.ref .nat [4] "h") (.ref .nat [4] "b"))))) := rfl

/-- uint8 beside uint32 is uint32. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[7]? = some (.assign .nat [4] "mixed"
    (.alg (.natFit IntType.u32 (.add .nat (.consSame .nil) (.ref .nat [4] "b") (.ref .nat [4] "u"))))) := rfl

/-- uint64 arithmetic wraps at 2^64. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[8]? = some (.assign .nat [4] "wide"
    (.alg (.mod .nat .scalarR (.add .nat (.consSame .nil) (.ref .nat [4] "w") (.ref .nat [4] "u"))
      (.constNat 18446744073709551616)))) := rfl

/-- uint8 beside an int32 tensor is int32: the check is at int32. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[9]? = some (.assign .int [4] "signed"
    (.alg (.intFit IntType.i32 (.add .int (.consSame .nil) (.castNatToInt (.ref .nat [4] "b")) (.castNatToInt (.ref .nat [4] "offs")))))) := rfl

/-- The maximum of uint8 values is int32. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[11]? = some (.assign .int [] "beyond"
    (.alg (.intFit IntType.i32 (.add .int .nil (.castNatToInt (.ref .nat [] "largest")) (.castNatToInt (.constNat 1)))))) := rfl

/-- The sum of uint8 values is uint32. -/
example (W U B H : RegionName) : (widths W U B H).surfaceBody[13]? = some (.assign .nat [] "after"
    (.alg (.natFit IntType.u32 (.add .nat .nil (.ref .nat [] "total") (.constNat 1))))) := rfl

def signedBesideWide (W I : RegionName) : ComputeKernel := triton {
  tl.region W = tl.uint64, I = tl.int32
  offs = tl.arange(0, 4)
  w = tl.load(W + offs)
  i = tl.load(I + offs)
  a = w + i
}

/-- A signed tensor beside a uint64 one is converted to uint64, and the sum
wraps there. -/
example (W I : RegionName) : (signedBesideWide W I).surfaceBody.getLast? =
    some (.assign .nat [4] "a" (.alg
      (.mod .nat .scalarR (.add .nat (.consSame .nil) (.ref .nat [4] "w")
        (.intToUnsigned 64 (.ref .int [4] "i")))
        (.constNat 18446744073709551616)))) := rfl

/-- `tl.sum` of a Bool tensor is uint32 in Triton 3.7.1, so arithmetic on it
wraps at 2^32. -/
def boolCount (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  o = tl.arange(0, 4)
  m = tl.load(A + o) > 0
  s = tl.sum(m, 0)
  r = s * 2147483648
}

example (A : RegionName) : (boolCount A).surfaceBody[3]? = some (.assign .nat [] "r"
    (.alg (.natFit ⟨IntType.u32, .checked⟩
      (.mul .nat .nil (.ref .nat [] "s") (.constNat 2147483648))))) := rfl

end VeriTile.Tests.UnsignedWidths
