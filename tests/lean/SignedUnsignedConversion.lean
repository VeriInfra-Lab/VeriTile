import VeriTile.Triton

/-!
A signed integer beside a uint32 or uint64 value, as Triton 3.7.1 compiles it:
the signed operand is converted to the unsigned type and the operation is the
unsigned one. Division and remainder between the two are rejected.
-/

namespace VeriTile.Tests.SignedUnsignedConversion

open VeriTile.Triton

def mixed (S U V : RegionName) : ComputeKernel := triton {
  tl.region S = tl.int32, U = tl.uint32, V = tl.uint64
  s = tl.load(S)
  u = tl.load(U)
  v = tl.load(V)
  sum = s + v
  product = s * u
  less = s < v
  shifted = s >> u
  chosen = tl.where(s > 0, s, v)
}

/-- Beside uint64 the signed operand becomes uint64 and the sum wraps there. -/
example (S U V : RegionName) : (mixed S U V).surfaceBody[3]? = some (.assign .nat [] "sum" (.alg
    (.mod .nat .nil (.add .nat .nil (.intToUnsigned 64 (.ref .int [] "s")) (.ref .nat [] "v"))
      (.constNat 18446744073709551616)))) := rfl

/-- Beside uint32 an int32 becomes uint32. -/
example (S U V : RegionName) : (mixed S U V).surfaceBody[4]? = some (.assign .nat [] "product" (.alg
    (.natFit IntType.u32 (.mul .nat .nil (.intToUnsigned 32 (.ref .int [] "s")) (.ref .nat [] "u"))))) := rfl

/-- The comparison is unsigned: a negative `s` is a large uint64. -/
example (S U V : RegionName) : (mixed S U V).surfaceBody[5]? = some (.assign .bool [] "less" (.alg
    (.lt .nat .nil (.intToUnsigned 64 (.ref .int [] "s")) (.ref .nat [] "v")))) := rfl

/-- A right shift of a signed left operand is arithmetic, then converted. -/
example (S U V : RegionName) : (mixed S U V).surfaceBody[6]? = some (.assign .nat [] "shifted" (.alg
    (.intToUnsigned 32 (.intShiftRight .nil (.ref .int [] "s")
      (.natRequire (.lt .nat .nil (.ref .nat [] "u") (.constNat 32)) (.ref .nat [] "u")))))) := rfl

/-- `tl.where` gives the unsigned type. -/
example (S U V : RegionName) : (mixed S U V).surfaceBody[7]? = some (.assign .nat [] "chosen" (.alg
    (.where (.gt .int .nil (.ref .int [] "s") (.constInt 0))
      (.intToUnsigned 64 (.ref .int [] "s")) (.ref .nat [] "v")))) := rfl

/-- error: runtime integer division: Triton rejects `/`, `//` and `%` between a signed and an unsigned integer. Convert one of them explicitly -/
#guard_msgs (error) in
def floorDivision (S V : RegionName) : ComputeKernel := triton {
  tl.region S = tl.int32, V = tl.uint64
  s = tl.load(S)
  v = tl.load(V)
  q = s // v
}

/-- error: true division: Triton rejects `/`, `//` and `%` between a signed and an unsigned integer. Convert one of them explicitly -/
#guard_msgs (error) in
def trueDivision (S B : RegionName) : ComputeKernel := triton {
  tl.region S = tl.int32, B = tl.uint8
  s = tl.load(S)
  b = tl.load(B)
  q = s / b
}

/-- An int32 sum keeps its recorded width: beside uint32 it converts to
uint32, and the sum is checked there. -/
def recordedWidth (S U : RegionName) : ComputeKernel := triton {
  tl.region S = tl.int32, U = tl.uint32
  s = tl.load(S)
  u = tl.load(U)
  t = s + 1
  r = t + u
}

example (S U : RegionName) : (recordedWidth S U).surfaceBody[3]? = some (.assign .nat [] "r"
    (.alg (.natFit IntType.u32 (.add .nat .nil (.intToUnsigned 32 (.ref .int [] "t"))
      (.ref .nat [] "u"))))) := rfl

/-! A Bool is unsigned in a division: Triton 3.7.1 rejects it beside a signed
integer or a Python integer. (Beside an unsigned integer Triton accepts it;
that division is not modelled here.) -/

/-- error: true division: Triton rejects `/`, `//` and `%` between a Bool, which is unsigned, and a signed integer. Convert one of them explicitly -/
#guard_msgs (error) in
def signedByBool (S : RegionName) : ComputeKernel := triton {
  tl.region S = tl.int32
  s = tl.load(S)
  q = s / (s > 0)
}

/-- error: true division: Triton rejects `/`, `//` and `%` between a Bool, which is unsigned, and a signed integer. Convert one of them explicitly -/
#guard_msgs (error) in
def boolByLiteral (S : RegionName) : ComputeKernel := triton {
  tl.region S = tl.int32
  s = tl.load(S)
  q = (s > 0) / 2
}

end VeriTile.Tests.SignedUnsignedConversion
