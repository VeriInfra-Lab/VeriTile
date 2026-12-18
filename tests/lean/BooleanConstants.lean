import VeriTile.Triton

/-!
`True` and `False`, a Bool beside a value of an unsigned type, and the maximum
and reductions of Bool tensors, as Triton 3.7.1 compiles them.
-/

namespace VeriTile.Tests.BooleanConstants

open VeriTile.Triton

def booleans (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint8
  offs = tl.arange(0, 4)
  i = tl.load(I)
  u = tl.load(U)
  c = i > 0
  d = i > 1
  cs = tl.load(I + offs) > 0
  successor = i + True
  kept = c & True
  byte = c + u
  either = tl.maximum(c, d)
  both = tl.minimum(c, d)
  any = tl.max(cs, axis=0)
}

/-- `True` beside an integer is 1. -/
example (I U : RegionName) : (booleans I U).surfaceBody[6]? = some (.assign .int [] "successor"
    (.alg (.intFit IntType.i32 (.add .int .nil (.ref .int [] "i") (.boolToInt (.constBool Bool.true)))))) := rfl

/-- `True` beside a Bool is a Bool constant. -/
example (I U : RegionName) : (booleans I U).surfaceBody[7]? = some (.assign .bool [] "kept"
    (.alg (.boolAnd .nil (.ref .bool [] "c") (.constBool Bool.true)))) := rfl

/-- A Bool beside a uint8 value becomes uint8, and the sum is checked there. -/
example (I U : RegionName) : (booleans I U).surfaceBody[8]? = some (.assign .nat [] "byte" (.alg
    (.natFit IntType.u8 (.add .nat .nil (.castIntToNat (.boolToInt (.ref .bool [] "c")))
      (.ref .nat [] "u"))))) := rfl

/-- The maximum of two Bool values is disjunction, the minimum conjunction. -/
example (I U : RegionName) : (booleans I U).surfaceBody[9]? = some (.assign .bool [] "either"
    (.alg (.boolOr .nil (.ref .bool [] "c") (.ref .bool [] "d")))) := rfl

example (I U : RegionName) : (booleans I U).surfaceBody[10]? = some (.assign .bool [] "both"
    (.alg (.boolAnd .nil (.ref .bool [] "c") (.ref .bool [] "d")))) := rfl

/-- `tl.max` of a Bool tensor is the integer maximum of its 0 and 1 values. -/
example (I U : RegionName) : (booleans I U).surfaceBody[11]? = some (.assign .int [] "any"
    (.alg (.reduceMaxInt (shape := [4]) ⟨0, by decide⟩ Bool.false
      (.boolToInt (.ref .bool [4] "cs"))))) := rfl

end VeriTile.Tests.BooleanConstants
