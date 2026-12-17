import VeriTile.Triton.DSL

/-! Values read from `tl.uint32` storage: the record belongs to one binding,
and the complement, the negation and a narrowing store follow the unsigned
type. A signed integer beside such a value is converted, as Triton 3.7.1
does; `tests/lean/SignedUnsignedConversion.lean` states that. -/
namespace VeriTile.Tests.SignedBesideUnsigned
open VeriTile.Triton

def rebound (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  i = tl.load(I)
  u = tl.load(U)
  u = tl.program_id(0)
  r = i + u
}

/-- The fact belongs to one binding. `tl.program_id` is int32 in Triton, so
the sum after the rebinding is an ordinary signed sum. -/
example (I U : RegionName) :
    (rebound I U).surfaceBody[3]? = some (.assign .int [] "r"
      (.alg (.intFit IntType.i32 (.add .int .nil (.ref .int [] "i") (.castNatToInt (.ref .nat [] "u")))))) := rfl

def complement (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U)
  r = ~u
}

/-- The complement of a uint32 value is `2^32 - 1 - u`. -/
example (U : RegionName) :
    (complement U).surfaceBody[1]? = some (.assign .nat [] "r"
      (.alg (.sub .nat .nil (.constNat 4294967295) (.ref .nat [] "u")))) := rfl

def negateAndNarrow (U O : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, O = tl.bfloat16
  u = tl.load(U)
  n = -u
  tl.store(O, u)
}

/-- The negation of a uint32 value is `0 - u`, a checked uint32 result:
debug mode stops the program unless `u = 0`, and otherwise it wraps. -/
example (U O : RegionName) :
    (negateAndNarrow U O).surfaceBody[1]? = some (.assign .nat [] "n"
      (.alg (.castIntToNat (.intFit IntType.u32
        (.sub .int .nil (.constInt 0) (.castNatToInt (.ref .nat [] "u"))))))) := rfl

/-- A uint32 value stored through a bf16 pointer is rounded once; it is exact
in fp64. -/
example (U O : RegionName) :
    (negateAndNarrow U O).surfaceBody[2]? = some (.store .bf16 []
      (.region (Region.cast O) (.constNat 0))
      (.alg (.castFloat .real .bf16 (.withPrecision .real .fp64 (.natToReal (.ref .nat [] "u")))))
      .none) := rfl

end VeriTile.Tests.SignedBesideUnsigned
