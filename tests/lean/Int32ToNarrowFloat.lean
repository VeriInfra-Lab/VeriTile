import VeriTile.Triton.DSL

/-! An int32 value converted to bf16 or fp16, by `.to` or by a store through a
narrow pointer. Triton 3.7.1 rounds once (`cvt.rn.bf16.s32`). An int32 is exact
in fp64, so one rounding from fp64 is the same value. -/
namespace VeriTile.Tests.Int32ToNarrowFloat
open VeriTile.Triton

def castAndStore (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, O = tl.bfloat16
  x = tl.load(X)
  r = x.to(tl.bfloat16)
  tl.store(O, x)
}

example (X O : RegionName) :
    (castAndStore X O).surfaceBody[1]? = some (.assign .bf16 [] "r"
      (.alg (.castFloat .real .bf16 (.withPrecision .real .fp64 (.intToReal (.ref .int [] "x")))))) := rfl

example (X O : RegionName) :
    (castAndStore X O).surfaceBody[2]? = some (.store .bf16 []
      (.region (Region.cast O) (.constNat 0))
      (.alg (.castFloat .real .bf16 (.withPrecision .real .fp64 (.intToReal (.ref .int [] "x")))))
      .none) := rfl

-- The result of integer arithmetic has no retained width and is still rejected for bf16; fp16 is in `NarrowBesideInt64`.
/-- error: integer-to-float cast requires an explicit FP32 or FP64 destination -/
#guard_msgs in
def arithmeticResultStore (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, O = tl.bfloat16
  x = tl.load(X)
  tl.store(O, x + 1)
}

end VeriTile.Tests.Int32ToNarrowFloat
