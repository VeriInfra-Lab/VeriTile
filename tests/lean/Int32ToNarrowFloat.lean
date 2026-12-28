import VeriTile.Triton.DSL

/-! An int32 value converted to bf16 or fp16, by `.to` or by a store through a
narrow pointer. For sm_90 Triton 3.7.1 rounds once (`cvt.rn.bf16.s32`). An
int32 is exact in fp64, so one rounding from fp64 is the same value. -/
namespace VeriTile.Tests.Int32ToNarrowFloat
open VeriTile.Triton

def castAndStore (X O : RegionName) : ComputeKernel := triton (X : *i32, O : *bf16) {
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

/-- The result of int32 arithmetic is an int32 too, also when a store
converts it. -/
def arithmeticResultStore (X O : RegionName) : ComputeKernel := triton (X : *i32, O : *bf16) {
  x = tl.load(X)
  y = x + 1
  tl.store(O, y)
}

example (X O : RegionName) :
    (arithmeticResultStore X O).surfaceBody[2]? = some (.store .bf16 []
      (.region (Region.cast O) (.constNat 0))
      (.alg (.castFloat .real .bf16 (.withPrecision .real .fp64 (.intToReal (.ref .int [] "y")))))
      .none) := rfl

/-- The target may be a type parameter of the kernel. -/
def castToParameter (dtype : FloatDType) (X O : RegionName) : ComputeKernel :=
    triton (X : *i32, O : *DTYPE) {
  x = tl.load(X)
  y = (x & 15).to(DTYPE)
  tl.store(O, y)
}

-- fp64 does not hold every int64, so one rounding from fp64 is not the
-- conversion Triton makes.
/-- error: the DSL does not model the conversion of a 64-bit integer, or of an integer whose width it does not know, to tl.bfloat16 or a type parameter; convert to tl.float32 first -/
#guard_msgs in
def int64Cast (X O : RegionName) : ComputeKernel := triton (X : *i64, O : *bf16) {
  x = tl.load(X)
  tl.store(O, x.to(tl.bfloat16))
}

end VeriTile.Tests.Int32ToNarrowFloat
