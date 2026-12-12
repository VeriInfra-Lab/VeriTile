import VeriTile.Triton.DSL

/-! fp32 `%`. Triton 3.7.1 lowers it to `div.rn.f32`, `cvt.rzi.f32.f32`,
`neg.f32`, `fma.rn.f32` ("fp32 `%`" in
`experiments/floating_point/triton_source_facts/report.txt`): the rounded
quotient is truncated toward zero and one fused operation follows. -/
namespace VeriTile.Tests.FloatRemainder
open VeriTile.Triton

def remainder (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  x = tl.load(X)
  y = tl.load(Y)
  r = x % y
}

example (X Y : RegionName) :
    (remainder X Y).surfaceBody[2]? = some (.assign .real [] "r"
      (.fma .fp32 .nil .nil
        (.compute (.alg .fp32 (.negFloat .real (.intToReal
          (.floatToInt (some .fp32) .real 64 (.div .real .nil (.ref .real [] "x") (.ref .real [] "y")))))))
        (.compute (.alg .fp32 (.ref .real [] "y")))
        (.compute (.alg .fp32 (.ref .real [] "x"))))) := rfl

def narrowRemainder (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.float16
  x = tl.load(X)
  y = tl.load(Y)
  r = x % y
}

/-- bf16 and fp16 operands are widened to fp32 and the result is fp32. -/
example (X Y : RegionName) :
    (narrowRemainder X Y).surfaceBody[2]? = some (.assign .real [] "r"
      (.fma .fp32 .nil .nil
        (.compute (.alg .fp32 (.negFloat .real (.intToReal
          (.floatToInt (some .fp32) .real 64 (.div .real .nil
            (.castFloat .bf16 .real (.ref .bf16 [] "x"))
            (.castFloat .fp16 .real (.ref .fp16 [] "y"))))))))
        (.compute (.alg .fp32 (.castFloat .fp16 .real (.ref .fp16 [] "y"))))
        (.compute (.alg .fp32 (.castFloat .bf16 .real (.ref .bf16 [] "x")))))) := rfl

end VeriTile.Tests.FloatRemainder
