import VeriTile.Triton.DSL

/-! fp32 `%`. Triton 3.7.1 lowers it to `div.rn.f32`, `cvt.rzi.f32.f32`,
`neg.f32`, `fma.rn.f32` ("fp32 `%`" in
`experiments/floating_point/triton_source_facts/report.txt`): the rounded
quotient is truncated toward zero and one fused operation follows. The
quotient is `tl.div_rn`'s, not the `div.full.f32` of `/`. -/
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
          (.floatToInt (some .fp32) .real 64 (.divRN .nil (.ref .real [] "x") (.ref .real [] "y")))))))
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
          (.floatToInt (some .fp32) .real 64 (.divRN .nil
            (.castFloat .bf16 .real (.ref .bf16 [] "x"))
            (.castFloat .fp16 .real (.ref .fp16 [] "y"))))))))
        (.compute (.alg .fp32 (.castFloat .fp16 .real (.ref .fp16 [] "y"))))
        (.compute (.alg .fp32 (.castFloat .bf16 .real (.ref .bf16 [] "x")))))) := rfl

def integerRemainder (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I)
  r = i % 2
}

/-- Integer operands keep the integer remainder. -/
example (I : RegionName) :
    (integerRemainder I).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.tritonMod .int .nil (.ref .int [] "i") (.constInt 2)))) := rfl

def integerBesideFloat (I Y : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, Y = tl.float32
  i = tl.load(I)
  y = tl.load(Y)
  r = i % y
}

/-- An integer beside a floating operand is converted to fp32. -/
example (I Y : RegionName) :
    (integerBesideFloat I Y).surfaceBody[2]? = some (.assign .real [] "r"
      (.fma .fp32 .nil .nil
        (.compute (.alg .fp32 (.negFloat .real (.intToReal
          (.floatToInt (some .fp32) .real 64 (.divRN .nil
            (.intToReal (.ref .int [] "i")) (.ref .real [] "y")))))))
        (.compute (.alg .fp32 (.ref .real [] "y")))
        (.compute (.alg .fp32 (.intToReal (.ref .int [] "i")))))) := rfl

end VeriTile.Tests.FloatRemainder
