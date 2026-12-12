import VeriTile.Triton.DSL

/-! Result types for operands of two different types. The Triton behaviour is
recorded in `experiments/floating_point/triton_source_facts/report.txt`. -/
namespace VeriTile.Tests.MixedOperandTypes
open VeriTile.Triton

def maxBF16FP16 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.float16
  x = tl.load(X)
  y = tl.load(Y)
  r = tl.maximum(x, y)
}

/-- bf16 beside fp16 in `tl.maximum`: both are widened and the result is fp32. -/
example (X Y : RegionName) :
    (maxBF16FP16 X Y).surfaceBody[2]? = some (.assign .fp32 [] "r"
      (.alg (.maximumFloat .fp32 .nil
        (.withPrecision .fp32 .fp32 (.castFloat .bf16 .fp32 (.ref .bf16 [] "x")))
        (.withPrecision .fp32 .fp32 (.castFloat .fp16 .fp32 (.ref .fp16 [] "y")))))) := rfl

def intTimesFloat (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  r = x * 1.5
}

/-- An integer tensor times a Python float is an fp32 product. -/
example (X : RegionName) :
    (intTimesFloat X).surfaceBody[2]? = some (.assign .real [4] "r"
      (.compute (.alg .fp32 (.mul .real .scalarR (.intToReal (.ref .int [4] "x")) (.const 1.5))))) := rfl

end VeriTile.Tests.MixedOperandTypes
