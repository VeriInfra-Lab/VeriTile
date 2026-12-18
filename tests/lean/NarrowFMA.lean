import VeriTile.Triton.DSL

/-! `tl.fma` on narrow operands. Triton 3.7.1 emits one fused operation at
the operands' common type (`fma.rn.bf16`, `fma.rn.f16`, or `fma.rn.f32` when
an operand is fp32), converting the others to it first. -/
namespace VeriTile.Tests.NarrowFMA
open VeriTile.Triton

def bf16FMA (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.bfloat16, Z = tl.bfloat16
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  r = tl.fma(x, y, z)
}

example (X Y Z : RegionName) :
    (bf16FMA X Y Z).surfaceBody[3]? = some (.assign .bf16 [] "r"
      (.fmaTyped .bf16 .nil .nil (.alg (.ref .bf16 [] "x")) (.alg (.ref .bf16 [] "y"))
        (.alg (.ref .bf16 [] "z")))) := rfl

def fp16FMA (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16, Y = tl.float16, Z = tl.float16
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  r = tl.fma(x, y, z)
}

example (X Y Z : RegionName) :
    (fp16FMA X Y Z).surfaceBody[3]? = some (.assign .fp16 [] "r"
      (.fmaTyped .fp16 .nil .nil (.alg (.ref .fp16 [] "x")) (.alg (.ref .fp16 [] "y"))
        (.alg (.ref .fp16 [] "z")))) := rfl

def mixedNarrow (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.float16, Z = tl.bfloat16
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  r = tl.fma(x, y, z)
}

/-- bf16 beside fp16: the bf16 operands are converted to fp16 (through fp32,
like the explicit cast) and the fused operation is at fp16. -/
example (X Y Z : RegionName) :
    (mixedNarrow X Y Z).surfaceBody[3]? = some (.assign .fp16 [] "r"
      (.fmaTyped .fp16 .nil .nil
        (.alg (.castFloat .bf16 .fp16 (.withPrecision .bf16 .fp32 (.ref .bf16 [] "x"))))
        (.alg (.ref .fp16 [] "y"))
        (.alg (.castFloat .bf16 .fp16 (.withPrecision .bf16 .fp32 (.ref .bf16 [] "z")))))) := rfl

def narrowWithFP32 (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.bfloat16, Z = tl.float32
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  r = tl.fma(x, y, z)
}

/-- A narrow operand beside fp32 is widened and the fused operation is fp32. -/
example (X Y Z : RegionName) :
    (narrowWithFP32 X Y Z).surfaceBody[3]? = some (.assign .real [] "r"
      (.fma .fp32 .nil .nil
        (.compute (.alg .fp32 (.castFloat .bf16 .real (.ref .bf16 [] "x"))))
        (.compute (.alg .fp32 (.castFloat .bf16 .real (.ref .bf16 [] "y"))))
        (.compute (.alg .fp32 (.ref .real [] "z"))))) := rfl

/-- error: tl.fma: assign the result to a variable before using it in another expression or conversion -/
#guard_msgs (error) in
def nestedFP32FMA (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  r = tl.fma(x, x, x) * 2.0
}

/-- error: tl.fma: assign the result to a variable before using it in another expression or conversion -/
#guard_msgs (error) in
def convertedFP32FMA (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  r = tl.fma(x, x, x).to(tl.float16)
}

/-- error: tl.fma: assign the result to a variable before using it in another expression or conversion -/
#guard_msgs (error) in
def convertedFP16FMA (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  r = tl.fma(x, x, x).to(tl.float32)
}

/-- A materialized result composes as usual. -/
def materializedFP32FMA (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  r = tl.fma(x, x, x)
  s = r.to(tl.float16)
}

example (X : RegionName) : (materializedFP32FMA X).surfaceBody.length = 4 := rfl

end VeriTile.Tests.NarrowFMA
