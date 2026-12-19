import VeriTile.Triton.DSL

/-! `tl.sigmoid`. Triton 3.7.1 defines it in `triton/language/standard.py` as
the jit function `1 / (1 + math.exp(-x))`, so the DSL lowers it to that
composition and it equals the explicit spelling. Like `math.exp`, it accepts
fp32 and fp64 operands only. -/
namespace VeriTile.Tests.SigmoidComposition
open VeriTile.Triton

def sigmoidFP32 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = tl.sigmoid(x)
}

def sigmoidFP32Spelled (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = 1 / (1 + tl.exp(-x))
}

/-- `tl.sigmoid(x)` is `1 / (1 + tl.exp(-x))`. -/
example (X : RegionName) :
    (sigmoidFP32 X).surfaceBody = (sigmoidFP32Spelled X).surfaceBody := rfl

/-- The lowering: negation, `exp`, `1 + _` and `1 / _`, all in fp32. -/
example (X : RegionName) :
    (sigmoidFP32 X).surfaceBody[1]? = some (.assign .real [] "r"
      (.compute (.alg .fp32 (.div .real .nil (.const 1)
        (.add .real .nil (.const 1) (.exp (.negFloat .real (.ref .real [] "x")))))))) := rfl

def sigmoidCompound (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = tl.sigmoid(2 * x + 1)
}

def sigmoidCompoundSpelled (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = 1 / (1 + tl.exp(-(2 * x + 1)))
}

/-- A compound operand is negated as a whole. -/
example (X : RegionName) :
    (sigmoidCompound X).surfaceBody = (sigmoidCompoundSpelled X).surfaceBody := rfl

def sigmoidFP64 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float64
  x = tl.load(X)
  r = tl.sigmoid(x)
}

def sigmoidFP64Spelled (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float64
  x = tl.load(X)
  r = 1 / (1 + tl.exp(-x))
}

example (X : RegionName) :
    (sigmoidFP64 X).surfaceBody = (sigmoidFP64Spelled X).surfaceBody := rfl

/-- error: tl.sigmoid: Triton accepts fp32 or fp64 operands only, got fp16; widen the operand with .to(tl.float32) -/
#guard_msgs in
def sigmoidFP16 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  x = tl.load(X)
  r = tl.sigmoid(x)
}

/-- error: tl.sigmoid: Triton accepts fp32 or fp64 operands only, got bf16; widen the operand with .to(tl.float32) -/
#guard_msgs in
def sigmoidBF16 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  x = tl.load(X)
  r = tl.sigmoid(x)
}

end VeriTile.Tests.SigmoidComposition
