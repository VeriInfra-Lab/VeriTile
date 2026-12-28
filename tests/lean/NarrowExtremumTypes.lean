import VeriTile.Triton.DSL

/-! Result types of `tl.maximum` and `tl.minimum` on bf16 and fp16 operands.
Triton turns a Python float into an fp32 tensor and promotes bf16 operands to
fp32, so these calls do not keep the operand type the way `x + 1` does. The
Triton behaviour is recorded in
`experiments/floating_point/triton_source_facts/report.txt`. -/
namespace VeriTile.Tests.NarrowExtremumTypes
open VeriTile.Triton

def bf16Literal (X : RegionName) : ComputeKernel := triton (X : *bf16) {
  x = tl.load(X)
  r = tl.maximum(x, 0.0)
}

/-- bf16 beside a float literal: the operand is widened and the result is fp32. -/
example (X : RegionName) :
    (bf16Literal X).surfaceBody[1]? = some (.assign .fp32 [] "r"
      (.alg (.maximumFloat .fp32 .nil
        (.withPrecision .fp32 .fp32 (.castFloat .bf16 .fp32 (.ref .bf16 [] "x")))
        (.constFloat .fp32 0.0)))) := rfl

def bf16Pair (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *bf16) {
  x = tl.load(X)
  y = tl.load(Y)
  r = tl.minimum(x, y)
}

/-- Two bf16 operands are both widened; the result is fp32. -/
example (X Y : RegionName) :
    (bf16Pair X Y).surfaceBody[2]? = some (.assign .fp32 [] "r"
      (.alg (.minimumFloat .fp32 .nil
        (.withPrecision .fp32 .fp32 (.castFloat .bf16 .fp32 (.ref .bf16 [] "x")))
        (.withPrecision .fp32 .fp32 (.castFloat .bf16 .fp32 (.ref .bf16 [] "y")))))) := rfl

def bf16Integer (X : RegionName) : ComputeKernel := triton (X : *bf16) {
  x = tl.load(X)
  r = tl.maximum(x, 257)
}

/-- An integer beside bf16 becomes fp32. bf16 does not hold 257. -/
example (X : RegionName) :
    (bf16Integer X).surfaceBody[1]? = some (.assign .fp32 [] "r"
      (.alg (.maximumFloat .fp32 .nil
        (.withPrecision .fp32 .fp32 (.castFloat .bf16 .fp32 (.ref .bf16 [] "x")))
        (.constFloat .fp32 257)))) := rfl

def fp16Literal (X : RegionName) : ComputeKernel := triton (X : *fp16) {
  x = tl.load(X)
  r = tl.minimum(x, 1.0)
}

/-- fp16 beside a float literal is fp32 too. -/
example (X : RegionName) :
    (fp16Literal X).surfaceBody[1]? = some (.assign .fp32 [] "r"
      (.alg (.minimumFloat .fp32 .nil
        (.withPrecision .fp32 .fp32 (.castFloat .fp16 .fp32 (.ref .fp16 [] "x")))
        (.constFloat .fp32 1.0)))) := rfl

def fp16Pair (X Y : RegionName) : ComputeKernel := triton (X : *fp16, Y : *fp16) {
  x = tl.load(X)
  y = tl.load(Y)
  r = tl.maximum(x, y)
}

/-- Two fp16 operands keep fp16. -/
example (X Y : RegionName) :
    (fp16Pair X Y).surfaceBody[2]? = some (.assign .fp16 [] "r"
      (.alg (.maximumFloat .fp16 .nil (.ref .fp16 [] "x") (.ref .fp16 [] "y")))) := rfl

def bf16Operator (X : RegionName) : ComputeKernel := triton (X : *bf16) {
  x = tl.load(X)
  r = x + 1
}

/-- An operator keeps the operand type. -/
example (X : RegionName) :
    (bf16Operator X).surfaceBody[1]? = some (.assign .bf16 [] "r"
      (.alg (.add .bf16 .nil (.ref .bf16 [] "x") (.constFloat .bf16 1)))) := rfl

end VeriTile.Tests.NarrowExtremumTypes
