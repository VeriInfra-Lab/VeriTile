import VeriTile.Triton.DSL

/-! `tl.clamp` and `tl.abs` on integers. Triton 3.7.1 lowers `tl.clamp` to a
maximum followed by a minimum with the result type of that composition and
rejects an integer operand with integer bounds; see
`experiments/floating_point/triton_source_facts/report.txt`. An integer
operand beside a floating bound is converted to fp32 first (`tt.clampf` after
`arith.sitofp` in an offline Triton 3.7.1 compilation). -/
namespace VeriTile.Tests.ClampAndIntegerAbs
open VeriTile.Triton

def clampFP32 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = tl.clamp(x, 0.0, 1.0)
}

def clampFP32Spelled (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = tl.minimum(tl.maximum(x, 0.0), 1.0)
}

/-- `tl.clamp` is the maximum-then-minimum composition. -/
example (X : RegionName) : (clampFP32 X).surfaceBody = (clampFP32Spelled X).surfaceBody := rfl

def clampBF16 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  x = tl.load(X)
  r = tl.clamp(x, 0.0, 1.0)
}

/-- A bf16 operand is widened and the result is fp32. -/
example (X : RegionName) :
    (clampBF16 X).surfaceBody[1]? = some (.assign .fp32 [] "r"
      (.alg (.minimumFloat .fp32 .nil
        (.withPrecision .fp32 .fp32 (.maximumFloat .fp32 .nil
          (.castFloat .bf16 .fp32 (.ref .bf16 [] "x")) (.constFloat .fp32 0.0)))
        (.constFloat .fp32 1.0)))) := rfl

/-- error: tl.clamp: Triton clamps floating values only; an integer operand needs a floating bound or .to(tl.float32) -/
#guard_msgs in
def clampInt (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X)
  r = tl.clamp(x, 0, 1)
}

def clampIntFloatBounds (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X)
  r = tl.clamp(x, 0, 1.0)
}

def clampIntFloatBoundsSpelled (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X)
  r = tl.minimum(tl.maximum(tl.cast(x, tl.float32), 0), 1.0)
}

/-- An integer operand beside a floating bound is converted to fp32. -/
example (X : RegionName) :
    (clampIntFloatBounds X).surfaceBody = (clampIntFloatBoundsSpelled X).surfaceBody := rfl

def absInt (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  x = tl.load(X)
  r = tl.abs(x)
}

/-- Integer absolute value is `math.absi`, which is not checked: the result
is an int32 result that wraps in every Triton configuration, so under
`triton R` the absolute value of -2^31 is -2^31. -/
example (X : RegionName) :
    (absInt X).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.intFit ⟨IntType.i32, FitKind.wraps⟩ (.where (.lt .int .nil (.ref .int [] "x") (.constInt 0))
        (.sub .int .nil (.constInt 0) (.ref .int [] "x")) (.ref .int [] "x"))))) := rfl

end VeriTile.Tests.ClampAndIntegerAbs
