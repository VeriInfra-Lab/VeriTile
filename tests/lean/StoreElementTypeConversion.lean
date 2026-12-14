import VeriTile.Triton.DSL

/-! `tl.store` converts the stored value to the element type of the pointer.
The Triton behaviour is recorded in
`experiments/floating_point/triton_source_facts/report.txt`. -/
namespace VeriTile.Tests.StoreElementTypeConversion
open VeriTile.Triton

def fp32IntoBF16 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.bfloat16
  x = tl.load(X)
  tl.store(Y, x)
}

/-- An fp32 value stored through a bf16 pointer is rounded to bf16. -/
example (X Y : RegionName) :
    (fp32IntoBF16 X Y).surfaceBody[1]? = some (.store .bf16 [] (.region (Region.cast Y) (.constNat 0))
      (.alg (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [] "x")))) .none) := rfl

def bf16IntoFP32 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.float32
  x = tl.load(X)
  tl.store(Y, x)
}

/-- A bf16 value stored through an fp32 pointer is widened. -/
example (X Y : RegionName) :
    (bf16IntoFP32 X Y).surfaceBody[1]? = some (.store .real [] (.region Y (.constNat 0))
      (.compute (.alg .fp32 (.castFloat .bf16 .real (.ref .bf16 [] "x")))) .none) := rfl

def bf16IntoFP16 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.float16
  x = tl.load(X)
  tl.store(Y, x)
}

/-- bf16 into fp16 goes through fp32, like the explicit cast. -/
example (X Y : RegionName) :
    (bf16IntoFP16 X Y).surfaceBody[1]? = some (.store .fp16 [] (.region (Region.cast Y) (.constNat 0))
      (.alg (.castFloat .bf16 .fp16 (.withPrecision .bf16 .fp32 (.ref .bf16 [] "x")))) .none) := rfl

def fp32IntoInt32 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.int32
  x = tl.load(X)
  tl.store(Y, x)
}

/-- An fp32 value stored through an int32 pointer is truncated. -/
example (X Y : RegionName) :
    (fp32IntoInt32 X Y).surfaceBody[1]? = some (.store .int [] (.region (Region.cast Y) (.constNat 0))
      (.alg (.floatToInt (some .fp32) .real 32 (.withPrecision .real .fp32 (.ref .real [] "x")))) .none) := rfl

def int32IntoFP32 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, Y = tl.float32
  x = tl.load(X)
  tl.store(Y, x)
}

/-- An int32 value stored through an fp32 pointer is converted to fp32. -/
example (X Y : RegionName) :
    (int32IntoFP32 X Y).surfaceBody[1]? = some (.store .real [] (.region Y (.constNat 0))
      (.compute (.alg .fp32 (.intToReal (.ref .int [] "x")))) .none) := rfl

def sameType (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.bfloat16
  x = tl.load(X)
  tl.store(Y, x)
}

/-- A value of the pointer's element type is stored unchanged. -/
example (X Y : RegionName) :
    (sameType X Y).surfaceBody[1]? = some (.store .bf16 [] (.region (Region.cast Y) (.constNat 0))
      (.alg (.ref .bf16 [] "x")) .none) := rfl

def boolIntoInt32 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.int32
  x = tl.load(X)
  tl.store(Y, x > 0)
}

/-- A Bool stored through an integer pointer is stored as 0 or 1. -/
example (X Y : RegionName) :
    (boolIntoInt32 X Y).surfaceBody[1]? = some (.store .int [] (.region (Region.cast Y) (.constNat 0))
      (.alg (.boolToInt (.gt .real .nil (.ref .real [] "x") (.const 0)))) .none) := rfl

def boolIntoFP32 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  x = tl.load(X)
  tl.store(Y, x > 0)
}

/-- A Bool stored through a floating pointer is stored as 1.0 or 0.0. -/
example (X Y : RegionName) :
    (boolIntoFP32 X Y).surfaceBody[1]? = some (.store .real [] (.region Y (.constNat 0))
      (.compute (.alg .fp32 (.castFloat .fp32 .real
        (.where (.gt .real .nil (.ref .real [] "x") (.const 0))
          (.constFloat .fp32 1.0) (.constFloat .fp32 0.0))))) .none) := rfl

def typedFP32IntoFP32 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.float32
  x = tl.load(X)
  tl.store(Y, tl.maximum(x, 0.0))
}

/-- An fp32 result of narrow operands lands on the carrier that loads from an
fp32 region read. -/
example (X Y : RegionName) :
    (typedFP32IntoFP32 X Y).surfaceBody[1]? = some (.store .real [] (.region Y (.constNat 0))
      (.compute (.alg .fp32 (.castFloat .fp32 .real
        (.maximumFloat .fp32 .nil
          (.castFloat .bf16 .fp32 (.ref .bf16 [] "x"))
          (.constFloat .fp32 0.0))))) .none) := rfl

def boolToUnsigned (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  m = (x > 0).to(tl.uint32)
}

/-- A Bool converted to an unsigned integer is the integer 0 or 1, not a Bool. -/
example (X : RegionName) :
    (boolToUnsigned X).surfaceBody[1]? = some (.assign .nat [] "m"
      (.alg (.castIntToNat (.boolToInt (.gt .real .nil (.ref .real [] "x") (.const 0)))))) := rfl

end VeriTile.Tests.StoreElementTypeConversion
