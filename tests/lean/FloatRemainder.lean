import VeriTile.Triton.DSL

/-! fp32 `%`. Triton 3.7.1 lowers `arith.remf` on sm_90 to `div.rn.f32`,
`cvt.rzi.f32.f32`, `neg.f32`, `fma.rn.f32`, then `testp.infinite.f32` and a
`selp` that returns the dividend when the divisor is infinite ("fp32 `%`" in
`experiments/floating_point/triton_source_facts/report.txt`, and an offline
compile). Each kernel below is equal to that sequence written in source,
with the quotient `tl.div_rn`. The truncation goes through a 64-bit integer,
so a quotient outside that range has no value here, and the infinite-divisor
select is not modeled. -/
namespace VeriTile.Tests.FloatRemainder
open VeriTile.Triton

def remainder (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  x = tl.load(X)
  y = tl.load(Y)
  r = x % y
}

def remainderSteps (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  x = tl.load(X)
  y = tl.load(Y)
  r = tl.fma(-(tl.cast(tl.cast(tl.div_rn(x, y), tl.int64), tl.float32)), y, x)
}

example (X Y : RegionName) : remainder X Y = remainderSteps X Y := rfl

def literalDivisor (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = x % 3.0
}

def literalDivisorSteps (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  r = tl.fma(-(tl.cast(tl.cast(tl.div_rn(x, 3.0), tl.int64), tl.float32)), 3.0, x)
}

example (X : RegionName) : literalDivisor X = literalDivisorSteps X := rfl

def narrowRemainder (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.float16
  x = tl.load(X)
  y = tl.load(Y)
  r = x % y
}

/-- bf16 and fp16 operands are widened to fp32 and the result is fp32. -/
def narrowRemainderSteps (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.float16
  x = tl.load(X)
  y = tl.load(Y)
  r = tl.cast(x, tl.float32) % tl.cast(y, tl.float32)
}

example (X Y : RegionName) : narrowRemainder X Y = narrowRemainderSteps X Y := rfl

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
def integerBesideFloatSteps (I Y : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, Y = tl.float32
  i = tl.load(I)
  y = tl.load(Y)
  r = tl.cast(i, tl.float32) % y
}

example (I Y : RegionName) : integerBesideFloat I Y = integerBesideFloatSteps I Y := rfl

end VeriTile.Tests.FloatRemainder
