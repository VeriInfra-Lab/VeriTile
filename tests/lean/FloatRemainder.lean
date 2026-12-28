import VeriTile.Triton.DSL

/-! fp32 `%`. Triton 3.7.1 lowers it to `div.rn.f32`, `cvt.rzi.f32.f32`,
`neg.f32`, `fma.rn.f32` ("fp32 `%`" in
`experiments/floating_point/triton_source_facts/report.txt`): the correctly
rounded quotient of `tl.div_rn`, not the `div.full.f32` of
`/`, is truncated toward zero and one fused operation follows. -/
namespace VeriTile.Tests.FloatRemainder
open VeriTile.Triton

/-- The remainder as the DSL writes it: the quotient `q` is truncated where it
is less than `2 ^ 63`, and is its own truncation elsewhere, being an integer, an
infinity or NaN. For an infinite divisor Triton selects the dividend. -/
def written (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X)
  y = tl.load(Y)
  r = tl.fma(-tl.where(tl.abs(y) > 3.4028234663852886e38, 0.0,
      tl.where(tl.abs(tl.div_rn(x, y)) < 9223372036854775808.0,
        tl.cast(tl.cast(tl.div_rn(x, y), tl.int64), tl.float32), tl.div_rn(x, y))),
    tl.where(tl.abs(y) > 3.4028234663852886e38, 1.0, y), x)
}

def remainder (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X)
  y = tl.load(Y)
  r = x % y
}

example (X Y : RegionName) : remainder X Y = written X Y := rfl

/-- A finite number written in the kernel needs no test for an infinite divisor. -/
def byLiteral (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = x % 3.0
}
def byLiteralWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = tl.fma(-tl.where(tl.abs(tl.div_rn(x, 3.0)) < 9223372036854775808.0,
      tl.cast(tl.cast(tl.div_rn(x, 3.0), tl.int64), tl.float32), tl.div_rn(x, 3.0)), 3.0, x)
}

example (X : RegionName) : byLiteral X = byLiteralWritten X := rfl

def narrowRemainder (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *fp16) {
  x = tl.load(X)
  y = tl.load(Y)
  r = x % y
}
def narrowWidened (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *fp16) {
  x = tl.load(X)
  y = tl.load(Y)
  r = tl.cast(x, tl.float32) % tl.cast(y, tl.float32)
}

/-- bf16 and fp16 operands are widened to fp32 and the result is fp32. -/
example (X Y : RegionName) : narrowRemainder X Y = narrowWidened X Y := rfl

/-- error: `%` is modeled for integers and for fp16, bf16 and fp32 values; convert this operand with .to(tl.float32) -/
#guard_msgs in
example (D : RegionName) : ComputeKernel := triton (D : *fp64) {
  d = tl.load(D)
  r = d % 2.0
}

def integerRemainder (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  r = i % 2
}

/-- Integer operands keep the integer remainder. -/
example (I : RegionName) :
    (integerRemainder I).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.tritonMod .int .nil (.ref .int [] "i") (.constInt 2)))) := rfl

def integerBesideFloat (I Y : RegionName) : ComputeKernel := triton (I : *i32, Y : *fp32) {
  i = tl.load(I)
  y = tl.load(Y)
  r = i % y
}
def integerConverted (I Y : RegionName) : ComputeKernel := triton (I : *i32, Y : *fp32) {
  i = tl.load(I)
  y = tl.load(Y)
  r = tl.cast(i, tl.float32) % y
}

/-- An integer beside a floating operand is converted to fp32. -/
example (I Y : RegionName) : integerBesideFloat I Y = integerConverted I Y := rfl

end VeriTile.Tests.FloatRemainder
