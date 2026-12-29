import VeriTile.Triton.DSL
import VeriTile.Triton.Float.EvalOpR

/-! Triton 3.7.1 `fp_downcast_rounding` (`language/semantic.py`, `cast`):
`"rtne"` or `"rtz"`, only on a narrowing floating conversion; a same-type cast
returns its operand. Compiled offline for sm_90: fp32 to fp16 is
`cvt.rz.f16.f32`, fp32 to bf16 `cvt.rz.bf16.f32`, and fp32 to float8e5
`cvt.rz.f16.f32` followed by the high byte. `"rtz"` from fp64, and to
float8e4nv, fails in Triton's backend; fp16 to fp32 or bf16 with the option
is a Triton error. -/
namespace VeriTile.Tests.RoundTowardZeroCast
open VeriTile.Triton

def towardZero (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 16))
  a = x.to(tl.float16, fp_downcast_rounding="rtz")
}

/-- `"rtz"` is its own conversion, not the round-to-nearest `castFloat`. -/
example (X : RegionName) :
    (towardZero X).surfaceBody[1]? = some (.assign .fp16 [16] "a"
      (.alg (.castFloatTowardZero .real .fp16
        (.withPrecision .real .fp32 (.ref .real [16] "x"))))) := rfl

def castForm (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 16))
  a = tl.cast(x, tl.float16, fp_downcast_rounding="rtz")
}

example (X : RegionName) : towardZero X = castForm X := rfl

def nearestEven (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 16))
  a = x.to(tl.bfloat16, fp_downcast_rounding="rtne")
  b = x.to(tl.float32, fp_downcast_rounding="rtz")
}

def plain (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 16))
  a = x.to(tl.bfloat16)
  b = x.to(tl.float32)
}

/-- `"rtne"` is the default rounding, and a same-type cast ignores the option. -/
example (X : RegionName) : nearestEven X = plain X := rfl

def towardZeroE5 (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 16))
  a = (x * 2.0).to(tl.float8e5, fp_downcast_rounding="rtz")
}

example (X : RegionName) :
    (towardZeroE5 X).surfaceBody[1]? = some (.assign .f8e5 [16] "a"
      (.alg (.castFloatTowardZero .real .f8e5
        (.withPrecision .real .fp32 (.mul .real .scalarR (.ref .real [16] "x") (.const 2.0)))))) :=
  rfl

def fromLoad (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 16)
  a = tl.load(X + o).to(tl.float16, fp_downcast_rounding="rtz")
  b = tl.load(X + o, mask=o < 8, other=0.0).to(tl.bfloat16, fp_downcast_rounding="rtz")
}

def fromParenthesizedLoad (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 16)
  a = (tl.load(X + o)).to(tl.float16, fp_downcast_rounding="rtz")
  b = (tl.load(X + o, mask=o < 8, other=0.0)).to(tl.bfloat16, fp_downcast_rounding="rtz")
}

/-- The option also applies directly to a load, with or without a mask. -/
example (X : RegionName) : fromLoad X = fromParenthesizedLoad X := rfl

example (X : RegionName) :
    (fromLoad X).surfaceBody[1]? = some (.assign .fp16 [16] "a"
      (.alg (.castFloatTowardZero .real .fp16
        (.withPrecision .real .fp32
          (.load .real (MemAccess.region X (.ref .nat [16] "o")) .none))))) := rfl

/-- The rounding model rounds an `"rtz"` conversion with `roundTowardZero`. -/
example (R : RoundingModel) (a : Op FloatDType.real.toTileDType [16]) (s : BlockState) :
    evalOpR R (.castFloatTowardZero .real .fp16 a) s = (do
      let va ← evalOpR R a s
      some ⟨fun i => R.castTowardZero .real .fp16 (va.data i)⟩) :=
  evalOpR_castFloatTowardZero R .real .fp16 a s

/-- error: the cast of fp64 to fp32 is not supported: the backend cannot round this cast toward zero. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def fromFP64 (X : RegionName) : ComputeKernel := triton (X : *fp64) {
  x = tl.load(X + tl.arange(0, 16))
  a = x.to(tl.float32, fp_downcast_rounding="rtz")
}

/-- error: the cast of fp32 to fp8e4nv is not supported: the backend cannot round this cast toward zero. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def toE4 (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 16))
  a = x.to(tl.float8e4nv, fp_downcast_rounding="rtz")
}

/-- error: Triton rejects the cast of fp16 to fp32: a rounding mode needs a cast to a narrower float -/
#guard_msgs in
def widening (X : RegionName) : ComputeKernel := triton (X : *fp16) {
  x = tl.load(X + tl.arange(0, 16))
  a = x.to(tl.float32, fp_downcast_rounding="rtne")
}

/-- error: Triton rejects the cast of fp16 to bf16: a rounding mode needs a cast to a narrower float -/
#guard_msgs in
def sameWidth (X : RegionName) : ComputeKernel := triton (X : *fp16) {
  x = tl.load(X + tl.arange(0, 16))
  a = x.to(tl.bfloat16, fp_downcast_rounding="rtz")
}

/-- error: Triton rejects `.to`: there is no rounding mode "rd" -/
#guard_msgs in
def otherMode (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 16))
  a = x.to(tl.float16, fp_downcast_rounding="rd")
}

/-! A load in place is converted from the element type of its pointer. -/

def loadInPlace (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  a = tl.load(X).to(tl.float16, fp_downcast_rounding="rtz")
}
example (X : RegionName) : (loadInPlace X).surfaceBody = (triton (X : *fp32) {
    a = tl.cast(tl.load(X), tl.float16, fp_downcast_rounding="rtz")
  }).surfaceBody := rfl

/-- error: the cast of fp64 to fp32 is not supported: the backend cannot round this cast toward zero. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def doubleInPlace (D X : RegionName) : ComputeKernel := triton (D : *fp64, X : *fp32) {
  tl.store(X, tl.load(D).to(tl.float32, fp_downcast_rounding="rtz"))
}

/-- error: the cast of fp64 to fp16 is not supported: the backend cannot round this cast toward zero. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def doubleToHalfInPlace (D H : RegionName) : ComputeKernel := triton (D : *fp64, H : *fp16) {
  h = tl.load(D).to(tl.float16, fp_downcast_rounding="rtz")
}

/-- error: Triton rejects the cast of fp16 to fp32: a rounding mode needs a cast to a narrower float -/
#guard_msgs in
def halfInPlace (H X : RegionName) : ComputeKernel := triton (H : *fp16, X : *fp32) {
  tl.store(X, tl.load(H).to(tl.float32, fp_downcast_rounding="rtz"))
}

/-- error: Triton rejects the cast of int32 to fp32: a rounding mode needs a cast to a narrower float -/
#guard_msgs in
def integerInPlace (I X : RegionName) : ComputeKernel := triton (I : *i32, X : *fp32) {
  tl.store(X, tl.load(I).to(tl.float32, fp_downcast_rounding="rtz"))
}

end VeriTile.Tests.RoundTowardZeroCast
