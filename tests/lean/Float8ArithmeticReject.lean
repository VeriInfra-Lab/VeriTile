import VeriTile.Triton.DSL

/-! Triton 3.7.1 cannot compile arithmetic, negation, comparison of two values
or a sum on fp8 operands. The source language rejects them as well and accepts
the forms Triton compiles. The Triton behaviour is recorded in
`experiments/floating_point/triton_source_facts/report.txt`. -/
namespace VeriTile.Tests.Float8ArithmeticReject
open VeriTile.Triton

/-- error: `+` between fp8e5 and fp8e5 is not supported: the backend has no arithmetic on fp8e5; cast to a wider type. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def add (X : RegionName) : ComputeKernel := triton (X : *fp8e5) {
  x = tl.load(X)
  r = x + x
}

/-- error: `-` on fp8e4nv is not supported: the backend has no arithmetic on fp8e4nv; cast to a wider type. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def negate (X : RegionName) : ComputeKernel := triton (X : *fp8e4nv) {
  x = tl.load(X)
  r = -x
}

/-- error: `<` between fp8e5 and fp8e5 is not supported: the backend cannot compare fp8e5; cast to a wider type. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def compare (X : RegionName) : ComputeKernel := triton (X : *fp8e5) {
  x = tl.load(X)
  c = x < x
}

/-- error: tl.maximum: Triton cannot compile this operation on fp8 operands; widen them with .to(tl.float16) or .to(tl.float32) -/
#guard_msgs in
def maximum (X : RegionName) : ComputeKernel := triton (X : *fp8e5) {
  x = tl.load(X)
  r = tl.maximum(x, x)
}

/-- Widened operands are accepted. -/
def widened (X : RegionName) : ComputeKernel := triton (X : *fp8e5) {
  x = tl.load(X)
  r = x.to(tl.float16) * x.to(tl.float16)
}

/-- `tl.abs` and a maximum with a float literal are accepted, as in Triton. -/
def accepted (X : RegionName) : ComputeKernel := triton (X : *fp8e5) {
  x = tl.load(X)
  a = tl.abs(x)
  r = tl.maximum(x, 0.0)
}

end VeriTile.Tests.Float8ArithmeticReject
