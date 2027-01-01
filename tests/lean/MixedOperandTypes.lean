import VeriTile.Triton.DSL

/-! Result types for operands of two different types. The Triton behaviour is
recorded in `experiments/floating_point/triton_source_facts/report.txt`. -/
namespace VeriTile.Tests.MixedOperandTypes
open VeriTile.Triton

def maxBF16FP16 (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *fp16) {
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

def intTimesFloat (X : RegionName) : ComputeKernel := triton (X : *i32) {
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  r = x * 1.5
}

/-- An integer tensor times a Python float is an fp32 product. -/
example (X : RegionName) :
    (intTimesFloat X).surfaceBody[2]? = some (.assign .real [4] "r"
      (.compute (.alg .fp32 (.mul .real .scalarR (.intToReal (.ref .int [4] "x")) (.const 1.5))))) := rfl

def intScalarTimesFloat (X : RegionName) : ComputeKernel := triton (X : *i32) {
  x = tl.load(X)
  r = x * 1.5
}

/-- A loaded integer scalar is a tensor too: the product is fp32. -/
example (X : RegionName) :
    (intScalarTimesFloat X).surfaceBody[1]? = some (.assign .real [] "r"
      (.compute (.alg .fp32 (.mul .real .nil (.intToReal (.ref .int [] "x")) (.const 1.5))))) := rfl

def whereTwoLiterals (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = tl.where(x > 0, 1.0, 0.0)
}

/-- `tl.where` on two Python floats builds an fp32 tensor. -/
example (X : RegionName) :
    (whereTwoLiterals X).surfaceBody[1]? = some (.assign .real [] "r"
      (.alg (.castFloat .fp32 .real (.withPrecision .fp32 .fp32
        (.where (.gt .real .nil (.ref .real [] "x") (.const 0))
          (.constFloat .fp32 1.0) (.constFloat .fp32 0.0)))))) := rfl

def whereTwoIntegers (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = tl.where(x > 0, 1, 0)
}

/-- `tl.where` on two Python integers builds an integer tensor. -/
example (X : RegionName) :
    (whereTwoIntegers X).surfaceBody[1]? = some (.assign .int [] "r"
      (.alg (.where (.gt .real .nil (.ref .real [] "x") (.const 0))
        (.constInt 1) (.constInt 0)))) := rfl

noncomputable def boolUpdate (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  x += (x > 0)
  tl.store(X, x)
}

noncomputable def boolUpdateWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  x = x + (x > 0)
  tl.store(X, x)
}

/-- An update with a Bool is the sum: the Bool counts as 0 or 1. -/
example (X : RegionName) : boolUpdate X = boolUpdateWritten X := rfl

noncomputable def computedBesideInteger (X I : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, I : *i32, A : i32 := a) {
  v = tl.load(I) * 0.5
  tl.store(X, v > A)
}

noncomputable def computedBesideIntegerWritten (X I : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, I : *i32, A : i32 := a) {
  v = tl.load(I) * 0.5
  tl.store(X, v > A.to(tl.float32))
}

/-- `tl.load(I) * 0.5` is an fp32 value, so the integer beside it in a comparison becomes one. -/
example (X I : RegionName) (a : Int) : computedBesideInteger X I a = computedBesideIntegerWritten X I a := rfl

noncomputable def chosenBesideInteger (X I : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, I : *i32, A : i32 := a) {
  v = tl.where(A > 0, 1.0, 0.0)
  tl.store(X, tl.where(A > 1, v, A))
}

noncomputable def chosenBesideIntegerWritten (X I : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, I : *i32, A : i32 := a) {
  v = tl.where(A > 0, 1.0, 0.0)
  tl.store(X, tl.where(A > 1, v, A.to(tl.float32)))
}

/-- So is a choice between two Python floats. -/
example (X I : RegionName) (a : Int) : chosenBesideInteger X I a = chosenBesideIntegerWritten X I a := rfl

noncomputable def namedFloatOther (L : RegionName) (r : ℝ) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  v = tl.load(L, mask=A > 0, other=r)
  tl.store(L, v)
}

noncomputable def namedFloatOtherWritten (L : RegionName) (r : ℝ) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  v = tl.load(L, mask=A > 0, other=tl.cast(r, tl.int64))
  tl.store(L, v)
}

/-- A named float in `other=` is an fp32 constant, converted to the element type. -/
example (L : RegionName) (r : ℝ) (a : Int) : namedFloatOther L r a = namedFloatOtherWritten L r a := rfl

noncomputable def namedFloatOtherBool (X T : RegionName) (r : ℝ) (a : Int) : ComputeKernel := triton (X : *fp32, T : *i1, A : i32 := a) {
  v = tl.load(T, mask=A > 0, other=r)
  tl.store(X, v)
}

noncomputable def namedFloatOtherBoolWritten (X T : RegionName) (r : ℝ) (a : Int) : ComputeKernel := triton (X : *fp32, T : *i1, A : i32 := a) {
  v = tl.load(T, mask=A > 0, other=tl.cast(r, tl.int8) != 0)
  tl.store(X, v)
}

/-- For an int1 element it becomes a byte that is compared with zero. -/
example (X T : RegionName) (r : ℝ) (a : Int) : namedFloatOtherBool X T r a = namedFloatOtherBoolWritten X T r a := rfl

noncomputable def infiniteBranch (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  x = tl.load(X)
  c = tl.where(x > 1, 1.0, float("inf"))
  tl.store(X, c * tl.load(I))
}

noncomputable def infiniteBranchWritten (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  x = tl.load(X)
  c = tl.where(x > 1, 1.0, -float("-inf"))
  tl.store(X, c * tl.load(I))
}

/-- An infinity may be a branch of a value that is used further. -/
example (X I : RegionName) : infiniteBranch X I = infiniteBranchWritten X I := rfl

/-- A comparison with an infinity reads it as a value. -/
noncomputable def belowInfinity (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  tl.store(X, x < float("inf"))
}

/-- The choice has the type of the sum, so a loop may carry it. -/
noncomputable def chosenInLoop (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  v = tl.where(tl.load(I) > 1, 1.0, 0.0)
  for i in range(0, 3):
      v += tl.load(I + i)
  tl.store(X, v)
}

end VeriTile.Tests.MixedOperandTypes
