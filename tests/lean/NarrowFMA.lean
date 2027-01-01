import VeriTile.Triton.DSL

/-! `tl.fma` on narrow operands. Triton 3.7.1 emits one fused operation at
the operands' common type (`fma.rn.bf16`, `fma.rn.f16`, or `fma.rn.f32` when
an operand is fp32), converting the others to it first. -/
namespace VeriTile.Tests.NarrowFMA
open VeriTile.Triton

def bf16FMA (X Y Z : RegionName) : ComputeKernel := triton (X : *bf16, Y : *bf16, Z : *bf16) {
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  r = tl.fma(x, y, z)
}

example (X Y Z : RegionName) :
    (bf16FMA X Y Z).surfaceBody[3]? = some (.assign .bf16 [] "r"
      (.fmaTyped .bf16 .nil .nil (.alg (.ref .bf16 [] "x")) (.alg (.ref .bf16 [] "y"))
        (.alg (.ref .bf16 [] "z")))) := rfl

def fp16FMA (X Y Z : RegionName) : ComputeKernel := triton (X : *fp16, Y : *fp16, Z : *fp16) {
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  r = tl.fma(x, y, z)
}

example (X Y Z : RegionName) :
    (fp16FMA X Y Z).surfaceBody[3]? = some (.assign .fp16 [] "r"
      (.fmaTyped .fp16 .nil .nil (.alg (.ref .fp16 [] "x")) (.alg (.ref .fp16 [] "y"))
        (.alg (.ref .fp16 [] "z")))) := rfl

def mixedNarrow (X Y Z : RegionName) : ComputeKernel :=
    triton (X : *bf16, Y : *fp16, Z : *bf16) {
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

def narrowWithFP32 (X Y Z : RegionName) : ComputeKernel :=
    triton (X : *bf16, Y : *bf16, Z : *fp32) {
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

def nestedFP32FMA (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = tl.fma(x, x, x) * 2.0
}

/-- A fused operation inside another expression is computed in a variable of its own first. -/
example (X : RegionName) : (nestedFP32FMA X).surfaceBody.drop 1 = [
    .assign .real [] "__held_value_0" (.fma .fp32 .nil .nil (.compute (.alg .fp32 (.ref .real [] "x")))
      (.compute (.alg .fp32 (.ref .real [] "x"))) (.compute (.alg .fp32 (.ref .real [] "x")))),
    .assign .real [] "r" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "__held_value_0") (.const 2.0))))] := rfl

def storedFP16FMA (X Y : RegionName) : ComputeKernel := triton (X : *fp16, Y : *fp32) {
  x = tl.load(X)
  tl.store(Y, tl.fma(x, x, x))
}

/-- So is one that is stored to another type. -/
example (X Y : RegionName) : (storedFP16FMA X Y).surfaceBody[1]? = some
    (.assign .fp16 [] "__held_value_0" (.fmaTyped .fp16 .nil .nil (.alg (.ref .fp16 [] "x"))
      (.alg (.ref .fp16 [] "x")) (.alg (.ref .fp16 [] "x")))) := rfl

def nestedRemainder (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = x % 3.0 + 1.0
}

example (X : RegionName) : (nestedRemainder X).surfaceBody.length = 3 := rfl

def integerFactors (I C X : RegionName) : ComputeKernel := triton (I : *i32, C : *i8, X : *fp32) {
  i = tl.load(I)
  c = tl.load(C)
  tl.store(X, tl.fma(i, c, 0.5))
}

def integerFactorsWritten (I C X : RegionName) : ComputeKernel := triton (I : *i32, C : *i8, X : *fp32) {
  i = tl.load(I)
  c = tl.load(C)
  tl.store(X, tl.fma(i.to(tl.float32), c.to(tl.float32), 0.5))
}

/-- Two integer factors take the type of the float added to their product. -/
example (I C X : RegionName) : integerFactors I C X = integerFactorsWritten I C X := rfl

def chosenFMA (X I : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32, I : *i32) {
  x = tl.load(X)
  tl.store(X, tl.fma(x, x, 1.0) if b else tl.load(I + 7))
}

/-- In a choice on a constexpr the operation is computed where its branch is chosen. -/
example (X I : RegionName) (b : Bool) : (chosenFMA X I b).surfaceBody.length = 2 := rfl

/-- A named Python float beside a tensor is an fp32 constant, as a written one is. -/
noncomputable def namedRemainder (X : RegionName) (r : ℝ) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = x % r
  z = r % x
}

example (X : RegionName) (r : ℝ) : (namedRemainder X r).surfaceBody.length = 3 := rfl

/--
error: `%` of the Python numbers `r` and `2` is not modeled: Python computes it on doubles, and a rounding error there can change the whole result. Give the kernel the result as a parameter
-/
#guard_msgs (error) in
noncomputable example (X : RegionName) (r : ℝ) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, r % 2)
}

/-- A materialized result composes as usual. -/
def materializedFP32FMA (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  r = tl.fma(x, x, x)
  s = r.to(tl.float16)
}

example (X : RegionName) : (materializedFP32FMA X).surfaceBody.length = 4 := rfl

end VeriTile.Tests.NarrowFMA
