import VeriTile.Triton

/-!
A comparison's result is Bool and carries no precision, so its operands carry
their own: Triton 3.7.1 compares the fp32 product `x * x`, not an unrounded
one. An integer beside a Python float or an fp32 value is converted to fp32
(`arith.sitofp`, then `arith.cmpf`, `arith.maxnumf` or `arith.select`).
-/

namespace VeriTile.Tests.ComparisonOperandPrecision

open VeriTile.Triton

def source (I X : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, X = tl.float32
  i = tl.load(I)
  x = tl.load(X)
  a = x * x < 2.5
  b = i < 2.5
  c = i < x
  d = tl.maximum(i, 2.5)
  e = tl.where(i > 0, i, 0.5)
}

example (I X : RegionName) : (source I X).surfaceBody[2]? = some (.assign .bool [] "a" (.alg
    (.lt .real .nil
      (.withPrecision .real .fp32 (.mul .real .nil (.ref .real [] "x") (.ref .real [] "x")))
      (.const 2.5)))) := rfl

example (I X : RegionName) : (source I X).surfaceBody[3]? = some (.assign .bool [] "b" (.alg
    (.lt .real .nil (.withPrecision .real .fp32 (.intToReal (.ref .int [] "i"))) (.const 2.5)))) := rfl

example (I X : RegionName) : (source I X).surfaceBody[4]? = some (.assign .bool [] "c" (.alg
    (.lt .real .nil (.withPrecision .real .fp32 (.intToReal (.ref .int [] "i")))
      (.ref .real [] "x")))) := rfl

example (I X : RegionName) : (source I X).surfaceBody[5]? = some (.assign .real [] "d" (.compute
    (.alg .fp32 (.maximumFloat .real .nil (.intToReal (.ref .int [] "i")) (.const 2.5))))) := rfl

example (I X : RegionName) : (source I X).surfaceBody[6]? = some (.assign .real [] "e" (.compute
    (.alg .fp32 (.where (.gt .int .nil (.ref .int [] "i") (.constInt 0))
      (.intToReal (.ref .int [] "i")) (.const 0.5))))) := rfl

def searched (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  offs = tl.arange(0, 4)
  v = tl.load(X + offs)
  a = tl.argmin(v * 0.1, axis=0)
}

/-- `tl.argmin` returns an index, which carries no precision either: it
searches the fp32 products. -/
example (X : RegionName) : (searched X).surfaceBody[2]? = some (.assign .nat [] "a" (.alg
    (.argMin ⟨0, by simp⟩ (.withPrecision .real .fp32
      (.mul .real .scalarR (.ref .real [4] "v") (.const 0.1)))))) := rfl

end VeriTile.Tests.ComparisonOperandPrecision
