import VeriTile.Triton

/-!
Three Python-level forms as Triton 3.7.1 compiles them: the extremum of a
signed integer and an integer literal, the conditional expression, and
`return` inside a loop.
-/

namespace VeriTile.Tests.IntegerExtremumAndTernary

open VeriTile.Triton

def forms (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  o = tl.arange(0, 4)
  i = tl.load(I)
  x = tl.load(X + o)
  low = tl.minimum(i, 3)
  high = tl.maximum(0, i)
  chosen = (x if i > 0 else x * 2)
}

/-- The minimum of an int32 value and an integer literal is an integer. -/
example (X I : RegionName) : (forms X I).surfaceBody[3]? = some (.assign .int [] "low" (.alg
    (.where (.lt .int .nil (.ref .int [] "i") (.constInt 3)) (.ref .int [] "i") (.constInt 3)))) := rfl

example (X I : RegionName) : (forms X I).surfaceBody[4]? = some (.assign .int [] "high" (.alg
    (.where (.gt .int .nil (.constInt 0) (.ref .int [] "i")) (.constInt 0) (.ref .int [] "i")))) := rfl

/-- The product inside the conditional expression is an fp32 product. -/
example (X I : RegionName) : (forms X I).surfaceBody[5]? = some (.assign .real [4] "chosen"
    (.compute (.alg .fp32 (.ite (.gt .int .nil (.ref .int [] "i") (.constInt 0))
      (.ref .real [4] "x") (.mul .real .scalarR (.ref .real [4] "x") (.const 2)))))) := rfl

/-- error: `return` inside a `for` or `while` loop: Triton rejects this, unless a constexpr condition leaves the `return` out, which the DSL does not support -/
#guard_msgs (error) in
def returnInLoop (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  for j in range(4):
    if i > j:
      return
}

end VeriTile.Tests.IntegerExtremumAndTernary
