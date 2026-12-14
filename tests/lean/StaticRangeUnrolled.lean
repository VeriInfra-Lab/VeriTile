import VeriTile.Triton

/-!
Triton 3.7.1 unrolls `tl.static_range`. A variable may change type between
iterations, and a variable first assigned in the body, like the index, is
defined after the loop. The DSL expands the iterations one after another in
those cases and keeps a loop otherwise.
-/

namespace VeriTile.Tests.StaticRangeUnrolled

open VeriTile.Triton

/-- An int32 value becomes fp32 in the first iteration. -/
def typeChange (X I O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32, O = tl.float32
  x = tl.load(X)
  a = tl.load(I)
  for j in tl.static_range(2) { a = a * x }
  tl.store(O, a)
}

/-- Iteration 0 converts the integer; iteration 1 multiplies two fp32 values. -/
example (X I O : RegionName) : (typeChange X I O).surfaceBody[3]? = some (.assign .real [] "a"
    (.compute (.alg .fp32 (.mul .real .nil (.intToReal (.ref .int [] "a")) (.ref .real [] "x"))))) := rfl

example (X I O : RegionName) : (typeChange X I O).surfaceBody[5]? = some (.assign .real [] "a"
    (.compute (.alg .fp32 (.mul .real .nil (.ref .real [] "a") (.ref .real [] "x"))))) := rfl

/-- A variable first assigned in the body is read after the loop. -/
def definedAfter (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  x = tl.load(X)
  for j in tl.static_range(2) { a = x + j }
  tl.store(O, a)
}

example (X O : RegionName) : (definedAfter X O).surfaceBody[4]? = some (.assign .real [] "a"
    (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "x") (.const 1))))) := rfl

/-- A loop whose variables keep their types stays a loop. -/
def stable (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  x = tl.load(X)
  a = x
  for j in tl.static_range(3) { a = a * x }
  tl.store(O, a)
}

example (X O : RegionName) : (stable X O).surfaceBody[2]? = some (.forLoop "j" 3
    [.assign .real [] "a" (.compute (.alg .fp32 (.mul .real .nil (.ref .real [] "a") (.ref .real [] "x"))))]) := rfl

end VeriTile.Tests.StaticRangeUnrolled
