import VeriTile.Triton

/-!
`v += e` is `v = v + e` in Triton 3.7.1 for every type of `v`. These are the
types whose updates had their own expansion and differed from the expression.
-/

namespace VeriTile.Tests.VariableUpdates

open VeriTile.Triton

def updates (H U : RegionName) : ComputeKernel := triton {
  tl.region H = tl.bfloat16, U = tl.uint8
  pid = tl.program_id(0)
  h = tl.load(H)
  u = tl.load(U)
  n = pid
  n += 1
  m = pid
  m /= 2
  g = h
  g += 1
  b = u
  b += 1.5
  f = u + 1.5
}

/-- An integer literal keeps a natural variable an integer, and the int32
sum is checked. -/
example (H U : RegionName) : (updates H U).surfaceBody[4]? = some (.assign .int [] "n" (.alg
    (.intFit IntType.i32 (.add .int .nil (.castNatToInt (.ref .nat [] "n")) (.castNatToInt (.constNat 1)))))) := rfl

/-- `/=` on an integer is the true division, computed in fp32. -/
example (H U : RegionName) : (updates H U).surfaceBody[6]? = some (.assign .real [] "m"
    (.compute (.alg .fp32 (.div .real .nil (.natToReal (.ref .nat [] "m"))
      (.castFloat .real .real (.const 2)))))) := rfl

/-- A Python integer beside a bf16 variable is bf16, and the sum is bf16. -/
example (H U : RegionName) : (updates H U).surfaceBody[8]? = some (.assign .bf16 [] "g" (.alg
    (.add .bf16 .nil (.ref .bf16 [] "g") (.constFloat .bf16 1)))) := rfl

/-- A uint8 variable beside a Python float is converted to fp32. -/
example (H U : RegionName) : (updates H U).surfaceBody[10]? = some (.assign .real [] "b"
    (.compute (.alg .fp32 (.add .real .nil (.natToReal (.ref .nat [] "b")) (.const 1.5))))) := rfl

/-- The same in an expression: a value of an unsigned type is a tensor. -/
example (H U : RegionName) : (updates H U).surfaceBody[11]? = some (.assign .real [] "f"
    (.compute (.alg .fp32 (.add .real .nil (.natToReal (.ref .nat [] "u")) (.const 1.5))))) := rfl

end VeriTile.Tests.VariableUpdates
