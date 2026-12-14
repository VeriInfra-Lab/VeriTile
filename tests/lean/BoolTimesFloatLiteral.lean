import VeriTile.Triton

/-!
A Python float beside a Bool tensor is an fp32 constant in Triton 3.7.1 and the
product is fp32. The DSL must compute `mask * 0.1` in fp32, not as an exact
real number.
-/

namespace VeriTile.Tests.BoolTimesFloatLiteral

open VeriTile.Triton

def source : ComputeKernel := triton {
  pid = tl.program_id(0)
  a = (pid > 1) * 0.1
  b = -0.1 * (pid > 1)
}

/-- The mask is converted to fp32 and multiplied, as Triton does (`uitofp`,
`mulf`); the product is not a selection. -/
example : source.surfaceBody[1]? = some (.assign .real [] "a" (.compute (.alg .fp32
    (.mul .real .nil (.intToReal (.boolToInt (.gt .nat .nil (.ref .nat [] "pid") (.constNat 1))))
      (.const 0.1))))) := rfl

example : source.surfaceBody[2]? = some (.assign .real [] "b" (.compute (.alg .fp32
    (.mul .real .nil (.const (-0.1))
      (.intToReal (.boolToInt (.gt .nat .nil (.ref .nat [] "pid") (.constNat 1)))))))) := rfl

def integerProduct : ComputeKernel := triton {
  pid = tl.program_id(0)
  c = (pid > 1) * 2
}

/-- A Bool tensor times a Python integer is an integer tensor (int32 in Triton). -/
example : integerProduct.surfaceBody[1]? = some (.assign .int [] "c" (.alg
    (.where (.gt .nat .nil (.ref .nat [] "pid") (.constNat 1)) (.constInt 2) (.constInt 0)))) := rfl

end VeriTile.Tests.BoolTimesFloatLiteral
