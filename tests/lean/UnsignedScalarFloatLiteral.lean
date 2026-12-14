import VeriTile.Triton.DSL

/-! An unsigned scalar beside a Python float. In Triton 3.7.1
`tl.program_id`, `tl.num_programs`, the index of a `range` loop and copies of
these are int32 tensors: beside a Python float they are converted to fp32 and
the arithmetic is fp32. A `tl.static_range` index is a Python integer and its
product with a float is a Python double (`RangeIndexFloatLiteral.lean`). -/
namespace VeriTile.Tests.UnsignedScalarFloatLiteral
open VeriTile.Triton

def dyadic : ComputeKernel := triton {
  p = tl.program_id(0)
  r = p * 0.5
}

example : dyadic.surfaceBody[1]? = some (.assign .real [] "r"
    (.compute (.alg .fp32 (.mul .real .nil (.natToReal (.ref .nat [] "p")) (.const 0.5))))) := rfl

def nonDyadic : ComputeKernel := triton {
  p = tl.program_id(0)
  q = tl.num_programs(0)
  c = p
  r = p * 0.1
  s = q * 0.1
  t = c * 0.1
}

example : nonDyadic.surfaceBody[3]? = some (.assign .real [] "r"
    (.compute (.alg .fp32 (.mul .real .nil (.natToReal (.ref .nat [] "p")) (.const 0.1))))) := rfl
example : nonDyadic.surfaceBody[4]? = some (.assign .real [] "s"
    (.compute (.alg .fp32 (.mul .real .nil (.natToReal (.ref .nat [] "q")) (.const 0.1))))) := rfl
example : nonDyadic.surfaceBody[5]? = some (.assign .real [] "t"
    (.compute (.alg .fp32 (.mul .real .nil (.natToReal (.ref .nat [] "c")) (.const 0.1))))) := rfl

def converted : ComputeKernel := triton {
  p = tl.program_id(0)
  r = p.to(tl.float32) * 0.1
}

end VeriTile.Tests.UnsignedScalarFloatLiteral
