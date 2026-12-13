import VeriTile.Triton.DSL

/-! An unsigned scalar register beside a Python float. In Triton 3.7.1 a
`tl.static_range` index is a Python integer (double arithmetic), while
`tl.program_id` is a tensor (fp32 arithmetic). Apart from the index of a
`range` loop (`RangeIndexFloatLiteral.lean`) the DSL cannot tell them apart,
so it accepts only literals for which both readings agree. -/
namespace VeriTile.Tests.UnsignedScalarFloatLiteral
open VeriTile.Triton

def dyadic : ComputeKernel := triton {
  p = tl.program_id(0)
  r = p * 0.5
}

example : dyadic.surfaceBody[1]? = some (.assign .real [] "r"
    (.alg (.mul .real .nil (.natToReal (.ref .nat [] "p")) (.const 0.5)))) := rfl

/--
error: arithmetic: an unsigned scalar beside a non-dyadic Python float is double arithmetic in Triton when the scalar is a Python integer (a constant, a tl.static_range index) and fp32 arithmetic when it is a tensor; convert it explicitly with .to(tl.float32) or .to(tl.float64)
-/
#guard_msgs in
def nonDyadic : ComputeKernel := triton {
  p = tl.program_id(0)
  r = p * 0.1
}

def converted : ComputeKernel := triton {
  p = tl.program_id(0)
  r = p.to(tl.float32) * 0.1
}

end VeriTile.Tests.UnsignedScalarFloatLiteral
