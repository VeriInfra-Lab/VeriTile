import VeriTile.Triton.DSL

/-! The index of a `range` loop beside a Python float. Triton 3.7.1 keeps a
`range` loop as a loop even over compile-time bounds, and its index is an
int32 tensor: `j * 0.1` converts `j` to fp32 and multiplies in fp32
(`sitofp`, then `mulf` with the fp32 constant). A `tl.static_range` loop is
unrolled, its index is a Python integer and `j * 0.1` is a Python double
product (`StaticRangePythonFloat.lean`; "loop index beside a Python float" in
`experiments/floating_point/triton_source_facts/report.txt`). -/
namespace VeriTile.Tests.RangeIndexFloatLiteral
open VeriTile.Triton

def tensorIndex (X : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X)
  for j in range(1, $(N)) {
    r = x * (j * 0.1)
    h = j * 0.5
  }
}

example (X : RegionName) (N : Nat) :
    (tensorIndex X N).surfaceBody[1]? = some (.forRangeDyn "j" (.constNat 1) (.constNat N) (.constNat 1)
      [.assign .real [] "r" (.compute (.alg .fp32
          (.mul .real .nil (.ref .real [] "x")
            (.mul .real .nil (.natToReal (.ref .nat [] "j")) (.const 0.1))))),
       .assign .real [] "h" (.compute (.alg .fp32
          (.mul .real .nil (.natToReal (.ref .nat [] "j")) (.const 0.5))))]) := rfl

end VeriTile.Tests.RangeIndexFloatLiteral
