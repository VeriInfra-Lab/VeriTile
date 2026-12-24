import VeriTile.Triton

/-!
A uint32 value stays uint32 through every operation that keeps its element
type: indexing, `tl.abs`, `tl.flip`, `tl.trans`, `tl.expand_dims`,
`tl.zeros_like`. Arithmetic on the result is checked against uint32, as on
the value itself. An index (`tl.argmax`), a comparison and a conversion to another type
are not uint32.
-/

namespace VeriTile.Tests.Unsigned32ThroughViews

open VeriTile.Triton

def views (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U + tl.arange(0, 4))
  column = u[:, None]
  a = column + 1
  flipped = tl.flip(u, 0)
  b = flipped + 1
  index = tl.argmax(u, axis=0)
  c = index + 1
  wide = u.to(tl.uint64)
  d = wide + 1
}

example (U : RegionName) : (views U).surfaceBody[2]? = some (.assign .nat [4, 1] "a" (.alg
    (.natFit IntType.u32 (.add .nat .scalarR (.ref .nat [4, 1] "column") (.constNat 1))))) := rfl

example (U : RegionName) : (views U).surfaceBody[4]? = some (.assign .nat [4] "b" (.alg
    (.natFit IntType.u32 (.add .nat .scalarR (.ref .nat [4] "flipped") (.constNat 1))))) := rfl

/-- The index of the maximum is int32, not uint32: the check is at int32. -/
example (U : RegionName) : (views U).surfaceBody[6]? = some (.assign .int [] "c" (.alg
    (.intFit IntType.i32 (.add .int .nil (.castNatToInt (.ref .nat [] "index")) (.castNatToInt (.constNat 1)))))) := rfl

end VeriTile.Tests.Unsigned32ThroughViews
