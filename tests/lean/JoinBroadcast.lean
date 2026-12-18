import VeriTile.Triton.DSL

/-! Triton 3.7.1 `tl.join(a, b)` and `tl.interleave(a, b)` broadcast the two
operands to a common shape first (`semantic.join`). Compiled offline for
sm_90: `tl.join(v, s)` with `v : [4]` and scalar `s` is `[4, 2]`,
`tl.join(m, v)` with `m : [4, 4]` is `[4, 4, 2]`, and `tl.interleave(m, v)`
is `[4, 8]`. The scalar broadcast lowers like the explicit `tl.broadcast_to`;
the row case has no explicit spelling of the same rank, since Triton's
`tl.broadcast_to` rejects a rank change, so only its shapes are checked. -/
namespace VeriTile.Tests.JoinBroadcast
open VeriTile.Triton

def implicitScalar (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 4))
  s = tl.load(X)
  y = tl.join(v, s)
}

def explicitScalar (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 4))
  s = tl.load(X)
  y = tl.join(v, tl.broadcast_to(s, [4]))
}

example (X : RegionName) : (implicitScalar X).surfaceBody = (explicitScalar X).surfaceBody := rfl
example (X : RegionName) : ∃ e, (implicitScalar X).surfaceBody[2]? =
    some (.assign .real [4, 2] "y" e) := ⟨_, rfl⟩

def implicitRow (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  v = tl.load(X + r)
  y = tl.join(m, v)
  z = tl.interleave(m, v)
}

example (X : RegionName) : ∃ e f, (implicitRow X).surfaceBody.drop 3 =
    [.assign .real [4, 4, 2] "y" e, .assign .real [4, 8] "z" f] := ⟨_, _, rfl⟩

end VeriTile.Tests.JoinBroadcast
