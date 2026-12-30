import VeriTile.Triton.DSL

/-! `tl.floor` and `tl.ceil` on fp32. Triton 3.7.1 emits
`cvt.rmi.ftz.f32.f32` and `cvt.rpi.ftz.f32.f32` ("floor and ceil" in
`experiments/floating_point/triton_source_facts/report.txt`): exact rounding,
with a subnormal input flushed to zero first. With `t` the value truncated
toward zero, the floor is `t - 1` when `x < t` and `x` is at most `-2^-126`
(not subnormal), else `t`. The truncation goes through int64; a float that int64
does not hold is its own floor. -/
namespace VeriTile.Tests.FloorAndCeil
open VeriTile.Triton

/-- `e` where int64 holds `x`, and `x` elsewhere. -/
abbrev held (x e : Op .real []) : Op .real [] :=
  .where (.lt .real .nil (.absFloat .real x) (.const 9223372036854775808.0)) e x

def floor (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = tl.floor(x)
}

example (X : RegionName) :
    (floor X).surfaceBody[1]? = some (.assign .real [] "r"
      (.compute (.alg .fp32 (held (.ref .real [] "x") (.where
        (.lt .real .nil (.ref .real [] "x")
          (.intToReal (.floatToInt (some .fp32) .real 64 (.ref .real [] "x"))))
        (.where (.le .real .nil (.ref .real [] "x") (.castFloat .fp32 .real (.constFloat .fp32 (-1.1754943508222875e-38))))
          (.sub .real .nil (.intToReal (.floatToInt (some .fp32) .real 64 (.ref .real [] "x"))) (.const 1.0))
          (.intToReal (.floatToInt (some .fp32) .real 64 (.ref .real [] "x"))))
        (.intToReal (.floatToInt (some .fp32) .real 64 (.ref .real [] "x")))))))) := rfl

def ceil (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = tl.ceil(x)
}

example (X : RegionName) :
    (ceil X).surfaceBody[1]? = some (.assign .real [] "r"
      (.compute (.alg .fp32 (held (.ref .real [] "x") (.where
        (.gt .real .nil (.ref .real [] "x")
          (.intToReal (.floatToInt (some .fp32) .real 64 (.ref .real [] "x"))))
        (.where (.ge .real .nil (.ref .real [] "x") (.castFloat .fp32 .real (.constFloat .fp32 1.1754943508222875e-38)))
          (.add .real .nil (.intToReal (.floatToInt (some .fp32) .real 64 (.ref .real [] "x"))) (.const 1.0))
          (.intToReal (.floatToInt (some .fp32) .real 64 (.ref .real [] "x"))))
        (.intToReal (.floatToInt (some .fp32) .real 64 (.ref .real [] "x")))))))) := rfl

/-- error: Triton rejects tl.math.floor on bf16: it needs fp32 or fp64 -/
#guard_msgs in
def narrowFloor (X : RegionName) : ComputeKernel := triton (X : *bf16) {
  x = tl.load(X)
  r = tl.floor(x)
}

/-- On fp64 the floor has no flush to zero: `t - 1` when `x < t`, else `t`. -/
def wideFloor (X : RegionName) : ComputeKernel := triton (X : *fp64) {
  x = tl.load(X)
  r = tl.floor(x)
  c = tl.ceil(x)
}

example (X : RegionName) : ∃ x a b c, (wideFloor X).surfaceBody[1]? = some (.assign .real [] "r"
    (.compute (.alg .fp64 (held x (.where (.lt .real .nil a b) c b))))) := ⟨_, _, _, _, rfl⟩

end VeriTile.Tests.FloorAndCeil
