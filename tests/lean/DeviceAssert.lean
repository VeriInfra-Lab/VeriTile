import VeriTile.Triton.DSL

/-! With the default `debug=False`, Triton 3.7.1 removes `tl.device_assert`
(no `tt.assert` in TTIR, no trap in PTX; offline sm_90 compile). The DSL
models that default, so the statement has the effect of `tl.static_assert`:
none. -/

open VeriTile.Triton

def asserted (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)
  a = tl.load(X + o)
  tl.device_assert(a > 0.0, "positive", mask=o < 2)
  tl.store(Y + o, a)
}

/-- The assertion changes no value. -/
def unasserted (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)
  a = tl.load(X + o)
  tl.static_assert(True, "positive")
  tl.store(Y + o, a)
}

example (X Y : RegionName) : asserted X Y = unasserted X Y := rfl

/-- error: tl.static_assert: `a` has no value when the kernel is compiled; Triton rejects this -/
#guard_msgs in
def staticallyAsserted (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  a = tl.load(X)
  tl.static_assert(a > 0.0, "positive")
}

def bare (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  a = tl.load(X + tl.arange(0, 4))
  tl.device_assert(a == a)
}
