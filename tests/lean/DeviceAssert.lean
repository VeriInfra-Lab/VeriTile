import VeriTile.Triton.DSL

/-! Triton 3.7.1 emits `tt.assert` for `tl.device_assert` with `debug=True`
only (offline sm_90 compile). The statement is a checked int32 result in a
register that nothing reads: it has no value when the condition is false on a
lane of the mask, and otherwise the kernel goes on. -/

open VeriTile.Triton

def asserted (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)
  a = tl.load(X + o)
  tl.device_assert(a > 0.0, "positive", mask=o < 2)
  tl.store(Y + o, a)
}

example (X Y : RegionName) : (asserted X Y).surfaceBody[2]? =
    some (.alg (.assign .int [4] "__assertion" (.intFit { ty := .i32 }
      (.where (.boolOr (.consSame .nil) (.gt .real .scalarR (.ref .real [4] "a") (.const 0.0))
          (.boolNot (.lt .nat .scalarR (.ref .nat [4] "o") (.constNat 2))))
        (.full [4] (.constInt 0)) (.full [4] (.constInt 2147483648)))))) := rfl

/-- The other statements are those of the kernel without the assertion. -/
def unasserted (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)
  a = tl.load(X + o)
  tl.store(Y + o, a)
}

example (X Y : RegionName) :
    (asserted X Y).surfaceBody.eraseIdx 2 = (unasserted X Y).surfaceBody := rfl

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
