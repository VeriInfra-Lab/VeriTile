import VeriTile.Triton.DSL

/-! Cache and volatility hints of `tl.load` and `tl.store`. Triton 3.7.1 accepts
`""`, `.ca`, `.cg`, `.cv` on a load and `""`, `.wb`, `.cg`, `.cs`, `.wt` on a
store, an empty eviction policy, and `volatile` on a load. The hints do not
change the lowered statements. -/
namespace VeriTile.Tests.MemoryCacheHints
open VeriTile.Triton

def plain (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def hinted (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o, cache_modifier=".ca", eviction_policy="", volatile=True)
  tl.store(O + o, x, cache_modifier=".wt", eviction_policy="")
}

theorem hints_have_no_meaning (A O : RegionName) :
    (hinted A O).surfaceBody = (plain A O).surfaceBody := rfl

/-- error: tl.load: cache modifier `.wb` is not supported; Triton rejects this -/
#guard_msgs in
def storeModifierOnLoad (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  x = tl.load(A, cache_modifier=".wb")
}

/-- error: tl.store: cache modifier `.ca` is not supported; Triton rejects this -/
#guard_msgs in
def loadModifierOnStore (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  x = tl.load(A)
  tl.store(A, x, cache_modifier=".ca")
}

/-- error: tl.load: eviction policy `zz` is not supported; Triton rejects this -/
#guard_msgs in
def unknownLoadPolicy (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  x = tl.load(A, eviction_policy="zz")
}

/-- error: tl.store: `volatile` is only valid on tl.load -/
#guard_msgs in
def volatileStore (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  x = tl.load(A)
  tl.store(A, x, volatile=True)
}

end VeriTile.Tests.MemoryCacheHints
