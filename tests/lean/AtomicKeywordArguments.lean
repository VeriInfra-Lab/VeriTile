import VeriTile.Triton.DSL

/-! Keyword arguments of the atomics in Triton 3.7.1. Every atomic takes
`mask`, `sem` (relaxed, acquire, release, acq_rel) and `scope` (gpu, cta,
sys) and rejects any other keyword. `sem` and `scope` order an atomic against
other memory operations, which are not modelled; the value it reads and
writes is the same with or without them. -/
namespace VeriTile.Tests.AtomicKeywordArguments
open VeriTile.Triton

def plain (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x, mask=o < 4)
}

def ordered (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x, mask=o < 4, sem="relaxed", scope="cta")
}

example (A O : RegionName) : (ordered A O).surfaceBody = (plain A O).surfaceBody := rfl

def exchanged (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x)
}

def exchangedOrdered (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x, sem="acquire", scope="sys")
}

example (A O : RegionName) :
    (exchangedOrdered A O).surfaceBody = (exchanged A O).surfaceBody := rfl

#guard_msgs in
def maxOrdered (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_max(O + o, x, mask=o < 4, sem="release", scope="gpu")
}

/-- error: tl.atomic_add: memory order `seq_cst` is not supported; Triton rejects this -/
#guard_msgs in
def seqCst (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x, sem="seq_cst")
}

/-- error: tl.atomic_max: scope `block` is not supported; Triton rejects this -/
#guard_msgs in
def badScope (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_max(O + o, x, scope="block")
}

/-- error: tl.atomic_max: Triton rejects any keyword but `mask`, `sem` and `scope` -/
#guard_msgs in
def cacheHint (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_max(O + o, x, cache_modifier=".cg")
}

/-- error: tl.atomic_add: unknown kwarg `dtype`. Only `mask`, `sem` and `scope` are recognized; Triton rejects any other -/
#guard_msgs in
def addDType (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.float32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x, dtype=tl.float32)
}

end VeriTile.Tests.AtomicKeywordArguments
