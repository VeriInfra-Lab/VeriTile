import VeriTile.Triton.DSL

/-! Keyword arguments of the atomics in Triton 3.7.1. Every atomic takes
`sem` (relaxed, acquire, release, acq_rel) and `scope` (gpu, cta, sys); every
one but `tl.atomic_cas` takes `mask`; any other keyword is rejected. `sem`
and `scope` order an atomic against other memory operations, which are not
modelled; the value it reads and writes is the same with or without them.

A masked `tl.atomic_xchg` exchanges the lanes where the mask holds. The value
it returns on the other lanes is read from shared memory those lanes never
wrote (`@mask st.shared` followed by an unconditional load in the generated
code), so it is not defined: the mask is accepted where the returned value is
discarded. -/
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

/-! ### `mask` on `tl.atomic_xchg` and `tl.atomic_cas` -/

def exchangedMasked (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x, mask=o < 4, sem="relaxed")
}

/-- The exchange carries the mask and discards the returned value. -/
example (A O : RegionName) : (exchangedMasked A O).surfaceBody[2]? = some
    (.atomicRMW .xchg .int [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.ref .int [8] "x")) none
      (.mask (.lt .nat .scalarR (.ref .nat [8] "o") (.constNat 4))) none) := rfl

/-- error: tl.atomic_xchg: with `mask`, the value Triton returns on a masked-off lane is not defined; use the call as a statement, or read the value where the mask holds -/
#guard_msgs in
def exchangedMaskedReturned (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  old = tl.atomic_xchg(O + o, x, mask=o < 4)
}

/-- error: tl.atomic_cas: Triton has no `mask` keyword on atomic_cas -/
#guard_msgs in
def casMasked (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_cas(O + o, x, x, mask=o < 4)
}

/-- error: tl.atomic_xchg: the keywords are `mask`, `sem` and `scope` -/
#guard_msgs in
def exchangedOther (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x, other=x)
}

end VeriTile.Tests.AtomicKeywordArguments
