import VeriTile.Triton.DSL
import VeriTile.Triton.Semantics.Step

/-! Keyword arguments of the atomics in Triton 3.7.1. Every atomic takes
`sem` (relaxed, acquire, release, acq_rel) and `scope` (gpu, cta, sys); every
one but `tl.atomic_cas` takes `mask`; any other keyword is rejected. `sem`
and `scope` order an atomic against other memory operations, which are not
modelled; the value it reads and writes is the same with or without them.

A masked `tl.atomic_xchg` exchanges the lanes where the mask holds. The value
it returns on the other lanes is read from shared memory those lanes never
wrote (`@mask st.shared` followed by an unconditional load in the generated
code), so it is not defined: the statement draws it from the state's
unspecified-value oracle, as a masked load without `other` does. -/
namespace VeriTile.Tests.AtomicKeywordArguments
open VeriTile.Triton

def plain (A O : RegionName) : ComputeKernel := triton (A : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x, mask=o < 4)
}

def ordered (A O : RegionName) : ComputeKernel := triton (A : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x, mask=o < 4, sem="relaxed", scope="cta")
}

example (A O : RegionName) : (ordered A O).surfaceBody = (plain A O).surfaceBody := rfl

def exchanged (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x)
}

def exchangedOrdered (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x, sem="acquire", scope="sys")
}

example (A O : RegionName) :
    (exchangedOrdered A O).surfaceBody = (exchanged A O).surfaceBody := rfl

#guard_msgs in
def maxOrdered (A O : RegionName) : ComputeKernel := triton (A : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_max(O + o, x, mask=o < 4, sem="release", scope="gpu")
}

/-- error: tl.atomic_add: memory order `seq_cst` is not supported; Triton rejects this -/
#guard_msgs in
def seqCst (A O : RegionName) : ComputeKernel := triton (A : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x, sem="seq_cst")
}

/-- error: tl.atomic_max: scope `block` is not supported; Triton rejects this -/
#guard_msgs in
def badScope (A O : RegionName) : ComputeKernel := triton (A : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_max(O + o, x, scope="block")
}

/-- error: tl.atomic_max: the keywords are `mask`, `sem` and `scope` -/
#guard_msgs in
def cacheHint (A O : RegionName) : ComputeKernel := triton (A : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_max(O + o, x, cache_modifier=".cg")
}

/-- error: tl.atomic_add: unknown kwarg `dtype`. Only `mask`, `sem` and `scope` are recognized; Triton rejects any other -/
#guard_msgs in
def addDType (A O : RegionName) : ComputeKernel := triton (A : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_add(O + o, x, dtype=tl.float32)
}

/-! ### `mask` on `tl.atomic_xchg` and `tl.atomic_cas` -/

def exchangedMasked (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x, mask=o < 4, sem="relaxed")
}

/-- The mask is computed into a variable first; the exchange carries it and
discards the returned value. -/
example (A O : RegionName) : (exchangedMasked A O).surfaceBody[3]? = some
    (.atomicRMW .xchg .int [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.ref .int [8] "x")) none
      (.mask (.ref .bool [8] "__atomic_mask_0")) none) := rfl

def exchangedMaskedReturned (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  old = tl.atomic_xchg(O + o, x, mask=o < 4)
}

/-- The exchange carries the mask and names the returned value. -/
example (A O : RegionName) : (exchangedMaskedReturned A O).surfaceBody[3]? = some
    (.atomicRMW .xchg .int [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.ref .int [8] "x")) none
      (.mask (.ref .bool [8] "__atomic_mask_0")) (some "old")) := rfl

/-! The returned value on a masked-off lane is the state's unspecified value
at that lane's address, not a fixed number; on a lane where the mask holds it
is the value the cell held. -/

example (s : BlockState) (O : RegionName) (v : Tile .real []) :
    (rmwDispatch .xchg (.region (Region.cast O) (.constNat 5)) v none
        (fun _ => Bool.false) s).map (fun x => x.2.data PUnit.unit) =
      some (Ext.fin (s.undef O 5)) := by
  simp [rmwDispatch, foldAtomicRMWIndices, TileShape.allIndices,
    BlockState.paddingValue, BlockState.unspecifiedValue]

/-- error: tl.atomic_cas: Triton has no `mask` keyword on atomic_cas -/
#guard_msgs in
def casMasked (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_cas(O + o, x, x, mask=o < 4)
}

/-- error: tl.atomic_add: the mask is known when the kernel is compiled; an atomic takes a tensor, and Triton rejects this -/
#guard_msgs in
def addMaskedByConstant (O : RegionName) : ComputeKernel := triton (O : *i32) {
  tl.atomic_add(O, 1, mask=True)
}

/-- error: tl.atomic_xchg: the mask is known when the kernel is compiled; an atomic takes a tensor, and Triton rejects this -/
#guard_msgs in
def exchangedMaskedByConstant (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i32) {
  tl.atomic_xchg(O, 1, mask=n < 2)
}

-- `or` stops at the operand that is known to be true and gives that operand.
/-- error: tl.atomic_add: the mask is known when the kernel is compiled; an atomic takes a tensor, and Triton rejects this -/
#guard_msgs in
def addMaskedByKnownOr (O : RegionName) (a : Int) : ComputeKernel := triton (O : *i32, A : i32 := a) {
  tl.atomic_add(O, 1, mask=A > 0 or True)
}

/-- error: tl.atomic_xchg: the keywords are `mask`, `sem` and `scope` -/
#guard_msgs in
def exchangedOther (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x, other=x)
}

end VeriTile.Tests.AtomicKeywordArguments
