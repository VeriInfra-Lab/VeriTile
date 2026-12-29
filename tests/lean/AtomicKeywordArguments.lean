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

/-- error: tl.atomic_max: got an unexpected keyword argument 'cache_modifier' -/
#guard_msgs in
def cacheHint (A O : RegionName) : ComputeKernel := triton (A : *fp32, O : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_max(O + o, x, cache_modifier=".cg")
}

/-- error: tl.atomic_add: got an unexpected keyword argument 'dtype' -/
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

/-- The exchange carries the mask, names the returned value and records the
element type of its undefined lanes. -/
example (A O : RegionName) : (exchangedMaskedReturned A O).surfaceBody[3]? = some
    (.atomicRMW .xchg .int [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.ref .int [8] "x")) none
      (.mask (.ref .bool [8] "__atomic_mask_0")) (some "old") (some .i32)) := rfl

/-! The returned value on a masked-off lane is the state's unspecified value
at that lane's address, not a fixed number; on a lane where the mask holds it
is the value the cell held. -/

example (s : BlockState) (O : RegionName) (v : Tile .real []) :
    (rmwDispatch .xchg (.region (Region.cast O) (.constNat 5)) v none
        (fun _ => Bool.false) s).map (fun x => x.2.data PUnit.unit) =
      some (s.undef O 5) := by
  simp [rmwDispatch, foldAtomicRMWIndices, TileShape.allIndices, Op.signedLanes, Op.signedOffset?]

/-- error: tl.atomic_cas: got an unexpected keyword argument 'mask' -/
#guard_msgs in
def casMasked (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_cas(O + o, x, x, mask=o < 4)
}

/-! ### A mask that Triton knows when it compiles

Triton makes no tensor of a Python bool in the mask of an atomic. Only the float
versions of `tl.atomic_max` and `tl.atomic_min` at one address do. -/

/-- error: Triton rejects tl.atomic_add at a pointer to int32 with mask=True: the mask must be an int1 tensor -/
#guard_msgs in
def addMaskedByConstant (O : RegionName) : ComputeKernel := triton (O : *i32) {
  tl.atomic_add(O, 1, mask=True)
}

/-- error: Triton rejects tl.atomic_xchg at a pointer to int32 with mask=the Python bool `n < 2`: the mask must be an int1 tensor -/
#guard_msgs in
def exchangedMaskedByConstant (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i32) {
  tl.atomic_xchg(O, 1, mask=n < 2)
}

-- `or` stops at the operand that is known to be true and gives that operand.
/-- error: Triton rejects tl.atomic_add at a pointer to int32 with mask=True: the mask must be an int1 tensor -/
#guard_msgs in
def addMaskedByKnownOr (O : RegionName) (a : Int) : ComputeKernel := triton (O : *i32, A : i32 := a) {
  tl.atomic_add(O, 1, mask=A > 0 or True)
}

def maxMaskedByConstexpr (O : RegionName) (b : Bool) : ComputeKernel := triton (O : *fp32) {
  tl.atomic_max(O, 1.0, mask=b)
}

example (O : RegionName) (b : Bool) : (maxMaskedByConstexpr O b).surfaceBody = [
    .assign .bool [] "__atomic_mask_0" (.alg (.constBool b)),
    .atomicRMW .max .real [] (.region (Region.cast O) (.constNat 0)) (.alg (.const 1.0)) none
      (.mask (.ref .bool [] "__atomic_mask_0")) none] := rfl

-- After an assignment the mask is a tensor, which every atomic takes.
def addMaskedByVariable (O : RegionName) (b : Bool) : ComputeKernel := triton (O : *i32) {
  m = b
  tl.atomic_add(O, 1, mask=m)
}

def minMaskedByCondition (O : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (O : *fp64) {
  old = tl.atomic_min(O + n, 2.5, mask=n > 3 and not b)
  tl.store(O, old)
}

-- For every `n` Triton takes the mask: it is `False` or the tensor `A > 0`.
def maxMaskedByKnownAnd (O : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (O : *fp32, A : i32 := a) {
  tl.atomic_max(O, 1.0, mask=n > 3 and A > 0)
}

-- Triton rejects this kernel for `n > 3`, where the mask is `True`. There it has no
-- value: the required condition of the first branch is false.
def addMaskedByChoice (O : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (O : *i32, A : i32 := a) {
  c = A > 1
  tl.atomic_add(O, 1, mask=(True if n > 3 else c))
}

example (O : RegionName) (n : Nat) (a : Int) :
    ((addMaskedByChoice O n a).surfaceBody[2]?.map fun s =>
      match s with | .ifThenElse c rejected _ => some (c, rejected) | _ => none) =
    some (some (.gt .nat .nil (.constNat n) (.constNat 3),
      [.alg (.ifThen (.lt .nat .nil (.natRequire (.constBool Bool.false) (.constNat 1)) (.constNat 0)) [])])) := rfl

/-- error: Triton rejects tl.atomic_max at a pointer to fp32 with mask=the Python bool `b`: at a tensor of pointers the mask must be an int1 tensor -/
#guard_msgs in
def maxOfTensorMaskedByConstexpr (O : RegionName) (b : Bool) : ComputeKernel := triton (O : *fp32) {
  tl.atomic_max(O + tl.arange(0, 4), 1.0, mask=b)
}

/-- error: Triton rejects tl.atomic_max at a pointer to int32 with mask=the Python bool `b`: the mask must be an int1 tensor -/
#guard_msgs in
def integerMaxMaskedByConstexpr (O : RegionName) (b : Bool) : ComputeKernel := triton (O : *i32) {
  tl.atomic_max(O, 1, mask=b)
}

/-- error: Triton rejects tl.atomic_max at a pointer to fp32 with mask=the Python integer 1: the mask must be an int1 tensor -/
#guard_msgs in
def maxMaskedByInteger (O : RegionName) : ComputeKernel := triton (O : *fp32) {
  tl.atomic_max(O, 1.0, mask=1)
}

/-- error: tl.atomic_xchg: got an unexpected keyword argument 'other' -/
#guard_msgs in
def exchangedOther (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.atomic_xchg(O + o, x, other=x)
}

end VeriTile.Tests.AtomicKeywordArguments
