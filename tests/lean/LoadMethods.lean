import VeriTile.Triton.DSL

/-! Forms Triton 3.7.1 compiles that stand on the result of a call: a method of
a loaded value, a variable that holds the tuple of a random function, and a
layout hint on a pointer argument or with one value for each axis. Each is the
kernel written with a variable in between. -/
namespace VeriTile.Tests.LoadMethods
open VeriTile.Triton

def reshapeLoad (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X + tl.arange(0, 8)).reshape(2, 4)
}
def reshapeCall (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.reshape(tl.load(X + tl.arange(0, 8)), [2, 4])
}
example : reshapeLoad = reshapeCall := rfl

def sumLoad (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.program_id(0) > 0
  y = tl.load(X + tl.arange(0, 8), mask=m, other=0.0).sum(0)
  tl.store(X, y)
}
def sumCall (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.program_id(0) > 0
  y = tl.sum(tl.load(X + tl.arange(0, 8), mask=m, other=0.0), 0)
  tl.store(X, y)
}
example : sumLoad = sumCall := rfl

/-- The type of a load is still read after it. -/
def convertThenSum (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  y = tl.load(H + tl.arange(0, 8)).to(tl.float32).sum(0)
  tl.store(X, y)
}

def randomTuple (X : RegionName) (seed : Int) : ComputeKernel := triton (X : *fp32, s : i32 := seed) {
  o = tl.arange(0, 8)
  t = tl.rand4x(s, o)
  tl.store(X + o, t[0] + t[-1])
}
def normalTuple (X : RegionName) (seed : Int) : ComputeKernel := triton (X : *fp32, s : i32 := seed) {
  o = tl.arange(0, 8)
  t = tl.randn4x(s, o, n_rounds=6)
  a, b, c, d = t
  tl.store(X + o, a + d)
}
def wordTuples (U : RegionName) (seed : Int) : ComputeKernel := triton (U : *u32, s : i32 := seed) {
  o = tl.arange(0, 8)
  w = o.to(tl.uint32)
  t = tl.randint4x(s, o)
  v = tl.philox(s, w, w, w, w)
  z = tl.philox_impl(w, w, w, w, w, w)
  tl.store(U + o, t[0] ^ v[3] ^ z[2])
}
def normalPair (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  t = tl.pair_uniform_to_normal(tl.load(X), tl.load(X + 1))
  tl.store(X, t[1])
}

/-- error: Triton rejects (fp32, fp32) indexed by the Python integer 2: the tuple has no such part -/
#guard_msgs in
def pastThePair (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  t = tl.pair_uniform_to_normal(tl.load(X), tl.load(X + 1))
  tl.store(X, t[2])
}

def hintedPointer (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(tl.multiple_of(X, 8), 1.0)
}
def plainPointer (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(tl.multiple_of(X + 0, [8]), 1.0)
}
example : hintedPointer = plainPointer := rfl

def assignedHint (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.multiple_of(X, 8)
  tl.store(p + 1, tl.load(p))
}

def hintForEachAxis (X : RegionName) (N : Nat) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 8))
  y = tl.multiple_of(x[:, None], [2, N])
  z = tl.max_contiguous(y, (2, 4))
  w = tl.max_constancy(z, (N, 1))
  v = tl.max_contiguous(x, (2,))
  u = tl.multiple_of(x, values=8)
}

/-- error: tl.multiple_of: 2 alignment values for a tensor of rank 1; Triton rejects this -/
#guard_msgs in
def tooManyValues (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.multiple_of(tl.load(X + tl.arange(0, 8)), [2, 2])
}

/-- error: tl.multiple_of: 0 alignment values for a tensor of rank 0; Triton rejects this -/
#guard_msgs in
def noValue (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.multiple_of(tl.load(X), [])
}

/-- error: tl.max_contiguous: one contiguity value for a tensor of rank 0; Triton rejects this -/
#guard_msgs in
def contiguousPointer (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.max_contiguous(X, 8)
}

end VeriTile.Tests.LoadMethods
