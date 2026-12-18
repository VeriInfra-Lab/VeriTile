import VeriTile.Triton.DSL

/-! Triton 3.7.1 binds each tensor member with `_tensor_member_fn`, so
`x.f(args)` is `tl.f(x, args)`. Each method spelling below lowers exactly as
its function form. Offline sm_90 compiles with Triton 3.7.1 accept every
method form here. -/

open VeriTile.Triton

def reshapeMethods (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  m = tl.load(X + tl.arange(0, 16))
  a = m.reshape(2, 8)
  b = m.reshape((2, 8))
  c = m.reshape([2, 8])
  d = m.reshape(16)
}

def reshapeFunctions (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  m = tl.load(X + tl.arange(0, 16))
  a = tl.reshape(m, 2, 8)
  b = tl.reshape(m, (2, 8))
  c = tl.reshape(m, [2, 8])
  d = tl.reshape(m, 16)
}

example (X : RegionName) : reshapeMethods X = reshapeFunctions X := rfl

def reductionMethods (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  s = a.sum(axis=1)
  m = a.max(axis=0)
  t = a.trans()
  e = a.exp().sum(axis=1)
  r = (a * 2.0).sum(axis=1)
  u = a[:, None, :].sum(axis=1)
}

def reductionFunctions (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  s = tl.sum(a, axis=1)
  m = tl.max(a, axis=0)
  t = tl.trans(a)
  e = tl.sum(tl.exp(a), axis=1)
  r = tl.sum((a * 2.0), axis=1)
  u = tl.sum(a[:, None, :], axis=1)
}

example (X : RegionName) : reductionMethods X = reductionFunctions X := rfl

def logicalMethods (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  p = a > 0.0
  q = a < 1.0
  r = p.logical_and(q)
  s = (a > 2.0).logical_or(q)
}

/--
error: tl.logical_and: Triton 3.7.1 has no function tl.logical_and; write a.logical_and(b), or a & b on Bool tensors
-/
#guard_msgs in
def logicalFunction (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  r = tl.logical_and(a > 0.0, a < 1.0)
}

/--
error: tl.logical_not: Triton 3.7.1 has no function tl.logical_not; write `not a`
-/
#guard_msgs in
def logicalNotFunction (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  r = tl.logical_not(a > 0.0)
}

/--
error: tensor method .frobnicate(...): Triton 3.7.1 tensors have no member frobnicate
-/
#guard_msgs in
def unknownMethod (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  r = (a * 2.0).frobnicate(1)
}

/-- `tl.cast(x, dtype, bitcast=True)` is the Triton 3.7.1 bitcast spelling. -/
def castBitcast (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  b = tl.cast(a, tl.int32, bitcast=True)
  c = a.to(tl.int32, bitcast=True)
}

/--
error: tl.bitcast: Triton 3.7.1 has no function tl.bitcast; write tl.cast(x, dtype, bitcast=True) or x.to(dtype, bitcast=True)
-/
#guard_msgs in
def bitcastFunction (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  b = tl.bitcast(a, tl.int32)
}
