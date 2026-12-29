import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature

/-! The spellings that Python allows for one call. Triton 3.7.1 binds the
arguments of a call to the parameters of its function, so a position, a keyword,
a default and the method of a tensor are one call. Each kernel below is the one
with the call written out. -/
namespace VeriTile.Tests.CallSpellings
open VeriTile.Triton

/-! A keyword for a positional parameter, in any order, and a position for a
keyword parameter. -/

def reduceWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], mask=None)
  a = tl.sum(m, axis=1)
  b = tl.max(m, axis=1, keep_dims=True)
  tl.store(X + tl.arange(0, 4), a)
}

def reducePositions (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], None)
  a = tl.sum(m, 1, False)
  b = tl.max(m, -1, False, True, True)
  tl.store(X + tl.arange(0, 4), a, None)
}

def reduceKeywords (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(mask=None, pointer=X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  a = tl.sum(axis=1, input=m, dtype=None)
  b = tl.max(input=m, keep_dims=True, axis=1)
  tl.store(value=a, pointer=X + tl.arange(0, 4))
}

def reduceMethods (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  a = m.sum(1)
  b = m.max(axis=1, keep_dims=True)
  (X + tl.arange(0, 4)).store(a)
}

example (X : RegionName) : reducePositions X = reduceWritten X := rfl
example (X : RegionName) : reduceKeywords X = reduceWritten X := rfl
example (X : RegionName) : reduceMethods X = reduceWritten X := rfl

/-! Shapes, dimensions, the names of a function in several modules, `x.T`, a
negative `dim` of `tl.softmax` and the comparison flags. -/

def shapesWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  a = tl.zeros([4, 4], tl.float32)
  b = tl.full([4, 4], 1.0, tl.float32)
  c = tl.reshape(m, [2, 8])
  d = tl.trans(m)
  e = tl.permute(m, [1, 0])
  f = tl.exp(m)
  g = tl.extra.cuda.libdevice.exp(m)
  h = tl.softmax(m, dim=1)
  i = tl.maximum(m, a, propagate_nan=tl.PropagateNan.ALL)
  j = tl.expand_dims(m, 0)
  tl.store(X, tl.sum(d + e + f + g + h + i + b))
}

def shapesSpelled (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  a = tl.zeros(shape=(4, 4), dtype=tl.float32)
  b = tl.full(value=1.0, dtype=tl.float32, shape=[4, 4])
  c = m.reshape(2, 8)
  d = m.T
  e = m.permute((1, 0))
  f = tl.math.exp(x=m)
  g = libdevice.exp(m)
  h = m.softmax(-1)
  i = tl.maximum(m, a, tl.PropagateNan.ALL)
  j = tl.expand_dims(m, (0,))
  tl.store(X, tl.sum(d + e + f + g + h + i + b))
}

example (X : RegionName) : shapesSpelled X = shapesWritten X := rfl

/-! A cast with its bit pattern, a conversion with its defaults, and `max` of
Python with more than two values. -/

def scalarsWritten (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  s = tl.load(X)
  k = tl.load(I)
  a = s.to(tl.int32, bitcast=True)
  b = s.to(tl.float16)
  tl.store(I, max(max(k, 1), 3))
  tl.store(X, b)
}

def scalarsSpelled (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  s = tl.load(X)
  k = tl.load(I)
  a = tl.cast(s, tl.int32, None, True)
  b = s.to(tl.float16, None)
  tl.store(I, max(k, 1, 3))
  tl.store(X, b)
}

example (X I : RegionName) : scalarsSpelled X I = scalarsWritten X I := rfl

/-! The iterators of a loop. -/

def loopWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for j in tl.range(0, 4, 2):
    tl.store(X + j, 1.0)
}

def loopSpelled (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for (j) in tl.range(4, step=2):
    tl.store(X + j, 1.0)
}

example (X : RegionName) : loopSpelled X = loopWritten X := rfl

/-! The dimensions of a tensor. -/

def dimsWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 8 + tl.arange(0, 8)[None, :])
  a = 4
  b = 8
  tl.store(X + a, tl.sum(m) * 8 * 2)
}

def dimsSpelled (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 8 + tl.arange(0, 8)[None, :])
  a, b = m.shape
  tl.store(X + a, tl.sum(m) * m.shape[-1] * len(m.shape))
}

example (X : RegionName) : dimsSpelled X = dimsWritten X := rfl

/-! A method of a value that is no variable. -/

def chainWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  tl.store(X, tl.sum(tl.sum(m, 1), 0))
  tl.store(X + tl.arange(0, 4), tl.max(tl.max(tl.expand_dims(m, 2), 2), 1))
}

def chainSpelled (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  tl.store(X, m.sum(1).sum(0))
  tl.store(X + tl.arange(0, 4), m.expand_dims(-1).max(-1).max(-1))
}

example (X : RegionName) : chainSpelled X = chainWritten X := rfl

/-! The two results of a reduction, with the axis kept. -/

def keptWritten (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  v, w = tl.max(m, 1, return_indices=True)
  a = tl.expand_dims(v, 1)
  b = tl.expand_dims(w, 1)
  tl.store(X + tl.arange(0, 4)[:, None], a)
  tl.store(I + tl.arange(0, 4)[:, None], b)
}

def keptSpelled (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  a, b = m.max(1, return_indices=True, keep_dims=True)
  tl.store(X + tl.arange(0, 4)[:, None], a)
  tl.store(I + tl.arange(0, 4)[:, None], b)
}

/-- The two results are read before the axis is put back; only the names of the
two variables that hold them differ. -/
example (X I : RegionName) : (keptSpelled X I).surfaceBody.length = (keptWritten X I).surfaceBody.length ∧
    (keptSpelled X I).surfaceBody.drop 4 = (keptWritten X I).surfaceBody.drop 4 := ⟨rfl, rfl⟩

/-! A component of a call that gives a tuple, a call whose value is not used, and
tuples written as lists. -/

def tuplesWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  q = tl.load(X + tl.arange(0, 4)[:, None] * 2 + tl.arange(0, 2)[None, :])
  a, b = tl.split(q)
  tl.store(X + tl.arange(0, 4), b)
}

def tuplesSpelled (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  q = tl.load(X + tl.arange(0, 4)[:, None] * 2 + tl.arange(0, 2)[None, :])
  a, b = q.split()
  tl.store(X + tl.arange(0, 4), b)
}

example (X : RegionName) : tuplesSpelled X = tuplesWritten X := rfl

#guard_msgs in
def components (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  q = tl.load(X + tl.arange(0, 4)[:, None] * 2 + tl.arange(0, 2)[None, :])
  t = [q, q + 1.0]
  u = (t[0],)
  r = tl.store(X, 1.0)
  tl.store(X + tl.arange(0, 4), u[0].split()[1])
}

/-! What Python and Triton reject. -/

/-- error: tl.sum: got an unexpected keyword argument 'axs' -/
#guard_msgs in
def unknownKeyword (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  tl.store(X, tl.sum(x, axs=0))
}

/-- error: tl.sum: multiple values for argument 'axis' -/
#guard_msgs in
def twice (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  tl.store(X, tl.sum(x, 0, axis=0))
}

/-- error: tl.store: missing a required argument: 'value' -/
#guard_msgs in
def missingValue (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X)
}

/-- error: tl.exp: too many positional arguments -/
#guard_msgs in
def tooMany (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.exp(1.0, 2.0))
}

/-- error: tl.full: 'shape' is a tuple; write `(8,)` -/
#guard_msgs in
def bareShape (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + tl.arange(0, 8), tl.full((8), 1.0, tl.float32))
}

/-- error: tl.foo: Triton 3.7.1 has no such function -/
#guard_msgs in
def noFunction (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.foo(1.0))
}

/-- error: tl.map_elementwise: the DSL does not support this function -/
#guard_msgs in
def notSupported (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.map_elementwise(1.0))
}

/-- error: `sum` of Python is not defined in a kernel; write `tl.sum` -/
#guard_msgs in
def pythonSum (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, sum(1.0))
}

/-- error: tl.max: the axis must be an integer constant; the element-wise operation on two tensors is tl.maximum(a, b) -/
#guard_msgs in
def twoTensors (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  tl.store(X, tl.max(x, x))
}

/-- error: `tl.store(…)` has no value -/
#guard_msgs in
def storeValue (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, 1.0 + tl.store(X, 1.0))
}

/-- error: 3 names for a shape of 1 dimensions -/
#guard_msgs in
def wrongRank (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  a, b, c = x.shape
}

/-- error: the DSL reads a shape one dimension at a time, `x.shape[0]`, or unpacked, `a, b = x.shape` -/
#guard_msgs in
def shapeValue (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  s = x.shape
}

end VeriTile.Tests.CallSpellings
