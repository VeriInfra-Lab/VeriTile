import VeriTile.Triton.DSL.CallSignature

/-! The body of a call is read by the reader of a handwritten one: every
spelling of `CallSpellings.lean` is the same kernel in `with_triton_signature`
and `with_triton_call`. Each kernel below is beside the one with its calls
written out. -/
namespace VeriTile.Tests.PastedCallSpellings
open VeriTile.Triton

def signature : CallSignature :=
  {pointers := [("X", .fp32), ("I", .i32)], constexpr := ["n"]}

/-! Loops with a step or their bounds by keyword. -/

def loops (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  for i in tl.range(8, step=2):
    tl.store(X + i, 1.0)
  for j in tl.range(arg2=4, arg1=1):
    tl.store(X + j, 2.0)
}

def loopsWritten (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  for i in range(0, 8, 2):
    tl.store(X + i, 1.0)
  for j in range(1, 4):
    tl.store(X + j, 2.0)
}

example (X I : RegionName) (n : Nat) : loops X I n = loopsWritten X I n := rfl

/-! `min` and `max` of three values, flags given as `1`, methods, `.T.T`. -/

def values (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], other=None, mask=None)
  k = tl.load(I)
  a = tl.sort(m, 1, 1)
  b = tl.cumsum(m, reverse=1)
  c = m.T.T
  d = tl.where(m > 0, m, 0.0).to(dtype=tl.float16)
  e = tl.sum(m, axis=1 - 0)
  f = tl.expand_dims(m, (0, 1))
  tl.store(I, min(k, 3, n))
  (X).store(tl.sum(a + b + c))
  return None
}

def valuesWritten (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  k = tl.load(I)
  a = tl.sort(m, dim=1, descending=True)
  b = tl.cumsum(m, axis=0, reverse=True)
  c = tl.trans(tl.trans(m))
  d = (tl.where(m > 0, m, 0.0)).to(tl.float16)
  e = tl.sum(m, axis=1)
  f = tl.expand_dims(tl.expand_dims(m, 0), 1)
  tl.store(I, min(min(k, 3), n))
  tl.store(X, tl.sum(a + b + c))
}

example (X I : RegionName) (n : Nat) : values X I n = valuesWritten X I n := rfl

/-! A tuple in a variable, unpacked and by component. -/

def tuples (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  x = tl.load(X + tl.arange(0, 8))
  t = x.max(axis=0, return_indices=True)
  u, w = x.min(0, True)
  a, b = x.reshape(4, 2).split()
  tl.store(X, t[0])
  tl.store(I, w)
  tl.store(X + tl.arange(0, 4), b)
}

def tuplesWritten (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  x = tl.load(X + tl.arange(0, 8))
  t = tl.max(x, axis=0, return_indices=True)
  u, w = tl.min(x, axis=0, return_indices=True)
  a, b = tl.split(tl.reshape(x, [4, 2]))
  tl.store(X, t[0])
  tl.store(I, w)
  tl.store(X + tl.arange(0, 4), b)
}

example (X I : RegionName) (n : Nat) : tuples X I n = tuplesWritten X I n := rfl

/-! With `keep_dims=True` too the tuple may stay in a variable. -/

def kept (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  t = tl.min(m, 0, True, keep_dims=1)
  tl.store(X + tl.arange(0, 4)[None, :], t[0])
}

/-! A variable is what its name is, also when it looks like a function: only a
call of an atomic updates memory. -/

def names (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  atomic_a = tl.load(X)
  load = tl.load(X + 1)
  tl.store(X, tl.where(atomic_a > 0, y=atomic_a, x=load))
}

def namesInBlock (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  atomic_m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  if tl.max(atomic_m, None) > 0:
    tl.store(X + tl.arange(0, 4), tl.max(atomic_m, 1, return_indices=True)[0])
}

/-! An error is the one of a handwritten body, at the same place. -/

/--
@ +3:16...26
error: tl.sum: the DSL reads 'axis' as a number, not as `n - 6`
-/
#guard_msgs (positions := true) in
example (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  a = tl.sum(m, axis=n - 6)
}

/--
@ +2:6...12
error: np.exp: `np` is no variable of this kernel; a kernel calls the functions of `tl` and of `libdevice`, and the methods of its variables
-/
#guard_msgs (positions := true) in
example (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
  x = np.exp(tl.load(X))
}

/--
@ +3:6...6
error: this `(` is not closed
-/
#guard_msgs (positions := true) in
def notClosed (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  y = (s + 1
  tl.store(X, y)
}

/-- error: the DSL does not read `**`; write the number, or a `let` with the power before the block -/
#guard_msgs in
example (X I : RegionName) (n : Nat) : ComputeKernel := with_triton_signature signature in triton {
    tl.store(X, 2.0 ** n)
  }

end VeriTile.Tests.PastedCallSpellings
