import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Float.Structural

/-!
# Python's `max` and `min`

Triton 3.7.1 computes `max` of constants when it compiles the kernel. With a
tensor among the values it emits `tl.maximum`, one after the other from the
left (`builtin_max`), so a NaN beside a number gives the number.
-/

open VeriTile.Triton FP.Structural

namespace VeriTile.Tests.PythonMaximum

def larger (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  tl.store(X, max(s, 0.0))
  tl.store(X + 1, min(1.0, s))
}
def largerWrittenOut (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  tl.store(X, tl.maximum(s, 0.0))
  tl.store(X + 1, tl.minimum(1.0, s))
}
example (X : RegionName) : larger X = largerWrittenOut X := rfl

/-- Of three values, two constants before the tensor are tensors as well. -/
def three (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  tl.store(X, max(s, 0.0, 1.0))
  tl.store(X + 1, min(0.5, 1.0, s))
}
def threeWrittenOut (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  tl.store(X, tl.maximum(tl.maximum(s, 0.0), 1.0))
  tl.store(X + 1, tl.minimum(tl.minimum(0.5, 1.0), s))
}
example (X : RegionName) : three X = threeWrittenOut X := rfl

def integers (I : RegionName) : ComputeKernel := triton (I : *i32) {
  k = tl.load(I)
  tl.store(I, max(k, 3, tl.load(I + 1)))
}
def integersWrittenOut (I : RegionName) : ComputeKernel := triton (I : *i32) {
  k = tl.load(I)
  tl.store(I, tl.maximum(tl.maximum(k, 3), tl.load(I + 1)))
}
example (I : RegionName) : integers I = integersWrittenOut I := rfl

/-- Constants stay Python numbers. -/
def constants (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  tl.store(I + max(n, 2, 5), min(3, n))
}

/-- error: Triton rejects `-0.0` in a `max` of constants -/
#guard_msgs in
def negativeZero (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, max(0.0, -0.0))
}

def signature : CallSignature where
  pointers := [("X", .fp32)]
  readPorts := ["X"]
  writePorts := ["X"]

def pasted (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  s = tl.load(X)
  tl.store(X, max(s, 0.0, 1.0))
}
def pastedWrittenOut (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  s = tl.load(X)
  tl.store(X, tl.maximum(tl.maximum(s, 0.0), 1.0))
}
example (X : RegionName) : pasted X = pastedWrittenOut X := rfl

end VeriTile.Tests.PythonMaximum
