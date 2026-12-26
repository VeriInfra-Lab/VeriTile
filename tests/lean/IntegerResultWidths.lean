import VeriTile.Triton.DSL

/-! The integer type of a result in Triton 3.7.1, which decides whether a
store truncates it and whether two paths through an `if` agree.

* `tl.maximum`, `tl.minimum` and the shifts give the wider operand type; a
  Python integer in `tl.maximum` and `tl.minimum` is int32.
* `tl.abs` keeps the type.
* `tl.sum`, `tl.max` and `tl.min` of a signed integer narrower than int32 are
  int32; `tl.argmax` and `tl.argmin` are int32. -/
namespace VeriTile.Tests.IntegerResultWidths
open VeriTile.Triton

def maximumInto32 (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.maximum(x, x)
  tl.store(O + o, m)
}

def maximumInto32Explicit (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.maximum(x, x)
  tl.store(O + o, tl.cast(m, tl.int32))
}

example (A O : RegionName) :
    (maximumInto32 A O).surfaceBody = (maximumInto32Explicit A O).surfaceBody := rfl

def minimumInto32 (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.minimum(x, x)
  tl.store(O + o, m)
}

def minimumInto32Explicit (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.minimum(x, x)
  tl.store(O + o, tl.cast(m, tl.int32))
}

example (A O : RegionName) :
    (minimumInto32 A O).surfaceBody = (minimumInto32Explicit A O).surfaceBody := rfl

def absInto32 (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.abs(x)
  tl.store(O + o, m)
}

def absInto32Explicit (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.abs(x)
  tl.store(O + o, tl.cast(m, tl.int32))
}

example (A O : RegionName) :
    (absInto32 A O).surfaceBody = (absInto32Explicit A O).surfaceBody := rfl

def sumInto32 (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.sum(x, 0)
  tl.store(O, m)
}

def sumInto32Explicit (A O : RegionName) : ComputeKernel := triton (A : *i64, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.sum(x, 0)
  tl.store(O, tl.cast(m, tl.int32))
}

example (A O : RegionName) :
    (sumInto32 A O).surfaceBody = (sumInto32Explicit A O).surfaceBody := rfl

def maxInto8 (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.max(x, 0)
  tl.store(O, m)
}

def maxInto8Explicit (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.max(x, 0)
  tl.store(O, tl.cast(m, tl.int8))
}

example (A O : RegionName) :
    (maxInto8 A O).surfaceBody = (maxInto8Explicit A O).surfaceBody := rfl

def narrowSumInto8 (A O : RegionName) : ComputeKernel := triton (A : *i8, O : *i8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.sum(x, 0)
  tl.store(O, m)
}

def narrowSumInto8Explicit (A O : RegionName) : ComputeKernel := triton (A : *i8, O : *i8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.sum(x, 0)
  tl.store(O, tl.cast(m, tl.int8))
}

example (A O : RegionName) :
    (narrowSumInto8 A O).surfaceBody = (narrowSumInto8Explicit A O).surfaceBody := rfl

def literalMaximumInto8 (A O : RegionName) : ComputeKernel := triton (A : *i8, O : *i8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.maximum(x, 1)
  tl.store(O + o, m)
}

def literalMaximumInto8Explicit (A O : RegionName) : ComputeKernel :=
    triton (A : *i8, O : *i8) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.maximum(x, 1)
  tl.store(O + o, tl.cast(m, tl.int8))
}

example (A O : RegionName) :
    (literalMaximumInto8 A O).surfaceBody = (literalMaximumInto8Explicit A O).surfaceBody := rfl

/-- A result of the same width as the region is stored as it is. -/
def sameWidth (A O : RegionName) : ComputeKernel := triton (A : *i32, O : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  m = tl.maximum(x, 1)
  tl.store(O + o, m)
}

example (A O : RegionName) : ∃ e, (sameWidth A O).surfaceBody[3]? =
    some (.store .int [8] (.region (.cast O) (.ref .nat [8] "o")) (.alg (.ref .int [8] "m")) .none) ∧ e = 0 :=
  ⟨0, rfl, rfl⟩

/-- error: if: `y` is an integer of one width on one path through this `if` and of another width on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs (error) in
def joinWidths (A B C : RegionName) : ComputeKernel := triton (A : *i64, B : *i32, C : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  w = tl.load(B + o)
  c = tl.load(C)
  if c > 0 {
    y = tl.maximum(x, w)
  } else {
    y = tl.load(B + o)
  }
}

/-- The value is widened to the type of a wider count, as Triton widens it. -/
def wideCount (A B : RegionName) : ComputeKernel := triton (A : *i32, B : *i64) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  w = tl.load(B + o)
  y = x << w
}
def wideCountExplicit (A B : RegionName) : ComputeKernel := triton (A : *i32, B : *i64) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  w = tl.load(B + o)
  y = x.to(tl.int64) << w
}
example : wideCount = wideCountExplicit := rfl

end VeriTile.Tests.IntegerResultWidths
