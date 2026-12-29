import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-! The walk over the types of a kernel (`DSL/Typing/Walk.lean`). Triton 3.7.1 rejects
each kernel with an error here for every value of its constants, unless the text says
otherwise, and compiles each of the others for some. -/

namespace VeriTile.Tests.TypingWalk
open VeriTile.Triton

/-! ## A variable keeps its type -/

/-- error: Triton rejects the values of `v` after this `if`: it was fp32 before and becomes fp64 -/
#guard_msgs in
example (X G I : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, G : *fp64, I : *i32, A : i32 := a) {
  v = tl.load(I) * 0.5
  if A > 3:
      v = tl.load(G)
  tl.store(X, v)
}

/-- error: Triton rejects the change of `v` in this loop: it is fp32 before the loop and becomes fp64 -/
#guard_msgs in
example (X G : RegionName) (r : ℝ) : ComputeKernel := triton (X : *fp32, G : *fp64) {
  v = r * 2
  for i in range(4):
      v = v * tl.load(G)
  tl.store(X, v)
}

/-- error: Triton rejects the change of `v` in this loop: it is fp32 before the loop and becomes fp64 -/
#guard_msgs in
example (X G : RegionName) (r : ℝ) : ComputeKernel := triton (X : *fp32, G : *fp64) {
  v = r
  while v < 3:
      v = v + tl.load(G)
  tl.store(X, v)
}

/-- error: Triton rejects the values of `v` after this `if`: it was int1 before and becomes int32 -/
#guard_msgs in
example (I : RegionName) (a : Int) : ComputeKernel := triton (I : *i32, A : i32 := a) {
  v = A > 2
  if A > 3:
      v = 5
  else:
      v = 6
  tl.store(I, v)
}

/-- A constexpr float is fp32, and stays it here. -/
example (X : RegionName) (r : ℝ) : ComputeKernel := triton (X : *fp32) {
  v = r
  for i in range(4):
      v = v * tl.load(X)
  tl.store(X, v)
}

/-! ## The index of a finished loop has the type of the bounds -/

/-- error: Triton rejects the values of `i` after this `if`: it was int32 before and becomes int64 -/
#guard_msgs in
example (L : RegionName) (a w : Int) : ComputeKernel := triton (L : *i64, A : i32 := a, W : i64 := w) {
  for i in range(3):
      pass
  if A > 1:
      for i in range(W):
          tl.store(L, i)
}

/-- error: Triton rejects the values of `i` after this `if`: it was int32 before and becomes fp32 -/
#guard_msgs in
example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in range(3):
      pass
  if A > 1:
      i = 5.5
  tl.store(L, 1)
}

example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in range(3):
      pass
  if A > 1:
      for i in range(5):
          tl.store(L, i)
}

/-! ## A tuple is one value -/

/-- error: Triton rejects the values of `t` after this `if`: it was (int32, int32) before and becomes int32 -/
#guard_msgs in
example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  t = 1, 2
  if A > 1:
      t = 5
  tl.store(L, 1)
}

/-- error: Triton rejects the change of `x` in this loop: it is int32 before the loop and becomes (int32, int32) -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  x = n
  for i in range(3):
      x = (1, 2)
  tl.store(L, 1)
}

/-- error: Triton rejects the change of `x` in this loop: it is (int32, int32) before the loop and becomes (int32, int32, int32) -/
#guard_msgs in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  x = (1, 2)
  for i in range(3):
      x = (1, 2, 3)
  tl.store(L, x[0])
}

/-! ## A division by the index of a `tl.static_range` loop -/

/-- error: Triton rejects `/` between the Python integer 1 and the Python integer 0: division by zero -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for q in tl.static_range(2):
      tl.store(X + q, 1 / q)
}

/-- Triton visits only the arm that the index selects. -/
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for q in tl.static_range(2):
      if q > 0:
          tl.store(X + q, 1 / q)
}

/-! ## Names without a value -/

/-- error: `y` is not defined on every path to this place -/
#guard_msgs in
example (I : RegionName) (a : Int) : ComputeKernel := triton (I : *i32, A : i32 := a) {
  if A > 1:
      y = 1
  y += 1
  tl.store(I, y)
}

/-- error: `y` is not defined -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = y.to(tl.float32)
  tl.store(X, y)
}

/-- error: `y` is not defined -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.load(y))
}

/-- error: `y` is not defined -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y *= 2.0
  tl.store(X, y)
}

/-! ## The dtype of an expression -/

-- Triton compiles this. The DSL says that the limit is its own.
/-- error: the dtype of an expression is not supported: give the value a name, and read the dtype of the name -/
#guard_msgs in
example (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  x = (tl.load(X), tl.load(H))
  tl.store(X, tl.zeros([], x[0].dtype))
}

/-! ## The call form -/

def signature : CallSignature where
  pointers := [("X", .fp32), ("I", .i32)]
  scalars := [("A", .i32)]

/-- error: Triton rejects the values of `v` after this `if`: it was fp32 before and becomes int32 -/
#guard_msgs in
example (X I : RegionName) (A : Int) : ComputeKernel := with_triton_call signature call_args [A := A] in triton {
  v = tl.load(I) * 0.5
  if A > 3:
      v = tl.load(I)
  tl.store(X, v)
}

/-! ## Constants -/

/-- Triton rejects the kernel for `b = False` only, so the text is accepted. -/
example (I : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32) {
  if b:
      x = 1
  tl.store(I, x)
}

-- An error of one path and an error of the other leave no value.
/-- error: Triton rejects `/` between the Python integer 1 and the Python integer 0: division by zero. This is so if `b` is true; Triton rejects the kernel in every other case too -/
#guard_msgs in
example (X I : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32, I : *i32) {
  if b:
      tl.store(X, 1 / 0)
  else:
      tl.store(I, tl.load(I) & 1.5)
}

-- The time does not double with each condition. The error after forty of them is found.
/-- error: Triton rejects the change of `v` in this loop: it is fp32 before the loop and becomes fp64 -/
#guard_msgs in
example (X G : RegionName) (c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 d0 d1 d2 d3 d4 d5 d6 d7 d8 d9
    e0 e1 e2 e3 e4 e5 e6 e7 e8 e9 f0 f1 f2 f3 f4 f5 f6 f7 f8 f9 : Bool) :
    ComputeKernel := triton (X : *fp32, G : *fp64) {
  v = tl.load(X)
  if c0:
      v = v + 0.5
  if c1:
      v = v + 1.5
  if c2:
      v = v + 2.5
  if c3:
      v = v + 3.5
  if c4:
      v = v + 4.5
  if c5:
      v = v + 5.5
  if c6:
      v = v + 6.5
  if c7:
      v = v + 7.5
  if c8:
      v = v + 8.5
  if c9:
      v = v + 9.5
  if d0:
      v = v + 0.5
  if d1:
      v = v + 1.5
  if d2:
      v = v + 2.5
  if d3:
      v = v + 3.5
  if d4:
      v = v + 4.5
  if d5:
      v = v + 5.5
  if d6:
      v = v + 6.5
  if d7:
      v = v + 7.5
  if d8:
      v = v + 8.5
  if d9:
      v = v + 9.5
  if e0:
      v = v + 0.5
  if e1:
      v = v + 1.5
  if e2:
      v = v + 2.5
  if e3:
      v = v + 3.5
  if e4:
      v = v + 4.5
  if e5:
      v = v + 5.5
  if e6:
      v = v + 6.5
  if e7:
      v = v + 7.5
  if e8:
      v = v + 8.5
  if e9:
      v = v + 9.5
  if f0:
      v = v + 0.5
  if f1:
      v = v + 1.5
  if f2:
      v = v + 2.5
  if f3:
      v = v + 3.5
  if f4:
      v = v + 4.5
  if f5:
      v = v + 5.5
  if f6:
      v = v + 6.5
  if f7:
      v = v + 7.5
  if f8:
      v = v + 8.5
  if f9:
      v = v + 9.5
  for i in range(2):
      v = tl.load(G)
}

end VeriTile.Tests.TypingWalk
