import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.StatementJitFunctions

/-! The walk over the types of a kernel (`DSL/Typing/Walk.lean`). Triton 3.7.1 rejects
each kernel with an error here for every value of its constants, unless the text says
otherwise, and compiles each of the others for some. -/

set_option linter.unusedVariables false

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

-- Brackets mean nothing in a dtype, and the walk knows the type of an expression.
example (X H : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, H : *fp16, A : i32 := a) {
  f = tl.load(X)
  t = (f, A)
  tl.store(X, tl.load(H).to((X.dtype.element_ty)))
  tl.store(X, tl.load(H).to(((X)).dtype.element_ty))
  tl.store(X, tl.load(H).to((X + 1).dtype.element_ty))
  tl.store(X, tl.load(H).to((X.type.element_ty)))
  tl.store(X, tl.load(H).to((X).type.element_ty))
  tl.store(X, tl.load(H).to(((f.dtype))))
  tl.store(X, tl.load(H).to((f).dtype))
  tl.store(X, tl.load(H).to((f * f + 1).dtype))
  tl.store(X, tl.load(H).to((-f).dtype))
  tl.store(X, tl.load(H).to((A * 2.5).dtype))
  tl.store(X, tl.load(H).to(t[0].dtype))
  tl.store(X, tl.load(H).to((t[0]).dtype))
  tl.store(X, tl.load(H).to(dtype=(f.dtype)))
  tl.store(X, tl.sum(tl.zeros((4,), dtype=(X.dtype.element_ty)), axis=0))
}

-- Triton compiles these. The DSL says that the limit is its own.
/-- error: the dtype of `(A + 1)` is not supported: it is int32, and the DSL reads the dtype of a float only; give the value a name, and read the dtype of the name -/
#guard_msgs in
example (X H : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, H : *fp16, A : i32 := a) {
  tl.store(X, tl.load(H).to((A + 1).dtype))
}

/-- error: `f.type` is not supported: the DSL reads `f.dtype` only -/
#guard_msgs in
example (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  f = tl.load(X)
  tl.store(X, tl.load(H).to(f.type))
}

/-- error: `X.type` is not supported: the DSL reads `X.dtype` only -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  if X.type == tl.float32:
      tl.store(X, 1.0)
}

-- Triton rejects these.
/-- error: Triton rejects the Python integer `n + 1`: it has no members -/
#guard_msgs in
example (X H : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  tl.store(X, tl.load(H).to((n + 1).dtype))
}

/-- error: `zz` is not defined -/
#guard_msgs in
example (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  tl.store(X, tl.load(H).to((zz + 1).dtype))
}

/-! ## The call form -/

def signature : CallSignature where
  pointers := [("X", .fp32), ("I", .i32)]
  scalars := [("A", .i32)]

def indexed : CallSignature := { signature with constexpr := ["n"] }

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

-- Conditions that have nothing to do with each other do not multiply, and neither do dtype
-- parameters. Each kernel here is read in a few seconds.
example (d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 : FloatDType) (X0 X1 X2 X3 X4 X5 X6 X7 X8 X9 X10 X11 Z : RegionName) : ComputeKernel :=
  with_triton_signature ({
    pointers := [("Z", .fp32)]
    floatingPointers := [("X0", d0), ("X1", d1), ("X2", d2), ("X3", d3), ("X4", d4), ("X5", d5), ("X6", d6), ("X7", d7), ("X8", d8), ("X9", d9), ("X10", d10), ("X11", d11)] } : CallSignature) in triton {
  tl.store(X0, tl.load(X0) + 1.0)
  tl.store(X1, tl.load(X1) + 1.0)
  tl.store(X2, tl.load(X2) + 1.0)
  tl.store(X3, tl.load(X3) + 1.0)
  tl.store(X4, tl.load(X4) + 1.0)
  tl.store(X5, tl.load(X5) + 1.0)
  tl.store(X6, tl.load(X6) + 1.0)
  tl.store(X7, tl.load(X7) + 1.0)
  tl.store(X8, tl.load(X8) + 1.0)
  tl.store(X9, tl.load(X9) + 1.0)
  tl.store(X10, tl.load(X10) + 1.0)
  tl.store(X11, tl.load(X11) + 1.0)
}

-- Triton rejects this one for some pairs of dtypes that follow each other, and the test in front
-- of it names the pairs.
set_option maxHeartbeats 400000 in
example (d0 d1 d2 d3 d4 d5 d6 d7 d8 d9 d10 d11 : FloatDType) (X0 X1 X2 X3 X4 X5 X6 X7 X8 X9 X10 X11 Z : RegionName) : ComputeKernel :=
  with_triton_signature ({
    pointers := [("Z", .fp32)]
    floatingPointers := [("X0", d0), ("X1", d1), ("X2", d2), ("X3", d3), ("X4", d4), ("X5", d5), ("X6", d6), ("X7", d7), ("X8", d8), ("X9", d9), ("X10", d10), ("X11", d11)] } : CallSignature) in triton {
  x = tl.load(Z)
  x = x.to(X0.dtype.element_ty)
  x = x.to(X1.dtype.element_ty)
  x = x.to(X2.dtype.element_ty)
  x = x.to(X3.dtype.element_ty)
  x = x.to(X4.dtype.element_ty)
  x = x.to(X5.dtype.element_ty)
  x = x.to(X6.dtype.element_ty)
  x = x.to(X7.dtype.element_ty)
  x = x.to(X8.dtype.element_ty)
  x = x.to(X9.dtype.element_ty)
  x = x.to(X10.dtype.element_ty)
  x = x.to(X11.dtype.element_ty)
  tl.store(Z, x.to(tl.float32))
}

example (X : RegionName) (n0 n1 n2 n3 n4 n5 n6 n7 n8 n9 n10 n11 n12 n13 n14 n15 n16 n17 n18 n19 : Nat) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  z = x * ((1 if n0 > 3 else 2) + (1 if n1 > 3 else 2) + (1 if n2 > 3 else 2) + (1 if n3 > 3 else 2) + (1 if n4 > 3 else 2) + (1 if n5 > 3 else 2) + (1 if n6 > 3 else 2) + (1 if n7 > 3 else 2) + (1 if n8 > 3 else 2) + (1 if n9 > 3 else 2) + (1 if n10 > 3 else 2) + (1 if n11 > 3 else 2) + (1 if n12 > 3 else 2) + (1 if n13 > 3 else 2) + (1 if n14 > 3 else 2) + (1 if n15 > 3 else 2) + (1 if n16 > 3 else 2) + (1 if n17 > 3 else 2) + (1 if n18 > 3 else 2) + (1 if n19 > 3 else 2))
  tl.store(X, z)
}

example (X : RegionName) (n0 n1 n2 n3 n4 n5 n6 n7 n8 n9 n10 n11 n12 n13 n14 n15 n16 n17 n18 n19 : Nat) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y0 = (1.5 if n0 > 3 else 1)
  if n0 % 2 == 1:
      x = x + (y0 & 1)
  y1 = (1.5 if n1 > 3 else 1)
  if n1 % 2 == 1:
      x = x + (y1 & 1)
  y2 = (1.5 if n2 > 3 else 1)
  if n2 % 2 == 1:
      x = x + (y2 & 1)
  y3 = (1.5 if n3 > 3 else 1)
  if n3 % 2 == 1:
      x = x + (y3 & 1)
  y4 = (1.5 if n4 > 3 else 1)
  if n4 % 2 == 1:
      x = x + (y4 & 1)
  y5 = (1.5 if n5 > 3 else 1)
  if n5 % 2 == 1:
      x = x + (y5 & 1)
  y6 = (1.5 if n6 > 3 else 1)
  if n6 % 2 == 1:
      x = x + (y6 & 1)
  y7 = (1.5 if n7 > 3 else 1)
  if n7 % 2 == 1:
      x = x + (y7 & 1)
  y8 = (1.5 if n8 > 3 else 1)
  if n8 % 2 == 1:
      x = x + (y8 & 1)
  y9 = (1.5 if n9 > 3 else 1)
  if n9 % 2 == 1:
      x = x + (y9 & 1)
  y10 = (1.5 if n10 > 3 else 1)
  if n10 % 2 == 1:
      x = x + (y10 & 1)
  y11 = (1.5 if n11 > 3 else 1)
  if n11 % 2 == 1:
      x = x + (y11 & 1)
  y12 = (1.5 if n12 > 3 else 1)
  if n12 % 2 == 1:
      x = x + (y12 & 1)
  y13 = (1.5 if n13 > 3 else 1)
  if n13 % 2 == 1:
      x = x + (y13 & 1)
  y14 = (1.5 if n14 > 3 else 1)
  if n14 % 2 == 1:
      x = x + (y14 & 1)
  y15 = (1.5 if n15 > 3 else 1)
  if n15 % 2 == 1:
      x = x + (y15 & 1)
  y16 = (1.5 if n16 > 3 else 1)
  if n16 % 2 == 1:
      x = x + (y16 & 1)
  y17 = (1.5 if n17 > 3 else 1)
  if n17 % 2 == 1:
      x = x + (y17 & 1)
  y18 = (1.5 if n18 > 3 else 1)
  if n18 % 2 == 1:
      x = x + (y18 & 1)
  y19 = (1.5 if n19 > 3 else 1)
  if n19 % 2 == 1:
      x = x + (y19 & 1)
  tl.store(X, x)
}

/-! ## Loops over `tl.static_range` whose types repeat -/

/-- `x` and `y` have their first types again after two visits. -/
example (X : RegionName) (n m : Nat) : ComputeKernel := triton (X : *fp32) {
  x = 1
  y = 2.5
  for s in tl.static_range(n):
      for t in tl.static_range(m):
          x, y = y, x
  tl.store(X, x)
}

example (X : RegionName) (n m k l : Nat) : ComputeKernel := triton (X : *fp32) {
  x = 1
  y = 2.5
  for s in tl.static_range(n):
      for t in tl.static_range(m):
          for u in tl.static_range(k):
              for v in tl.static_range(l):
                  x, y = y, x
  tl.store(X, x)
}

/-- error: Triton rejects `&` between fp32 and the Python integer 1: it needs integers, and the common type is fp32 -/
#guard_msgs in
example (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  x = 1
  y = 2.5
  for s in tl.static_range(1000001):
      x, y = y, x
  tl.store(I, x & 1)
}

/-! ## Questions about sums -/

/-- error: Triton rejects `//` between the Python integer 7 and the Python integer `n * 0`: division by zero -/
#guard_msgs in
example (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) { tl.store(I, 7 // (n * 0)) }

/-- error: Triton rejects `//` between the Python integer 7 and the Python integer `n - n`: division by zero -/
#guard_msgs in
example (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) { tl.store(I, 7 // (n - n)) }

/-- error: Triton rejects the values of `x` after this `if`: it was int32 before and becomes fp32 -/
#guard_msgs in
example (X I : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (X : *fp32, I : *i32, A : i32 := a) {
  for i in tl.static_range(n + 1):
      x = tl.load(I + i)
  if A > 0:
      x = tl.load(X)
      tl.store(X, x)
}

/-! ## Names of the Lean context -/

example (I : RegionName) : ComputeKernel :=
  let m := 4
  let half := m / 2
  triton (I : *i32) { tl.store(I + tl.arange(0, m), half) }
example (I : RegionName) : ComputeKernel :=
  have m := 4
  triton (I : *i32) { tl.store(I, m) }
example (I : RegionName) : List ComputeKernel := [1, 2].map fun n => triton (I : *i32) { tl.store(I, n) }
example : Prop := ∀ m, ∀ I : RegionName, (triton (I : *i32) { tl.store(I, m) } : ComputeKernel) = triton (I : *i32) { tl.store(I, m) }
def Size := Nat
example (I : RegionName) (n : Size) : ComputeKernel := triton (I : *i32) { tl.store(I, n) }
example (I : RegionName) (n : Fin 4) : ComputeKernel := triton (I : *i32) { tl.store(I + n, 1) }
example (I : RegionName) (n : ℕ+) : ComputeKernel := triton (I : *i32) { tl.store(I, n) }
example (I : RegionName) (n : {k : Nat // k > 0}) : ComputeKernel := triton (I : *i32) { tl.store(I, n) }
example (I : RegionName) (p : Prop) [Decidable p] : ComputeKernel := triton (I : *i32) {
  if p:
      tl.store(I, 1)
}

/-- error: `g` has the Lean type `ℕ → ℕ`; a constexpr has the type `Nat`, `Int`, `ℝ` or `Bool` -/
#guard_msgs in
example (I : RegionName) (g : Nat → Nat) : ComputeKernel := triton (I : *i32) { tl.store(I, g) }

-- The value of a `let` counts.
/-- error: Triton rejects `//` between the Python integer 7 and the Python integer 0: division by zero -/
#guard_msgs in
example (I : RegionName) : ComputeKernel :=
  let m := 2
  triton (I : *i32) { tl.store(I, 7 // (m - 2)) }

/-! ## Operations that the backend does not have

Triton removes an operation whose result reaches no write to memory. -/

example (X G : RegionName) : ComputeKernel := triton (X : *fp32, G : *fp64) {
  r = tl.load(G).to(tl.float8e5)
  tl.store(X, 1.0)
}

/-- error: the cast of fp64 to fp8e5 is not supported: the backend has no conversion from fp64 to fp8e5. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
example (X G : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, G : *fp64, A : i32 := a) {
  r = tl.load(G).to(tl.float8e5)
  s = r
  for i in range(3):
      if A > i:
          s = r
  tl.store(X, s.to(tl.float32))
}

/-- The store reads the value for one constant only. -/
example (X G : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32, G : *fp64) {
  r = tl.load(G).to(tl.float8e5)
  if b:
      tl.store(X, r.to(tl.float32))
}

/-! ## `is None`, annotations and arguments of helper functions -/

/-- error: `x` is not defined on every path to this place -/
#guard_msgs in
example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0:
      x = 1
  if x is not None:
      tl.store(L, 1)
}

example (X I : RegionName) (A : Int) : ComputeKernel := with_triton_call signature call_args [A := A] in triton {
  if A is not None:
      tl.store(I, A)
}

/-- error: Triton rejects `//` between the Python integer 1 and the Python integer 0: division by zero -/
#guard_msgs in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  K: tl.constexpr = 1 // 0
  tl.store(L, 1)
}

/-- error: Triton rejects `//` between the Python integer 1 and the Python integer 0: division by zero -/
#guard_msgs in
example (X I : RegionName) (A : Int) : ComputeKernel := with_triton_call signature call_args [A := A] in triton {
  K: tl.constexpr = 1 // 0
  tl.store(I, K)
}

/-- error: `nothing` is not defined -/
#guard_msgs in
example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0:
      K: tl.constexpr = nothing
  tl.store(L, 1)
}

def first : StatementJitFunction := triton_function (a, c) constexpr_args [] {
  return a
}

/-- error: Triton rejects `//` between the Python integer 1 and the Python integer 0: division by zero -/
#guard_msgs in
example (X I : RegionName) (A : Int) : ComputeKernel :=
    with_triton_call signature call_args [A := A] jit_functions [f := first] in triton {
  x = f(A, 1 // 0)
  tl.store(I, x)
}

/-! ## Texts -/

/-- error: `y` is not defined -/
#guard_msgs in
example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 3:
      tl.store(L, y + 1)
}

/-- error: `y` is not defined on every path to this place. This is so if `n` lies between 2 and 3. The DSL lowers one kernel for every value of the constexprs, so give the name a value on every path -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 3:
      y = 2
  if n > 1:
      tl.store(L, y + 1)
}

/-- error: `x.to`: the DSL does not read these arguments; write the dtype itself, as in `x.to(tl.float32)` -/
#guard_msgs in
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  t = X.dtype.element_ty
  x = tl.load(I)
  tl.store(X, x.to(t))
}

-- The call form has the same text as the block.
/-- error: `y` gets its value inside a compile-time `if` or loop, and the DSL does not support reading it after that; assign it before the `if` or loop too -/
#guard_msgs in
example (X I : RegionName) (A : Int) (n : Nat) : ComputeKernel := with_triton_call indexed call_args [A := A] in triton {
  for y in tl.static_range(n, n + 2):
      tl.store(I + 2, y)
  tl.store(I, y)
}

/-- error: `x` gets its value inside a compile-time `if` or loop, and the DSL does not support reading it after that; assign it before the `if` or loop too -/
#guard_msgs in
example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for s in tl.static_range(n):
      if s == 1:
          x = A
      elif s > 1:
          x = x + 1
          tl.store(L + s, x)
}

-- `y` has a value on every path. What fails is its type, for an odd `n`.
/-- error: loop: `y` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal of at most 64. Give it one type before the loop -/
#guard_msgs in
example (X I : RegionName) (A : Int) (n : Nat) : ComputeKernel := with_triton_call indexed call_args [A := A] in triton {
  x = 1
  y = 2.5
  for j in range(3):
      for t in tl.static_range(n):
          x, y = y, x
  tl.store(X, y)
}

/-- error: `.dtype.is_fp32()` is not supported: compare the element type of a pointer, as in `X.dtype.element_ty == tl.float32` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  tl.store(X, 1 if x.dtype.is_fp32() else 2)
}

/-- error: Triton rejects `d.dtype.element_ty` of a tensor descriptor: `d.dtype` is fp32 already -/
#guard_msgs in
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  d = tl.make_tensor_descriptor(X, shape=[48], strides=[1], block_shape=[4])
  x = tl.load(I).to(d.dtype.element_ty)
  tl.store(X, x)
}

/-- error: the dtype of a tensor descriptor is not supported: it is fp32; write the dtype itself -/
#guard_msgs in
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  d = tl.make_tensor_descriptor(X, shape=[48], strides=[1], block_shape=[4])
  x = tl.load(I)
  tl.store(X, x.to(d.dtype))
}

-- A constexpr that a part of the kernel defines ends with it.
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  if tl.load(I) > 0:
      s: tl.constexpr = 3
      tl.store(X, s)
  else:
      s: tl.constexpr = 4
      tl.store(X, s)
  for i in range(3):
      s: tl.constexpr = 5
      tl.store(X + i, s)
  s: tl.constexpr = 6
  tl.store(X, s)
}

/-- error: `s` is annotated as a constexpr inside a block and read after it; the DSL keeps such a constexpr in its block, so drop the annotation -/
#guard_msgs in
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  if tl.load(I) > 0:
      s: tl.constexpr = 3
  else:
      s: tl.constexpr = 3
  tl.store(X, s)
}

-- A cast to the type of a block takes the type of its numbers, but such a type makes no tensor.
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  p = tl.make_block_ptr(base=X, shape=(4,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  q = tl.make_block_ptr(base=I, shape=(4,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  x = tl.load(q)
  tl.store(p, x.to(p.dtype.element_ty) + tl.cast(x, p.type.element_ty))
}

/-- error: Triton rejects `p.dtype.element_ty` of a block pointer to fp32: it is the type of a block, and no dtype of numbers; read it from the pointer to the memory -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(base=X, shape=(4,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  tl.store(p, tl.zeros((4,), p.dtype.element_ty))
}

-- The element type of a block pointer is the type of a block, which is no type of numbers.
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, (48,), (1,), (0,), (4,), (0,))
  tl.static_assert(p.dtype.element_ty != tl.float32)
  if p.type.element_ty == tl.float32:
      tl.static_assert(False)
  q = X + 4
  if q.type.element_ty == tl.float32:
      tl.store(q, 1.0)
  else:
      tl.static_assert(False)
}

/-- error: Triton rejects tl.static_assert of False: the test is false -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, (48,), (1,), (0,), (4,), (0,))
  tl.static_assert(p.dtype.element_ty == tl.float32)
}

-- Triton compiles this one, and the text does not say otherwise.
/-- error: the DSL does not support this type: `p.dtype.element_ty` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, (48,), (1,), (0,), (4,), (0,))
  tl.store(X, tl.sum(tl.load(p), axis=0, dtype=p.dtype.element_ty))
}

-- The last index of a loop is shown by the name of the index.
/-- error: Triton rejects the values of `y` after this `if`: it was int32 before and becomes the Python integer `y`. This is so if `m` is at least 1; the DSL supports no other case either, but Triton may compile one -/
#guard_msgs in
example (L : RegionName) (A : Int) (m : Nat) : ComputeKernel := triton (L : *i64, A : i32 := A) {
  for y in range(3):
      pass
  if A > 0:
      for y in tl.static_range(m):
          pass
  tl.store(L + 9, y)
}

-- An `if` with a constexpr annotation in it is read before the others.
/-- error: Triton rejects the Python float 1.5 as a condition: a Python float cannot decide a branch -/
#guard_msgs in
example (X : RegionName) (m : Nat) : ComputeKernel := triton (X : *fp32) {
  if 1.5 or m:
      tl.store(X, 1.0)
  else:
      K: tl.constexpr = 2
}

-- `x.to` is one name to Lean. The error keeps its place in the kernel of a call too.
/--
@ +4:6...30
error: `p.dtype.element_ty` is a block type here, and Triton converts no scalar to it; name the element type of the pointer argument
-/
#guard_msgs (positions := true) in
example (X I : RegionName) (A : Int) : ComputeKernel := with_triton_call signature call_args [A := A] in triton {
  p = tl.make_block_ptr(X, (48,), (1,), (0,), (4,), (0,))
  w = A + 1
  y = w.to(p.dtype.element_ty)
  tl.store(X, y)
}

-- Triton leaves the index of a finished `range` loop undefined.
/-- error: `x`, the index of a `range` loop that has ended, is not supported: Triton leaves it undefined after the loop; give the last index a name in the loop -/
#guard_msgs in
example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = A
  for s in tl.static_range(1):
      for x in range(0, 4, 2):
          x = x + 1
  tl.store(L, x)
}

/-! ## The place of a read -/

/-- error: `j` is a variable of the kernel, and a length, a shape or a count needs a constexpr -/
#guard_msgs in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for j in range(3):
      for s in tl.static_range(j):
          tl.store(L + s, 1)
}

/-- error: `y` is a variable of the kernel, and a length, a shape or a count needs a constexpr -/
#guard_msgs in
example (L : RegionName) (b : Bool) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if b:
      y = A
      for s in tl.static_range(y):
          tl.store(L, s)
}

-- Triton compiles the kernels from here on. The DSL says that the limit is its own.
/--
error: the DSL does not support the index `s` of a `tl.static_range` loop at this place
---
error: the index `s` has no value known when the kernel is read: the type of `p[s]` would depend on it
-/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = (X, X + 3)
  for s in tl.static_range(2):
      tl.store(p[s], 1)
}

/-- error: `m` is an argument of the kernel, and a compile-time `if` or loop gives the name another value; the DSL does not support reading it after that. Use another name there -/
#guard_msgs in
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  for m in tl.static_range(n):
      pass
  tl.store(L, m)
}

-- The loops run at least once, so the text says nothing of a path without a value.
/-- error: `s` gets its value inside a compile-time `if` or loop, and the DSL does not support reading it after that; assign it before the `if` or loop too -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 0:
      for s in tl.static_range(1, n + 1):
          pass
      tl.store(L, s)
}

/-- error: `s` gets its value inside a compile-time `if` or loop, and the DSL does not support reading it after that; assign it before the `if` or loop too -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 0:
      for s in tl.static_range(n, 0, -1):
          pass
      tl.store(L, s)
}

/-- error: `s` gets its value inside a compile-time `if` or loop, and the DSL does not support reading it after that; assign it before the `if` or loop too -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 0:
      for s in tl.static_range(n, 0, -2):
          pass
      tl.store(L, s)
}

/-- error: `.dtype.is_ptr()` is not supported: compare the element type of a pointer, as in `X.dtype.element_ty == tl.float32` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  if X.dtype.is_ptr():
      tl.store(X, 1.0)
}

/-- error: Triton rejects `.dtype.is_foo`: a dtype has no such method -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  if X.dtype.is_foo():
      tl.store(X, 1.0)
}

def bools : CallSignature where
  pointers := [("T", .boolean)]
  scalars := []

/-- error: tl.make_block_ptr: a block pointer into tl.int1 memory reads and writes int8 values in Triton, which the DSL does not support; use tl.load and tl.store with an offset, or declare the argument *i8 -/
#guard_msgs in
example (T : RegionName) : ComputeKernel := with_triton_call bools call_args [] in triton {
  bp = tl.make_block_ptr(T, (16,), (1,), (0,), (4,), (0,))
  tl.store(bp, tl.load(bp))
}

/-! ## Definitions beside the kernel -/

def besideWhere (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *i32) {
  x = k
  tl.store(X + k, x)
  tl.store(X, 1 if j > 3 else 2)
} where
  k : Nat := 4
  j : Nat := n + 1

def besideLetRec (X : RegionName) : ComputeKernel :=
  let rec k : Nat := 4
  triton (X : *i32) {
    tl.store(X + k, k)
  }

mutual
def besideMutual (X : RegionName) : ComputeKernel := triton (X : *i32) {
  tl.store(X, inMutual)
}
def inMutual : Nat := 4
end

-- The kernel itself is no value.
/-- error: `itself` is not defined -/
#guard_msgs in
def itself (X : RegionName) : ComputeKernel := triton (X : *i32) {
  tl.store(X, itself)
}

/-! ## A value that Lean does not compute quickly is a value that is not known -/

def sumTo : Nat → Nat
  | 0 => 0
  | n + 1 => (n + 1) + sumTo n

example (X : RegionName) : ComputeKernel :=
  let total := sumTo 200
  triton (X : *i32) {
    tl.store(X, total)
  }

def manyItems : Nat := (List.range 200).length
def manyOnes : Nat := (List.replicate 4096 1).sum
def largePower : Nat := 2 ^ 100000

example (X : RegionName) : ComputeKernel := triton (X : *i32) {
  tl.store(X, manyItems)
  tl.store(X, manyOnes)
  tl.store(X, largePower)
}

/-! ## Many questions about one constant

The time grew with the fourth power of their number. -/

example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = A
  if n == 0:
      x = x + 0
  elif n == 1:
      x = x + 1
  elif n == 2:
      x = x + 2
  elif n == 3:
      x = x + 3
  elif n == 4:
      x = x + 4
  elif n == 5:
      x = x + 5
  elif n == 6:
      x = x + 6
  elif n == 7:
      x = x + 7
  elif n == 8:
      x = x + 8
  elif n == 9:
      x = x + 9
  elif n == 10:
      x = x + 10
  elif n == 11:
      x = x + 11
  elif n == 12:
      x = x + 12
  elif n == 13:
      x = x + 13
  elif n == 14:
      x = x + 14
  elif n == 15:
      x = x + 15
  elif n == 16:
      x = x + 16
  elif n == 17:
      x = x + 17
  elif n == 18:
      x = x + 18
  elif n == 19:
      x = x + 19
  elif n == 20:
      x = x + 20
  elif n == 21:
      x = x + 21
  elif n == 22:
      x = x + 22
  elif n == 23:
      x = x + 23
  elif n == 24:
      x = x + 24
  elif n == 25:
      x = x + 25
  elif n == 26:
      x = x + 26
  elif n == 27:
      x = x + 27
  elif n == 28:
      x = x + 28
  elif n == 29:
      x = x + 29
  tl.store(L, x)
}

example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  tl.store(L, 1 if n != 0 and n != 1 and n != 2 and n != 3 and n != 4 and n != 5 and n != 6 and n != 7 and n != 8 and n != 9 and n != 10 and n != 11 and n != 12 and n != 13 and n != 14 and n != 15 and n != 16 and n != 17 and n != 18 and n != 19 and n != 20 and n != 21 and n != 22 and n != 23 and n != 24 and n != 25 and n != 26 and n != 27 and n != 28 and n != 29 else 2)
}

example (L : RegionName) (n : Nat) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = A
  for s in tl.static_range(n):
      if s == 0:
          x = x + 0
      elif s == 1:
          x = x + 1
      elif s == 2:
          x = x + 2
      elif s == 3:
          x = x + 3
      elif s == 4:
          x = x + 4
      elif s == 5:
          x = x + 5
      elif s == 6:
          x = x + 6
      elif s == 7:
          x = x + 7
      elif s == 8:
          x = x + 8
      elif s == 9:
          x = x + 9
      elif s == 10:
          x = x + 10
      elif s == 11:
          x = x + 11
      elif s == 12:
          x = x + 12
      elif s == 13:
          x = x + 13
      elif s == 14:
          x = x + 14
      elif s == 15:
          x = x + 15
      elif s == 16:
          x = x + 16
      elif s == 17:
          x = x + 17
      elif s == 18:
          x = x + 18
      elif s == 19:
          x = x + 19
  tl.store(L, x)
}

end VeriTile.Tests.TypingWalk
