import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-! A loop that reuses the index name of a loop around it, if one of the two is a `tl.static_range` loop
(`DSL/Typing/PythonNames.lean`). For Triton 3.7.1 the name is one Python variable: an inner loop leaves its last
number in it, and a loop without iterations leaves it alone. Triton accepts every kernel that the DSL accepts here,
for some of the constants at least. -/

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false

namespace VeriTile.Tests.ReusedIndexNames
open VeriTile.Triton

/-! ## Values -/

/-- Both stores are to cell 1: `h` is the number of the inner loop there. -/
def simplest (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(2):
      for h in tl.static_range(2):
          pass
      tl.store(L + h, 7)
  tl.store(L + 5, h)
}

example (s : BlockState) :
    ∃ t, exec (simplest "L").toAlgKernel s = some t ∧ t.readMemValue .int "L" 1 = 7 ∧ t.readMemValue .int "L" 5 = 1 ∧ t.mem "L" 0 = s.mem "L" 0 := by
  simp [simplest, exec, stepStmts, stepStmt, evalOp, NumericDType.add, NumericDType.sub, MemCell.of,
    BlockState.readMemValue, BlockState.readMemTyped, BlockState.writeMemTyped, MemCell.readAs]

/-- Without an iteration of the inner loop, `h` is the index of the outer one. -/
def maybeEmpty (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(2):
      for h in tl.static_range(n):
          pass
      tl.store(L + h, 7)
}

example (s : BlockState) :
    ∃ t, exec (maybeEmpty "L" 0).toAlgKernel s = some t ∧ t.readMemValue .int "L" 0 = 7 ∧ t.readMemValue .int "L" 1 = 7 := by
  simp [maybeEmpty, exec, stepStmts, stepStmt, evalOp, NumericDType.add, NumericDType.sub, MemCell.of,
    BlockState.readMemValue, BlockState.readMemTyped, BlockState.writeMemTyped, MemCell.readAs]

example (s : BlockState) :
    ∃ t, exec (maybeEmpty "L" 2).toAlgKernel s = some t ∧ t.readMemValue .int "L" 1 = 7 ∧ t.mem "L" 0 = s.mem "L" 0 := by
  simp [maybeEmpty, exec, stepStmts, stepStmt, evalOp, NumericDType.add, NumericDType.sub, MemCell.of,
    BlockState.readMemValue, BlockState.readMemTyped, BlockState.writeMemTyped, MemCell.readAs]

/-- The inner loop has the number of the outer one as its end. -/
def ownEnd (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(1, 2):
      for h in tl.static_range(h):
          pass
      tl.store(L + h, 7)
}

example (s : BlockState) :
    ∃ t, exec (ownEnd "L").toAlgKernel s = some t ∧ t.readMemValue .int "L" 0 = 7 ∧ t.mem "L" 1 = s.mem "L" 1 := by
  simp [ownEnd, exec, stepStmts, stepStmt, evalOp, NumericDType.add, NumericDType.sub, MemCell.of,
    BlockState.readMemValue, BlockState.readMemTyped, BlockState.writeMemTyped, MemCell.readAs]

/-- A loop that goes down, and numbers below zero. -/
def down (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(1):
      for h in tl.static_range(1, -2, -1):
          pass
      tl.store(L + 3 + h, h)
}

example (s : BlockState) :
    ∃ t, exec (down "L").toAlgKernel s = some t ∧ t.readMemValue .int "L" 2 = -1 ∧ t.mem "L" 3 = s.mem "L" 3 := by
  simp [down, exec, stepStmts, stepStmt, evalOp, NumericDType.add, NumericDType.sub, MemCell.of,
    BlockState.readMemValue, BlockState.readMemTyped, BlockState.writeMemTyped, MemCell.readAs]

/-- The name is a tensor after the assignment, and a number again after the next loop. -/
def twoKinds (L : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  h = A
  for h in tl.static_range(1):
      h = h + A
      tl.store(L, h)
      for h in tl.static_range(n):
          pass
      tl.store(L + 1, h)
}

example (s : BlockState) :
    ∃ t, exec (twoKinds "L" 5 0).toAlgKernel s = some t ∧ t.readMemValue .int "L" 0 = 5 ∧ t.readMemValue .int "L" 1 = 5 := by
  simp [twoKinds, exec, stepStmts, stepStmt, evalOp, NumericDType.add, NumericDType.sub, MemCell.of,
    BlockState.readMemValue, BlockState.readMemTyped, BlockState.writeMemTyped, MemCell.readAs]

example (s : BlockState) :
    ∃ t, exec (twoKinds "L" 5 2).toAlgKernel s = some t ∧ t.readMemValue .int "L" 0 = 5 ∧ t.readMemValue .int "L" 1 = 1 := by
  simp [twoKinds, exec, stepStmts, stepStmt, evalOp, NumericDType.add, NumericDType.sub, MemCell.of,
    BlockState.readMemValue, BlockState.readMemTyped, BlockState.writeMemTyped, MemCell.readAs]

/-! ## Kernels that Triton accepts -/

/-- Two arms of a run-time `if` assign the name. -/
example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = A
  for h in tl.static_range(3):
      for h in tl.static_range(2):
          pass
      if A > 0:
          h = x
      else:
          h = x
      tl.store(L + 1, h)
}

example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for h in tl.static_range(3):
      for h in tl.static_range(4):
          pass
      if A > 0:
          h = A
          for h in tl.static_range(2):
              pass
      else:
          h = A + 5
          for h in tl.static_range(3):
              pass
      tl.store(L + 1, h)
}

example (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for q in tl.static_range(3):
      for q in tl.static_range(2):
          pass
      if A > 0:
          h = A
          for h in tl.static_range(2):
              tl.store(L + 9, h)
      else:
          h = A + 5
          for h in tl.static_range(3):
              pass
      tl.store(L + q, h)
}

/-- Starts and ends that read the name. -/
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(0, 5, 2):
      for h in tl.static_range(h, 4):
          pass
      tl.store(L + (3 - h) * (3 - h), 1)
}

example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(n):
      for h in tl.static_range(5):
          pass
      tl.store(L + (3 - h) * (3 - h), 1)
}

example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(0, 5, 2):
      for j in tl.static_range(h, 4):
          for h in tl.static_range(3):
              pass
      tl.store(L + (j - h) * (j - h), 1)
}

example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(3):
      for h in tl.static_range(2):
          pass
      for j in tl.static_range(h, 2):
          pass
      tl.store(L + h, j)
}

example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(3):
      for h in tl.static_range(2):
          pass
      for j in tl.static_range(h):
          tl.store(L + 10 + j, 1)
      tl.store(L + h, h + 5)
}

example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for n in tl.static_range(3):
      for j in tl.static_range(1, n):
          if j > 0:
              for n in tl.static_range(2):
                  pass
  tl.store(L + 41, n)
}

/-- A loop under a compile-time `if`. Which number the name has depends on the constants and the iteration. -/
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(2):
      if h > 0 and q > 0:
          for h in tl.static_range(5):
              pass
      for q in tl.static_range(2):
          pass
      tl.store(L + h, 1)
  tl.store(L + 19, h)
}

example (I L : RegionName) (n : Nat) (m : Nat) (k : Nat) (b : Bool) : ComputeKernel := triton (I : *i32, L : *i64) {
  for k in tl.static_range(m):
      if not b:
          for k in tl.static_range(3, 0, -1):
              tl.store(I + 38, k + 1)
      else:
          k = n
  tl.store(L + 41, k * 2)
}

example (L : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  q = 1
  for h in tl.static_range(n):
      if q > 0:
          for h in tl.static_range(3, 0, -1):
              pass
      if h > 1:
          tl.store(L + 18, A)
  tl.store(L + 41, h * 2)
}

example (L : RegionName) (m : Nat) : ComputeKernel := triton (L : *i64) {
  q = 0
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if q > 0:
              for h in tl.static_range(5):
                  pass
          for q in tl.static_range(2):
              pass
      tl.store(L + h, 1)
}

example (L : RegionName) (n : Nat) (m : Nat) : ComputeKernel := triton (L : *i64) {
  h = 0.5
  for h in tl.static_range(m):
      for j in tl.static_range(1, n):
          if h > 0 and j > 0:
              for h in tl.static_range(n + 1):
                  pass
  tl.store(L + 41, h)
}

example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(3):
      for j in tl.static_range(n):
          if h == 1:
              for h in tl.static_range(5):
                  pass
      tl.store(L + h, 1)
  tl.store(L + 19, h)
}

example (L : RegionName) (m : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
      tl.store(L + h, 1)
  for q in tl.static_range(2):
      for q in tl.static_range(3):
          pass
      tl.store(L + 13, q)
}

example (L : RegionName) (m : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
          for q in tl.static_range(1):
              for q in tl.static_range(2):
                  pass
              tl.store(L + 13, q)
      tl.store(L + h, 1)
}

example (L : RegionName) (n : Nat) (m : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(n):
      for j in tl.static_range(m):
          if h == 1:
              for h in tl.static_range(2):
                  tl.store(L + 20 + h, j)
      tl.store(L + h, 1)
  for q in tl.static_range(2):
      for q in tl.static_range(3):
          pass
      tl.store(L + 13, q)
}

/-- A loop under a run-time `if`: Triton gives the name its number from before the `if` again. -/
example (L : RegionName) (a : Int) (m : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
      if A > 0:
          for h in tl.static_range(2):
              pass
      tl.store(L + h, 1)
}

example (L : RegionName) (a : Int) (m : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for h in tl.static_range(3):
      for j in tl.static_range(m):
          if h > 0:
              for h in tl.static_range(5):
                  pass
          if A > 0:
              for h in tl.static_range(2):
                  pass
      tl.store(L + h, 1)
}

example (L : RegionName) (a : Int) (n : Nat) (m : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = A
  for h in tl.static_range(n):
      if A > 0:
          for h in tl.static_range(2):
              pass
      tl.atomic_add(L + 7, A + h)
      for j in tl.static_range(4):
          tl.store(L + 7, j - m)
          if h > 0:
              for h in tl.static_range(n):
                  tl.store(L + 2, h)
          for q in tl.static_range(0, 5, 2):
              tl.store(L + q * 2 + h % 2, q - m)
              tl.atomic_add(L + 3, x)
              if A > 0:
                  for q in tl.static_range(m):
                      tl.store(L + 0, q)
              tl.store(L + 3, q - m)
      tl.atomic_add(L + h + 7, x)
  for c in range(2):
      tl.store(L + 5, 1)
  tl.store(L + 20, x)
}

/-- A `range` loop around, and one inside that takes the name. -/
example (L : RegionName) (a : Int) (n : Nat) (m : Nat) (k : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = 0
  y = 1
  h = n
  q = 7
  for h in tl.static_range(1, 4):
      for q in tl.static_range(2):
          for h in range(2):
              x = k
              x = h if h > 1 else h
      for h in tl.static_range(n):
          tl.store(L + 1, A)
      for h in tl.static_range(n + 1):
          for q in tl.static_range(m):
              if h > 0:
                  tl.store(L + 2, h)
      if q < 0 and A > 0:
          tl.store(L + 3, (q * 1))
          tl.store(L + 4, x)
  for h in tl.static_range(m, n):
      tl.store(L + 5, q)
      h = h
  q = n
  tl.store(L + 44, x)
  tl.store(L + 45, h)
}

example (X L : RegionName) (a : Int) (n : Nat) (m : Nat) (k : Nat) (b : Bool) : ComputeKernel := triton (X : *fp32, L : *i64, A : i32 := a) {
  x = 0
  y = 1
  h = 2
  q = n
  for q in tl.static_range(n):
      for q in tl.static_range(m):
          tl.store(L + 1, h)
      for q in tl.static_range(4, 0, -1):
          for h in tl.static_range(m):
              if h == 2:
                  q = h
              tl.store(L + 2, x)
          for q in tl.static_range(2):
              q = h
          o = tl.arange(0, 4)
          tl.store(L + 4 * 3 + o, o * 1, mask=o < h)
      if b:
          for q in tl.static_range(n + 1):
              y = q
              for q in tl.static_range(1, n):
                  y = (h - 2)
                  x = q if q > 1 else h
                  x = k
      else:
          if h == 0:
              tl.store(L + 4, q)
          else:
              for q in tl.static_range(3):
                  q = (h - n)
      for q in range(h):
          tl.store(L + 5, x)
          tl.store(L + 6, A)
  x = h if h == m else h
  for q in tl.static_range(1, n):
      tl.store(L + 7, h)
      tl.store(L + 8, (h * m))
      for h in tl.static_range(m):
          for q in tl.static_range(m, n):
              tl.store(X + 9, tl.load(X + 10) * q)
  tl.store(L + 44, x)
}

/-! ## Rejected kernels -/

/-! Triton rejects these two for every value of the constants. -/
/-- error: `h` is the index of a loop inside another loop with the same index name, and one path of this `if` makes it a tensor, and the other one leaves a Python integer in it; Triton rejects the kernel for all constants for which this is so; use another name for one of the indices -/
#guard_msgs (error) in
example (L : RegionName) (a : Int) (n : Nat) (m : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = n
  y = 1
  h = 2
  for q in tl.static_range(1, 4):
      for n in tl.static_range(0, 6, 2):
          tl.store(L + 1, h)
      for q in tl.static_range(m):
          for n in range(A):
              n = A
      tl.store(L + 2, n)
      for q in tl.static_range(2):
          for h in tl.static_range(0, 6, 2):
              if q < 2 and A > 0:
                  h = h
          tl.store(L + 3, q)
  tl.store(L + 44, x)
  tl.store(L + 45, q)
}

/-- error: `h` is the index of a loop inside another loop with the same index name, and one path of this `if` leaves a Python integer in it, and the other one a tensor; Triton rejects the kernel for all constants for which this is so; use another name for one of the indices -/
#guard_msgs (error) in
example (X L : RegionName) (a : Int) (n : Nat) (m : Nat) (b : Bool) : ComputeKernel := triton (X : *fp32, L : *i64, A : i32 := a) {
  x = n
  y = 1
  h = m
  q = m
  for q in tl.static_range(3):
      for q in range(A):
          x = h if h != m else h
          if A > 0:
              x, h = q, x
          else:
              if A > 1 and h > 2:
                  x = min(h, n) if h == m else h
                  q = q
              else:
                  x, q = h, x
      for q in tl.static_range(5):
          for h in tl.static_range(1, 4):
              tl.store(L + 1, A)
              x = A if A > 2 else h
              if A > 2:
                  tl.store(X + 2, tl.load(X + 3) * h)
      y = q
      x += h
      x = q if b else q
  tl.store(X + 4, tl.load(X + 5) * q)
  tl.store(L + 44, x)
  tl.store(L + 45, q)
}

/-! With `n` 0 and `b` true, or `n` 1 and `b` false, one arm leaves a number and the other one a tensor, and Triton rejects the kernel. -/
/-- error: `h` is the index of a loop inside another loop with the same index name, and one path of this `if` makes it a tensor, and the other one leaves a Python integer in it; Triton rejects the kernel for all constants for which this is so; use another name for one of the indices -/
#guard_msgs (error) in
example (L : RegionName) (a : Int) (n : Nat) (b : Bool) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for h in tl.static_range(3):
      for h in tl.static_range(4):
          pass
      if A > 0:
          h = A
          for h in tl.static_range(n):
              pass
      else:
          h = A + 7
          if b:
              for h in tl.static_range(3):
                  pass
      tl.store(L + 1, h)
}

/-! Triton rejects a run-time loop that makes a tensor of the number. -/
/-- error: Triton rejects the change of `h` in this loop: it is the Python integer 0 before the loop and cannot change in it. This is so if `n` is 0; Triton rejects the kernel in every other case too -/
#guard_msgs (error) in
example (L : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for h in tl.static_range(2):
      for h in tl.static_range(n):
          pass
      for u in range(2):
          h = A
      tl.store(L + 1, h)
}

/-! A shape needs a number that is the same for all constants and iterations. -/
/-- error: `h` is the index of a loop inside another loop with the same index name, and the DSL needs its number here when it reads the kernel, which is not one number for all constants and iterations; use another name for one of the indices -/
#guard_msgs (error) in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(1, 3):
      for h in tl.static_range(n):
          pass
      x = tl.sum(tl.full((h,), 1, tl.int32), axis=0)
      tl.store(L + h, x)
}

/-! A finished `range` index has no value. -/
/-- error: `h`, the index of a `range` loop that has ended, is not supported: Triton leaves it undefined after the loop; give the last index a name in the loop -/
#guard_msgs (error) in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for h in tl.static_range(2):
      for h in range(2):
          pass
      tl.store(L + h, 1)
}

/-! A compile-time `if` that asks for a Python float made from the name. -/
/-- error: a Python float computed from a tl.static_range index stays a Python constant in Triton and takes its type where it is used; write the expression where the tensor uses it -/
#guard_msgs (error) in
example (X : RegionName) (n : Nat) (m : Nat) : ComputeKernel := triton (X : *fp32) {
  h = 0.5
  for h in tl.static_range(n):
      for h in tl.static_range(m):
          pass
  x = h * 2.0
  for h in tl.static_range(2):
      pass
  tl.store(X + h, x)
}

/-! A constexpr that is no integer before the loop. -/
/-- error: `b` is a constexpr and the index of a loop inside another loop with the same index name, and it is no integer before the loop; use another name for the index -/
#guard_msgs (error) in
example (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  for b in tl.static_range(3):
      for b in tl.static_range(2):
          tl.store(L + b, 1)
}

/-! An int64 argument in the name before the loops: the loops leave a Python integer in it, so `x` is an int32
tensor and the shift drops the bits above 31. -/

def argumentCall : CallSignature where
  pointers := [("L", .i64)]
  scalars := [("W", .i64)]

def argumentBefore (L : RegionName) (W : Int) : ComputeKernel := with_triton_call argumentCall call_args [W := W] in triton {
  h = W
  for h in tl.static_range(2):
      for h in tl.static_range(2):
          pass
  x = h + 1
  tl.store(L, x << 31)
}

/-- The shift is one of 32 bits. -/
example (L : RegionName) (W : Int) : (argumentBefore L W).surfaceBody.getLast? = some
    (.store .int [] (.region L (.constNat 0)) (.alg (.intFit ⟨IntType.i32, FitKind.wraps⟩
      (.mul .int .nil (.ref .int [] "x") (.castNatToInt (.shiftLeft .nil (.full [] (.constNat 1)) (.constNat 31))))))
      .none) := rfl

/-! A `range` loop on one path of a run-time `if`: after it the name has no defined value, not the one from before. -/
/-- error: `h` is the index of a loop inside another loop with the same index name, and it was the index of a `range` loop that has ended; Triton leaves it undefined after the loop; use another name for one of the indices -/
#guard_msgs (error) in
example (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i64, A : i32 := A) {
  h = A
  if A > 1:
      for h in range(2):
          for h in tl.static_range(2):
              pass
  tl.store(L + 1, h)
}

/-- An assignment after that `if` gives the name a value again. -/
example (L : RegionName) (A : Int) : ComputeKernel := triton (L : *i64, A : i32 := A) {
  h = A
  if A > 1:
      for h in range(2):
          for h in tl.static_range(2):
              pass
  h = A + 2
  tl.store(L + 1, h)
}

end VeriTile.Tests.ReusedIndexNames
