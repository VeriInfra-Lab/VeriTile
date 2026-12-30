import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-! Values that Python computes when Triton 3.7.1 reads a kernel, and arguments that
Triton checks: `and` and `or` of numbers, the index of a loop after the loop, the
conversions of `tl.fma`, the type of a block pointer, and tensor descriptors. Two kernels
that are equal here are the same program in Triton. -/

namespace VeriTile.Tests.PythonLogicAndIndices
open VeriTile.Triton

/-! ## `and` and `or` give an operand -/

example (X : RegionName) (b : Bool) :
    (triton (X : *fp32) { tl.store(X, b and 2.5) } : ComputeKernel) =
      triton (X : *fp32) { tl.store(X, 2.5 if b else False) } := rfl

example (X : RegionName) (b : Bool) (n : Nat) :
    (triton (X : *fp32) { tl.store(X, b or n) } : ComputeKernel) =
      triton (X : *fp32) { tl.store(X, True if b else n) } := rfl

example (L : RegionName) (n : Nat) (k : Int) :
    (triton (L : *i64) { tl.store(L, n and k) } : ComputeKernel) =
      triton (L : *i64) { tl.store(L, k if n != 0 else 0) } := rfl

example (X : RegionName) (r : ℝ) (n : Nat) :
    (triton (X : *fp32) { tl.store(X, r or 2.5) } : ComputeKernel) =
      triton (X : *fp32) { tl.store(X, r if r != 0.0 else 2.5) } := rfl

/-- Python multiplies the chosen number in double precision. -/
example (X : RegionName) (b : Bool) :
    (triton (X : *fp32) { tl.store(X, (b and 0.1) * 3) } : ComputeKernel) =
      triton (X : *fp32) { tl.store(X, (0.1 if b else False) * 3) } := rfl

/-- A tensor is the value where the constexpr does not decide, on either side of it. -/
example (L : RegionName) (a : Int) (n : Nat) :
    (triton (L : *i64, A : i32 := a) { tl.store(L, n and A) } : ComputeKernel) =
      triton (L : *i64, A : i32 := a) { tl.store(L, A if n != 0 else 0) } := rfl

example (L : RegionName) (a : Int) (n : Nat) :
    (triton (L : *i64, A : i32 := a) { tl.store(L, A or n) } : ComputeKernel) =
      triton (L : *i64, A : i32 := a) { tl.store(L, n if n != 0 else A) } := rfl

example (X : RegionName) (b : Bool) (n : Nat) :
    (triton (X : *fp32) { tl.store(X, 1 if not (n and b) else 2) } : ComputeKernel) =
      triton (X : *fp32) { tl.store(X, 1 if not (n != 0 and b) else 2) } := rfl

/-- A chain is read as a whole: each operand is written for its test and for its value. -/
example (I : RegionName) (n m k : Nat) :
    (triton (I : *i32) { tl.store(I, (n or m) or k or 3) } : ComputeKernel) =
      triton (I : *i32) { tl.store(I, n if n != 0 else (m if m != 0 else (k if k != 0 else 3))) } := rfl

example (I : RegionName) (n m : Nat) : ComputeKernel := triton (I : *i32) {
  tl.store(I, n or m or (n - 1) or (m - 1) or (n - 2) or (m - 2) or (n - 3) or (m - 3)
    or (n - 4) or (m - 4) or (n - 5) or (m - 5) or (n - 6) or (m - 6) or (n - 7) or (m - 7))
  tl.store(I + 1, n and m and (n - 1) and (m - 1) and (n - 2) and (m - 2) and (n - 3) and (m - 3)
    and (n - 4) and (m - 4) and (n - 5) and (m - 5) and (n - 6) and (m - 6) and (n - 7) and (m - 7))
}

/-- Conditions in a row that give the same value are one condition. -/
example (I : RegionName) (n m : Nat) :
    (triton (I : *i32) {
      x = n > 0 and m > 0 and n > 1 and m > 1 and n > 2 and m > 2 and n > 3 and m > 3 and 3
      tl.store(I, x)
    } : ComputeKernel) = triton (I : *i32) {
      x = 3 if (n > 0 and m > 0 and n > 1 and m > 1 and n > 2 and m > 2 and n > 3 and m > 3) else False
      tl.store(I, x)
    } := rfl

/-- Conditions and numbers in turn, of three types: the chain has one path for each. -/
example (X : RegionName) (n m : Nat) (b : Bool) : ComputeKernel := triton (X : *fp32) {
  x = n > 0 and m and n > 1 and (n - 1) and m > 1 and (m - 1) and n > 2 and (n - 2) and b and 3.5
  tl.store(X, x)
}

/-- False is 0 as an offset, and Triton reads True there as -1. -/
example (L : RegionName) (b : Bool) :
    (triton (L : *i64) { tl.store(L + (b and 2), 1) } : ComputeKernel) =
      triton (L : *i64) { tl.store(L + (2 if b else False), 1) } := rfl

example (L : RegionName) :
    (triton (L : *i64) { tl.store(L + False, 1) } : ComputeKernel) =
      triton (L : *i64) { tl.store(L + 0, 1) } := rfl

example (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  x = b and 2
  tl.store(L + x, 1)
}

/-- `max` and `min` of a written Bool and a number give one of the two. -/
example (X : RegionName) :
    (triton (X : *fp32) {
      tl.store(X, max(False, 2))
      tl.store(X + 1, min(True, 0.5))
    } : ComputeKernel) = triton (X : *fp32) {
      tl.store(X, 2)
      tl.store(X + 1, 0.5)
    } := rfl

/-- A name that holds an integer first may hold a float or a Bool later. -/
example (L : RegionName) (a : Int) (b : Bool) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  x = A
  x = not b or 0.0
  tl.store(L, x)
}

/-- Each of two integers fills a tensor of floats. -/
example (X : RegionName) (n : Nat) :
    (triton (X : *fp32) { tl.store(X, tl.sum(tl.full((4,), n and 2, tl.float32))) } : ComputeKernel) =
      triton (X : *fp32) {
        tl.store(X, tl.sum((tl.full((4,), 2, tl.float32) if n != 0 else tl.full((4,), 0, tl.float32))))
      } := rfl

/-- A bound of `range` that is False is 0. -/
example (X : RegionName) (b : Bool) :
    (triton (X : *fp32) {
      for i in range(b and 2):
          tl.store(X + i, 1.0)
    } : ComputeKernel) = triton (X : *fp32) {
      for i in range(2 if b else 0):
          tl.store(X + i, 1.0)
    } := rfl

/-- error: range: for some values of the constexprs a bound is a Bool, and Triton reads True as -1 here; write the integer, for example `(1 if c else 0)` -/
#guard_msgs in
example (X : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32) {
  for i in range(b or 2):
      tl.store(X + i, 1.0)
}

/-- A tensor that is the value is compared with zero. -/
example (X : RegionName) (a : Int) (n : Nat) :
    (triton (X : *fp32, A : i32 := a) {
      if n and A:
          tl.store(X, 1.0)
    } : ComputeKernel) = triton (X : *fp32, A : i32 := a) {
      if (n != 0) and (A != 0):
          tl.store(X, 1.0)
    } := rfl

/-- The index of a `tl.static_range` loop is a Python integer. -/
example (X : RegionName) (n : Nat) :
    (triton (X : *fp32) {
      for i in tl.static_range(n):
          tl.store(X + i, 3 * (i and 2.5))
    } : ComputeKernel) = triton (X : *fp32) {
      for i in tl.static_range(n):
          tl.store(X + i, 3 * (2.5 if i != 0 else False))
    } := rfl

/-- No execution where the condition is false: the operand of the comparison has no value then. -/
def requires (condition : Op .bool []) : Stmt :=
  .ifThen (.lt .nat .nil (.natRequire condition (.constNat 1)) (.constNat 0)) []

def noExecution : Stmt := requires (.constBool Bool.false)

/-- Triton rejects the Python float where `b` is false, and that path does not run. -/
example (L : RegionName) (b : Bool) (n : Nat) :
    (triton (L : *i64) {
      if (n if b else 1.5):
          tl.store(L, 1)
    } : ComputeKernel).body =
      [requires (.constBool b), .ifThenElse (.constBool b)
        [.ifThen (.ne .nat .nil (.constNat n) (.constNat 0))
          [.store .int [] (.region (Region.cast L) (.constNat 0)) (.castNatToInt (.constNat 1)) .none]]
        [noExecution]] := rfl

/-- `x or 1.5` gives the index where that is not zero, and a float in the first iteration. So
Triton takes the kernel only where the loop has no iteration. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      for i in tl.static_range(n):
          if i or 1.5:
              tl.store(L, 1)
    } : ComputeKernel).body = [requires (.eq .nat .nil (.constNat n) (.constNat 0))] := rfl

/-- The same for the condition of a choice. -/
example (L : RegionName) (b : Bool) :
    (triton (L : *i64) { tl.store(L, 1 if b and 1.5 else 2) } : ComputeKernel).body =
      [requires (.boolNot (.constBool b)), .ifThenElse (.constBool b) [noExecution]
        [.store .int [] (.region (Region.cast L) (.constNat 0))
          (.castNatToInt (.ite (.constBool Bool.false) (.constNat 1) (.constNat 2))) .none]] := rfl

example (X : RegionName) (r : ℝ) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, 1 if r and n else 3)
  if 1 if r and (n or 2.5) else 3:
      tl.store(X + 1, 1.0)
}

/-- Triton visits the float for `n > 3` only. -/
example (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  s = 3
  if n > 3:
      if s or 1.5:
          tl.store(X, 1.0)
}

/-- `A and n` is the number 0 for `n = 0`. Else it is the int32 tensor `A`, and Triton rejects `not A`. -/
example (X : RegionName) (a : Int) (n : Nat) : (triton (X : *fp32, A : i32 := a) {
      if not (A and n):
          tl.store(X, 1.0)
    } : ComputeKernel).surfaceBody =
    ComputeStmt.ifThen (.lt .nat .nil (.natRequire (.eq .nat .nil (.constNat n) (.constNat 0)) (.constNat 1)) (.constNat 0)) [] :: (triton (X : *fp32, A : i32 := a) {
      tl.store(X, 1.0)
    } : ComputeKernel).surfaceBody := rfl

/-! ## The index of a loop after the loop -/

/-- The second loop leaves its last index, not that of the first. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      for i in tl.static_range(2):
          pass
      for i in tl.static_range(n):
          pass
      tl.store(L, i)
    } : ComputeKernel).body.getLast? =
      some (.store .int [] (.region (Region.cast L) (.constNat 0)) (.castNatToInt (.ref .nat [] "i")) .none) := rfl

/-- The same where the second loop has a signed register. -/
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(2):
      pass
  for i in tl.static_range(n, 0, -1):
      pass
  tl.store(L, i)
}

/-- error: `i`, the index of a `range` loop that has ended, is not supported: Triton leaves it undefined after the loop; give the last index a name in the loop -/
#guard_msgs in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(2):
      pass
  for i in range(3):
      pass
  tl.store(L, i)
}

/-! Where a compile-time condition decides whether the loop runs, the index has its old value
on the path without the loop, and a read on the other path has no execution. -/

example (L : RegionName) (b : Bool) :
    (triton (L : *i64) {
      i = 7
      if b:
          for i in range(3):
              pass
      tl.store(L, i)
    } : ComputeKernel).body.getLast? =
      some (.ifThenElse (.constBool b) [noExecution]
        [.store .int [] (.region (Region.cast L) (.constNat 0)) (.ref .int [] "i") .none]) := rfl

/-- Also where the other path gives the name another type. -/
example (X : RegionName) (a : Int) (b : Bool) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  i = A
  if b:
      for i in range(3):
          pass
  else:
      i = 1.5
  tl.store(X, i)
}

/-- A `tl.static_range` loop with a named count may run no iteration. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      i = 7
      for s in tl.static_range(n):
          for i in range(3):
              pass
      tl.store(L, i)
    } : ComputeKernel).body.getLast? =
      some (.ifThenElse (.ne .nat .nil (.constNat n) (.constNat 0)) [noExecution]
        [.store .int [] (.region (Region.cast L) (.constNat 0)) (.ref .int [] "i") .none]) := rfl

/-- The index of a `tl.static_range` loop is read from its own register where the loop ran, and
the name keeps the float from before where it did not. -/
example (X : RegionName) (n : Nat) :
    (triton (X : *fp32) {
      x = 1.5
      for x in tl.static_range(n):
          pass
      tl.store(X, x)
    } : ComputeKernel).body.getLast? =
      some (.ifThenElse (.ne .nat .nil (.constNat n) (.constNat 0))
        [.store .real [] (.region X (.constNat 0)) (.natToReal (.ref .nat [] "x")) .none]
        [.store .real [] (.region X (.constNat 0)) (.ref .real [] "x") .none]) := rfl

/-- The loop over `x` is inside another loop and nothing reads `x`, so its float does no harm. -/
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  x = 1.5
  for t in tl.static_range(m, 0, -1):
      for x in tl.static_range(n):
          tl.store(L, t)
}

/-- The body reads `x` only where it is assigned in the same iteration. -/
example (X L : RegionName) (n m : Nat) : ComputeKernel := triton (X : *fp32, L : *i64) {
  x = 1.5
  for t in tl.static_range(m):
      x = tl.load(X)
      tl.store(X + 1, x)
      for x in tl.static_range(n):
          tl.store(L, t)
}

/-- error: `x`, the index of a `tl.static_range` loop, also gets a value from another loop or an assignment, and the DSL has no register for the one that Triton takes here. Use another name there -/
#guard_msgs in
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  x = 1.5
  for t in tl.static_range(m):
      for x in tl.static_range(n):
          tl.store(L, t)
  tl.store(L + 1, x)
}

/-- The body gives the index a value in another register than the name had before. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      y = 7
      for y in tl.static_range(n):
          y = y + 1
      tl.store(L, y)
    } : ComputeKernel).body.getLast? =
      some (.ifThenElse (.ne .nat .nil (.constNat n) (.constNat 0))
        [.store .int [] (.region (Region.cast L) (.constNat 0)) (.castNatToInt (.ref .nat [] "y")) .none]
        [.store .int [] (.region (Region.cast L) (.constNat 0)) (.ref .int [] "y") .none]) := rfl

/-- error: `y`, the index of a `tl.static_range` loop, also gets a value from another loop or an assignment, and the DSL has no register for the one that Triton takes here. Use another name there -/
#guard_msgs in
example (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  y = 7
  for j in tl.static_range(n):
      tl.store(L + j, y)
      for y in tl.static_range(m):
          y = y * 2
}

/-- The second loop has another register for the index than the first, and the last number of
the first loop is in it where the second one runs no iteration. -/
example (L : RegionName) (n : Nat) :
    (triton (L : *i64) {
      i = 7
      for i in tl.static_range(n):
          pass
      for i in tl.static_range(n, 0, -1):
          tl.store(L + i, 1)
      tl.store(L, i)
    } : ComputeKernel).body.getLast? =
      some (.store .int [] (.region (Region.cast L) (.constNat 0)) (.ref .int [] "i") .none) := rfl

/-- error: `i`, the index of a `tl.static_range` loop, also gets a value from another loop or an assignment, and the DSL has no register for the one that Triton takes here. Use another name there -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  i = 7
  for i in tl.static_range(n):
      i = i + 1
  for i in tl.static_range(n, 0, -1):
      i = i - 1
  tl.store(L, i)
}

/-- An iteration after the first starts with the index undefined. -/
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  i = 7
  for s in tl.static_range(n):
      tl.store(L + s, i)
      for i in range(3):
          pass
}

/-! The loop has ended on each path. -/

/-- error: `i`, the index of a `range` loop that has ended, is not supported: Triton leaves it undefined after the loop; give the last index a name in the loop -/
#guard_msgs in
example (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  i = 7
  if b:
      for i in range(3):
          pass
  else:
      for i in range(2):
          pass
  tl.store(L, i)
}

/-- The index is a Python integer, which takes the type of a narrow float beside it. -/
example (X H : RegionName) (n : Nat) :
    (triton (X : *fp32, H : *fp16) {
      for i in tl.static_range(n):
          tl.store(X + i, tl.load(H) * (i + 1))
    } : ComputeKernel) = triton (X : *fp32, H : *fp16) {
      for i in tl.static_range(n):
          tl.store(X + i, tl.load(H) * tl.cast(i + 1, tl.float16))
    } := rfl

/-! ## Loops around loops over one name -/

/-- After a runtime `if` or a `range` loop Triton goes back to the number from before,
also where a loop inside used the register of the index. -/
example (L : RegionName) (a : Int) (n : Nat) :
    (triton (L : *i64, A : i32 := a) {
      for i in tl.static_range(3):
          pass
      if A > 0:
          for i in tl.static_range(n):
              pass
      tl.store(L, i)
    } : ComputeKernel) = triton (L : *i64, A : i32 := a) {
      for i in tl.static_range(3):
          pass
      if A > 0:
          for i in tl.static_range(n):
              pass
      tl.store(L, 2)
    } := rfl

/-- error: `i`, the index of a `tl.static_range` loop, also gets a value from another loop or an assignment, and the DSL has no register for the one that Triton takes here. Use another name there -/
#guard_msgs in
example (L : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  i = 7
  for i in tl.static_range(n):
      pass
  if A > 0:
      for i in tl.static_range(n):
          pass
  tl.store(L, i)
}

/-! ## `tl.fma` and `tl.clamp` join two integers first -/

example (X U : RegionName) :
    (triton (X : *fp32, U : *u32) { tl.store(X, tl.fma(tl.load(U), -1, tl.load(X))) } : ComputeKernel) =
      triton (X : *fp32, U : *u32) {
        tl.store(X, tl.fma(tl.load(U), tl.cast(-1, tl.uint32), tl.load(X)))
      } := rfl

/-- A constexpr integer beside a float is converted from its own value, also outside int32. -/
example (X : RegionName) (r : Nat) :
    (triton (X : *fp32) { tl.store(X, tl.fma(tl.load(X), r, 1.0)) } : ComputeKernel) =
      triton (X : *fp32) { tl.store(X, tl.fma(tl.load(X), tl.cast(r, tl.float32), 1.0)) } := rfl

example (X : RegionName) (r n : Nat) :
    (triton (X : *fp32) { tl.store(X, tl.fma(r, n, tl.load(X))) } : ComputeKernel) =
      triton (X : *fp32) {
        tl.store(X, tl.fma(tl.cast(r, tl.float32), tl.cast(n, tl.float32), tl.load(X)))
      } := rfl

/-- Beside an int32 tensor it is uint32 where that is the first type that holds it. -/
example (X I : RegionName) (r : Nat) : ComputeKernel := triton (X : *fp32, I : *i32) {
  tl.store(X, tl.fma(tl.load(I), r, tl.load(X)))
}

/-- Here -1 meets a float, the lower bound beside the upper one. -/
example (X U : RegionName) :
    (triton (X : *fp32, U : *u32) { tl.store(X, tl.clamp(-1, tl.load(U), tl.load(X))) } : ComputeKernel) =
      triton (X : *fp32, U : *u32) {
        tl.store(X, tl.clamp(tl.cast(-1, tl.float32), tl.load(U), tl.load(X)))
      } := rfl

/-! ## The element type of a block pointer is a block type -/

example (X : RegionName) :
    (triton (X : *fp32) {
      bp = tl.make_block_ptr(X, (8,), (1,), (0,), (4,), (0,))
      tl.store(X, 1 if bp.dtype.element_ty == tl.float32 else 2)
    } : ComputeKernel) = triton (X : *fp32) {
      bp = tl.make_block_ptr(X, (8,), (1,), (0,), (4,), (0,))
      tl.store(X, 2)
    } := rfl

/-- A block is converted to the element type. -/
example (X H : RegionName) :
    (triton (X : *fp32, H : *fp16) {
      bp = tl.make_block_ptr(X, (8,), (1,), (0,), (4,), (0,))
      tl.store(bp, tl.load(H + tl.arange(0, 4)).to(bp.dtype.element_ty))
    } : ComputeKernel) = triton (X : *fp32, H : *fp16) {
      bp = tl.make_block_ptr(X, (8,), (1,), (0,), (4,), (0,))
      tl.store(bp, tl.load(H + tl.arange(0, 4)).to(tl.float32))
    } := rfl

/-- A scalar of that type stays as it is, and Triton converts no other to a block type. -/
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  bp = tl.make_block_ptr(X, (8,), (1,), (0,), (4,), (0,))
  tl.store(X, tl.load(X).to(bp.dtype.element_ty))
}

/-- error: `bp.dtype.element_ty` is a block type here, and Triton converts no scalar to it; name the element type of the pointer argument -/
#guard_msgs in
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  bp = tl.make_block_ptr(X, (8,), (1,), (0,), (4,), (0,))
  tl.store(X, tl.load(I).to(bp.dtype.element_ty))
}

/-! ## Tensor descriptors -/

/-- error: tensor descriptor load: an offset must be a scalar; Triton rejects a tensor -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  d = tl.make_tensor_descriptor(X, shape=[48], strides=[1], block_shape=[4])
  x = d.load([tl.arange(0, 4)])
  tl.store(X, tl.sum(x))
}

/-- error: tensor descriptor store: an offset must be a scalar; Triton rejects a tensor -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  d = tl.make_tensor_descriptor(X, shape=[48], strides=[1], block_shape=[4])
  d.store([tl.zeros((1,), tl.int32)], tl.zeros((4,), tl.float32))
}

/-- error: tl.make_tensor_descriptor: an entry of the shape or the strides must be a scalar; Triton rejects a tensor -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  d = tl.make_tensor_descriptor(X, shape=[tl.arange(0, 4)], strides=[1], block_shape=[4])
  tl.store(X, tl.sum(d.load([0])))
}

/-- error: tl.make_tensor_descriptor: an entry of the shape or the strides must be an integer; Triton rejects a Python float -/
#guard_msgs in
example (X : RegionName) (r : ℝ) : ComputeKernel := triton (X : *fp32) {
  d = tl.make_tensor_descriptor(X, shape=[r], strides=[1], block_shape=[4])
  tl.store(X, tl.sum(d.load([0])))
}

/-- error: tl.make_tensor_descriptor: Triton holds an entry of the shape in int32, and 3000000000 does not fit -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  d = tl.make_tensor_descriptor(X, shape=[3000000000], strides=[1], block_shape=[4])
  tl.store(X, tl.sum(d.load([0])))
}

/-- An entry of the shape is an int32 number, whatever type it has. -/
example (X U : RegionName) :
    (triton (X : *fp32, U : *u32) {
      d = tl.make_tensor_descriptor(X, shape=[tl.load(U)], strides=[1], block_shape=[4])
      tl.store(X, tl.sum(d.load([0])))
    } : ComputeKernel) = triton (X : *fp32, U : *u32) {
      d = tl.make_tensor_descriptor(X, shape=[tl.cast(tl.load(U), tl.int32)], strides=[1], block_shape=[4])
      tl.store(X, tl.sum(d.load([0])))
    } := rfl

/-- An atomic takes an integer of the width of memory, and reads its bits as memory does. -/
example (U : RegionName) :
    (triton (U : *u32) {
      d = tl.make_tensor_descriptor(U, shape=[48], strides=[1], block_shape=[4])
      d.atomic_max([8], tl.arange(0, 4) - 2)
    } : ComputeKernel) = triton (U : *u32) {
      d = tl.make_tensor_descriptor(U, shape=[48], strides=[1], block_shape=[4])
      d.atomic_max([8], (tl.arange(0, 4) - 2).to(tl.uint32))
    } := rfl

example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  d = tl.make_tensor_descriptor(I, shape=[48], strides=[1], block_shape=[4])
  d.atomic_or([8], tl.arange(0, 4))
}

/-- error: Triton rejects an atomic_add of int64 through a tensor descriptor of int32: the value must have the type of memory; cast it -/
#guard_msgs in
example (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  d = tl.make_tensor_descriptor(I, shape=[48], strides=[1], block_shape=[4])
  d.atomic_add([8], tl.load(L + tl.arange(0, 4)))
}

end VeriTile.Tests.PythonLogicAndIndices
