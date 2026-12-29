import VeriTile.Triton.DSL.CallSignature

/-!
# Every operator on Python integers

Python evaluates arithmetic on written numbers, constexpr names and the index of
a `tl.static_range` loop before Triton sees it: `//` rounds toward minus
infinity, and `~`, shifts, `&`, `|`, `^` and a conditional expression give
Python integers too. The result meets a tensor as one number. The accepted and
the rejected kernels were compiled with Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.PythonIntegerOperators

/-! ## Two's complement of any length -/

example : [pythonAnd (-5) 6, pythonOr (-5) 6, pythonXor (-5) 6] = [2, -1, -3] := by decide
example : [pythonAnd 6 (-5), pythonOr 6 (-5), pythonXor 6 (-5)] = [2, -1, -3] := by decide
example : [pythonAnd (-5) (-6), pythonOr (-5) (-6), pythonXor (-5) (-6)] = [-6, -5, 1] := by decide
example : [pythonAnd 5 6, pythonOr 5 6, pythonXor 5 6] = [4, 7, 3] := by decide

/-- On 8 bits they are the operations of the machine words. -/
example : ∀ a ∈ (List.range 24).map (fun k => (k : Int) - 12), ∀ b ∈ (List.range 24).map (fun k => (k : Int) - 12),
    pythonAnd a b % 256 = ((a % 256).toNat &&& (b % 256).toNat : Nat) ∧
    pythonOr a b % 256 = ((a % 256).toNat ||| (b % 256).toNat : Nat) ∧
    pythonXor a b % 256 = ((a % 256).toNat ^^^ (b % 256).toNat : Nat) := by decide

/-! ## Written numbers -/

/-- The value of the arithmetic, and the number itself. -/
def written (L : RegionName) : ComputeKernel := triton (L : *i64) {
  tl.store(L, (3 if 0 >= 4 else -7) // 2)
  tl.store(L + 1, ((1 << 1) - 5) // 2)
  tl.store(L + 2, (~3) // 3)
  tl.store(L + 3, ((-5) & 6) - ((-5) | 6) + ((-5) ^ 6))
}

example (L : RegionName) : written L = triton (L : *i64) {
  tl.store(L, -4)
  tl.store(L + 1, -2)
  tl.store(L + 2, -2)
  tl.store(L + 3, 0)
} := rfl

/-! ## The index of a loop

A loop with a `return` is written out, and its numbers are computed. A loop that
stays a loop holds the same arithmetic in its term. -/

/-- The iterations store -3, -2, -1 and -2, -1, 0. -/
def writtenOut (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(3):
      if A == i:
          return
      tl.store(L + i, ((i << 1) - 5) // 2)
      tl.store(L + 3 + i, (i - 3 if i < 2 else 0) // 2)
}

example (L : RegionName) (a : Int) : writtenOut L a = triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(3):
      if A == i:
          return
      tl.store(L + i, i - 3)
      tl.store(L + 3 + i, -2 if i == 0 else -1 if i == 1 else 0)
} := rfl

/-- The same numbers in a loop. -/
def inLoop (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(n):
      tl.store(L + i, ((i << 1) - 5) // 2)
      if ((i << 1) - 5) // 2 == -3:
          tl.store(L + i, (i - 3 if i < 2 else 0) // 2)
      if not (-(-i)):
          tl.store(L, 1)
}

/-- Signed bitwise operations need the value of the index, and take any name. -/
def signedBits (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  tl.store(L, (n - 5) & 3)
  for i in tl.static_range(4):
      tl.store(L + i, ((i - 2) & 5) + ((i - 2) | 1) * ((i - 2) ^ 3))
}

/-- error: `&`, `|` and `^` of a Python integer that may be negative: for the index of a `tl.static_range` loop the DSL computes them only where the loop count is a number of at most 64 -/
#guard_msgs (error) in
def signedBitsNamedCount (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(n):
      tl.store(L + i, (i - 5) & 3)
}

/-- error: `&`, `|` and `^` of a Python integer that may be negative: for the index of a `tl.static_range` loop the DSL computes them only where the loop count is a number of at most 64 -/
#guard_msgs (error) in
def signedBitsLongLoop (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(100):
      tl.store(L + i, (i - 5) & 3)
}

/-! ## Beside a tensor -/

/-- `&`, `|` and `^` give a named number the type of the signed tensor beside it. -/
def bitsBesideTensor (L I H : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64, I : *i32, H : *i8) {
  x = tl.load(I)
  tl.store(L, x & n)
  tl.store(L + 1, x | min(n, 3))
  tl.store(L + 2, (5 + n) ^ x)
  h = tl.load(H)
  tl.store(L + 3, h & n)
  tl.store(L + 4, h ^ (n - 5))
  tl.store(L + 5, (h << 1) + (h >> 2))
}

/-- The number is an int32, and has no value outside that type. -/
example (L I : RegionName) (n : Nat) : (triton (L : *i64, I : *i32) {
  x = tl.load(I)
  tl.store(L, x & n)
} : ComputeKernel).surfaceBody[1]? =
    some (.store .int [] (.region (Region.cast L) (.constNat 0))
      (.alg (.unsignedToInt 32 (.bitAnd .nil (.intToUnsigned 32 (.ref .int [] "x"))
        (.intToUnsigned 32 (.castNatToInt (.natFit ⟨.i32, .undefined⟩ (.constNat n))))))) .none) := rfl

/-- `2 * (q - 5)` wraps each step at 64 bits, also in a kernel with an integer argument. -/
def wrappedDifference (L Q : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, Q : *u64, A : i32 := a) {
  q = tl.load(Q)
  tl.store(L, 2 * (q - 5))
}

example (L Q : RegionName) (a : Int) : ∃ rest, (wrappedDifference L Q a).surfaceBody[2]? =
    some (.store .int [] (.region (Region.cast L) (.constNat 0)) (.alg (.intToSigned 64 (.castNatToInt
      (.mod .nat .nil (.mul .nat .nil (.constNat 2) (.mod .nat .nil rest (.constNat (2 ^ 64)))) (.constNat (2 ^ 64)))))) .none) :=
  ⟨_, rfl⟩

/-- `~` and unary `-` keep the width of the tensor. -/
def complementBesideTensor (L : RegionName) (I : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64, I : *i32) {
  x = tl.load(I)
  tl.store(L, x * (~3))
  tl.store(L + 1, x * (n * (~5)))
  tl.store(L + 2, (~3) * x // 2)
  for i in tl.static_range(-2, 1):
      tl.store(L + 5 + i, x * (-i))
  l = tl.load(L + 9)
  tl.store(L + 10, (l & ~3) + 1)
}

/-- `x * (~3)` is `x * -4`. -/
example (L I : RegionName) : (triton (L : *i64, I : *i32) {
  x = tl.load(I)
  tl.store(L, x * (~3))
  tl.store(L + 1, x // (~3))
} : ComputeKernel) = triton (L : *i64, I : *i32) {
  x = tl.load(I)
  tl.store(L, x * (-4))
  tl.store(L + 1, x // (-4))
} := rfl

/-- An unsigned byte wraps at 8 bits with a computed number too, and the number may not be negative. -/
def byteBesideNumber (L G : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64, G : *u8) {
  g = tl.load(G)
  for i in tl.static_range(3):
      g += 2 - i
      tl.store(L + i, (g + (2 - i)) // 2)
      if g + (2 - i) > 100:
          tl.store(L, 1)
  tl.store(L + 4, g + (2 - n))
  g *= -(~n)
  tl.store(L + 5, g)
}

/-- An unsigned number has no signed operand here: the number of names is a Python integer. -/
def numberBesideUnsigned (L U Q : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64, U : *u32, Q : *u64) {
  u = tl.load(U)
  q = tl.load(Q)
  u += n - 1
  if u > n - 1:
      tl.store(L, u + (n - 1))
  tl.store(L + 1, q % (n + 1 - 1))
  tl.store(L + 2, tl.where(u > 3, u, n - 1))
  for i in tl.static_range(-2, 1):
      tl.store(U + 3 + i, u * (-i))
}

/-- error: a negative Python integer beside a uint8 tensor: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def negativeBesideByte (L G : RegionName) : ComputeKernel := triton (L : *i64, G : *u8) {
  g = tl.load(G)
  for i in tl.static_range(2):
      g -= (~i) + 1 - 1
  tl.store(L, g)
}

/- `if A > 0:` gives one width to a number on both paths. -/
def complementOnPath (L I : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, I : *i32, A : i32 := a) {
  y = tl.load(I)
  if A > 0:
      y = y - (~7)
  tl.store(L, y)
}

/-! ## Division by zero -/

/-- error: division by zero: Python raises ZeroDivisionError when Triton compiles this -/
#guard_msgs (error) in
def zeroDivisorOfIndex (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(2):
      tl.store(L, (-n) % (i % 0))
}

/-- A path that Python does not evaluate does not divide. -/
def dividesOnOnePath (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i32) {
  for i in tl.static_range(2):
      tl.store(L + i, (i // i) if (i - 2) >= n else (i - i))
}

/-! ## A known condition selects one path -/

/-- Triton compiles the second path only. -/
def deadPath (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0 and 0 > 1:
      x = tl.load(L)
  else:
      x = A
  if A > 0 or True:
      y = 1
  tl.store(L, x + y)
}

/-- Each iteration selects its own path. -/
def deadPathInIteration (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      if not i:
          x = tl.load(L)
      else:
          x = A
      tl.store(L + i, x)
}

/-! ## The index after the loop -/

/-- The second loop defines `i` as a constexpr again. -/
def indexAgain (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      tl.store(L + i, 1)
  if A > 0:
      for i in tl.static_range(3):
          tl.store(L + i, 2)
  i = A
  tl.store(L, i)
}

/-- error: `i` is the index of a `tl.static_range` loop, and a path of a runtime `if` makes it a tensor; Triton rejects this. Use another name -/
#guard_msgs (error) in
def indexInBranch (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      tl.store(L + i, 1)
  if A > 0:
      for i in range(A):
          tl.store(L + i, 2)
}

/-- error: `i` is the index of a `tl.static_range` loop, and a `for` or `while` loop makes it a tensor; Triton rejects this. Use another name -/
#guard_msgs (error) in
def indexInLoop (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      tl.store(L + i, 1)
  for j in range(3):
      i = A
      tl.store(L, i)
}

/-- A `for` loop leaves `i` the constexpr that it was. -/
def indexRestoredInLoop (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      tl.store(L + i, 1)
  for j in range(3):
      i = A
      tl.store(L + 3, i)
      for i in tl.static_range(3):
          tl.store(L + i, 2)
}

/-- error: `i` is a tensor before a path of a runtime `if`, which makes it the index of a `tl.static_range` loop; Triton rejects this. Use another name -/
#guard_msgs (error) in
def tensorBecomesIndex (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  i = A
  if A > 0:
      for i in tl.static_range(2):
          tl.store(L + i, 2)
}

/-- error: `i` is a tensor before a path of a runtime `if`, which makes it the index of a `tl.static_range` loop; Triton rejects this. Use another name -/
#guard_msgs (error) in
def rangeIndexBecomesIndex (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in range(2):
      tl.store(L + i, 1)
  if A > 0:
      for i in tl.static_range(2):
          tl.store(L + i, 2)
}

/-- error: `i` is the index of a `tl.static_range` loop, and a path of a runtime `if` makes it a tensor; Triton rejects this. Use another name -/
#guard_msgs (error) in
def namedCountIndexInBranch (L : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(n):
      tl.store(L + i, 1)
  if A > 0:
      i = A
      tl.store(L, i)
}

/-! ## A number held by a variable is a tensor -/

/-- error: tl.arange: `u` is a variable of the kernel, and both bounds must be constexpr: Triton rejects this -/
#guard_msgs (error) in
def tensorAsLength (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  s, u = A, 4
  x = tl.arange(0, u)
  tl.store(L + x, x)
}

/-- One assignment to two names is two assignments. -/
def twoNames (L X : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, X : *fp32, A : i32 := a) {
  s, u = A, 64
  p = tl.make_block_ptr(X, (u,), (1,), (0,), (4,), (0,))
  tl.store(p, tl.load(p))
  tl.store(L, (s - u) // 2)
}

/-! ## A moved block pointer after a `return` -/

/-- Triton compiles the read: a store follows the last `if` with a `return`. -/
def movedThenStored (X L : RegionName) (a b : Int) : ComputeKernel := triton (X : *fp32, L : *i64, A : i32 := a, B : i32 := b) {
  q = tl.make_block_ptr(X, (32,), (1,), (0,), (4,), (0,))
  p = tl.advance(q, (A,))
  if B == 1:
      q = tl.advance(p, (4,))
      if A > B:
          return
      tl.store(L, 1)
  else:
      return
  tl.store(q, tl.load(q))
}

/-! ## A path that Triton does not visit

A division by zero in it is no error, and has no value here. -/

def divisionInUnvisitedPath (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  tl.store(L, (3 // (4 % 0)) if n < 1 else (n - 1))
  if n > 2:
      tl.store(L + 1, 5 // 0)
}

/-- Triton reads the operands of `and` and `or` up to the first one that decides. -/
def divisionAfterDecision (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0 and 0 and 5 // 0:
      tl.store(L, 1)
  if 1 or A == 5 // 0:
      tl.store(L, 2)
}

/-- error: division by zero: Python raises ZeroDivisionError when Triton compiles this -/
#guard_msgs (error) in
def divisionBeforeDecision (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in tl.static_range(2):
      if A == 5 // i and i:
          tl.store(L, 1)
}

/-- error: Triton reads this operand, which divides by zero or shifts by a negative count, for some values of the constexpr names before it only; the DSL reads every operand -/
#guard_msgs (error) in
def divisionAfterName (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 3 and 5 // 0 > 1:
      tl.store(L, 1)
}

/-- error: Triton reads this condition, which divides by zero or shifts by a negative count, for some values of the constexpr names only; the DSL knows its value and keeps no operand of it -/
#guard_msgs (error) in
def divisionInKnownCondition (L : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if n > 3:
      if A == 5 // 0 and 0:
          tl.store(L, 1)
}

/-- error: division by zero: Python raises ZeroDivisionError when Triton compiles this -/
#guard_msgs (error) in
def divisionInVisitedPath (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 2:
      tl.store(L + 1, 5 // 0)
}

/-! ## A condition that is a float

`and` and `or` give one of their operands. -/

/-- Each of these conditions is a Bool or a tensor. -/
def floatsInConditions (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if not 1.5:
      tl.store(L, 1)
  if 1.5 and A > 0:
      tl.store(L, 2)
  if A > 3 and (A > 0 or 1.5):
      tl.store(L, 3)
}

/-- error: a Python float is not a condition in Triton: `if` takes an integer, a Bool or a tensor -/
#guard_msgs (error) in
def floatAfterTensor (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  if A > 0 and 0.0:
      tl.store(L, 1)
}

/-- error: this condition is a Python float for some values of the constexpr names in it, and Triton rejects it then; the DSL needs a condition that never is one. Write a comparison -/
#guard_msgs (error) in
def floatForSomeNames (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  if n > 5 and 1.5:
      tl.store(L, 1)
}

/-! ## A name after the index of a loop -/

/-- An `if` whose two paths both make the name an index is accepted. -/
def indexOnBothPaths (L : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, A : i32 := a) {
  for i in range(2):
      tl.store(L + i, 1)
  if A > 0:
      for i in tl.static_range(2):
          tl.store(L + i, 2)
  else:
      for i in tl.static_range(1, 3):
          if A < i:
              return
}
