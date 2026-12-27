import VeriTile.Triton.DSL.CallSignature

/-!
# Atomics inside larger expressions

Every memory call of such a statement runs on its own, in the order and under
the conditions Triton 3.7.1 runs it. The accepted and the rejected kernels were
compiled with Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.AtomicEvaluationOrder

/-- Only the chosen branch of `a if c else b` runs. -/
def choice (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = tl.atomic_add(I, 1) if tl.load(I) > 3 else tl.load(L).to(tl.int32)
  tl.store(I, v)
}
def choiceWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  __atomic_value_0 = tl.load(I)
  if __atomic_value_0 > 3:
      __atomic_value_1 = tl.atomic_add(I, 1)
  else:
      __atomic_value_1 = tl.load(L).to(tl.int32)
  v = __atomic_value_1
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (choice I L n).surfaceBody = (choiceWrittenOut I L n).surfaceBody := rfl

/-- A compile-time constant decides whether the rest of an `and` runs. -/
def constantFirst (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if n > 3 and tl.atomic_add(I, 1) > 0:
      v = 1
  tl.store(I, v)
}
def constantFirstWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if not (n > 3):
      __atomic_value_0 = False
  else:
      __atomic_value_0 = tl.atomic_add(I, 1) > 0
  if n > 3 and __atomic_value_0:
      v = 1
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (constantFirst I L n).surfaceBody = (constantFirstWrittenOut I L n).surfaceBody := rfl

/-- What stands before the constant has run. -/
def constantLast (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if tl.atomic_add(I, 1) > 0 or n > 3:
      v = 1
  tl.store(I, v)
}
def constantLastWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  __atomic_value_0 = tl.atomic_add(I, 1)
  if __atomic_value_0 > 0 or n > 3:
      v = 1
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (constantLast I L n).surfaceBody = (constantLastWrittenOut I L n).surfaceBody := rfl

/-- `if` conditions, the bound of `range`, which Triton visits twice, and `+=`. -/
def conditions (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if tl.atomic_add(I, 1) < tl.load(I):
      v = 1
  for k in range(tl.atomic_add(I, 1)):
      v += tl.atomic_add(I, k) + tl.load(I)
  tl.store(I, v)
}
def conditionsWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  __atomic_value_0 = tl.atomic_add(I, 1)
  __atomic_value_1 = tl.load(I)
  if __atomic_value_0 < __atomic_value_1:
      v = 1
  __atomic_value_2 = tl.atomic_add(I, 1)
  __atomic_value_3 = tl.atomic_add(I, 1)
  for k in range(__atomic_value_3):
      __atomic_value_4 = tl.atomic_add(I, k)
      __atomic_value_5 = tl.load(I)
      v += __atomic_value_4 + __atomic_value_5
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (conditions I L n).surfaceBody = (conditionsWrittenOut I L n).surfaceBody := rfl

/-- The condition of an `elif` runs only when the first one failed. -/
def laterBranch (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if tl.load(I) > 3:
      v = 1
  elif tl.atomic_add(I, 1) > 2:
      v = 2
  tl.store(I, v)
}
def laterBranchWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if tl.load(I) > 3:
      v = 1
  else:
      __atomic_value_0 = tl.atomic_add(I, 1)
      if __atomic_value_0 > 2:
          v = 2
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (laterBranch I L n).surfaceBody = (laterBranchWrittenOut I L n).surfaceBody := rfl

/-- `and` binds more tightly than `or`. -/
def mixedChain (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if tl.load(I) > 1 and tl.atomic_add(I, 1) > 90 or tl.load(L) > 9:
      v = 1
  tl.store(I, v)
}
def mixedChainWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  __atomic_value_0 = tl.load(I)
  __atomic_value_1 = tl.atomic_add(I, 1)
  __atomic_value_2 = tl.load(L)
  if __atomic_value_0 > 1 and __atomic_value_1 > 90 or __atomic_value_2 > 9:
      v = 1
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (mixedChain I L n).surfaceBody = (mixedChainWrittenOut I L n).surfaceBody := rfl

/-- The keyword arguments of a call run before the positional ones. -/
def keywordsFirst (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  tl.store(I + 5, tl.atomic_add(I, 1), mask=tl.atomic_xchg(I, 9) > 2)
}
def keywordsFirstWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  __atomic_value_0 = tl.atomic_xchg(I, 9)
  __atomic_value_1 = tl.atomic_add(I, 1)
  tl.store(I + 5, __atomic_value_1, mask=__atomic_value_0 > 2)
}
example (I L : RegionName) (n : Nat) :
    (keywordsFirst I L n).surfaceBody = (keywordsFirstWrittenOut I L n).surfaceBody := rfl

/-- The condition runs before the chosen branch, also when only it holds an atomic. -/
def conditionFirst (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = tl.load(I) if tl.atomic_add(I, 1) > 3 else 4
  tl.store(I, v)
}
def conditionFirstWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  __atomic_value_0 = tl.atomic_add(I, 1)
  if __atomic_value_0 > 3:
      __atomic_value_1 = tl.load(I)
  else:
      __atomic_value_1 = 4
  v = __atomic_value_1
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (conditionFirst I L n).surfaceBody = (conditionFirstWrittenOut I L n).surfaceBody := rfl

/-- A constant inside parentheses decides the chain around them too. -/
def constantInside (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if (n > 3 and tl.load(I) < 4) and tl.atomic_add(I, 1) > 2:
      v = 1
  tl.store(I, v)
}
def constantInsideWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  if not (n > 3):
      __atomic_value_0 = False
  else:
      __atomic_value_0 = tl.load(I) < 4
  if not (n > 3):
      __atomic_value_1 = False
  else:
      __atomic_value_1 = tl.atomic_add(I, 1) > 2
  if (n > 3 and __atomic_value_0) and __atomic_value_1:
      v = 1
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (constantInside I L n).surfaceBody = (constantInsideWrittenOut I L n).surfaceBody := rfl

/-- `tl.range` visits its bound once. -/
def tlRange (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  for k in tl.range(tl.atomic_add(I, 1)):
      v += k
  tl.store(I, v)
}
def tlRangeWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = 0
  __atomic_value_0 = tl.atomic_add(I, 1)
  for k in range(0, __atomic_value_0):
      v += k
  tl.store(I, v)
}
example (I L : RegionName) (n : Nat) :
    (tlRange I L n).surfaceBody = (tlRangeWrittenOut I L n).surfaceBody := rfl

/-- The condition of a `return`. -/
def returns (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  if tl.atomic_add(I, 1) > 2:
      return
  tl.store(I, 1)
}
def returnsWrittenOut (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  __atomic_value_0 = tl.atomic_add(I, 1)
  if __atomic_value_0 > 2:
      return
  tl.store(I, 1)
}
example (I L : RegionName) (n : Nat) :
    (returns I L n).surfaceBody = (returnsWrittenOut I L n).surfaceBody := rfl

/-- error: if: a conditional expression or an `and` or `or` with an atomic is an integer of one width on one path through this `if` and of another width on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs (error) in
def branchWidths (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  v = tl.atomic_add(L, 1) if tl.load(I) > 1 else 3
  tl.store(L, v)
}

/-! ### Integer types of the branches of `if` -/

/-- An integer literal is an int32 tensor. -/
def sameType (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  x = tl.load(I)
  if x > 5:
      x = 5
  y = tl.load(L)
  if y > 5:
      y = y + 5
  tl.store(L, y + x)
}

/-- error: if: `x` is an integer of one width on one path through this `if` and of another width on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs (error) in
def literalNarrows (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  x = tl.load(L)
  if x > 5:
      x = 5
  tl.store(L, x)
}

/-- error: if: `x` is an integer of one width on one path through this `if` and of another width on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs (error) in
def literalWidens (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  x = 0
  u = tl.load(L)
  if u > 0:
      x = x + u
  tl.store(L, x)
}

/-- error: if: `x` is an integer of one width on one path through this `if` and of another width on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs (error) in
def pathsDiffer (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  u = tl.load(L)
  if u > 0:
      x = u
  else:
      x = 0
  tl.store(L, x)
}

/-- error: if: `x` is an integer of one width on one path through this `if` and of another width on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs (error) in
def bothWiden (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  x = 0
  if tl.load(I) > 0:
      x = tl.load(L)
  else:
      x = tl.load(L)
  tl.store(L, x)
}

end VeriTile.Tests.AtomicEvaluationOrder
