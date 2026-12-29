import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.KernelLemmas.WhileInvariant
import VeriTile.Triton.Source

/-!
A `while` whose number of iterations is not fixed when it starts is
`Stmt.whileLoop`: it tests its condition before every iteration, and has a
result only when it ends. The accepted and rejected forms are those of the
Triton 3.7.1 compiler.
-/

namespace VeriTile.Tests.WhileLoops

open VeriTile.Triton

/-! ## Accepted -/

def doubling (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i < 100:
      i = i * 2
  tl.store(I, i)
}

/-- The loop is a statement of its own, not a `range` loop. -/
example (I : RegionName) : ∃ c body,
    (doubling I).surfaceBody[1]? = some (.whileLoop c body) := ⟨_, _, rfl⟩

def notEqual (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i != 0:
      i = i // 2
  tl.store(I, i)
}

def conjunction (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  k = 0
  while i > 0 and k < 10:
      i = i // 2
      k += 1
  tl.store(I, k)
}

def bothBits (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while (i > 0) & (i < 9):
      i = i * 2
  tl.store(I, i)
}

def negated (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while not i > 5:
      i += 3
  tl.store(I, i)
}

def flag (I : RegionName) : ComputeKernel := triton (I : *i32) {
  bound = tl.load(I)
  i = 0
  go = bound > 0
  while go:
      i += 1
      go = i < bound
  tl.store(I, i)
}

/-- `False` before the loop becomes a Bool tensor that the loop carries. -/
def literalFlag (I : RegionName) : ComputeKernel := triton (I : *i32) {
  bound = tl.load(I)
  i = 0
  done = False
  while not done:
      i += 1
      done = i > bound
  tl.store(I, i)
}

def halving (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  while x > 1.0:
      x = x * 0.5
  tl.store(X, x)
}

/-- The bound is read again before every iteration. -/
def loadedBound (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = 0
  while i < tl.load(I):
      tl.store(I, i)
      i += 1
  tl.store(I + 1, i)
}

example (I : RegionName) : ∃ c body,
    (loadedBound I).surfaceBody[1]? = some (.whileLoop c body) := ⟨_, _, rfl⟩

def scan (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = 0
  while tl.load(I + i) > 0:
      i += 1
  tl.store(I, i)
}

def movingBound (I : RegionName) : ComputeKernel := triton (I : *i32) {
  n = tl.load(I)
  i = 0
  while i < n:
      n -= 1
      i += 1
  tl.store(I, i)
}

def tiles (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  s = tl.zeros([8], dtype=tl.float32)
  while i > 0:
      s += tl.load(X + i + tl.arange(0, 8))
      i -= 3
      i = i // 2
  tl.store(X + tl.arange(0, 8), s)
}

def nested (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  if i > 3:
      while i > 0:
          j = i
          while j > 0:
              j = j // 2
          i = i - 2
          i = i + j
  tl.store(I, i)
}

/-- An integer literal that the loop carries is an int32 tensor. -/
def carriedLiteral (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = 0
  s = 1
  while i < tl.load(I):
      s = s * 2
      i += s
  tl.store(I, s)
}

def widened (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  i = tl.load(I)
  k = tl.load(L)
  while i > 0:
      k += i
      i -= 1
  tl.store(L, k)
}

def wrapper (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while tl.condition(i > 0, disable_licm=True):
      i = i // 2
  tl.store(I, i)
}

/-- `pass` is a body. This loop does not end when it starts. -/
def endless (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i > 0:
      pass
  tl.store(I, i)
}

/-- The atomic operation runs before every test. -/
def spin (I : RegionName) : ComputeKernel := triton (I : *i32) {
  while tl.atomic_cas(I, 0, 1) == 1:
      pass
  tl.store(I, 0)
}

/-- A loop carries the offset of a block pointer. -/
def blockPointerOffset (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  b = tl.make_block_ptr(X, shape=(8,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  i = tl.load(I)
  k = 0
  while i > 0:
      k = k + 4
      i = i // 2
  b = tl.advance(b, (k,))
  tl.store(b, tl.zeros((4,), dtype=tl.float32))
}

/- Triton 3.7.1 cannot compile a `while` loop that carries a block pointer. -/
/-- error: `b` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def carriedBlockPointer (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  b = tl.make_block_ptr(X, shape=(8,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  i = tl.load(I)
  while i > 0:
      b = tl.advance(b, (4,))
      i = i // 2
  tl.store(b, tl.zeros((4,), dtype=tl.float32))
}

/-- An unsigned counter wraps below zero and the loop goes on from there. -/
def unsignedDown (U : RegionName) : ComputeKernel := triton (U : *u32) {
  a = tl.load(U)
  while a > 2:
      a -= 5
  tl.store(U, a)
}

/-- A variable that holds a literal is a tensor, also when no iteration
assigns it. -/
def unassignedLiteral (I : RegionName) : ComputeKernel := triton (I : *i32) {
  q = 10
  while q == 3:
      pass
  tl.store(I, q)
}

/-- The atomic runs before every iteration, beside a load. -/
def atomicAndLoad (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  i = 0
  while tl.atomic_add(I, 1) < 5 and tl.load(L) > 0:
      i += 1
      while tl.atomic_add(I, 2) < 7:
          i += 3
  tl.store(I, i)
}

/-- Every memory call of a statement that holds an atomic is computed on its
own, from left to right. -/
def orderOfEvaluation (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  c = tl.load(I) + tl.atomic_add(I, tl.load(I + 1)) + tl.load(I)
  tl.store(L + tl.atomic_add(I, 1), tl.load(L) + tl.atomic_xchg(I, c))
}
def orderWrittenOut (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  v0 = tl.load(I)
  v1 = tl.load(I + 1)
  v2 = tl.atomic_add(I, v1)
  v3 = tl.load(I)
  c = v0 + v2 + v3
  a0 = tl.atomic_add(I, 1)
  a1 = tl.load(L)
  a2 = tl.atomic_xchg(I, c)
  tl.store(L + a0, a1 + a2)
}
example (I L : RegionName) :
    (orderOfEvaluation I L).surfaceBody.length = (orderWrittenOut I L).surfaceBody.length := rfl

/-- A variable that holds an integer keeps its type through a loop and may be
the offset of a random call. -/
def randomCondition (X : RegionName) (seed : Int) : ComputeKernel :=
  triton (X : *fp32, s : i32 := seed) {
  i = 0
  while tl.rand(s, i) < 0.5:
      i += 1
  tl.store(X + i, 1.0)
}

def randomInBody (X L : RegionName) (seed : Int) : ComputeKernel :=
  triton (X : *fp32, L : *i64, s : i32 := seed) {
  i = tl.load(L)
  y = 0.0
  while y < 3.0:
      y += tl.rand(s, i)
      i = i - 1
  for k in range(0, 4):
      y += tl.rand(s, i)
      i += 1
  tl.store(X, y)
}

/-- A pointer may move within its elements, and a `tl.static_range` loop may
leave it at another type. -/
def scans (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = X + tl.program_id(0)
  while tl.load(p) > 0.0:
      p += 1
  tl.store(p, 1.0)
}

/-! ## Rejected, as Triton rejects them -/

/-- error: loop: `p` is pointer<fp32> before the loop and pointer<fp64> after its body; Triton rejects that in a `range` or `while` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal -/
#guard_msgs (error) in
def pointerChanges (X D I : RegionName) : ComputeKernel :=
  triton (X : *fp32, D : *fp64, I : *i32) {
  p = X
  i = tl.load(I)
  while i > 0:
      p = D
      i = i // 2
  tl.store(p, 1.0)
}

/-- error: loop: `p` is pointer<int32> before the loop and pointer<int64> after its body; Triton rejects that in a `range` or `while` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal -/
#guard_msgs (error) in
def pointerChangesInRange (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  p = I
  for i in range(3):
      p = L
  tl.store(p, 1)
}


/-- error: while: the condition is known when the kernel is compiled; Triton rejects this -/
#guard_msgs (error) in
def alwaysTrue (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = 0
  while True:
      i += 1
  tl.store(I, i)
}

/-- error: while: the condition is known when the kernel is compiled; Triton rejects this -/
#guard_msgs (error) in
def knownOr (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = 0
  while i < 3 or True:
      i += 1
  tl.store(I, i)
}

/-- error: while: the condition is known when the kernel is compiled; Triton rejects this -/
#guard_msgs (error) in
def constexprCondition (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  i = 0
  while n > 3:
      i += 1
  tl.store(I, i)
}

/-- error: while: the condition must be a Bool; Triton rejects a number here -/
#guard_msgs (error) in
def integerCondition (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i:
      i = i // 2
  tl.store(I, i)
}

/-- error: while: the condition must be a Bool; Triton rejects a number here -/
#guard_msgs (error) in
def floatCondition (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  while x:
      x = x * 0.5
  tl.store(X, x)
}

#guard_msgs (drop error) in
def tensorCondition (I : RegionName) : ComputeKernel := triton (I : *i32) {
  v = tl.load(I + tl.arange(0, 8))
  while v > 0:
      v = v - 1
  tl.store(I + tl.arange(0, 8), v)
}

#guard_msgs (drop error) in
def changesType (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i > 0:
      i = tl.cast(i, tl.int64) - 1
  tl.store(I, i)
}

#guard_msgs (drop error) in
def literalBecomesFloat (I X : RegionName) : ComputeKernel := triton (I : *i32, X : *fp32) {
  i = 0
  s = 1
  while i < tl.load(I):
      s = s * 0.5
      i += 1
  tl.store(X, s)
}

#guard_msgs (drop error) in
def definedInside (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i > 0:
      y = i * 2
      i = i // 2
  tl.store(I, y)
}

#guard_msgs (drop error) in
def breaks (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i > 0:
      i = i // 2
      if i > 5:
          break
  tl.store(I, i)
}

#guard_msgs (drop error) in
def continues (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i > 0:
      i = i // 2
      if i > 5:
          continue
  tl.store(I, i)
}

#guard_msgs (drop error) in
def returns (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i > 0:
      i = i // 2
      if i > 5:
          return
  tl.store(I, i)
}

#guard_msgs (drop error) in
def whileElse (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while i > 0:
      i = i // 2
  else:
      i = 7
  tl.store(I, i)
}

#guard_msgs (drop error) in
def chained (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  while 0 < i < 9:
      i = i * 2
  tl.store(I, i)
}

end VeriTile.Tests.WhileLoops
