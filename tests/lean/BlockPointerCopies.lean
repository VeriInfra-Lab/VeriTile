import VeriTile.Triton.DSL.CallSignature

/-!
# Copies of a block pointer and constexpr annotations in a loop

Triton 3.7.1 rejects a block pointer that a runtime condition chose, or that a
`while` loop carries, where the pointer is read; and an annotated name where a
statement that Triton visits defines it again. The accepted and the rejected
kernels were compiled with Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.BlockPointerCopies

/-! ## A pointer that nothing reads -/

def carriedAndNotRead (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  k = 0
  while k < A:
      p = tl.advance(p, (0, 16))
      k += 1
}

/-- error: `p` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def carriedAndRead (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  k = 0
  while k < A:
      p = tl.advance(p, (0, 16))
      k += 1
  tl.store(p, tl.load(p))
}

def chosenAndCopied (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  if A > 0:
      p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 16), (16, 16), (1, 0))
  q = p
  r = tl.advance(p, (0, 16))
}

/- A copy and a moved copy of a lost pointer are lost too. -/
/-- error: `q` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def chosenAndCopyRead (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  if A > 0:
      p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 16), (16, 16), (1, 0))
  q = tl.advance(p, (0, 16))
  tl.store(q, 1.0)
}

def chosenInLoop (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  for k in range(4):
      if A > k:
          p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 16), (16, 16), (1, 0))
}

/-! ## A pointer that a loop carries -/

/- An iteration may keep the pointer of the one before it. -/
/-- error: `p` is a block pointer that the loop carries to its next iteration after an `if` chose it; Triton cannot compile this. Make the block pointer inside the iteration and carry its offsets -/
#guard_msgs (error) in
def chosenInIteration (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  for k in range(4):
      if A > k:
          p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 16), (16, 16), (1, 0))
          tl.store(p, 1.0)
}

/-- No iteration reads the pointer that enters it. -/
def madeInIteration (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  for k in range(4):
      p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 16), (16, 16), (1, 0))
      if A > k:
          p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 16), (16, 16), (1, 0))
          tl.store(p, 1.0)
}

def movedInRange (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  for k in range(4):
      p = tl.advance(p, (0, 16))
      tl.store(X, 1.0)
}

/- The same move in a `while` loop. -/
/-- error: `p` is a block pointer that the loop carries to its next iteration of a `while` loop; Triton cannot compile this. Make the block pointer inside the iteration and carry its offsets -/
#guard_msgs (error) in
def movedInWhile (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  k = 0
  while k < A:
      p = tl.advance(p, (0, 16))
      tl.store(X, 1.0)
      k += 1
}

def madeInWhile (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  k = 0
  while k < A:
      p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 16), (16, 16), (1, 0))
      tl.store(X, 1.0)
      k += 1
}

/- The loop stays because `k` is read after it. -/
/-- error: `p` is a block pointer that the loop carries to its next iteration of a `while` loop; Triton cannot compile this. Make the block pointer inside the iteration and carry its offsets -/
#guard_msgs (error) in
def movedForCount (L X : RegionName) (a : Int) : ComputeKernel := triton (L : *i64, X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  k = 0
  while k < A:
      p = tl.advance(p, (0, 16))
      k += 1
  tl.store(L, k)
}

/- The pointer was a choice before the loop. -/
/-- error: `p` is a block pointer that the loop carries to its next iteration after an `if` chose it; Triton cannot compile this. Make the block pointer inside the iteration and carry its offsets -/
#guard_msgs (error) in
def chosenBeforeLoop (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  if A > 0:
      p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 16), (16, 16), (1, 0))
  for k in range(4):
      p = tl.advance(p, (0, 16))
      tl.store(X, 1.0)
}

/-! ## Two names of one pointer -/

def sameOnBothPaths (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  q = p
  if A > 0:
      p = q
  tl.store(p, 1.0)
}

def sameInExpression (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  q = p
  r = p if A > 0 else q
  tl.store(r, 1.0)
}

/- `q` is the pointer before the move. -/
/-- error: `p` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def movedAfterCopy (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  p = tl.make_block_ptr(X, (32, 32), (32, 1), (0, 0), (16, 16), (1, 0))
  q = p
  p = tl.advance(p, (0, 16))
  if A > 0:
      p = q
  tl.store(p, 1.0)
}

/-! ## `s: tl.constexpr = v` in a `tl.static_range` loop -/

/-- One iteration defines `s`. -/
def annotatedOnce (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(2):
      if i == 1:
          s: tl.constexpr = 3
          tl.store(L, s)
}

/-- The annotated value reads the index. -/
def annotatedFromIndex (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(1):
      s: tl.constexpr = i + 3
      tl.store(L, s)
}

/-- error: `s` is already defined here, by an earlier statement or iteration or as an argument; Triton rejects a constexpr annotation there -/
#guard_msgs (error) in
def annotatedTwice (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(2):
      s: tl.constexpr = 3
      tl.store(L, s)
}

/-- error: `s` is already defined here, by an earlier statement or iteration or as an argument; Triton rejects a constexpr annotation there -/
#guard_msgs (error) in
def annotatedOnBothPaths (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(2):
      if i == 1:
          s: tl.constexpr = 3
      else:
          s: tl.constexpr = 4
      tl.store(L, s)
}

end VeriTile.Tests.BlockPointerCopies
