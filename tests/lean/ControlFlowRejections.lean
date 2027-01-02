import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Memory.KernelSpec.StandardLaunch

/-!
# Statements that Triton does not compile

Each rejected kernel was compiled with Triton 3.7.1, which rejects it, and each
accepted one beside it is compiled by Triton.
-/

open VeriTile.Triton

namespace VeriTile.Tests.ControlFlowRejections

/-! ## `tl.advance` whose result is not used -/

/-- error: tl.advance: the result is not used, and the call does not move its argument. Assign the result to a variable, or remove the call -/
#guard_msgs (error) in
def unusedAdvance (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  tl.advance(p, [4])
  x = tl.load(p)
  tl.store(X + tl.arange(0, 4), x)
}

def usedAdvance (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  p = tl.advance(p, [4])
  x = tl.load(p)
  tl.store(X + tl.arange(0, 4), x)
}

/-! ## `x.sort()` and `tl.flip` of one element -/

/-- error: tensor method .sort(...): it returns None in Triton 3.7.1; write `tl.sort(x, …)` -/
#guard_msgs (error) in
def sortMethod (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 8)
  x = tl.load(X + o)
  y = x.sort()
  tl.store(X + o, y)
}

/-- error: tl.flip: Triton rejects a tensor with one element and one axis -/
#guard_msgs (error) in
def flipOne (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 1)
  x = tl.load(X + o)
  tl.store(X + o, tl.flip(x, 0))
}

def flipUnitAxis (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 1)[:, None] + tl.arange(0, 4)[None, :]
  x = tl.load(X + o)
  tl.store(X + o, tl.flip(x, 0))
}

/-- A length known only at launch has the same restriction as a literal. -/
def flipVector (X : RegionName) (B : Nat) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, B)
  x = tl.load(X + o)
  tl.store(X + o, tl.flip(x, -1))
}

example (X : RegionName) : ¬ (flipVector X 1).StandardSizes := by
  intro h
  have := h.shapes
  simp [flipVector] at this

example (X : RegionName) (s : BlockState) : exec (flipVector X 1).toAlgKernel s = none := by
  simp [flipVector, exec, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?]

example (X : RegionName) : (flipVector X 2).toAlgKernel.StandardSizes := by
  constructor <;> simp [flipVector, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?]

example (X : RegionName) : (flipUnitAxis X).StandardSizes := by
  constructor <;> simp [flipUnitAxis]

/-- Both lanes of each pair, and the order of the pairs, are reversed. -/
example {d : TileDType} (x : Tile d [4]) (i : Fin 4) :
    (Tile.reshape (outShape := [4]) (Tile.remap (TileShape.flipPairIndex 4) x)).data (i, ()) =
      x.data (i.rev, ()) := by
  fin_cases i <;> rfl

/-- The reversal used by descending sort has no such restriction. -/
def sortVector (X : RegionName) (B : Nat) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, B)
  x = tl.load(X + o)
  tl.store(X + o, tl.sort(x, descending=True))
}

example (X : RegionName) : (sortVector X 1).StandardSizes := by
  constructor <;> simp [sortVector]

example (X : RegionName) : sortVector X 1 = (triton (X : *fp32) {
  o = tl.arange(0, 1)
  x = tl.load(X + o)
  tl.store(X + o, tl.sort(x, descending=True))
} : ComputeKernel) := rfl

/-! ## 8-bit floating tensors have no comparison -/

/-- error: tl.sort on fp8e5 is not supported: the backend cannot combine fp8; cast to a wider type. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs (error) in
def sortFloat8 (X : RegionName) : ComputeKernel := triton (X : *fp8e5) {
  o = tl.arange(0, 8)
  tl.store(X + o, tl.sort(tl.load(X + o)))
}

/-- error: tl.argmax on fp8e5 is not supported: the backend cannot combine fp8; cast to a wider type. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs (error) in
def argmaxFloat8 (X I : RegionName) : ComputeKernel := triton (X : *fp8e5, I : *i32) {
  o = tl.arange(0, 8)
  tl.store(I, tl.argmax(tl.load(X + o), 0))
}

/-- error: tl.max with indices on fp8e5 is not supported: the backend cannot combine fp8; cast to a wider type. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs (error) in
def maxIndexFloat8 (X Y I : RegionName) : ComputeKernel := triton (X : *fp8e5, Y : *fp32, I : *i32) {
  o = tl.arange(0, 8)
  v, i = tl.max(tl.load(X + o), 0, return_indices=True)
  tl.store(Y, v)
  tl.store(I, i)
}

/-! ## A constexpr annotation of a name that is defined -/

/-- error: Triton rejects the definition of `s`: it has a value already, and a constexpr is defined once -/
#guard_msgs (error) in
def constexprInStaticRange (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(3):
      s: tl.constexpr = 3
      tl.store(L + i, s)
}

/-- error: Triton rejects the definition of `n`: it has a value already, and a constexpr is defined once -/
#guard_msgs (error) in
def constexprOfParameter (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  n: tl.constexpr = 3
  tl.store(L, n)
}

/-- error: Triton rejects the definition of `i`: it has a value already, and a constexpr is defined once -/
#guard_msgs (error) in
def constexprOfIndex (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in range(3):
      i: tl.constexpr = 3
      tl.store(L, i)
}

/-- error: Triton rejects the definition of `s`: it has a value already, and a constexpr is defined once -/
#guard_msgs (error) in
def constexprTwice (L : RegionName) : ComputeKernel := triton (L : *i64) {
  s: tl.constexpr = 3
  s: tl.constexpr = 4
  tl.store(L, s)
}

/-- One iteration defines the name once. -/
def constexprInOneIteration (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(1):
      s: tl.constexpr = 3
      tl.store(L + i, s)
}

/-- Each path of an `if` has its own constexpr names. -/
def constexprOnBothPaths (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  if tl.load(I) > 0:
      s: tl.constexpr = 3
      tl.store(L, s)
  else:
      s: tl.constexpr = 4
      tl.store(L, s)
  s: tl.constexpr = 5
  tl.store(L + 1, s)
}

/-! ## A block pointer that control flow chooses -/

/-- error: `p` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def madeOnBothPaths (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  if tl.load(I) > 0:
      p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  else:
      p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[4], block_shape=[4], order=[0])
  tl.store(X + tl.arange(0, 4), tl.load(p))
}

/-- error: `p` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def chosenFromTwo (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  q = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[4], block_shape=[4], order=[0])
  if tl.load(I) > 0:
      p = q
  tl.store(X + tl.arange(0, 4), tl.load(p))
}

/-- error: `r` is a block pointer that an `if` or a `while` loop assigned; Triton cannot compile a read of it here, except one whose result nothing uses, which it removes and the DSL does not. Make one block pointer and choose its offsets, or use it inside the branch -/
#guard_msgs (error) in
def chosenByExpression (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  q = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[4], block_shape=[4], order=[0])
  r = p if tl.load(I) > 0 else q
  tl.store(X + tl.arange(0, 4), tl.load(r))
}

/-- error: `p` is a block pointer that the loop carries to its next iteration of a `while` loop; Triton cannot compile this. Make the block pointer inside the iteration and carry its offsets -/
#guard_msgs (error) in
def carriedByWhile (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  n = tl.load(I)
  p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  while n > 0:
      tl.store(X + tl.arange(0, 4), tl.load(p))
      p = tl.advance(p, [4])
      n = n - 1
}

/-- A pointer that `tl.advance` moves on one path can be read. -/
def movedOnOnePath (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  if tl.load(I) > 0:
      p = tl.advance(p, [4])
  tl.store(X + tl.arange(0, 4), tl.load(p))
}

/-- So can one that only the constexpr condition chooses, and one that is read
on the path that made it. -/
def chosenByConstexpr (X I : RegionName) (b : Bool) : ComputeKernel := triton (X : *fp32, I : *i32) {
  if b:
      p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[0], block_shape=[4], order=[0])
  else:
      p = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[4], block_shape=[4], order=[0])
  if tl.load(I) > 0:
      q = tl.make_block_ptr(X, shape=[8], strides=[1], offsets=[4], block_shape=[4], order=[0])
      tl.store(X + tl.arange(0, 4), tl.load(q))
  tl.store(X + tl.arange(0, 4), tl.load(p))
}

end VeriTile.Tests.ControlFlowRejections
