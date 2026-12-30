import VeriTile.Triton.DSL.CallSignature

/-!
# Lengths written in different ways

Two lengths are the same when they have the same value or are the same sum of
products. A value and a mask are broadcast to the shape of the pointer they are
stored through. The accepted and the rejected kernels were compiled with
Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.EqualLengths

/-! ## `tl.arange` with a start -/

/-- Eight lanes from 8 are stored through eight lanes from 0. -/
def literalStart (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(8, 16))
  tl.store(X + tl.arange(0, 8), x)
}
/-- Both bounds are numbers: the length stays written as their difference. -/
example (X : RegionName) :
    (literalStart X).surfaceBody.head? =
      some (.assign .real [16 - 8] "x" (.compute (.load .fp32
        (.region X (.add .nat .scalarL (.constNat 8) (.arange (16 - 8)))) .none))) := rfl

def namedStart (X : RegionName) (n B : Nat) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(n, n + 8))
  y = tl.load(X + tl.arange(n * B, (n + 1) * B))
  tl.store(X + tl.arange(0, 8), x)
  tl.store(X + tl.arange(0, B), y)
}
/-- The length is what is left when the start cancels. -/
def namedStartOffsets (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *i32) {
  o = tl.arange(n, n + 8)
  tl.store(X + o, o)
}
example (X : RegionName) (n : Nat) :
    (namedStartOffsets X n).surfaceBody.head? =
      some (.assign .nat [8] "o" (.alg (.natFit ⟨IntType.i32, .undefined⟩
        (.add .nat .scalarL (.constNat n) (.arange 8))))) := rfl

/-- The index of `tl.static_range` cancels too. -/
def staticIndex (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for s in tl.static_range(2):
      x = tl.load(X + tl.arange(s * 4, (s + 1) * 4))
      tl.store(X + tl.arange(0, 4), x)
}

/-- Products and sums in any order. -/
def reordered (X : RegionName) (A B : Nat) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, A * B + A))
  tl.store(X + tl.arange(0, A * (1 + B)), x)
}

def raveled (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  tl.store(X + tl.arange(0, 16), tl.ravel(m))
}

/-- The inner length of a product of matrices. -/
def inner (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  a = tl.load(X + tl.arange(16, 32)[None, :])
  b = tl.load(X + tl.arange(0, 16)[:, None])
  tl.store(X, tl.sum(tl.dot(a, b)))
}

/-- error: tl.store value: the shapes [8] and [12 - 8] do not broadcast -/
#guard_msgs (error) in
def otherLength (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 8))
  tl.store(X + tl.arange(8, 12), x)
}

/-! ## Reductions of a reduction -/

def nested (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  tl.store(X, tl.max(tl.sum(m, 1), 0))
}
def nestedInTwoSteps (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  tl.store(X, tl.sum(tl.cumsum(tl.sum(tl.exp(m), 1), 0), 0))
}
def nestedWithIndex (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  m = tl.load(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :])
  v, i = tl.max(tl.sum(m, 1), 0, return_indices=True)
  tl.store(X, v)
  tl.store(I, i)
}

/-! ## A value and a mask at the shape of the pointer -/

/-- A row, a column, or a tensor of lower rank fills the whole tile. -/
def loaded (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  tl.store(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], x)
}
/-- The value of each lane is read where the broadcast shape reads it. -/
example (X : RegionName) :
    (loaded X).surfaceBody.getLast? =
      some (.store .real [4, 4]
        (.region X (Op.accessOffset (.add .int (.consR (.consL .nil))
          (.intFit { ty := .i32 } (.mul .int .scalarR (.castNatToInt (.expandDim 1 (.arange 4)))
            (.castNatToInt (.constNat 4))))
          (.castNatToInt (.expandDim 0 (.arange 4))))))
        (.compute (.alg .fp32 (.remap [4, 4]
          (Broadcast.leftIndex (.leadL (.consSame .nil))) (.ref .real [4] "x")))) .none) := rfl
def computed (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4)[:, None])
  tl.store(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], tl.fma(x, x, x))
}
def reinterpreted (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  x = tl.load(X + tl.arange(0, 4)[None, :])
  tl.store(I + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], x.to(tl.int32, bitcast=True))
}
def loadedInPlace (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], tl.load(X + tl.arange(0, 4)))
}

/-- The pointer of a load is broadcast to its mask. -/
def maskedLoad (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4), mask=tl.arange(0, 4)[:, None] < 2, other=0.0)
  tl.store(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], x)
}

def atomicRow (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4)[None, :])
  tl.atomic_add(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], x)
}

/-- error: tl.atomic_add value: a tensor of shape [4] for a pointer of shape [4, 4]; Triton broadcasts only a tensor of the same rank here and rejects this -/
#guard_msgs (error) in
def atomicLowerRank (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  tl.atomic_add(X + tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :], x)
}

/-- error: tl.load: a tensor `mask` for a scalar pointer; Triton rejects this -/
#guard_msgs (error) in
def tensorMask (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X, mask=tl.arange(0, 4) < 2, other=0.0)
  tl.store(X + tl.arange(0, 4), x)
}

/-- error: tl.store: a value of shape [1, 4] for a block pointer of shape [4, 4]; Triton broadcasts only a scalar here and rejects this -/
#guard_msgs (error) in
def blockRow (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, shape=(8, 8), strides=(8, 1), offsets=(0, 0), block_shape=(4, 4), order=(1, 0))
  x = tl.load(X + tl.arange(0, 4)[None, :])
  tl.store(p, x)
}

/-! ## One rule for every place where two lengths meet -/

/-- The paths of an `if` write one length in two ways. -/
def twoPaths (X Y : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32, A : i32 := a) {
  if A > 0:
      x = tl.load(X + tl.arange(0, 2 * n))
  else:
      x = tl.load(X + tl.arange(0, n * 2))
  tl.store(Y + tl.arange(0, 2 * n), x)
}

def onePath (X Y : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32, A : i32 := a) {
  x = tl.load(X + tl.arange(0, 2 * n))
  if A > 0:
      x = tl.load(X + tl.arange(0, n * 2))
  tl.store(Y + tl.arange(0, 2 * n), x)
}

def conditionalExpression (X Y : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32, A : i32 := a) {
  a = tl.load(X + tl.arange(0, 2 * n))
  b = tl.load(Y + tl.arange(0, n * 2))
  x = a if A > 0 else b
  tl.store(Y + tl.arange(0, 2 * n), x)
}

/-- error: if: `x` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
def twoLengths (X Y : RegionName) (a : Int) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32, A : i32 := a) {
  if A > 0:
      x = tl.load(X + tl.arange(0, n))
  else:
      x = tl.load(X + tl.arange(0, n * 2))
  tl.store(Y + tl.arange(0, 2 * n), x)
}

/-- `tl.cdiv` of numbers is a number. -/
def cdivLength (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + tl.arange(0, 8), tl.load(X + tl.arange(0, tl.cdiv(15, 2))))
}

def cdivLengthOnPath (X : RegionName) (a : Int) : ComputeKernel := triton (X : *fp32, A : i32 := a) {
  if A > 0:
      x = tl.load(X + tl.arange(0, 8))
  else:
      x = tl.load(X + tl.arange(0, tl.cdiv(16, 2)))
  tl.store(X + tl.arange(0, 8), x + tl.load(X + tl.arange(0, tl.cdiv(16, 2))))
}

/-- `min` and `max` do not depend on the order of their operands, and an exact
division cancels. -/
def commutedMin (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + tl.arange(0, min(n, 8)), tl.load(X + tl.arange(0, min(8, n))))
  tl.store(X + tl.arange(0, 2 * n // 2), tl.load(X + tl.arange(0, n)))
}

/-! ## A length that is a number once the names cancel -/

def fourLanes (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + tl.arange(n, n + 4), 1.0)
}

/-- error: tl.arange: the length 3 is not a power of 2: Triton rejects this -/
#guard_msgs (error) in
def threeLanes (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + tl.arange(n, n + 3), 1.0)
}

/-- error: Triton rejects tl.arange from the Python integer `n` to the Python integer `n`: the end must be greater than the start. This is so if `n` lies between 0 and 4294967295; Triton rejects the kernel in every other case too -/
#guard_msgs (error) in
def noLane (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + tl.arange(n, n), 1.0)
}

/-- error: Triton rejects tl.arange from the Python integer `n + 8` to the Python integer `n`: the end must be greater than the start. This is so if `n` lies between 0 and 4294967287; Triton rejects the kernel in every other case too -/
#guard_msgs (error) in
def fewerThanNone (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X + tl.arange(n + 8, n), 1.0)
}

/-- error: Triton rejects tl.arange from the Python integer 0 to the Python integer 3: the length is not a power of two -/
#guard_msgs (error) in
def threeLanesOfIndex (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for i in tl.static_range(2):
      tl.store(X + tl.arange(i * 4, i * 4 + 3), 1.0)
}

/-! ## The names of `tl.arange` are known when Triton compiles -/

/- `i` is a tensor, although it cancels from the length. -/
/-- error: Triton rejects tl.arange from int32 to int32: both ends must be Python integers -/
#guard_msgs (error) in
def rangeIndex (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for i in range(3):
      for j in tl.static_range(2):
          tl.store(X + tl.arange(i * 4 + j, i * 4 + j + 4), 1.0)
}

/-- error: Triton rejects tl.arange from int32 to int32: both ends must be Python integers -/
#guard_msgs (error) in
def assignedName (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for i in range(3):
      x = i
      for j in tl.static_range(2):
          tl.store(X + tl.arange(x + j, x + j + 4), 1.0)
}

end VeriTile.Tests.EqualLengths
