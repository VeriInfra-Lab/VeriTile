import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.StatementJitFunctions
import tests.lean.UndefinedLoadLanes

/-!
# Values stored through a block pointer, constexprs in atomics, and Python Bools in arithmetic

Triton 3.7.1 converts no value that is stored through a block pointer: the
value has the element type or the kernel is rejected. The cell is written on
the channel of the element type, where a later load reads it. `-b` and `~b` of
a Bool that is known when the kernel is compiled are Python integers. The
accepted and the rejected kernels were compiled with Triton 3.7.1.
-/

open VeriTile VeriTile.Triton VeriTile.Tests.UndefinedLoadLanes

namespace VeriTile.Tests.BlockPointerStores

/-! ## A load after the store reads the value that was stored -/

def literal (I O : RegionName) : ComputeKernel := triton (I : *i32, O : *i32) {
  q = tl.make_block_ptr(I, (1,), (1,), (0,), (1,), (0,))
  tl.store(q, 5)
  tl.store(O, tl.load(I))
}

def literalInt64 (L O : RegionName) : ComputeKernel := triton (L : *i64, O : *i64) {
  q = tl.make_block_ptr(L, (1,), (1,), (0,), (1,), (0,))
  tl.store(q, 5000000000)
  tl.store(O, tl.load(L))
}

def constexprInteger (I O : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, O : *i32) {
  q = tl.make_block_ptr(I, (1,), (1,), (0,), (1,), (0,))
  tl.store(q, n)
  tl.store(O, tl.load(I))
}

theorem literal_read (s : BlockState) :
    ∃ t, exec (literal "I" "O").toAlgKernel s = some t ∧
      t.readMemValue .int "I" 0 = 5 ∧ t.readMemValue .int "O" 0 = 5 := by
  kernel_simp [literal, Tile.blockLanesValid_iff, TileShape.indexToList, TileShape.allIndices,
    NumericDType.mul, List.finRange_succ]

theorem literalInt64_read (s : BlockState) :
    ∃ t, exec (literalInt64 "L" "O").toAlgKernel s = some t ∧
      t.readMemValue .int "L" 0 = 5000000000 ∧ t.readMemValue .int "O" 0 = 5000000000 := by
  kernel_simp [literalInt64, Tile.blockLanesValid_iff, TileShape.indexToList, TileShape.allIndices,
    NumericDType.mul, List.finRange_succ]

theorem constexprInteger_read (s : BlockState) :
    ∃ t, exec (constexprInteger "I" "O" 7).toAlgKernel s = some t ∧
      t.readMemValue .int "I" 0 = 7 ∧ t.readMemValue .int "O" 0 = 7 := by
  kernel_simp [constexprInteger, Tile.blockLanesValid_iff, TileShape.indexToList, TileShape.allIndices,
    NumericDType.mul, List.finRange_succ]

/-! ## The type of a literal is the one Triton gives its value -/

def unsignedLiteral (U : RegionName) : ComputeKernel := triton (U : *u32) {
  q = tl.make_block_ptr(U, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, 3000000000)
}

def checkedLiteral (I : RegionName) : ComputeKernel := triton (I : *i32) {
  q = tl.make_block_ptr(I, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, -1, boundary_check=(0,))
}

/-- error: Triton rejects tl.store of the Python integer 3000000000 to a block pointer to int32: the value is uint32 and memory holds int32; cast the value -/
#guard_msgs in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  q = tl.make_block_ptr(I, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, 3000000000)
}

/-- error: Triton rejects tl.store of the Python integer 300 to a block pointer to int8: the value is int32 and memory holds int8; cast the value -/
#guard_msgs in
example (C : RegionName) : ComputeKernel := triton (C : *i8) {
  q = tl.make_block_ptr(C, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, 300)
}

/-- error: Triton rejects tl.store of the Python integer 5 to a block pointer to int64: the value is int32 and memory holds int64; cast the value -/
#guard_msgs in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  q = tl.make_block_ptr(L, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, 5)
}

/-! ## fp64 values keep their type -/

/-- A written float outside the range of fp32 is an fp64 tensor. -/
def fp64Literal (D : RegionName) : ComputeKernel := triton (D : *fp64) {
  q = tl.make_block_ptr(D, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, 1e300)
}

/-- error: Triton rejects tl.store of the Python float 1e+300 to a block pointer to fp32: the value is fp64 and memory holds fp32; cast the value -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  q = tl.make_block_ptr(X, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, 1e300)
}

def fp64Fill (D : RegionName) : ComputeKernel := triton (D : *fp64) {
  q = tl.make_block_ptr(D, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, tl.full([4], 1.5, tl.float64))
}

def fp64Zeros (D : RegionName) : ComputeKernel := triton (D : *fp64) {
  q = tl.make_block_ptr(D, (4,), (1,), (0,), (4,), (0,))
  acc = tl.zeros([4], tl.float64)
  tl.store(q, acc)
}

/-- error: Triton rejects tl.store of fp64 to a block pointer to fp32: the value is fp64 and memory holds fp32; cast the value -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  q = tl.make_block_ptr(X, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, tl.zeros([4], tl.float64))
}

/-! ## A block pointer into Bool memory -/

/-- error: Triton rejects tl.store of True to a block pointer to int8: the value is int1 and memory holds int8; cast the value -/
#guard_msgs in
example (T : RegionName) : ComputeKernel := triton (T : *i1) {
  q = tl.make_block_ptr(T, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, True)
}

/-! ## `-` and `~` of a Python Bool -/

def negated (O : RegionName) (b : Bool) : ComputeKernel := triton (O : *i64) {
  y = -b
  tl.store(O, y)
}

theorem negated_value (s : BlockState) (b : Bool) :
    ∃ t, exec (negated "O" b).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = if b then -1 else 0 := by
  kernel_simp [negated]

def inverted (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i64) {
  y = ~(n > 3)
  tl.store(O, y)
}

theorem inverted_value (s : BlockState) :
    ∃ t, exec (inverted "O" 5).toAlgKernel s = some t ∧ t.readMemValue .int "O" 0 = -2 := by
  kernel_simp [inverted]

def writtenBools (O : RegionName) : ComputeKernel := triton (O : *i64) {
  tl.store(O, -True)
  tl.store(O + 1, ~False)
}

theorem writtenBools_value (s : BlockState) :
    ∃ t, exec (writtenBools "O").toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = -1 ∧ t.readMemValue .int "O" 1 = -1 := by
  kernel_simp [writtenBools]

/-- A Bool tensor stays one bit: its negation is the Bool itself. -/
def negatedTensor (I O : RegionName) : ComputeKernel := triton (I : *i32, O : *i32) {
  tl.store(O, -(tl.load(I) > 3))
}

/--
error: for some values of the constexprs this is a Python Bool, of which `-` and `~` are integers, and for others a Bool tensor, of which they are Bools; assign it to a variable first, which makes it a tensor
-/
#guard_msgs in
example (I O : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32, O : *i32) {
  tl.store(O, -(b or tl.load(I) > 3))
}

def assignedChoice (I O : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32, O : *i32) {
  v = b or tl.load(I) > 3
  tl.store(O, ~v)
}

/-- A constant operand that does not decide is left out: the value is a Bool
tensor. -/
def negatedConjunction (I O : RegionName) : ComputeKernel := triton (I : *i32, O : *i32) {
  tl.store(O, -(True and tl.load(I) > 3))
}

/-! ## A Python Bool in arithmetic is the integer 0 or 1 -/

def boolSquares (O : RegionName) (b : Bool) (n : Nat) : ComputeKernel := triton (O : *i64) {
  y = b * b
  z = (n > 3) + (n > 5)
  tl.store(O, y + y)
  tl.store(O + 1, z)
  tl.store(O + 2, b << 2)
}

theorem boolSquares_value (s : BlockState) :
    ∃ t, exec (boolSquares "O" Bool.true 7).toAlgKernel s = some t ∧
      t.readMemValue .int "O" 0 = 2 ∧ t.readMemValue .int "O" 1 = 2 ∧
      t.readMemValue .int "O" 2 = 4 := by
  kernel_simp [boolSquares]
  rfl

/-- Beside an integer tensor it takes the type of the tensor. -/
def boolBesideTensor (I O C : RegionName) (b : Bool) : ComputeKernel :=
    triton (I : *i32, O : *i32, C : *i8) {
  x = tl.load(I)
  q = tl.make_block_ptr(O, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, x * (not b) + (x << b) - (x & b))
  r = tl.make_block_ptr(C, (4,), (1,), (0,), (4,), (0,))
  tl.store(r, tl.load(C) + (b * 3))
}

/--
error: min: Python computes this value of a Bool and a number before the kernel exists; write the value
-/
#guard_msgs in
example (O : RegionName) (b : Bool) : ComputeKernel := triton (O : *i32) {
  tl.store(O, min(b, 1))
}

/-- error: Triton rejects the Python float `b / 2` as a condition: a Python float cannot decide a branch -/
#guard_msgs in
example (O : RegionName) (b : Bool) : ComputeKernel := triton (O : *i32) {
  if b / 2:
      tl.store(O, 1)
}

/-- Beside a Bool tensor it stays a Bool: the sum is one bit. -/
def boolBesideBool (I O : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32, O : *i32) {
  c = tl.load(I) > 1
  tl.store(O, c + b)
  tl.store(O + 1, c + True)
}

/-- error: Triton rejects tl.store of int1 to a block pointer to int32: the value is int1 and memory holds int32; cast the value -/
#guard_msgs in
example (I O : RegionName) (b : Bool) : ComputeKernel := triton (I : *i32, O : *i32) {
  x = tl.load(I)
  q = tl.make_block_ptr(O, (4,), (1,), (0,), (4,), (0,))
  tl.store(q, tl.where(x > 1, b, b))
}

/-! ## A constexpr added by an atomic is an integer in integer memory -/

def addedConstexpr (I : RegionName) (k : Int) : ComputeKernel := triton (I : *i32) {
  tl.atomic_add(I, k)
}

theorem addedConstexpr_value (s : BlockState) (h : s.readMemValue .int "I" 0 = 5) :
    ∃ t, exec (addedConstexpr "I" (-7)).toAlgKernel s = some t ∧
      t.readMemValue .int "I" 0 = -2 := by
  kernel_simp [addedConstexpr]
  rw [h]
  rfl

def addedNegatedBool (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  tl.atomic_add(L, -b)
}

theorem addedNegatedBool_value (s : BlockState) (h : s.readMemValue .int "L" 0 = 5) :
    ∃ t, exec (addedNegatedBool "L" Bool.true).toAlgKernel s = some t ∧
      t.readMemValue .int "L" 0 = 4 := by
  kernel_simp [addedNegatedBool]
  rw [h]
  rfl

/-! ## Atomics on pointers of two types in the branches of an `if` -/

def atomicPaths (I Q L : RegionName) : ComputeKernel := triton (I : *i32, Q : *u64, L : *i64) {
  x = tl.load(I)
  if x > 1:
      x = tl.atomic_xor(Q + (x & 7), 3).to(tl.int32)
  else:
      x = tl.atomic_max(L + (x & 7), 4).to(tl.int32)
  tl.store(L + 8, x)
}

/-- An atomic before the loop and one of another type inside it. -/
def atomicLoop (U L : RegionName) (n : Nat) : ComputeKernel := triton (U : *u32, L : *i64) {
  tl.atomic_add(L, 1)
  for i in range(n):
      x = tl.atomic_add(U, 1)
      y = tl.atomic_add(L + 1, 1)
}

/-! A pointer variable of the author keeps the check. -/

/-- error: Triton rejects the values of `p` after this `if`: it is a pointer to uint64 in one arm and a pointer to int64 in the other -/
#guard_msgs in
example (I Q L : RegionName) : ComputeKernel := triton (I : *i32, Q : *u64, L : *i64) {
  if tl.load(I) > 1:
      p = Q
  else:
      p = L
  tl.store(p, 1)
}

/-! ## A loop over an empty range -/

/-- An empty loop runs nothing, whatever its step. -/
def emptyRange (O : RegionName) (n : Nat) : ComputeKernel := triton (O : *i32) {
  for i in range(5, 2, n):
    tl.store(O + i, 1)
  tl.store(O, 2)
}

theorem emptyRange_value (n : Nat) (s : BlockState) :
    ∃ t, exec (emptyRange "O" n).toAlgKernel s = some t ∧ t.readMemValue .int "O" 0 = 2 := by
  kernel_simp [emptyRange]
  exact fun h => absurd h (by decide)

end VeriTile.Tests.BlockPointerStores
