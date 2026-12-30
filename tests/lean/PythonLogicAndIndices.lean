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

/-- error: `i` was the index of a `range` loop that has ended; Triton leaves it undefined after the loop. Assign it before reading it -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  i = 7
  for s in tl.static_range(n):
      for i in range(3):
          pass
  tl.store(L, i)
}

/-! An iteration after the first starts with the index undefined. -/

/-- error: `i` was the index of a `range` loop that has ended; Triton leaves it undefined after the loop. Assign it before reading it -/
#guard_msgs in
example (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  i = 7
  for s in tl.static_range(n):
      tl.store(L + s, i)
      for i in range(3):
          pass
}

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

/-- error: `i` is the index of more than one `tl.static_range` loop, and the DSL has no register for the number that Triton takes here. Give one of these loops another index name -/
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
