import VeriTile.Triton.DSL.StatementJitFunctions
import VeriTile.Triton.DSL.CallSignature

/-!
# The type of each number and value

A number that meets a tensor, a pointer, a loop index and the condition before a
`return` have the type that Triton 3.7.1 gives them. The accepted and the
rejected kernels were compiled with it.
-/

open VeriTile.Triton VeriTile.Triton.DSL

namespace VeriTile.Tests.TypesOfNumbers

/-! ## The remainder of floats -/

/-- An integer beside a floating tensor is the same number as a float. -/
example (X : RegionName) : (triton (X : *fp32) {
    x = tl.load(X)
    y = x % 3
    z = x % (-2)
    tl.store(X, y)
    tl.store(X + 1, z)
  }) = triton (X : *fp32) {
    x = tl.load(X)
    y = x % 3.0
    z = x % -2.0
    tl.store(X, y)
    tl.store(X + 1, z)
  } := by rfl

/-- An integer that fp32 does not hold is rounded, as the float is. -/
example (X : RegionName) : (triton (X : *fp32) { tl.store(X, tl.load(X) % 16777217) }) =
    triton (X : *fp32) { tl.store(X, tl.load(X) % 16777217.0) } := by rfl

/-- Python computes `%` and `//` of two numbers in doubles, rounding down. -/
example (X : RegionName) : (triton (X : *fp32) {
    x = tl.load(X)
    if 7 % 2.5 > 1.5:
        tl.store(X, x + 7 % 2.5)
        tl.store(X + 1, x + -7 % 2.5)
        tl.store(X + 2, x * (7 // 2.5))
        tl.store(X + 3, x * (-7.5 // 2))
        tl.store(X + 4, x * (7.5 % -2))
  }) = triton (X : *fp32) {
    x = tl.load(X)
    if True:
        tl.store(X, x + 2.0)
        tl.store(X + 1, x + 0.5)
        tl.store(X + 2, x * 2.0)
        tl.store(X + 3, x * -4.0)
        tl.store(X + 4, x * -0.5)
  } := by rfl

/-! ## The cast of a number

A number becomes a tensor of its own type and is then converted: an integer
keeps its low bits, a float is an fp32 value first. A type that a name gives is
the type itself. -/

example (U C G : RegionName) (k : Int) : (triton (U : *u8, C : *i8, G : *fp64) {
    c = tl.load(C)
    g = tl.load(G)
    tl.store(U, tl.cast(300, U.dtype.element_ty))
    tl.store(U + 1, tl.cast(-1, U.dtype.element_ty))
    tl.store(C, tl.cast(300, c.dtype))
    tl.store(C + 1, tl.cast(k, c.dtype))
    tl.store(G, tl.cast(0.1, g.dtype))
  }) = triton (U : *u8, C : *i8, G : *fp64) {
    c = tl.load(C)
    g = tl.load(G)
    tl.store(U, tl.cast(300, tl.uint8))
    tl.store(U + 1, tl.cast(-1, tl.uint8))
    tl.store(C, tl.cast(300, tl.int8))
    tl.store(C + 1, tl.cast(k, tl.int8))
    tl.store(G, tl.cast(0.1, tl.float64))
  } := by rfl

/-- A constant that is no int64 is a uint64. -/
example (Q : RegionName) : ComputeKernel := with_triton_call
    ({ pointers := [("Q", .u64)], scalars := [] } : CallSignature) call_args [] in triton {
  tl.store(Q, tl.cast(9223372036854775808, tl.uint64))
  tl.store(Q + 1, tl.cast(18446744073709551615, tl.uint64))
}

/-! ## An int32 operand of an int64 `&` keeps the check of its type -/

example (L : RegionName) : (triton (L : *i64) {
    l = tl.load(L)
    p = tl.program_id(0)
    tl.store(L, l & (p + 2147483647))
  }) = with_triton_call ({ pointers := [("L", .i64)], scalars := [] } : CallSignature) call_args [] in triton {
    l = tl.load(L)
    p = tl.program_id(0)
    tl.store(L, l & (p + 2147483647))
  } := by rfl

/-! ## A pointer in a loop with a named count -/

example (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  p = I
  for i in tl.static_range(n):
      tl.store(p, 1)
      p = I + i
}

/--
error: loop: `p` is pointer<int32> before the loop and pointer<int64> after its body; Triton rejects that in a `range` or `while` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal
-/
#guard_msgs in
example (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  p = I
  for i in tl.static_range(n):
      p = L + i
}

/-! ## The condition before a `return` -/

/-- The condition is read as in any other `if`. -/
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  if tl.load(X) * 0.1 > 0.3:
      tl.store(X, 1.0)
      return
  tl.store(X, 2.0)
}

/-! ## A store through a block pointer converts nothing -/

example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  q = tl.make_block_ptr(I, shape=(32,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  tl.store(q, tl.load(q) + 1)
  tl.store(q, 1)
}

/--
error: tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly
-/
#guard_msgs in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  q = tl.make_block_ptr(L, shape=(32,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  tl.store(q, 1)
}

/--
error: tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly
-/
#guard_msgs in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  q = tl.make_block_ptr(I, shape=(32,), strides=(1,), offsets=(0,), block_shape=(4,), order=(0,))
  tl.store(q, tl.load(q) > 1)
}

/-- Through an ordinary pointer the value is converted. -/
example (L : RegionName) : ComputeKernel := triton (L : *i64) { tl.store(L, 1) }

/-! ## The value of the masked lanes -/

/-- `other` keeps the low bits that the element type holds. -/
example (U I : RegionName) : (triton (U : *u8, I : *i32) {
    o = tl.arange(0, 4)
    tl.store(I + o, tl.load(U + o, mask=o < 2, other=300))
  }) = triton (U : *u8, I : *i32) {
    o = tl.arange(0, 4)
    tl.store(I + o, tl.load(U + o, mask=o < 2, other=44))
  } := by rfl

/-- `other` of another type is converted to the element type. -/
example (X H L B : RegionName) (A : Int) : (triton (X : *fp32, H : *fp16, L : *i64, B : *i1, A : i32 := A) {
    l = tl.load(L)
    q = H + 1
    b = B + 1
    tl.store(X, tl.load(q, mask=A > 0, other=l))
    tl.store(X + 1, tl.load(X, mask=A > 0, other=A > 3))
    tl.store(B, tl.load(b, mask=A > 0, other=l))
    tl.store(L, tl.load(L, mask=A > 0, other=A > 3))
  }) = triton (X : *fp32, H : *fp16, L : *i64, B : *i1, A : i32 := A) {
    l = tl.load(L)
    q = H + 1
    b = B + 1
    tl.store(X, tl.load(q, mask=A > 0, other=tl.cast(l, tl.float16)))
    tl.store(X + 1, tl.load(X, mask=A > 0, other=tl.cast(A > 3, tl.float32)))
    tl.store(B, tl.load(b, mask=A > 0, other=tl.cast(l, tl.int8) != 0))
    tl.store(L, tl.load(L, mask=A > 0, other=tl.cast(A > 3, tl.int64)))
  } := by rfl

/-! ## The index of a `range` loop -/

example (L : RegionName) (N : Nat) : ComputeKernel := triton (L : *i64, N : u32 := N) {
  for i in range(1, N, 2):
      tl.store(L + i, 1)
}

/--
error: range: the bounds give the index an unsigned type, which Triton compares as a signed number; the DSL reads such a loop only with a start that is a nonnegative constant and a step that is a positive one. Convert the unsigned bound with .to(tl.int32) or .to(tl.int64)
-/
#guard_msgs in
example (L : RegionName) (N : Nat) : ComputeKernel := triton (L : *i64, N : u32 := N) {
  w = 0
  for i in range(-3, N):
      w += 1
  tl.store(L, w)
}

/-- A loop may assign the program number to a variable that it carries. -/
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  x = tl.load(L).to(tl.int32)
  for i in range(3):
      tl.store(L + i, x)
      x = tl.program_id(0)
}

/-! ## Numbers and tensors of a call -/

/-- error: `j` is a Python number in Triton, which has no members; write tl.cast(j, dtype) -/
#guard_msgs in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  for j in tl.static_range(2):
      tl.store(I + j, j.to(tl.int32))
}

/-- The number is a parameter that the compiler knows until it is assigned. -/
def step : StatementJitFunction := triton_function (a, y) constexpr_args [] {
  y = y + 1
  return a + y
}

def signature : CallSignature where
  pointers := [("I", .i32)]
  scalars := []

example (I : RegionName) : (with_triton_call signature call_args [] jit_functions [step := step] in triton {
    x = tl.load(I)
    x = step(x, 3)
    tl.store(I, x)
  }).inputs = [I] := by rfl

/-! ## Options of a load that Triton does not compile together -/

/-- error: tl.load: `volatile=True` with cache_modifier ".ca"; Triton does not compile this -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.load(X, volatile=True, cache_modifier=".ca"))
}

example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.load(X, volatile=True, cache_modifier=".cv"))
}

/-! ## A literal before an `if` -/

/--
error: if: `v` is an integer literal before this `if` and a float after it; Triton makes the literal int32 and rejects that. Write the literal as a float
-/
#guard_msgs in
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  v = 0
  if tl.load(I) > 3:
      v = tl.load(X)
  else:
      v = tl.load(X + 1)
  tl.store(X, v)
}

/-! ## Operands of `tl.dot` -/

/-- error: tl.dot: an operand that is neither int8 nor floating: Triton rejects this -/
#guard_msgs in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  x = tl.load(I + tl.arange(0, 256)).reshape(16, 16)
  y = x + 1
  tl.store(I, tl.sum(tl.dot(y, y)))
}

/-! ## A condition in parentheses, in a body that a pass writes again -/

example (I : RegionName) : ComputeKernel := with_triton_call signature call_args [] in triton {
  x = tl.load(I)
  if (x > 1):
      if x > 2:
          tl.store(I, 1)
      else:
          tl.store(I, 2)
}

end VeriTile.Tests.TypesOfNumbers
