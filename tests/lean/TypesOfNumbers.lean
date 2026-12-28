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

/-! ## An integer made of a loaded float

The load reads fp32 values, and the conversion follows at that precision. -/

example (X L : RegionName) : (triton (X : *fp32, L : *i64) {
    v = tl.load(X).to(tl.int64)
    tl.store(L, v)
  }) = triton (X : *fp32, L : *i64) {
    v = (tl.load(X)).to(tl.int64)
    tl.store(L, v)
  } := by rfl

example (X L : RegionName) : (triton (X : *fp32, L : *i64) {
    v = (tl.load(X)).to(tl.int64)
    tl.store(L, v)
  }).surfaceBody[0]? = some (.assign .int [] "v" (.alg (.floatToInt (some .fp32) .real 64
    (.withPrecision .real .fp32 (.load .real (.region X (.constNat 0)) .none))))) := by rfl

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
