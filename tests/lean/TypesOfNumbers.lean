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

/-! ## Division in the assignment of a signed variable -/

/-- error: integer expression: Triton rejects `/`, `//` and `%` between a signed and an unsigned integer. Convert one of them explicitly -/
#guard_msgs in
example (E L : RegionName) (A : Int) : ComputeKernel := triton (E : *u8, L : *i64, A : i32 := A) {
  z = A + 1
  z //= tl.load(E)
  tl.store(L, z)
}

/-- error: integer expression: Triton rejects `/`, `//` and `%` between a signed and an unsigned integer. Convert one of them explicitly -/
#guard_msgs in
example (E L : RegionName) (A : Int) : ComputeKernel := triton (E : *u16, L : *i64, A : i32 := A) {
  u = tl.load(E)
  z = A + 1
  z %= u + 1
  tl.store(L, z)
}

/-- A divisor that is loaded must not be zero, and the least int32 value divided
by -1 has no value. -/
example (I L : RegionName) (A : Int) : (triton (I : *i32, L : *i64, A : i32 := A) {
    z = A
    z //= tl.load(I)
    z %= tl.load(I)
    tl.store(L, z)
  }).surfaceBody.drop 2 =
    let divisor : Op .int [] := .load .int (.region (.cast I) (.constNat 0)) .none
    let nonzero : Op .int [] := .intRequire (.ne .int .nil divisor (.constInt 0)) divisor
    let quotient : Op .int [] := Op.truncDiv .nil (.ref .int [] "z") divisor
    [.assign .int [] "z" (.alg (.intFit ⟨IntType.i32, FitKind.undefined⟩
       (Op.truncDiv .nil (.ref .int [] "z") nonzero))),
     .assign .int [] "z" (.alg (.intRequire
       (.ge .int .nil (.intFit ⟨IntType.i32, FitKind.undefined⟩ quotient) quotient)
       (Op.truncMod .nil (.ref .int [] "z") nonzero))),
     .store .int [] (.region (.cast L) (.constNat 0)) (.alg (.ref .int [] "z")) .none] := rfl

/-! ## The fill value of `tl.full` has the type of the tile -/

/-- A kernel that fills a tile with `v` is the kernel that converts `v` first. -/
local macro "same_fill" "(" value:tritonExpr "," type:tritonDType ")" : command =>
  `(example (H I T G : RegionName) (A : Int) :
      (lowered_triton (H : *fp16, I : *i32, T : *i1, G : *fp64, A : i32 := A) {
        z = tl.full([2], $value:tritonExpr, dtype=$type:tritonDType)
        tl.store(G + tl.arange(0, 2), z.to(tl.float64))
      }) =
      lowered_triton (H : *fp16, I : *i32, T : *i1, G : *fp64, A : i32 := A) {
        z = tl.full([2], tl.cast($value:tritonExpr, $type:tritonDType), dtype=$type:tritonDType)
        tl.store(G + tl.arange(0, 2), z.to(tl.float64))
      } := rfl)

same_fill (tl.load(H), tl.int32)
same_fill (tl.load(H), tl.uint8)
same_fill (tl.load(H), tl.float32)
same_fill (tl.load(I), tl.uint8)
same_fill (tl.load(I), tl.int64)
same_fill (tl.load(I), tl.float32)
same_fill (tl.load(I), tl.float16)
same_fill (tl.load(T), tl.int32)
same_fill (tl.program_id(0), tl.int8)
same_fill (True, tl.float64)
same_fill (not True, tl.float64)

/-- A zero of either sign fills an integer tile, and no other float does. -/
example (I : RegionName) : (triton (I : *i32) {
    tl.store(I + tl.arange(0, 2), tl.full([2], -0.0, tl.int32))
  }) = triton (I : *i32) {
    tl.store(I + tl.arange(0, 2), tl.full([2], 0, tl.int32))
  } := rfl

/-- error: a floating-point type is needed here, got a signed integer -/
#guard_msgs in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.store(I + tl.arange(0, 2), tl.full([2], 0.5, tl.int32))
}

/-- A tile of type fp64 is computed in fp64. -/
example (G : RegionName) : (triton (G : *fp64) {
    z = tl.full([2], 0.1, tl.float64)
    tl.store(G + tl.arange(0, 2), z * 0.1 + tl.zeros([2], tl.float64))
  }).surfaceBody = [
    .assign .real [2] "z" (.compute (.full [2] (.alg .fp64 (.const 0.1)))),
    .store .real [2] (.region G (.arange 2)) (.compute (.alg .fp64
      (.add .real (.consEq rfl .nil) (.mul .real .scalarR (.ref .real [2] "z") (.const 0.1))
        (.full [2] (.const 0))))) .none] := rfl

/-- An integer argument is a tensor in a call too, and the type may be named by
an integer variable. -/
example (H G : RegionName) (A : Int) : ComputeKernel := with_triton_call
    ({ pointers := [("H", .fp16), ("G", .fp64)], scalars := [("A", .i32)] } : CallSignature)
    call_args [A := A] in triton {
  w = A + 1
  z = tl.full([2], A, tl.int32) + tl.full([2], 3, w.dtype) + tl.zeros([2], dtype=w.dtype)
  u = tl.load(H)
  x = (u + A) / A - tl.maximum(u, A)
  if u > A:
      tl.store(G + tl.arange(0, 2), z.to(tl.float64) + x.to(tl.float64))
}

/-! ## A Bool tensor in `tl.abs`, `tl.min` and `tl.argmin` -/

example (T L : RegionName) : ComputeKernel := triton (T : *i1, L : *i64) {
  t = tl.load(T + tl.arange(0, 4))
  if tl.abs(tl.load(T)):
      tl.store(L, tl.min(t, axis=0) + tl.argmin(t, axis=0))
}

example (T L : RegionName) : (triton (T : *i1, L : *i64) {
    tl.store(L, tl.min(tl.load(T + tl.arange(0, 4)), axis=0))
  }) = triton (T : *i1, L : *i64) {
    tl.store(L, tl.min(tl.load(T + tl.arange(0, 4)).to(tl.int32), axis=0))
  } := rfl

/-! ## An integer tensor that is an expression, beside a bf16 or fp16 value -/

example (I H : RegionName) : (triton (I : *i32, H : *fp16) {
    tl.store(H, tl.minimum(tl.load(I), 3) * tl.load(H))
    tl.store(H + 1, tl.minimum(2, 3) * tl.load(H))
  }) = triton (I : *i32, H : *fp16) {
    tl.store(H, tl.cast(tl.minimum(tl.load(I), 3), tl.float16) * tl.load(H))
    tl.store(H + 1, tl.cast(tl.minimum(tl.cast(2, tl.int32), 3), tl.float16) * tl.load(H))
  } := rfl

/-- Two written integers make an int32 tensor. -/
example (L : RegionName) : (triton (L : *i64) {
    tl.store(L + 8, tl.minimum(2, 3) + tl.load(L))
  }) = triton (L : *i64) {
    tl.store(L + 8, tl.minimum(tl.cast(2, tl.int32), 3) + tl.load(L))
  } := rfl

/-! ## The fp32 result of an extremum compared with a number -/

example (B L : RegionName) : ComputeKernel := triton (B : *bf16, L : *i64) {
  u = tl.load(B)
  if tl.minimum(u, 3) > 1:
      tl.store(L, 1)
  if tl.minimum(u, 0.3) > u:
      tl.store(L, 2)
}

/-! ### A float that an address converts, and members of a Python number -/

/-- `e` stays an fp32 value where an address reads its conversion: the
product is the one that a kernel without that address computes. -/
example (X I : RegionName) : (triton (X : *fp32, I : *i32) {
    e = tl.load(X)
    tl.store(I + (e.to(tl.int32) & 7), 1)
    e = e * 0.5
    tl.store(X + 8, e)
  }).body[2]? = (triton (X : *fp32) {
    e = tl.load(X)
    e = e * 0.5
    tl.store(X + 8, e)
  }).body[1]? := rfl

/-- error: `j & 3` is a Python number in Triton, which has no members; write tl.cast(j & 3, dtype) -/
#guard_msgs in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  for j in tl.static_range(3):
    tl.store(I + (j & 3).to(tl.int64), 1)
}

end VeriTile.Tests.TypesOfNumbers
