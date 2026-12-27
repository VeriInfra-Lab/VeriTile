import VeriTile.Triton.DSL.CallSignature
open VeriTile.Triton

/-! An error of a kernel body stands at the smallest statement or expression
that is wrong, in the author's text, and is said in the words of that text. -/
namespace VeriTile.TritonTest.ErrorMessages

/-! Types and shapes: the message names both. -/

/--
@ +4:21...26
error: arithmetic: the shapes [8] and [16] do not broadcast
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.arange(0, 8)
  y = tl.arange(0, 16)
  tl.store(X, 1.0 + (x + y))
}

/--
@ +3:22...32
error: tl.load mask: a Bool is needed here, got a tl.bfloat16 value
-/
#guard_msgs (positions := true) in
example (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *bf16) {
  tl.store(X, tl.load(X))
  z = tl.load(X, mask=tl.load(Y))
}

/--
@ +5:10...22
error: tl.dot: the inner dimensions of [16, 16] and [32, 16] differ
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  a = tl.zeros([16, 16], tl.float32)
  b = tl.zeros([32, 16], tl.float32)
  if tl.load(X) > 0.0:
      c = tl.dot(a, b)
}

/--
@ +3:5...12
error: if condition: a scalar is needed here, got a tensor of shape [8]
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  a = tl.zeros([8], tl.float32)
  if a > 0.0:
      tl.store(X, 1.0)
}

/-! What the DSL does not read is named at its place. -/

/--
@ +3:10...23
error: Triton 3.7.1 has no function `tl.mean`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = x + tl.mean(x, 0)
}

/--
@ +2:19...43
error: the DSL does not support `tl.map_elementwise`; see documents/TritonSubset.md
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X) + tl.map_elementwise(X, 1)
}

/--
@ +3:14...18
error: the DSL does not support this expression: `x[0]`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.zeros([8], tl.float32)
  tl.store(X, x[0])
}

/--
@ +3:6...15
error: a tensor has no member `float`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = x.float()
  z = tl.exp(None)
}

/--
@ +4:10...10
error: Triton 3.7.1 does not support the `break` statement
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for i in range(3):
      if i > 1:
          break
}

/--
@ +3:2...2
error: the DSL does not support the statement `with x:`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  with x:
      tl.store(X, x)
}

/--
@ +3:45...45
error: the DSL does not read `[0]` in this call of `tl.sum`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = tl.sum(tl.zeros([8], tl.float32), axis=[0])
}

/--
@ +2:11...11
error: Triton 3.7.1 has no chained comparison; write `a < b and b < c`
-/
#guard_msgs (positions := true) in
example (A : Nat) (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  if 0 < A < 3:
      tl.store(X, 1.0)
}

/-! Names. -/

/--
@ +2:14...15
error: `X` is a pointer, and a value is needed here, such as `tl.load(X)`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, X)
}

/--
@ +2:6...7
error: `y` is not defined
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = y + 1
  tl.store(X, y)
}

/--
@ +3:8...9
error: `y` is not defined
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  while y > 0:
      x += 1.0
}

/--
@ +6:18...19
error: `y` is not defined on every path to this place
-/
#guard_msgs (positions := true) in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  a = tl.load(I)
  if a > 1:
      y = 1
  if a > 1:
      tl.store(I, y)
}

/--
@ +3:16...17
error: `n` is a variable of the kernel, and a length, a shape or a count needs a constexpr
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  n = tl.load(X)
  x = tl.zeros([n], tl.float32)
}

/--
@ +2:9...10
error: `X` is a pointer, and a value is needed here, such as `tl.load(X)`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  if not X:
      tl.store(X, 1.0)
}

/--
@ +2:27...28
error: `q` has the Lean type `ℚ`; a constexpr has the type `Nat`, `Int`, `ℝ` or `Bool`
-/
#guard_msgs (positions := true) in
example (X : RegionName) (q : ℚ) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.load(X) + q)
}

/--
@ +2:10...13
error: `"a"` is a string, and a nonnegative integer is needed here
-/
#guard_msgs (positions := true) in
example (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  if n == "a":
      tl.store(X, 1.0)
}

/--
@ +2:27...28
error: `k` is an integer, and a nonnegative integer is needed here
-/
#guard_msgs (positions := true) in
example (X : RegionName) (k : Int) : ComputeKernel := triton (X : *fp32) {
  for i in tl.static_range(k):
      tl.store(X, 1.0)
}

/--
@ +2:14...18
error: `sqrt` is not defined; a helper function is given to the call, `with_triton_call … pure_functions […]`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, sqrt(tl.load(X)))
}

/--
@ +5:18...19
error: `y` gets its value inside a compile-time `if` or loop, and the DSL does not support reading it after that; assign it before the `if` or loop too
-/
#guard_msgs (positions := true) in
example (X : RegionName) (A : Nat) : ComputeKernel := triton (X : *fp32) {
  if A > 1:
      y = 1.0
  if A > 1:
      tl.store(X, y)
}

/-! The header. -/

/--
@ +1:52...60
error: `X` is a pointer; write its type with a star, `X : *fp32`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : fp32) {
  tl.store(X, 1.0)
}

/--
@ +1:35...36
error: `X` is not defined; give the definition a parameter `(X : RegionName)`
-/
#guard_msgs (positions := true) in
example : ComputeKernel := triton (X : *fp32) {
  tl.store(X, 1.0)
}

/--
@ +1:45...54
error: `n` is declared as a pointer, and its Lean type is not `RegionName`
-/
#guard_msgs (positions := true) in
example (n : Nat) : ComputeKernel := triton (n : *fp32) {
  tl.store(n, 1.0)
}

/--
@ +1:82...83
error: `r` is no value of type `Int`, which an argument of type i32 takes
-/
#guard_msgs (positions := true) in
example (X : RegionName) (r : ℝ) : ComputeKernel := triton (X : *fp32, n : i32 := r) {
  tl.store(X, 1.0)
}

/--
@ +1:74...77
error: `1.5` is no value of type `Int`, which an argument of type i32 takes
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32, n : i32 := 1.5) {
  tl.store(X, 1.0)
}

/-! A header with a typed value sends the body through more passes; the place
stays. -/

/--
@ +3:22...25
error: tl.load mask: a Bool is needed here, got a float
-/
#guard_msgs (positions := true) in
example (X : RegionName) (N : Int) : ComputeKernel := triton (X : *fp32, N : i32 := N) {
  a = tl.load(X)
  x = tl.load(X, mask=1.0)
}

/--
@ +5:2...16
error: tl.store value: a scalar is needed here, got a tensor of shape [8]
-/
#guard_msgs (positions := true) in
example (X : RegionName) (N : Int) : ComputeKernel := triton (X : *fp32, N : i32 := N) {
  x = 1.0
  for i in tl.static_range(4):
      x = tl.zeros([8], tl.float32)
  tl.store(X, x)
}

/-! The bodies of calls have the same places and the same words. -/

def signature : CallSignature := {pointers := [("X", .fp32)]}

/--
@ +4:14...27
error: `undefinedname` is not defined
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  x = tl.load(X)
  y = x + 1.0
  tl.store(X, undefinedname)
}

/--
@ +3:12...12
error: Triton 3.7.1 has no chained comparison; write `a < b and b < c`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  x = tl.load(X)
  y = 0 < x < 1
}

/--
@ +5:10...64
error: arithmetic: the shapes [8] and [16] do not broadcast
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_call signature call_args [] in triton {
  x = tl.load(X)
  # The comment and the indentation of the author do not move the place.
  if x > 0.0:
      y = tl.zeros([8], tl.float32) + tl.zeros([16], tl.float32)
}

/-! A pass that writes a statement of a call body anew leaves its places. -/

/--
@ +3:22...32
error: tl.load mask: a Bool is needed here, got a float
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  y = 1.0
  x = tl.load(X, mask=tl.load(X))
}

/--
@ +2:31...41
error: a loaded value stands here, and a length, a shape or a count needs a constexpr
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  x = tl.load(X + tl.arange(0, tl.load(X)))
}

/--
@ +2:16...17
error: tensor shape: a length needs a constexpr of type `Nat`, and this number is an `Int` or a real
-/
#guard_msgs (positions := true) in
example (X : RegionName) (r : ℝ) : ComputeKernel := with_triton_signature signature in triton {
  y = tl.zeros([r], tl.float32)
}

/--
@ +2:6...20
error: the DSL does not support a cast of the pointer `X`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  p = X.to(tl.int64)
  tl.store(p, 1.0)
}

/--
@ +2:11...23
error: tl.store pointer: `tl.add(1, X)` is not an address with a known element type; a store starts from a pointer argument of the call
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  tl.store(tl.add(1, X), 1.0)
}

/--
@ +3:2...22
error: tl.store: got an unexpected keyword argument 'val'
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  y = 1.0
  tl.store(X, val=1.0)
}

-- The arguments of a store by name, in another order.
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  tl.store(value=1.0, pointer=X)
}

/-! A pointer where a value is needed. A name that the body assigns is no longer one. -/

/--
@ +2:13...14
error: `X` is a pointer, and a value is needed here, such as `tl.load(X)`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.exp(X)
}

/--
@ +2:10...11
error: `X` is a pointer, and a value is needed here, such as `tl.load(X)`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = 2 * X
}

/--
@ +2:6...26
error: the DSL does not support a cast of the pointer `X`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.cast(X, tl.int64)
}

example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  X = tl.load(X)
  y = -X
}

end VeriTile.TritonTest.ErrorMessages
