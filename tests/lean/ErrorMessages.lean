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
@ +3:6...33
error: Triton rejects tl.load from a pointer to fp32 with mask=bf16: the mask is bf16, and it must be int1
-/
#guard_msgs (positions := true) in
example (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *bf16) {
  tl.store(X, tl.load(X))
  z = tl.load(X, mask=tl.load(Y))
}

/--
@ +5:10...22
error: tl.dot: the shapes [16, 16] and [32, 16] do not fit: the last length of the left operand must be the second-last of the right one, and their batch lengths must agree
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
@ +3:10...17
error: tl.mean: Triton 3.7.1 has no such function
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = x + tl.mean(x, 0)
}

/--
@ +2:19...37
error: tl.map_elementwise: the DSL does not support this function
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X) + tl.map_elementwise(X, 1)
}

/--
@ +3:14...18
error: Triton rejects fp32 indexed by the Python integer 0: a tensor takes `:` and `None` only, and only a tuple has parts
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.zeros([8], tl.float32)
  tl.store(X, x[0])
}

/--
@ +3:6...13
error: tensor method .float(...): Triton 3.7.1 tensors have no member float
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = x.float()
  z = tl.exp(None)
}

/--
@ +4:10...10
error: Triton 3.7.1 has no `break` statement
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for i in range(3):
      if i > 1:
          break
}

/--
@ +3:2...2
error: a kernel has no `with` statement
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  with x:
      tl.store(X, x)
}

/--
@ +3:40...48
error: tl.sum: the DSL reads 'axis' as a number, not as `[0]`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = tl.sum(tl.zeros([8], tl.float32), axis=[0])
}

/--
@ +2:11...11
error: Triton 3.7.1 compares two values at a time; join the comparisons with `and`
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
@ +3:6...31
error: `n` is fp32, and Triton needs this value while it compiles the kernel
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
@ +2:14...30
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
@ +3:6...26
error: Triton rejects tl.load from a pointer to fp32 with mask=the Python float 1.0: the mask is the Python float 1.0, and it must be int1
-/
#guard_msgs (positions := true) in
example (X : RegionName) (N : Int) : ComputeKernel := triton (X : *fp32, N : i32 := N) {
  a = tl.load(X)
  x = tl.load(X, mask=1.0)
}

/--
@ +5:14...15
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
@ +3:6...33
error: Triton rejects tl.load from a pointer to fp32 with mask=fp32: the mask is fp32, and it must be int1
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  y = 1.0
  x = tl.load(X, mask=tl.load(X))
}

/--
@ +2:18...42
error: Triton rejects tl.arange from the Python integer 0 to fp32: both ends must be Python integers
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

#guard_msgs in
noncomputable example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  tl.store(tl.add(1, X), 1.0)
}

/--
@ +2:2...27
error: Triton rejects tl.store of the Python float 1.0 to fp32: it needs a pointer
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  tl.store(tl.load(X), 1.0)
}

/--
@ +3:14...21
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

/-! A bracket is reported where it stands. -/

/--
@ +2:7...7
error: this `(` is not closed
-/
#guard_msgs (positions := true) in
def openCall (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  print(tl.load(X)
  tl.store(X, 1.0)
}

/--
@ +2:6...6
error: this `(` is not closed before `]`
-/
#guard_msgs (positions := true) in
def crossed (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = (tl.load(X) + 1]
}

/-! A pointer is called a pointer, and an integer an integer. -/

/--
@ +2:22...23
error: `X` is a pointer, and a value is needed here, such as `tl.load(X)`
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X, mask=X)
}

/--
@ +2:6...24
error: Triton rejects tl.load from a pointer to fp32 with mask=the Python integer 1: the mask is the Python integer 1, and it must be int1
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X, mask=1)
}

/-- error: Triton rejects `*` between a pointer to fp32 and the Python integer 2: a pointer takes only `p + n`, `n + p` and `p - n` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = X + 1
  y = p * 2
}

/-- error: tl.where: the DSL does not choose between pointers; choose the offset, `p + tl.where(c, a, b)` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.where(tl.load(X) > 0, X, X + 1)
}

/-- error: tl.to_tensor: the DSL does not read this call with a pointer; write `X` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.to_tensor(X)
}

/-! An argument that is wrong is the place of the error, not its statement. -/

/--
@ +3:22...27
error: tl.load: a tensor `mask` for a scalar pointer; Triton rejects this
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 8))
  y = tl.load(X, mask=x > 0)
}

/--
@ +2:17...25
error: tl.load: got an unexpected keyword argument 'msk'
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X, msk=None)
}

/-- error: Triton 3.7.1 reads no element of a tensor by its number; an index is `:` or `None` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.atomic_add(X, 1.0) + tl.load(X + tl.arange(0, 8))[0]
}

/-! A name that is not defined is the fault, not the call around it. -/

/-- error: `float32` is not defined; write `tl.float32` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X).to(float32)
}

/-- error: torch.sum: `torch` is no variable of this kernel; a kernel calls the functions of `tl` and of `libdevice`, and the methods of its variables -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = torch.sum(tl.load(X))
}

/-- error: `tl` is a module, and a value is needed here -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl
}

/-! What Triton compiles and the DSL does not read is named as a limit. -/

/-- error: the DSL does not read a list written with `for`; write the elements -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = [a for a in (x, x)]
}

/-- error: tensor method .max: the DSL keeps the first of equal values only, `return_indices_tie_break_left=True` -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 8))
  v, i = x.max(0, True, False)
}

/-- error: tl.static_range: the DSL does not read the rank of a tensor as a count; write the number -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 8))
  for j in tl.static_range(len(x.shape)):
    tl.store(X, 1.0)
}

/-- error: tl.expand_dims: the DSL reads several axes that are all negative or all nonnegative; write a call for each axis -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 8))
  y = tl.expand_dims(x, (0, -1))
}

end VeriTile.TritonTest.ErrorMessages
