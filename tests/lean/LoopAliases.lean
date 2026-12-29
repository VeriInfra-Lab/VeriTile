import VeriTile.Triton
import VeriTile.Triton.DSL.LoopJitFunctions
import VeriTile.Triton.DSL.GuardedJitFunctions

/-!
Triton 3.7.1 carries a variable through a loop when the body leaves it with
another object of the compiler than it had before the loop. `z = y` gives `z`
the object of `y`: where `z` had that object already, each iteration starts with
the first value of `z`, and `z` has that value after the loop.
-/

namespace VeriTile.Tests.LoopAliases

open VeriTile.Triton
set_option linter.unusedVariables false

/-- `z` is dropped. -/
def dropped (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  for i in range(3):
    z = y
    y = y + 1
  tl.store(L, z)
}

def droppedRead (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  __before_loop_0_z = z
  for i in range(3):
    z = y
    y = y + 1
    z = __before_loop_0_z
  tl.store(L, z)
}

example : (dropped "I" "L").surfaceBody = (droppedRead "I" "L").surfaceBody := rfl
example : (dropped "I" "L").surfaceBody.length = 5 := rfl

/-- `z` starts with a value of its own and is carried. -/
def carried (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y + 0
  for i in range(3):
    z = y
    y = y + 1
  tl.store(L, z)
}

example : (carried "I" "L").surfaceBody.length = 4 := rfl

/-- A cast to the type of its operand returns the operand. One to another type
would change the type of `z`, which Triton rejects. -/
def cast (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  for i in range(3):
    z = y.to(tl.int32)
    y = y + 1
  tl.store(L, z)
}

example : (cast "I" "L").surfaceBody.length = 5 := rfl

/--
error: loop: `z` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal of at most 64. Give it one type before the loop
-/
#guard_msgs (error) in
def wideCast (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  for i in range(3):
    z = y.to(tl.int64)
    y = y + 1
  tl.store(L, z)
}

/-- The declared types and those of loads, arithmetic and casts say which casts
return their operand: the load gives fp16 and `z` is carried. -/
def halfState (H X : RegionName) : ComputeKernel := triton (H : *fp16, X : *fp32) {
  y = tl.load(H)
  z = y.to(tl.float32)
  for i in range(3):
    z = y.to(tl.float32)
    y = (z + 1.0).to(tl.float16)
  tl.store(X, z)
}

/-- Division widens fp16 to fp32, so this cast returns `y`. -/
def quotient (H X : RegionName) : ComputeKernel := triton (H : *fp16, X : *fp32) {
  y = tl.load(H) / 2.0
  z = y.to(tl.float32)
  for i in range(3):
    z = y.to(tl.float32)
    y = tl.load(H + i) / 2.0
  tl.store(X, z)
}

/-- The index of a loop with an int64 bound is int64, and the cast to int32
gives `z` a new object. -/
def indexed (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(L)
  z = y.to(tl.int32)
  for i in range(0, tl.load(L + 1)):
    z = y.to(tl.int32)
    y = i
  tl.store(L, z)
}

/-- The index of `range(3)` is int32, and this cast returns `y`. -/
def indexedInt32 (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y.to(tl.int32)
  for i in range(3):
    z = y.to(tl.int32)
    y = tl.load(I) + i
  tl.store(L, z)
}

example : (indexed "I" "L").surfaceBody.length = 4 := rfl
example : (indexedInt32 "I" "L").surfaceBody.length = 5 := rfl
example : (halfState "H" "X").surfaceBody.length = 4 := rfl
example : (quotient "H" "X").surfaceBody.length = 5 := rfl

/-- `tl.abs` returns an unsigned operand itself, and an index with colons only
returns the tensor. -/
def absoluteUnsigned (U L : RegionName) : ComputeKernel := triton (U : *u32, L : *i64) {
  y = tl.load(U)
  z = y
  for i in range(3):
    z = tl.abs(y)
    y = y + 1
  tl.store(L, z.to(tl.int64))
}

/-- `-(n > 3)` is an integer in Python, so `y` is an int32 tensor, `.to` returns
it unchanged, and `z` is dropped. -/
def negatedBool (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  y = -(n > 3)
  z = y
  for i in range(3):
    z = y.to(tl.int32)
    y = -(m > 2)
  tl.store(L, z)
}

def negatedBoolRead (L : RegionName) (n m : Nat) : ComputeKernel := triton (L : *i64) {
  y = -(n > 3)
  z = y
  __before_loop_0_z = z
  for i in range(3):
    z = y.to(tl.int32)
    y = -(m > 2)
    z = __before_loop_0_z
  tl.store(L, z)
}

example (n m : Nat) : (negatedBool "L" n m).surfaceBody = (negatedBoolRead "L" n m).surfaceBody := rfl

/-- `tl.abs` of a Bool tensor is the tensor itself, so `z` is dropped. -/
def absoluteBool (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i32) {
  y = tl.load(I) > 1
  z = y
  for i in range(3):
    z = tl.abs(y)
    y = ~y
  tl.store(L, z.to(tl.int32))
}

def absoluteBoolRead (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i32) {
  y = tl.load(I) > 1
  z = y
  __before_loop_0_z = z
  for i in range(3):
    z = tl.abs(y)
    y = ~y
    z = __before_loop_0_z
  tl.store(L, z.to(tl.int32))
}

example : (absoluteBool "I" "L").surfaceBody = (absoluteBoolRead "I" "L").surfaceBody := rfl

def absoluteSigned (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  for i in range(3):
    z = tl.abs(y)
    y = y + 1
  tl.store(L, z.to(tl.int64))
}

def wholeTensor (I : RegionName) : ComputeKernel := triton (I : *i32) {
  y = tl.load(I + tl.arange(0, 2)[:, None] + tl.arange(0, 2)[None, :])
  z = y
  for i in range(3):
    z = y[:, :]
    y = y + 1
  tl.store(I + 8 + tl.arange(0, 2)[:, None] * 2 + tl.arange(0, 2)[None, :], z)
}

example : (absoluteUnsigned "U" "L").surfaceBody.length = 5 := rfl
example : (absoluteSigned "I" "L").surfaceBody.length = 4 := rfl
example : (wholeTensor "I").surfaceBody.length = 5 := rfl

/-- A runtime `if` gives a new object to a variable that both paths assign, and
keeps the object that both paths leave. -/
def bothPaths (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  for i in range(3):
    if i > 0:
      z = y
    else:
      z = y
    y = y + 1
  tl.store(L, z)
}

def onePath (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  for i in range(3):
    if i > 0:
      z = y
    y = y + 1
  tl.store(L, z)
}

example : (bothPaths "I" "L").surfaceBody.length = 4 := rfl
example : (onePath "I" "L").surfaceBody.length = 5 := rfl

/-- Pointers, tuples, a `while` loop and a nested loop. -/
def pointer (I : RegionName) : ComputeKernel := triton (I : *i32) {
  p = I
  q = p
  for i in range(3):
    q = p
    p = p + 1
  tl.store(q, 5)
}

example : (pointer "I").surfaceBody.length = 5 := rfl

def tuple (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  t = (y, y + 1)
  for i in range(3):
    t = (y, t[1])
    y = y + 1
  tl.store(L, t[0])
}

def whileLoop (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  i = 3
  while i > 0:
    z = y
    y = y + 1
    i -= 1
  tl.store(L, z)
}

def whileRead (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  i = 3
  __before_loop_0_z = z
  while i > 0:
    z = y
    y = y + 1
    i -= 1
    z = __before_loop_0_z
  tl.store(L, z)
}

example : (whileLoop "I" "L").surfaceBody = (whileRead "I" "L").surfaceBody := rfl

def nested (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  y = tl.load(I)
  z = y
  for i in range(3):
    for j in range(2):
      z = y
      y = y + 1
  tl.store(L, z)
}

/-- The value of a constexpr decides. -/
def signature : CallSignature where
  pointers := [("I", .i32), ("L", .i64)]
  constexpr := ["n"]
  readPorts := ["I"]
  writePorts := ["L"]

/--
error: Triton starts each iteration of this loop with the first value of `z` when `z` and the variable that the body assigns to it are one object of its compiler, and carries `z` otherwise; a cast, a compile-time condition or the iteration of an outer `tl.static_range` loop decides that here, which the DSL does not read. Give `z` a value of its own before the loop, for example `z = z + 0`
-/
#guard_msgs (error) in
def undecided (I L : RegionName) (n : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    y = tl.load(I)
    z = y
    if n > 3:
        z = y + 1
    for i in range(3):
        z = y
        y = y + 1
    tl.store(L, z)
  }

/-- The parameters and the result of a helper function are objects of their
own: `z` is carried where the call gives one variable for two parameters. -/
def last : StatementJitFunction := triton_function (x, z) constexpr_args [] {
  for i in range(3):
    z = x
    x = x + 1
  return z
}

def helper (I L : RegionName) (n : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [last := last] in triton {
    y = tl.load(I)
    z = last(y, y)
    tl.store(L, z)
  }

/-- Inside the function `z = x` shares the object. -/
def first : StatementJitFunction := triton_function (x) constexpr_args [] {
  z = x
  for i in range(3):
    z = x
    x = x + 1
  return z
}

def helperDropped (I L : RegionName) (n : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [first := first] in triton {
    y = tl.load(I)
    z = first(y)
    tl.store(L, z)
  }

end VeriTile.Tests.LoopAliases
