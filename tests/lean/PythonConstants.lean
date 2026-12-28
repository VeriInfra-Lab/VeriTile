import VeriTile.Triton.DSL.StatementJitFunctions

/-!
# What Python computes and what depends on a constexpr

Operator precedence, numbers that Python computes before Triton sees them, and
values that are a constant for some values of the constexprs. The accepted and
the rejected kernels were compiled with Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.PythonConstants

/-! `+` binds tighter than `<<`, which binds tighter than `&`, `^` and `|`. -/

def precedence (I : RegionName) : ComputeKernel := triton (I : *i32) {
  k = tl.load(I)
  tl.store(I, k + 1 << 2)
  tl.store(I, k & 1 + 2)
  tl.store(I, k | k ^ k & k)
}
def parenthesized (I : RegionName) : ComputeKernel := triton (I : *i32) {
  k = tl.load(I)
  tl.store(I, (k + 1) << 2)
  tl.store(I, k & (1 + 2))
  tl.store(I, k | (k ^ (k & k)))
}
example (I : RegionName) : (precedence I).surfaceBody = (parenthesized I).surfaceBody := rfl

/-! Python computes these numbers; `True` is 1. -/

def computed (I : RegionName) : ComputeKernel := triton (I : *i32) {
  k = tl.load(I)
  tl.store(I, k & ~3)
  tl.store(I, k * max(3, 5))
  tl.store(I, True + True)
}
def written (I : RegionName) : ComputeKernel := triton (I : *i32) {
  k = tl.load(I)
  tl.store(I, k & tl.full([], -4, tl.int32))
  tl.store(I, k * 5)
  tl.store(I, 2)
}
example (I : RegionName) : (computed I).surfaceBody = (written I).surfaceBody := rfl

/-- A component of a tuple that is written in place. -/
def component (I : RegionName) : ComputeKernel := triton (I : *i32) {
  tl.store(I, (tl.load(I), 3)[1])
}

/-- A constexpr integer beside an int32 tensor is int32 in `&` too. -/
def constexprMask (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  tl.store(I, tl.load(I) & min(n, 4))
}

/-! One kernel is read for every value of the constexprs. -/

/--
@ +4:27...38
error: tl.atomic_add: the mask is a constant for some values of the constexprs, and Triton rejects those kernels; the DSL reads one kernel for every value. Write `|` for `or` and `&` for `and`, or an `if` on the constexprs
-/
#guard_msgs (positions := true) in
example (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  x = tl.load(I) > 0
  tl.store(I, 1)
  tl.atomic_add(I, 1, mask=n > 3 and x)
}

/--
@ +3:8...22
error: while: the condition is known when the kernel is compiled; Triton rejects this
-/
#guard_msgs (positions := true) in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  k = tl.load(I)
  while k > 0 or 3 > 1:
      k -= 1
}

/-- A number alone would be fp32, and the tensor is fp16. -/
def besideWider (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.load(X) * (1.5 if n > 3 else tl.load(X)))
}
/--
@ +2:19...49
error: conditional expression: for some values of the constexprs this is a Python number and for others a tl.float32 tensor, so the type of the result would depend on them; write `tl.full([], …, tl.float32)` for the number
-/
#guard_msgs (positions := true) in
example (X H : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  v = tl.load(H) + (1.5 if n > 3 else tl.load(X))
}

/-! Names that the DSL gives to its own values. -/

/--
@ +3:14...14
error: the DSL uses the name `__atomic_value_0` for a value it computes itself; write another name
-/
#guard_msgs (positions := true) in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  v = tl.load(I) + tl.atomic_add(I, 1)
  tl.store(I, __atomic_value_0)
}

/-! The errors of a call with helper functions stand in its body. -/

def signature : CallSignature := {pointers := [("I", .i32)]}
def twice : StatementJitFunction := triton_function (x) constexpr_args [] {
  return x * 2
}
/--
@ +4:16...21
error: the DSL reads the helper function `twice` only in a statement `v = twice(…)` of its own, and inside an `if` or a loop only where the call signature has a form for it
-/
#guard_msgs (positions := true) in
example (I : RegionName) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [twice := twice] in triton {
    v = tl.load(I)
    tl.store(I, twice(v) + 1)
  }

/-! `name: tl.constexpr = value` where the name is new, in a block too. -/

def annotated : CallSignature := {pointers := [("I", .i32), ("X", .fp32)], constexpr := ["n"]}

noncomputable example (I X : RegionName) (n : Nat) : ComputeKernel :=
  with_triton_signature annotated in triton {
    half: tl.constexpr = 0.5
    k = tl.load(I)
    if k > 0:
        c: tl.constexpr = n + 1
        tl.store(I, k + c)
    else:
        c: tl.constexpr = n - 5
        tl.store(I, k + c)
    tl.store(X, half)
  }

/-- error: `n` is already defined here, by an earlier statement or iteration or as an argument; Triton rejects a constexpr annotation there -/
#guard_msgs in
example (I X : RegionName) (n : Nat) : ComputeKernel :=
  with_triton_signature annotated in triton {
    n: tl.constexpr = 4
    tl.store(I, n)
  }

/-- error: `n` is already defined here, by an earlier statement or iteration or as an argument; Triton rejects a constexpr annotation there -/
#guard_msgs in
example (I : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32) {
  n: tl.constexpr = 4
  tl.store(I, n)
}

/-- error: `j` is already defined here, by an earlier statement or iteration or as an argument; Triton rejects a constexpr annotation there -/
#guard_msgs in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  for j in range(3):
      j: tl.constexpr = 4
      tl.store(I, j)
}

/--
error: `c` is already defined here, by an earlier statement or iteration or as an argument; Triton rejects a constexpr annotation there
-/
#guard_msgs in
example (I : RegionName) : ComputeKernel := triton (I : *i32) {
  for j in tl.static_range(3):
      c: tl.constexpr = 4
      tl.store(I, c)
}

/-! A Python number has no methods. -/

/--
error: `2.5 > 0` is a constexpr number, which has no members in Triton; give it to a function of `tl`
-/
#guard_msgs in
example (X Q : RegionName) : ComputeKernel := triton (X : *fp32, Q : *i1) {
  x = tl.load(X)
  tl.store(Q, (2.5 > 0).logical_and(x < 1))
}

end VeriTile.Tests.PythonConstants
