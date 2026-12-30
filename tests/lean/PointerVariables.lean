import VeriTile.Triton.DSL.CallSignature

/-!
# The element type of a pointer variable

A variable that holds an address has the element type of the pointer it comes
from, however it is assigned: a stored value is converted to that type and a
loaded value has it. The accepted and the rejected kernels were compiled with
Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.PointerVariables

/-- The value stored through a variable, converted as through the argument. -/
def stored (kernel : ComputeKernel) : Option (Σ d s, ComputeExpr d s) :=
  kernel.surfaceBody.reverse.findSome? fun
    | .store d s _ value _ => some ⟨d, s, value⟩
    | _ => none

def direct (H : RegionName) : ComputeKernel := triton (H : *fp16) {
  tl.store(H + 1, 0.1)
}

def fromTuple (H I : RegionName) : ComputeKernel := triton (H : *fp16, I : *i32) {
  p, q = H + 1, I
  tl.store(p, 0.1)
}
example (H I : RegionName) : stored (fromTuple H I) = stored (direct H) := rfl

def component (H I : RegionName) : ComputeKernel := triton (H : *fp16, I : *i32) {
  t = (H + 1, 2)
  tl.store(t[0], 0.1)
}
example (H I : RegionName) : stored (component H I) = stored (direct H) := rfl

def chosen (H I : RegionName) (n : Nat) : ComputeKernel := triton (H : *fp16, I : *i32) {
  p = H + 1 if n > 3 else H
  tl.store(p, 0.1)
}
example (H I : RegionName) (n : Nat) : stored (chosen H I n) = stored (direct H) := rfl

/-- An argument that the body assigns has the type of its new value. -/
def rebound (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  X = H + 1
  tl.store(X, 0.1)
}
example (X H : RegionName) : stored (rebound X H) = stored (direct H) := rfl

/-- The same in the body of a call. -/
def signature : CallSignature := {pointers := [("H", .fp16), ("X", .fp32)]}
def pastedTuple (H X : RegionName) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    (p, q) = (H + 1, X)
    tl.store(p, 0.1)
  }
example (H X : RegionName) : stored (pastedTuple H X) = stored (direct H) := rfl

/-- int16 storage keeps 16 bits, also through a variable. -/
def int16Direct (S : RegionName) : ComputeKernel := triton (S : *i16) {
  tl.store(S + 1, 70000)
}
def int16Variable (S : RegionName) : ComputeKernel := triton (S : *i16) {
  p = S + 1
  tl.store(p, 70000)
}
example (S : RegionName) : stored (int16Variable S) = stored (int16Direct S) := rfl

/-- A constexpr condition gives each kernel one of the two pointers. -/
example (I L : RegionName) (n : Nat) : ComputeKernel := triton (I : *i32, L : *i64) {
  if n > 3:
      p = I + 1
  else:
      p = L
  tl.store(p, 1)
}

/-! An address is not a number. -/

/--
@ +2:2...20
error: Triton rejects tl.store of a pointer to fp32 to a pointer to fp32: a pointer converts only to a 64-bit integer or int1, not to fp32
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, X + 1)
}

/--
@ +3:6...20
error: a conversion of a pointer: Triton converts one only to int64, and in the DSL an address is not a number
-/
#guard_msgs (positions := true) in
example (L : RegionName) : ComputeKernel := triton (L : *i64) {
  p = L + 1
  v = p.to(tl.int64)
}

/-! A tuple of pointers in a call: each name has the pointer of its component. -/

def tupleSignature : CallSignature := {pointers := [("X", .fp32), ("H", .fp16)]}

noncomputable example (X H : RegionName) : ComputeKernel := with_triton_signature tupleSignature in triton {
  t = (X, H)
  a, b = t
  tl.store(b, tl.load(a))
  tl.store(t[1] + 1, 0.1)
}

/-! The last statement too leaves one element type in a variable, unless its
condition is on constexprs. -/

/-- error: Triton rejects the values of `p` after this `if`: it was a pointer to fp32 before and becomes a pointer to fp16 -/
#guard_msgs in
example (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  p = X + 1
  if tl.load(X) > 0:
      p = H + 1
      tl.store(p, 0.5)
}

noncomputable example (X H : RegionName) (n : Nat) (flag : Bool) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  p = X + 1
  if n > 3 and flag:
      p = H + 1
      tl.store(p, 0.5)
}

/-! A store through a pointer whose element type is a parameter converts. -/

example (dtype : FloatDType) (X Y : RegionName) :
    (triton (X : *DTYPE, Y : *fp32) {
      p = X + 1
      tl.store(p, tl.load(Y))
    }) = (triton (X : *DTYPE, Y : *fp32) {
      p = X + 1
      tl.store(p, tl.load(Y).to(p.dtype.element_ty))
    }) := rfl

/-! A load in a condition has the element type of the pointer in a call too:
`tl.load(p) + 1` wraps in int16 and in uint8. -/

def narrowSignature : CallSignature := {pointers := [("D", .i16), ("E", .u8), ("L", .i64)]}

example (D E L : RegionName) :
    (with_triton_signature narrowSignature in triton {
      p = D + 2
      q = E + 2
      if tl.load(p) + 1 <= 5:
          tl.store(L, 3)
      tl.store(L + 1, 3 if tl.load(q) + 1 <= 5 else 7)
    }) = (triton (D : *i16, E : *u8, L : *i64) {
      p = D + 2
      q = E + 2
      if tl.load(p) + 1 <= 5:
          tl.store(L, 3)
      tl.store(L + 1, 3 if tl.load(q) + 1 <= 5 else 7)
    }) := rfl

end VeriTile.Tests.PointerVariables
