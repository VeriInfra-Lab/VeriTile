import VeriTile.Triton

/-!
Triton 3.7.1 requires a variable assigned under a runtime `if` to have one
type on both paths. A mismatch is a compile error there, and so it is here;
a variable that exists on one path only is not defined after the `if`.
-/

namespace VeriTile.Tests.BranchVariableTypes

open VeriTile.Triton

/-- error: if: `a` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O H X : RegionName) : ComputeKernel := triton (O : *fp32, H : *fp16, X : *fp32) {
  n = tl.program_id(0)
  if n > 0:
    a = tl.load(H)
  else:
    a = tl.load(X)
  tl.store(O, a * a)
}

/-- error: if: `a` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O H X : RegionName) : ComputeKernel := triton (O : *fp32, H : *fp16, X : *fp32) {
  n = tl.program_id(0)
  a = tl.load(X)
  if n > 0:
    a = tl.load(H)
  tl.store(O, a * a)
}

/-- error: if: `a` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  n = tl.program_id(0)
  offs = tl.arange(0, 4)
  if n > 0:
    a = tl.load(X + offs)
  else:
    a = tl.load(X)
  tl.store(O + offs, a)
}

/-- One type on both paths: the variable is defined after the `if`. -/
def agreed (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  n = tl.program_id(0)
  a = tl.load(X)
  if n > 0:
    a = a * 2.0
  else:
    b = tl.load(O)
    a = a + b
  tl.store(O, a)
}

/-- A variable used only inside its branch needs no counterpart. -/
def localOnly (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  n = tl.program_id(0)
  if n > 0:
    a = tl.load(X)
    tl.store(O, a)
}

/-! ### Floating precision and the type before the `if`

fp32 and fp64 values share the `.real` register; their precision is part of
the Triton type. Triton 3.7.1 checks a variable bound before a runtime `if`
against its type there on both paths (`initial value for a is of type
fp32[], but the then block redefines it as fp64[]`), even when the two paths
agree with each other. A constexpr `if` is resolved first and may change the
type. -/

/-- error: if: `a` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  a = tl.load(X)
  if tl.program_id(0) > 0:
    a = a.to(tl.float64)
  tl.store(O, a + 1.0)
}

/-- error: if: `a` has one type or shape before this `if` and its then path gives it another; Triton rejects that even when both paths agree. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O H X : RegionName) : ComputeKernel := triton (O : *fp32, H : *fp16, X : *fp32) {
  a = tl.load(X)
  if tl.program_id(0) > 0:
    a = tl.load(H)
  else:
    a = tl.load(H + 1)
  tl.store(O, a)
}

/-- error: if: `a` has one type or shape before this `if` and its then path gives it another; Triton rejects that even when both paths agree. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  a = tl.load(X)
  if tl.program_id(0) > 0:
    a = a.to(tl.float64)
  else:
    a = a.to(tl.float64) + 1.0
  tl.store(O, a)
}

/- An integer literal and a constexpr integer agree in type, and not with the value before. -/
/-- error: if: `a` has one type or shape before this `if` and its then path gives it another; Triton rejects that even when both paths agree. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  a = tl.load(X)
  if tl.program_id(0) > 0:
    a = 1
  else:
    a = n
  tl.store(X, a)
}

/- A variable new on both paths has one precision on both. -/
/-- error: if: `z` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  x = tl.load(X)
  if tl.program_id(0) > 0:
    z = x
  else:
    z = x.to(tl.float64)
  tl.store(O, z)
}

/-- A conversion to fp64 and back leaves `a` fp32 on both paths. -/
def roundTrip (O X : RegionName) : ComputeKernel := triton (O : *fp32, X : *fp32) {
  a = tl.load(X)
  if tl.program_id(0) > 0:
    a = a.to(tl.float64)
    a = a.to(tl.float32)
  b = a + 1.0
  tl.store(O, b)
}

example (O X : RegionName) : ∃ e, (roundTrip O X).surfaceBody[2]? =
    some (.assign .real [] "b" (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "a") e)))) := ⟨_, rfl⟩

/-- Two fp32 paths agree with the fp32 value before the `if`. -/
def bothFP32 (O H X : RegionName) : ComputeKernel := triton (O : *fp32, H : *fp16, X : *fp32) {
  a = tl.load(X)
  if tl.program_id(0) > 0:
    a = tl.load(H).to(tl.float32)
  else:
    a = a * 2.0
  tl.store(O, a)
}

/-- A constexpr `if` selects its path before any check: after it `a` is
fp64, and `a + 1.0` is fp64 arithmetic. -/
def constexprWiden (O X : RegionName) (WIDE : Bool) : ComputeKernel :=
    triton (O : *fp32, X : *fp32) {
      a = tl.load(X)
      if WIDE:
        a = a.to(tl.float64)
      b = a + 1.0
      tl.store(O, b)
    }

example (O X : RegionName) : ∃ t e, (constexprWiden O X Bool.true).surfaceBody[1]? = some (.ifThenElse t
    [.assign .real [] "a" (.compute (.alg .fp64 (.castFloat .real .real (.withPrecision .real .fp32 (.ref .real [] "a"))))),
     .assign .real [] "b" (.compute (.alg .fp64 (.add .real .nil (.ref .real [] "a") e))),
     .store .real [] (.region O (.constNat 0))
       (.compute (.alg .fp32 (.castFloat .real .real (.withPrecision .real .fp64 (.ref .real [] "b"))))) .none]
    [.assign .real [] "b" (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "a") e))),
     .store .real [] (.region O (.constNat 0)) (.compute (.alg .fp32 (.ref .real [] "b"))) .none]) :=
  ⟨_, _, rfl⟩

/-! An int32 value read from memory and arithmetic on it have one Triton
type, on one path or on both. Integers of two widths do not. -/

def loadedBesideArithmetic (A O NR : RegionName) : ComputeKernel :=
    triton (A : *i32, O : *i32, NR : *i32) {
      o = tl.arange(0, 8)
      x = tl.load(A + o)
      n = tl.load(NR)
      y = x
      if n > 0:
        y = x + 1
      if n > 1:
        z = x
      else:
        z = x + 1
      tl.store(O + o, y + z)
    }

/-- error: if: `y` is an integer of one width on one path through this `if` and of another width on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs (error) in
example (A O NR : RegionName) : ComputeKernel := triton (A : *i32, O : *i32, NR : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  n = tl.load(NR)
  y = x + 1
  if n > 0:
    y = (x + 1).to(tl.int64)
  tl.store(O + o, y)
}

/-- error: if: `y` is an integer of one width on one path through this `if` and of another width on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs (error) in
example (A O NR : RegionName) : ComputeKernel := triton (A : *i32, O : *i32, NR : *i32) {
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  n = tl.load(NR)
  y = x
  if n > 0:
    y = x.to(tl.int64)
  tl.store(O + o, y)
}

end VeriTile.Tests.BranchVariableTypes
