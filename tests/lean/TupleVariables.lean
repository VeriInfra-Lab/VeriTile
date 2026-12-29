import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature

/-!
A variable that holds a tuple is one variable for each component:
`t = tl.swizzle2d(…)`, `t = a, b`, `t = (a, b)` and
`t = tl.max(x, axis, return_indices=True)` bind them, `t[k]` reads one and
`a, b = t` unpacks them.
-/

namespace VeriTile.Tests.TupleVariables

open VeriTile.Triton

def held (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  x = tl.load(X + o)
  pid = tl.program_id(0)
  pj = tl.program_id(1)
  t = tl.swizzle2d(pid, pj, 4, 4, 2)
  tl.store(I + t[0], t[1])
  u = i, x, o
  w = u
  a, b, c = w
  tl.store(X + c, b + w[-2])
  m = tl.max(x, axis=0, return_indices=True)
  tl.store(X + m[1], m[0])
}

def written (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  x = tl.load(X + o)
  pid = tl.program_id(0)
  pj = tl.program_id(1)
  __tuple_t_0, __tuple_t_1 = tl.swizzle2d(pid, pj, 4, 4, 2)
  tl.store(I + __tuple_t_0, __tuple_t_1)
  __tuple_u_0, __tuple_u_1, __tuple_u_2 = i, x, o
  __tuple_w_0, __tuple_w_1, __tuple_w_2 = __tuple_u_0, __tuple_u_1, __tuple_u_2
  a, b, c = __tuple_w_0, __tuple_w_1, __tuple_w_2
  tl.store(X + c, b + __tuple_w_1)
  __tuple_m_0, __tuple_m_1 = tl.max(x, axis=0, return_indices=True)
  tl.store(X + __tuple_m_1, __tuple_m_0)
}

example (X I : RegionName) : (held X I).surfaceBody = (written X I).surfaceBody := rfl

/-- A name bound again to a tensor is a tensor. -/
def rebound (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  t = x
  tl.store(X + o, t)
}

/-- The third name of a parallel assignment has its integer type. -/
def threeNames (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  x = tl.load(X + o)
  a, b, c = i, x, o
  tl.store(X + c, b)
}

/-- A named constant chooses a component when its value is known. -/
def second : Nat := 1

def byConstant (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = o, x
  tl.store(X + o, t[second])
}

def byConstantWritten (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = o, x
  tl.store(X + o, t[1])
}

example (X : RegionName) :
    (byConstant X).surfaceBody = (byConstantWritten X).surfaceBody := rfl

/-- error: the index `J` has no value known when the kernel is read: the type of `t[J]` would depend on it -/
#guard_msgs (error) in
def byParameter (X : RegionName) (J : Nat) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = o, x
  tl.store(X + o, t[J])
}

/-- error: the tuple `t` used as a value: read a component with `t[0]` or unpack it -/
#guard_msgs (error) in
def asValue (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  tl.store(X + o, t)
}

/-- error: 3 names for a tuple of 2 values: Python rejects this -/
#guard_msgs (error) in
def wrongCount (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  a, b, c = t
}

/-- error: index out of range for the tuple `t` of 2 values -/
#guard_msgs (error) in
def outOfRange (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  r = t[2]
}

/-- error: `x` is not a tuple: Triton rejects unpacking a tensor -/
#guard_msgs (error) in
def notATuple (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  a, b = x
}

/-! ## Joins of paths

After a run-time `if` or loop a name has a value only when every path assigns it
or it had one before. A condition on constexprs chooses the path that Triton
compiles, so what a name holds may depend on it. -/

/-- The components of a tuple, assigned together. -/
abbrev components (values : List (String × Int)) : ComputeStmt :=
  .ifThen (.constBool Bool.true) (values.map fun (name, value) =>
    .assign .int [] name (.alg (.constInt value)))

/-- The statement of a path on which Triton rejects the kernel. -/
abbrev noValue : ComputeStmt :=
  .alg (.ifThen (.lt .nat .nil (.natRequire (.constBool (decide False)) (.constNat 1)) (.constNat 0)) [])

abbrev storeName (L : RegionName) (name : String) : ComputeStmt :=
  .store .int [] (.region (Region.cast L) (.constNat 0)) (.alg (.ref .int [] name)) .none

/-- `t` ends with each loop, so its next use may be of another kind. -/
def ended (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in range(2):
    t = (i, 1)
    tl.store(L, t[1])
  for i in range(2):
    t = i
    tl.store(L, t)
}

example (L : RegionName) : (ended L).surfaceBody = [
    .forRangeDyn "i" (.constNat 0) (.constNat 2) (.constNat 1) [
      .ifThen (.constBool Bool.true) [
        .assign .nat [] "__tuple_t_0" (.alg (.ref .nat [] "i")),
        .assign .int [] "__tuple_t_1" (.alg (.constInt 1))],
      storeName L "__tuple_t_1"],
    .forRangeDyn "i" (.constNat 0) (.constNat 2) (.constNat 1) [
      .assign .nat [] "t" (.alg (.ref .nat [] "i")),
      .store .int [] (.region (Region.cast L) (.constNat 0))
        (.alg (.castNatToInt (.ref .nat [] "t"))) .none]] := rfl

/-- The components that both tuples have can be read. -/
def shared (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  x = (4, 2)
  if n > 9:
    x = (5, 2, 3)
  tl.store(L, x[1])
}

example (L : RegionName) (n : Nat) : (shared L n).surfaceBody = [
    components [("__tuple_x_0", 4), ("__tuple_x_1", 2)],
    .ifThen (.gt .nat .nil (.constNat n) (.constNat 9))
      [components [("__tuple_x_0", 5), ("__tuple_x_1", 2), ("__tuple_x_2", 3)]],
    storeName L "__tuple_x_1"] := rfl

/-- `x[2]` exists for `n > 9` only; the kernel has no value for another `n`. -/
def third (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  x = (4, 2)
  if n > 9:
    x = (5, 2, 3)
  tl.store(L, x[2])
}

example (L : RegionName) (n : Nat) : (third L n).surfaceBody = [
    components [("__tuple_x_0", 4), ("__tuple_x_1", 2)],
    .ifThenElse (.gt .nat .nil (.constNat n) (.constNat 9))
      [components [("__tuple_x_0", 5), ("__tuple_x_1", 2), ("__tuple_x_2", 3)],
        storeName L "__tuple_x_2"]
      [noValue]] := rfl

/-- A conflict of the run-time paths for `n > 3` only. -/
def conflictInside (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  p = tl.program_id(0)
  x = (4, 2)
  if p > 0:
    if n > 3:
      x = 3
  tl.store(L, 3)
}

example (L : RegionName) (n : Nat) : (conflictInside L n).surfaceBody = [
    .assign .nat [] "p" (.alg (.programId 0)),
    components [("__tuple_x_0", 4), ("__tuple_x_1", 2)],
    .ifThenElse (.gt .nat .nil (.constNat n) (.constNat 3))
      [noValue]
      [.ifThen (.gt .nat .nil (.ref .nat [] "p") (.constNat 0)) []],
    .store .int [] (.region (Region.cast L) (.constNat 0)) (.alg (.castNatToInt (.constNat 3))) .none] := rfl

/- A function of Triton returns a tensor also for numbers, so this condition is
not known when Triton compiles the kernel. -/
/-- error: `x` holds a tuple on one path of this statement and another kind of value, or a tuple of another length, on another path; Triton rejects this. Use another name -/
#guard_msgs (error) in
def tensorCondition (L : RegionName) : ComputeKernel := triton (L : *i64) {
  x = (4, 2)
  if tl.maximum(5, 3) > 3:
    x = 3
  tl.store(L, 3)
}

/-- The constant `KK` is defined from `K`. -/
def signature : CallSignature where
  pointers := [("L", .i64)]
  scalars := []
  constexpr := []

example (L : RegionName) : (with_triton_signature signature in triton {
  K: tl.constexpr = 0
  KK: tl.constexpr = K + 1
  x = (4, 2)
  tl.store(L, x[KK])
}).surfaceBody = (with_triton_signature signature in triton {
  x = (4, 2)
  tl.store(L, x[1])
}).surfaceBody := rfl

end VeriTile.Tests.TupleVariables
