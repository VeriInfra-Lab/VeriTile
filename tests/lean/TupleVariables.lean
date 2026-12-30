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

/-- error: Triton rejects tl.store of (fp32, int32) to a pointer to fp32: (fp32, int32) is not a tensor or a number -/
#guard_msgs (error) in
def asValue (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  tl.store(X + o, t)
}

/-- error: Triton rejects this assignment: 3 names take the 2 parts of a tuple -/
#guard_msgs (error) in
def wrongCount (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  a, b, c = t
}

/-- error: Triton rejects (fp32, int32) indexed by the Python integer 2: the tuple has no such part -/
#guard_msgs (error) in
def outOfRange (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  r = t[2]
}

/-- error: Triton rejects this assignment: 2 names take the parts of a tuple, and the value is fp32 -/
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

/-- The first statement: a required condition. -/
abbrev requires (c : Op .bool []) : ComputeStmt :=
  .ifThen (.lt .nat .nil (.natRequire c (.constNat 1)) (.constNat 0)) []

abbrev storeName (L : RegionName) (name : String) : ComputeStmt :=
  .store .int [] (.region (Region.cast L) (.constNat 0)) (.alg (.ref .int [] name)) .none

/-- Triton gives the names the first parts of a longer tuple, and leaves the others. -/
def longer (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  t = (1, 2)
  if b:
    t = (3, 4, 5)
  x, y = t
  tl.store(L, y)
}

/-- What the two paths have after the values of `t`. -/
def longerRest (L : RegionName) : List ComputeStmt := [
  .ifThen (.constBool Bool.true) [
    .assign .int [] "x" (.alg (.ref .int [] "__tuple_t_0")),
    .assign .int [] "y" (.alg (.ref .int [] "__tuple_t_1"))],
  storeName L "y"]

example (L : RegionName) (b : Bool) : (longer L b).surfaceBody = [
    components [("__tuple_t_0", 1), ("__tuple_t_1", 2)],
    .ifThenElse (.constBool b)
      (components [("__tuple_t_0", 3), ("__tuple_t_1", 4), ("__tuple_t_2", 5)] :: longerRest L)
      (longerRest L)] := rfl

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
    requires (.ge .nat .nil (.constNat n) (.constNat 10)),
    components [("__tuple_x_0", 4), ("__tuple_x_1", 2)],
    components [("__tuple_x_0", 5), ("__tuple_x_1", 2), ("__tuple_x_2", 3)],
    storeName L "__tuple_x_2"] := rfl

/-- A conflict of the run-time paths for `n > 3` only. The kernel has no value there. -/
def conflictInside (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  p = tl.program_id(0)
  x = (4, 2)
  if p > 0:
    if n > 3:
      x = 3
  tl.store(L, 3)
}

abbrev storeThree (L : RegionName) : ComputeStmt :=
  .store .int [] (.region (Region.cast L) (.constNat 0)) (.alg (.castNatToInt (.constNat 3))) .none

example (L : RegionName) (n : Nat) : (conflictInside L n).surfaceBody = [
    requires (.le .nat .nil (.constNat n) (.constNat 3)),
    .assign .nat [] "p" (.alg (.programId 0)),
    components [("__tuple_x_0", 4), ("__tuple_x_1", 2)],
    .ifThen (.gt .nat .nil (.ref .nat [] "p") (.constNat 0)) [],
    storeThree L] := rfl

/-- So `x[1]` is the component of the tuple. -/
def readAfterConflict (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  p = tl.program_id(0)
  x = (4, 2)
  if p > 0:
    if n > 3:
      x = 3
  tl.store(L, x[1])
}

example (L : RegionName) (n : Nat) : (readAfterConflict L n).surfaceBody.getLast? = some (storeName L "__tuple_x_1") := rfl

/-- Triton leaves the `if` out for `n ≤ 9`. -/
def partlyKnown (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  p = tl.program_id(0)
  x = (4, 2)
  if n > 9 and p > 0:
    x = 3
  tl.store(L, 3)
}

/-- error: Triton rejects the values of `x` after this `if`: it was (int32, int32) before and becomes int32 -/
#guard_msgs (error) in
def bothUnknown (L : RegionName) : ComputeKernel := triton (L : *i64) {
  p = tl.program_id(0)
  x = (4, 2)
  if p > 1 and p < 9:
    x = 3
  tl.store(L, 3)
}

/-- The inner loop leaves `s = 0`, so the second `if s > 0` is another condition
than the first one. It is the number 0 there, and the index of the inner loop has its own name. -/
def indexAgain (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for s in tl.static_range(2):
    x = (4, 2)
    if s > 0:
      x = (4, 2, 3)
    for s in tl.static_range(1):
      pass
    if s > 0:
      tl.store(L + 1, 7)
    tl.store(L, x[-1])
}

example (L : RegionName) : (indexAgain L).surfaceBody = [
    .forLoop "s" 2 [
      components [("__tuple_x_0", 4), ("__tuple_x_1", 2)],
      .ifThenElse (.gt .nat .nil (.ref .nat [] "s") (.constNat 0))
        [components [("__tuple_x_0", 4), ("__tuple_x_1", 2), ("__tuple_x_2", 3)],
          .forLoop "__index_s_1" 1 [], storeName L "__tuple_x_2"]
        [.forLoop "__index_s_1" 1 [], storeName L "__tuple_x_1"]]] := rfl

/-- A loop with one iteration has no second one. -/
def once (L : RegionName) : ComputeKernel := triton (L : *i64) {
  x = (4, 2)
  for s in tl.static_range(1):
    x = x[1]
  tl.store(L, x)
}

example (L : RegionName) : (once L).surfaceBody = [
    components [("__tuple_x_0", 4), ("__tuple_x_1", 2)],
    .assign .int [] "s" (.alg (.constInt 0)),
    .assign .int [] "x" (.alg (.ref .int [] "__tuple_x_1")),
    storeName L "x"] := rfl

/-- The index decides what `x` holds in each iteration. -/
def byIndex (L : RegionName) : ComputeKernel := triton (L : *i64) {
  x = (4, 2, 9)
  for s in tl.static_range(2):
    if s == 0:
      x = x[1]
    else:
      x = (x, 5)
  tl.store(L, x[-1])
}

example (L : RegionName) : (byIndex L).surfaceBody = [
    components [("__tuple_x_0", 4), ("__tuple_x_1", 2), ("__tuple_x_2", 9)],
    .assign .int [] "s" (.alg (.constInt 0)),
    .assign .int [] "x" (.alg (.ref .int [] "__tuple_x_1")),
    .assign .int [] "s" (.alg (.constInt 1)),
    .ifThen (.constBool Bool.true) [
      .assign .int [] "__tuple_x_0" (.alg (.ref .int [] "x")),
      .assign .int [] "__tuple_x_1" (.alg (.constInt 5))],
    storeName L "__tuple_x_1"] := rfl

/-- The count of the inner loop reads the index, so the outer one is written out. -/
def indexInCount (L : RegionName) : ComputeKernel := triton (L : *i64) {
  x = (4, 2)
  for s in tl.static_range(1, 3):
    if s > 3:
      x = 3
    tl.store(L + tl.arange(0, 2 * s), 1)
}

/-- Conditions that no read depends on do not multiply the statements. The first one is that
of `n` for which Triton compiles the kernel. -/
def manyConditions (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  p = tl.program_id(0)
  x = (4, 2)
  if p > 0:
    if n > 0:
      x = (4, 3, 0)
    if n > 1:
      x = (4, 0)
    if n > 2:
      x = (4, 3, 0)
    if n > 3:
      x = (4, 0)
    if n > 4:
      x = (4, 3, 0)
    if n > 5:
      x = (4, 0)
    if n > 6:
      x = (4, 3, 0)
    if n > 7:
      x = (4, 0)
  tl.store(L, 3)
}

example (L : RegionName) (n : Nat) : (manyConditions L n).surfaceBody.length = 5 := rfl

/- A function of Triton returns a tensor also for numbers, so this condition is
not known when Triton compiles the kernel. -/
/-- error: Triton rejects the values of `x` after this `if`: it was (int32, int32) before and becomes int32 -/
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
