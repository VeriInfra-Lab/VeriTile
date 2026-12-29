import VeriTile.Triton.DSL.CallSignature

/-!
# `return` inside a `tl.static_range` loop

Triton unrolls the loop, so a `return` in it ends the kernel. Each accepted
kernel is compared with the one that writes the iterations out. The accepted
and the rejected kernels were compiled with Triton 3.7.1.
-/

open VeriTile.Triton

namespace VeriTile.Tests.ReturnInStaticRange

/-- The first iteration stores and ends the kernel. -/
def plain (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(1, 3):
      tl.store(L + 4, 5)
      return
  tl.store(L, 1)
}
def plainWrittenOut (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(1, 2):
      pass
  tl.store(L + 4, 5)
  if True:
      return
  for i in tl.static_range(2, 3):
      pass
  tl.store(L + 4, 5)
  if True:
      return
  tl.store(L, 1)
}
example (L : RegionName) : (plain L).surfaceBody = (plainWrittenOut L).surfaceBody := rfl

/-- A `return` under a condition ends the kernel on that path only. -/
def conditional (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in tl.static_range(2):
      if a == i:
          return
      tl.store(L + 1, 5)
  tl.store(L, 1)
}
def conditionalWrittenOut (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in tl.static_range(0, 1, 1):
      pass
  if a == 0:
      return
  tl.store(L + 1, 5)
  for i in tl.static_range(1, 2, 1):
      pass
  if a == 1:
      return
  tl.store(L + 1, 5)
  tl.store(L, 1)
}
example (L I : RegionName) :
    (conditional L I).surfaceBody = (conditionalWrittenOut L I).surfaceBody := rfl

/-- The path that returns runs its own statements first. -/
def storeThenReturn (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in tl.static_range(4, 0, -4):
      if a > 0:
          tl.store(L + 1, 7)
          return
  tl.store(L, 1)
}
def storeThenReturnWrittenOut (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in tl.static_range(4, 5, 1):
      pass
  if a > 0:
      tl.store(L + 1, 7)
  else:
      tl.store(L, 1)
}
example (L I : RegionName) :
    (storeThenReturn L I).surfaceBody = (storeThenReturnWrittenOut L I).surfaceBody := rfl

/-- A `return` in a nested loop and a nested `if` ends the kernel, and the
index of each loop is a Python integer in the arithmetic of the condition. -/
def nested (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in tl.static_range(2):
      for j in tl.static_range(1, 2):
          if a > 0:
              if a == 2 * i + j:
                  return
          tl.store(L + 1, 5)
}
def nestedWrittenOut (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in tl.static_range(0, 1, 1):
      pass
  for j in tl.static_range(1, 2, 1):
      pass
  if a > 0:
      if a == 1:
          return
  tl.store(L + 1, 5)
  for i in tl.static_range(1, 2, 1):
      pass
  for j in tl.static_range(1, 2, 1):
      pass
  if a > 0:
      if a == 3:
          return
  tl.store(L + 1, 5)
}
example (L I : RegionName) :
    (nested L I).surfaceBody = (nestedWrittenOut L I).surfaceBody := rfl

/-- A constexpr condition, also negated, with an `else`. -/
def constexprCondition (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(1, 2):
      if not (not b):
          return
      else:
          tl.store(L + 1, 5)
  tl.store(L, 1)
}
def constexprConditionWrittenOut (L : RegionName) (b : Bool) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(1, 2):
      pass
  if not (not b):
      return
  tl.store(L + 1, 5)
  tl.store(L, 1)
}
example (L : RegionName) (b : Bool) :
    (constexprCondition L b).surfaceBody = (constexprConditionWrittenOut L b).surfaceBody := rfl

/-- A loop that runs no iteration holds no `return`. -/
def noIteration (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(0):
      return
  tl.store(L, 1)
}
example (L : RegionName) : (noIteration L).surfaceBody =
    (triton (L : *i64) { tl.store(L, 1) }).surfaceBody := rfl

/- The statements after the loop never run here, and Triton compiles them all
the same. -/
/-- error: Triton rejects tl.arange from the Python integer 0 to the Python integer 3: the length is not a power of two -/
#guard_msgs (error) in
def deadCode (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(3):
      return
  tl.store(L + tl.arange(0, 3), 1)
}

/-- error: Triton rejects tl.arange from the Python integer 0 to the Python integer 3: the length is not a power of two -/
#guard_msgs (error) in
def deadCodeAfterStart (L : RegionName) : ComputeKernel := triton (L : *i64) {
  for i in tl.static_range(1, 3):
      return
  tl.store(L + tl.arange(0, 3), 1)
}

/-- error: `return` inside a `tl.static_range` loop: the loop is unrolled when the kernel is read, so its count must be a number -/
#guard_msgs (error) in
def namedCount (L I : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in tl.static_range(n):
      if a == i:
          return
  tl.store(L, 1)
}

/-- error: `return` inside a `tl.static_range` loop: at most 64 iterations are unrolled -/
#guard_msgs (error) in
def manyIterations (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in tl.static_range(65):
      if a == i:
          return
  tl.store(L, 1)
}

/- The `return` stands inside a loop that is not unrolled. -/
/-- error: Triton rejects a `return` inside a `for` or `while` loop: the loop has no way out before its end -/
#guard_msgs (error) in
def insideFor (L I : RegionName) : ComputeKernel := triton (L : *i64, I : *i32) {
  a = tl.load(I)
  for i in range(3):
      for j in tl.static_range(2):
          if a == j:
              return
  tl.store(L, 1)
}

end VeriTile.Tests.ReturnInStaticRange
