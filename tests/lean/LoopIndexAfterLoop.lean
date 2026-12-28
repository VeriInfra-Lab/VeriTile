import VeriTile.Triton

/-!
Two facts about a `range` loop in Triton 3.7.1.

After the loop its index name is undefined (`ub.poison`), whatever the name
held before the loop. The DSL rejects a read of it until it is assigned again.

A loop whose step is 0 is compiled as it stands and does not terminate, so it
has no value.
-/

namespace VeriTile.Tests.LoopIndexAfterLoop

open VeriTile.Triton

/-- error: `j` was the index of a `range` loop that has ended; Triton leaves it undefined after the loop. Assign it before reading it -/
#guard_msgs (error) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  acc = tl.load(X)
  j = 7
  for j in range(1, 4):
    acc = acc + 1.0
  tl.store(X + j, acc)
}

/-! Inside another loop, `j` has no value in its next iteration or after it. -/

/--
error: `j` is the index of a `range` loop inside this loop; Triton leaves it undefined after that loop, so it has no value in the next iteration and after this loop. Use another name
-/
#guard_msgs (error) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  j = 1
  for i in range(2):
    for j in range(2):
      tl.store(X + j, 1.0)
  tl.store(X + j, 2.0)
}

/--
error: `j` is the index of a `range` loop inside this loop; Triton leaves it undefined after that loop, so it has no value in the next iteration and after this loop. Use another name
-/
#guard_msgs (error) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  j = 1
  for i in range(2):
    tl.store(X + j, 1.0)
    for j in range(2):
      tl.store(X + j, 1.0)
}

/-- The name of an earlier loop is free for an inner one. -/
def reusedInside (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for j in range(2):
    tl.store(X + j, 1.0)
  for i in range(2):
    for j in range(2):
      tl.store(X + j, 1.0)
    j = 5
    tl.store(X + j, 1.0)
}

/-! An `if` joins no numbers: Triton keeps the earlier value of `j`. -/

/--
error: `j` is a variable before this `if` and the index of a `tl.static_range` loop on both of its paths; Triton gives `j` its earlier value after the `if`. Use another name
-/
#guard_msgs (error) in
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  j = tl.load(I)
  if j > 5:
    for j in tl.static_range(2):
      tl.store(X + j, 2.0)
  else:
    for j in tl.static_range(2):
      tl.store(X + j, 3.0)
  tl.store(X + j, 1.0)
}

/-- Assigned again, the name is readable; a second loop may reuse it. -/
def reassigned (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  acc = tl.load(X)
  j = 7
  for j in range(1, 4):
    acc = acc + 1.0
  for j in range(1, 4):
    acc = acc + 1.0
  j = 2
  tl.store(X + j, acc)
}

example (s : BlockState) (body : List Stmt) :
    stepStmt (.forRange "j" 0 4 0 body) s = none := by
  simp

example (s : BlockState) (body : List Stmt) :
    stepForRangeIntAux "j" 0 4 0 body s = none := by
  simp

/-! A `tl.static_range` loop leaves the indices of the loops inside it too, each
as a constexpr or a tensor; a runtime `if` or loop cannot change which. -/

/--
error: `j` is the index of a `tl.static_range` loop, and a path of a runtime `if` makes it a tensor; Triton rejects this. Use another name
-/
#guard_msgs (error) in
example (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  for q in tl.static_range(2):
    for j in tl.static_range(2):
      tl.store(X + j, 1.0)
  if tl.load(I) > 5:
    for j in range(2):
      tl.store(X + j, 2.0)
}

/--
error: `j` is a tensor before a `for` or `while` loop, which makes it the index of a `tl.static_range` loop; Triton rejects this. Use another name
-/
#guard_msgs (error) in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for q in tl.static_range(2):
    for j in range(2):
      tl.store(X + j, 1.0)
  for i in range(2):
    for j in tl.static_range(2):
      tl.store(X + j, 2.0)
}

/-- A `range` loop leaves none of its body. -/
def freeAfterRange (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for q in range(2):
    for j in tl.static_range(2):
      tl.store(X + j, 1.0)
  for i in range(2):
    for j in range(2):
      tl.store(X + j, 2.0)
}

/-! The index of a loop may have the name of an earlier variable, and the body
may assign it. -/

def shadowsVariable (L : RegionName) : ComputeKernel := triton (L : *i64) {
  j = tl.cast(1, tl.int32)
  for j in tl.static_range(2):
    j = 5
  tl.store(L, 1)
}

def shadowsInRange (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  j = tl.load(I)
  for j in range(4):
    j = j - 5
    tl.store(L + 20 + j, j)
  j = 1
  for i in range(2):
    j = j - 3
  tl.store(L, j)
}

end VeriTile.Tests.LoopIndexAfterLoop
