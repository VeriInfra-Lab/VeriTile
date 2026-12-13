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
example (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  acc = tl.load(X)
  j = 7
  for j in range(1, 4) {
    acc = acc + 1.0
  }
  tl.store(X + j, acc)
}

/-- Assigned again, the name is readable; a second loop may reuse it. -/
def reassigned (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  acc = tl.load(X)
  j = 7
  for j in range(1, 4) {
    acc = acc + 1.0
  }
  for j in range(1, 4) {
    acc = acc + 1.0
  }
  j = 2
  tl.store(X + j, acc)
}

example (s : BlockState) (body : List Stmt) :
    stepStmt (.forRange "j" 0 4 0 body) s = none := by
  simp

example (s : BlockState) (body : List Stmt) :
    stepForRangeIntAux "j" 0 4 0 body s = none := by
  simp

end VeriTile.Tests.LoopIndexAfterLoop
