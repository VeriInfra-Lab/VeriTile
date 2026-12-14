import VeriTile.Triton

/-!
Triton 3.7.1 rejects a loop-carried variable whose dtype or shape changes in
the body of a `range` loop. The DSL rejects the same programs: its registers
are typed, so the next iteration would read the register of the old type.
-/

namespace VeriTile.Tests.LoopCarriedVariableTypes

open VeriTile.Triton

/-- error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs (error) in
example (O H X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, H = tl.float16, X = tl.float32
  a = tl.load(H)
  for j in range(1, 4) {
    a = a + tl.load(X)
  }
  tl.store(O, a)
}

/-- error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  offs = tl.arange(0, 4)
  a = tl.load(X)
  for j in range(1, 4) {
    a = a + tl.load(X + offs)
  }
  tl.store(O + offs, a)
}

/-- One type throughout; a variable first assigned in the body is local. An
intermediate binding of another type is allowed: only the binding that leaves
the body is carried. -/
def carried (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  a = tl.load(X)
  for j in range(1, 4) {
    b = tl.load(X)
    a = a + b
  }
  tl.store(O, a)
}

end VeriTile.Tests.LoopCarriedVariableTypes
