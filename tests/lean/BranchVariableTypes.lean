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
example (O H X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, H = tl.float16, X = tl.float32
  n = tl.program_id(0)
  if n > 0 {
    a = tl.load(H)
  } else {
    a = tl.load(X)
  }
  tl.store(O, a * a)
}

/-- error: if: `a` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O H X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, H = tl.float16, X = tl.float32
  n = tl.program_id(0)
  a = tl.load(X)
  if n > 0 {
    a = tl.load(H)
  }
  tl.store(O, a * a)
}

/-- error: if: `a` has a different type or shape on the two paths through this `if`; Triton rejects that. Give it one type, for example with an explicit conversion -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  n = tl.program_id(0)
  offs = tl.arange(0, 4)
  if n > 0 {
    a = tl.load(X + offs)
  } else {
    a = tl.load(X)
  }
  tl.store(O + offs, a)
}

/-- One type on both paths: the variable is defined after the `if`. -/
def agreed (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  n = tl.program_id(0)
  a = tl.load(X)
  if n > 0 {
    a = a * 2.0
  } else {
    b = tl.load(O)
    a = a + b
  }
  tl.store(O, a)
}

/-- A variable used only inside its branch needs no counterpart. -/
def localOnly (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  n = tl.program_id(0)
  if n > 0 {
    a = tl.load(X)
    tl.store(O, a)
  }
}

end VeriTile.Tests.BranchVariableTypes
