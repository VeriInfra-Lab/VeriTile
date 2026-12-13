import VeriTile.Triton

/-!
A numeric scalar used as an `if` condition. Triton 3.7.1 compares it with
zero: `arith.cmpi ne` against 0 for an integer, `arith.cmpf une` against 0.0
for a float. A tensor with more than one element is rejected there and here.
-/

namespace VeriTile.Tests.ScalarIfCondition

open VeriTile.Triton

def floating (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  x = tl.load(X)
  if x {
    tl.store(O, 1.0)
  }
}

def integer (O I : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, I = tl.int32
  i = tl.load(I)
  if i {
    tl.store(O, 1.0)
  }
}

def written (O X I : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32, I = tl.int32
  x = tl.load(X)
  i = tl.load(I)
  if x != 0.0 {
    tl.store(O, 1.0)
  }
  if i != 0 {
    tl.store(O, 1.0)
  }
}

/-- The bare scalar is the comparison written out. -/
example (O X I : RegionName) :
    (floating O X).surfaceBody[1]? = (written O X I).surfaceBody[2]? := rfl

example (O X I : RegionName) :
    (integer O I).surfaceBody[1]? = (written O X I).surfaceBody[3]? := rfl

/-- error: if condition: dtype mismatch -/
#guard_msgs (error) in
example (O X : RegionName) : ComputeKernel := triton {
  tl.region O = tl.float32, X = tl.float32
  v = tl.load(X + tl.arange(0, 4))
  if v {
    tl.store(O, 1.0)
  }
}

end VeriTile.Tests.ScalarIfCondition
