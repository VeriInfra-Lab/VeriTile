import VeriTile.Triton.DSL

/-! Triton 3.7.1 converts neither operand of `tl.atomic_cas`: the comparand
and the new value must already have the pointer's element type and shape. -/
namespace VeriTile.Tests.AtomicCasOperands
open VeriTile.Triton

#guard_msgs in
def sameType (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  tl.atomic_cas(I + o, i, i)
}

/-- error: tl.atomic_cas: an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def floatComparand (A I : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, I = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  i = tl.load(I + o)
  tl.atomic_cas(I + o, x, i)
}

/-- error: tl.atomic_cas: an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def narrowIntoWide (I L : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, L = tl.int64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  tl.atomic_cas(L + o, i, i)
}

/-- error: tl.atomic_cas: an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def wideIntoNarrow (I J : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  tl.atomic_cas(I + o, i, j)
}

/-- error: tl.atomic_cas: an operand whose shape differs from the pointer's: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def scalarOperands (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  o = tl.arange(0, 8)
  tl.atomic_cas(I + o, 1, 2)
}

end VeriTile.Tests.AtomicCasOperands
