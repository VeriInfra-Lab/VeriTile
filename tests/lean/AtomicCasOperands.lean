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

/-! A written integer is int32 when it fits, a written float is fp32, and an
index value is int32: each is an operand of a pointer of that type. Checked
on Triton 3.7.1. -/

#guard_msgs in
def writtenOperands (I X : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, X = tl.float32
  o = tl.arange(0, 4)
  pid = tl.program_id(0)
  tl.atomic_cas(I + 2, 0, -1)
  tl.atomic_cas(I + 2, 3, pid + 1)
  tl.atomic_cas(I + 2, pid - 3, 9)
  tl.atomic_cas(I + o, o + 1, o)
  tl.atomic_cas(X + 2, 3.0, 5.0)
}

#guard_msgs in
def writtenWide (L : RegionName) : ComputeKernel := triton {
  tl.region L = tl.int64
  tl.atomic_cas(L + 2, 5000000000, 5000000000)
}

/-- error: tl.atomic_cas: an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def writtenIntoWide (L : RegionName) : ComputeKernel := triton {
  tl.region L = tl.int64
  tl.atomic_cas(L + 2, 3, 5)
}

/-- error: tl.atomic_cas: an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def writtenTooWide (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  tl.atomic_cas(I + 2, 3, 5000000000)
}

/-- error: tl.atomic_cas: an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def writtenIntegerIntoFloat (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.atomic_cas(X + 2, 3, 5)
}

/-- error: tl.atomic_cas: an operand whose type differs from the pointer's element type: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def writtenFloatIntoInteger (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  tl.atomic_cas(I + 2, 3.0, 5)
}

/-- error: tl.atomic_cas: an operand whose shape differs from the pointer's: Triton neither broadcasts nor converts the operands of tl.atomic_cas -/
#guard_msgs in
def scalarOperands (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  o = tl.arange(0, 8)
  tl.atomic_cas(I + o, 1, 2)
}

end VeriTile.Tests.AtomicCasOperands
