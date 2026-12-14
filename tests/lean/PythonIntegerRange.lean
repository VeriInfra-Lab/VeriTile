import VeriTile.Triton

/-!
Triton 3.7.1 rejects a Python integer that the integer tensor beside it
cannot hold. The DSL rejects the same programs.
-/

namespace VeriTile.Tests.PythonIntegerRange

open VeriTile.Triton

/-- The largest value of each type is accepted; a comparison and `tl.maximum`
accept any integer. -/
def accepted (U I B C : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, I = tl.int32, B = tl.uint8, C = tl.int8
  offs = tl.arange(0, 4)
  u = tl.load(U + offs)
  i = tl.load(I + offs)
  b = tl.load(B + offs)
  c = tl.load(C + offs)
  a1 = b + 255
  a2 = u + 4294967295
  a3 = i + 2147483647
  a4 = c + 127
  a5 = b == 300
  a6 = tl.maximum(b, 300)
  a7 = i + -5
}

/-- error: Python integer 256 is out of range for uint8: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def byteOverflow (B : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8
  b = tl.load(B + tl.arange(0, 4))
  a = b + 256
}

/-- error: a negative Python integer beside a uint32 tensor: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def negativeBesideUnsigned (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U + tl.arange(0, 4))
  a = u + -1
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def signedOverflow (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I + tl.arange(0, 4))
  a = i + 2147483648
}

/-- error: Python integer 256 is out of range for uint8: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def branchOverflow (U B : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, B = tl.uint8
  offs = tl.arange(0, 4)
  u = tl.load(U + offs)
  b = tl.load(B + offs)
  a = tl.where(u > 1, b, 256)
}

end VeriTile.Tests.PythonIntegerRange
