import VeriTile.Triton.DSL

/-! Limits Triton 3.7.1 places on axes and tensor sizes.

* `tl.program_id` and `tl.num_programs` take axis 0, 1 or 2.
* A tensor has at most 2^20 elements.
* `tl.sort` sorts along the last dimension, which is also its default. -/
namespace VeriTile.Tests.AxisAndNumelLimits
open VeriTile.Triton

/-- error: tl.program_id: the axis must be 0, 1 or 2 but got 3: Triton rejects this -/
#guard_msgs in
def programAxis (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  p = tl.program_id(3)
}

/-- error: tl.num_programs: the axis must be 0, 1 or 2 but got 3: Triton rejects this -/
#guard_msgs in
def numProgramsAxis (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  p = tl.num_programs(3)
}

/-- error: tl.arange: 2097152 elements exceed Triton's maximum of 1048576: Triton rejects this -/
#guard_msgs in
def longArange (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  o = tl.arange(0, 2097152)
}

/-- error: tl.full: 2097152 elements exceed Triton's maximum of 1048576: Triton rejects this -/
#guard_msgs in
def largeZeros (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  z = tl.zeros([2048, 1024], dtype=tl.float32)
}

/-- error: arithmetic: a tensor of 2097152 elements exceeds Triton's maximum of 1048576; Triton rejects this -/
#guard_msgs in
def largeOuter (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  z = tl.arange(0, 2048)[:, None] + tl.arange(0, 1024)[None, :]
}

/-- error: tl.sort: dim 0 is not the last dimension 1: Triton sorts only along the last dimension -/
#guard_msgs in
def sortFirstAxis (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  m = tl.reshape(tl.load(A + tl.arange(0, 32)), [4, 8])
  y = tl.sort(m, 0)
}

def sortDefault (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  m = tl.reshape(tl.load(A + tl.arange(0, 32)), [4, 8])
  y = tl.sort(m)
}

def sortLast (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  m = tl.reshape(tl.load(A + tl.arange(0, 32)), [4, 8])
  y = tl.sort(m, 1)
}

example (A : RegionName) : (sortDefault A).surfaceBody = (sortLast A).surfaceBody := rfl

/-- The largest tensor Triton accepts. -/
def largestArange (_A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32
  o = tl.arange(0, 1048576)
}

/-- `tl.TRITON_MAX_TENSOR_NUMEL` is the Python integer 1048576. -/
def namedLimit : ComputeKernel := triton {
  n = tl.TRITON_MAX_TENSOR_NUMEL
  half = tl.TRITON_MAX_TENSOR_NUMEL // 2
  o = tl.arange(0, tl.TRITON_MAX_TENSOR_NUMEL)
}

def writtenLimit : ComputeKernel := triton {
  n = 1048576
  half = 1048576 // 2
  o = tl.arange(0, 1048576)
}

example : namedLimit = writtenLimit := rfl

end VeriTile.Tests.AxisAndNumelLimits
