import VeriTile.Triton.DSL

/-! Triton 3.7.1 requires every dimension of a tensor it builds to be a power
of 2; 0 and 1 are accepted. It rejects a static assertion that is false, that
is a bare integer, or that depends on the launch. -/
namespace VeriTile.Tests.TensorDimensionPowers
open VeriTile.Triton

def accepted : ComputeKernel := triton {
  a = tl.zeros([8], dtype=tl.int32)
  b = tl.full([1, 4], 1, dtype=tl.int32)
  c = tl.reshape(a, [2, 4])
  tl.static_assert(8 == 8)
  tl.static_assert(2 * 4 >= 8, "block")
}

/-- error: tensor shape: the dimension 3 is not a power of 2: Triton rejects this -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.zeros([3], dtype=tl.int32)
}

/-- error: tensor shape: the dimension 6 is not a power of 2: Triton rejects this -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.full([2, 6], 1, dtype=tl.int32)
}

/-- error: tl.reshape: the dimension 3 is not a power of 2; Triton rejects this -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.zeros([16], dtype=tl.int32)
  b = tl.reshape(a, [3, 3])
}

/-- error: tl.broadcast_to: the dimension 3 is not a power of 2: Triton rejects this -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.zeros([1, 8], dtype=tl.int32)
  b = tl.broadcast_to(a, [3, 8])
}

/-- error: Triton rejects tl.static_assert of False: the test is false -/
#guard_msgs in
example : ComputeKernel := triton {
  tl.static_assert(8 == 9)
}

/-- error: Triton rejects tl.static_assert of the Python integer 1: the test must be a Python bool -/
#guard_msgs in
example : ComputeKernel := triton {
  tl.static_assert(1)
}

/-- error: Triton rejects tl.static_assert of int1: the test must be a Python bool -/
#guard_msgs in
example : ComputeKernel := triton {
  tl.static_assert(tl.program_id(0) == 0)
}

end VeriTile.Tests.TensorDimensionPowers
