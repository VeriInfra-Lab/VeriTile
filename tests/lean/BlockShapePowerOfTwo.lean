import VeriTile.Triton.DSL

/-! Triton 3.7.1 rejects a block shape with an entry that is not a power of two
(`validate_block_shape` in `triton/_utils.py`; `0` passes its test), or with more
than 1048576 elements. A literal shape is checked when it is written. -/
namespace VeriTile.Tests.BlockShapePowerOfTwo
open VeriTile.Triton

/-- error: tl.full: the shape entry 6 is not a power of 2: Triton rejects this -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.zeros([6], dtype=tl.float32)
}

/-- error: tl.full: the shape entry 3 is not a power of 2: Triton rejects this -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.full([2, 3], 1.0, dtype=tl.float32)
}

/-- error: tl.reshape: the shape entry 12 is not a power of 2: Triton rejects this -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  a = tl.reshape(v, [12, 1])
}

/-- error: tl.full: 2097152 elements exceed Triton's maximum tensor size of 1048576 -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.zeros([2048, 1024], dtype=tl.float32)
}

/-- error: tl.arange: the length 2097152 exceeds Triton's maximum tensor size of 1048576 -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.arange(0, 2097152)
}

def accepted (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  a = tl.reshape(v, [4, 4])
  z = tl.zeros([1, 8], dtype=tl.float32)
}

example (X : RegionName) : ∃ e, (accepted X).surfaceBody[2]? = some (.assign .real [1, 8] "z" e) := ⟨_, rfl⟩

end VeriTile.Tests.BlockShapePowerOfTwo
