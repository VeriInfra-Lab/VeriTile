import VeriTile.Triton.DSL

/-! Triton 3.7.1 rejects a block shape with an entry that is not a power of two
(`validate_block_shape` in `triton/_utils.py`; `0` passes its test). A literal
entry is checked when the shape is written. -/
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

def accepted (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  a = tl.reshape(v, [4, 4])
  z = tl.zeros([1, 8], dtype=tl.float32)
}

example (X : RegionName) : ∃ e, (accepted X).surfaceBody[2]? = some (.assign .real [1, 8] "z" e) := ⟨_, rfl⟩

end VeriTile.Tests.BlockShapePowerOfTwo
