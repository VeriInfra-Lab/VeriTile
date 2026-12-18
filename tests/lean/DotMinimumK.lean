import VeriTile.Triton.DSL

/-! Triton 3.7.1 on NVIDIA asserts that the inner dimension of `tl.dot` is at
least 16, or at least 32 for 8-bit operands (`min_dot_size` in
`backends/nvidia/compiler.py`); M and N may be 1. A literal K is checked. -/
namespace VeriTile.Tests.DotMinimumK
open VeriTile.Triton

/-- error: tl.dot: K = 8 is below 16, the smallest inner dimension Triton accepts for these operands -/
#guard_msgs in
example : ComputeKernel := triton {
  a = tl.zeros([16, 8], dtype=tl.float32)
  b = tl.zeros([8, 16], dtype=tl.float32)
  c = tl.dot(a, b)
}

/-- error: tl.dot: K = 16 is below 32, the smallest inner dimension Triton accepts for these operands -/
#guard_msgs in
example (A B : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8, B = tl.int8
  i = tl.arange(0, 16)
  a = tl.load(A + i[:, None] * 16 + i[None, :])
  b = tl.load(B + i[:, None] * 16 + i[None, :])
  c = tl.dot(a, b)
}

def accepted : ComputeKernel := triton {
  a = tl.zeros([1, 16], dtype=tl.float16)
  b = tl.zeros([16, 16], dtype=tl.float16)
  c = tl.dot(a, b)
}

example : ∃ t s e, accepted.surfaceBody[2]? = some (.assign t s "c" e) := ⟨_, _, _, rfl⟩

end VeriTile.Tests.DotMinimumK
