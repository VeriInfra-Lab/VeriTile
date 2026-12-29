import VeriTile.Triton

/-!
Triton 3.7.1 rejects `tl.dot` on operands of two floating types and on int32
operands. Two bf16 operands give an fp32 result.
-/

namespace VeriTile.Tests.DotOperandTypes

open VeriTile.Triton

def halfDot (H : RegionName) : ComputeKernel := triton (H : *bf16) {
  a = tl.load(H + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
  r = tl.dot(a, a)
}

/-- The product of two bf16 tiles is an fp32 tile. -/
example (H : RegionName) : (halfDot H).surfaceBody[1]? = some (.assign .fp32 [16, 16] "r"
    (.alg (.dotTyped .bf16 .bf16 .fp32 (batch := []) (M := 16) (K := 16) (N := 16)
      (.ref .bf16 [16, 16] "a") (.ref .bf16 [16, 16] "a")))) := rfl

/-- error: Triton rejects tl.dot of bf16 and fp32 with out_dtype=fp32: both operands must have the same type -/
#guard_msgs (error) in
def mixedDot (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *bf16) {
  a = tl.load(H + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
  b = tl.load(X + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
  r = tl.dot(a, b)
}

/-- error: Triton rejects tl.dot of int32 and int32 with out_dtype=fp32: it cannot multiply int32 -/
#guard_msgs (error) in
def wordDot (I : RegionName) : ComputeKernel := triton (I : *i32) {
  a = tl.load(I + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
  r = tl.dot(a, a)
}

end VeriTile.Tests.DotOperandTypes
