import VeriTile.Triton

/-!
`v, i = tl.min(x, axis, return_indices=True)`, as in Triton 3.7.1
(`standard.min`): the minimum and its leftmost index along the same axis.
-/

namespace VeriTile.Tests.MinReturnIndices

open VeriTile.Triton

def paired : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  v, i = tl.min(x, axis=1, return_indices=True)
}

def negativeAxis : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  v, i = tl.min(x, -1, return_indices=True, return_indices_tie_break_left=True)
}

/-- A negative axis wraps by the rank, and leftmost tie breaking is the default. -/
example : negativeAxis = paired := rfl

def separate : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  v = tl.min(x, axis=1)
  i = tl.argmin(x, axis=1)
}

/-- The pair is the ordinary minimum and the smallest-index argmin. -/
example : paired.surfaceBody =
    separate.surfaceBody.take 1 ++ [.ifThen (.constBool Bool.true) (separate.surfaceBody.drop 1)] := rfl

def bf16Paired : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.bfloat16)
  v, i = tl.min(x, axis=0, return_indices=True)
}

def bf16Widened : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.bfloat16)
  v, i = tl.min(x.to(tl.float32), axis=0, return_indices=True)
}

/-- Triton promotes a bf16 operand to fp32 first. -/
example : bf16Paired = bf16Widened := rfl

/-- error: tl.min return_indices: Triton 3.7.1 keeps this operand in its own narrow type, which is not modeled; convert it with .to(tl.float32) -/
#guard_msgs (error) in
def fp16Paired : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float16)
  v, i = tl.min(x, axis=0, return_indices=True)
}

/-- error: tl.min return_indices requires an explicit axis -/
#guard_msgs (error) in
def noAxis : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  v, i = tl.min(x, return_indices=True)
}

/-- error: Triton rejects this assignment: 2 names take the parts of a tuple, and the value is fp32 -/
#guard_msgs (error) in
def notIndices : ComputeKernel := triton {
  x = tl.zeros([4, 8], dtype=tl.float32)
  v, i = tl.min(x, axis=0, return_indices=False)
}

end VeriTile.Tests.MinReturnIndices
