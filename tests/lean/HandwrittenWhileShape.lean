import VeriTile.Triton.DSL.CallSignature

/-!
In Triton 3.7.1 the counter of a `while` loop holds its final value after the
loop, and the index of a `range` loop is undefined after it, also when the
`range` loop starts at its own index and increments it in the body.
-/

namespace VeriTile.Tests.HandwrittenWhileShape

open VeriTile.Triton

def signature : CallSignature := {scalars := [("N", .i64)], constexpr := ["stride"]}

/-- The counter of a `while` loop is read after the loop. -/
def whileCounter (stride : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    N = tl.cast(N, tl.uint64)
    i = tl.full((), 0, tl.uint64)
    while i < N:
      i += stride
    after = i
  }

example (stride : Nat) : (whileCounter stride).surfaceBody.getLast? =
    some (.assign .nat [] "after" (.alg (.ref .nat [] "i"))) := rfl

/-- error: `i`, the index of a `range` loop that has ended, is not supported: Triton leaves it undefined after the loop; give the last index a name in the loop -/
#guard_msgs (error) in
def rangeIndex (stride : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    N = tl.cast(N, tl.int64)
    i = tl.full((), 0, tl.int64)
    for i in range(i, N, stride):
      i += stride
    after = i
  }

/-- Assigned again, the name is readable. -/
def rangeIndexAssigned (stride : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    N = tl.cast(N, tl.int64)
    i = tl.full((), 0, tl.int64)
    for i in range(i, N, stride):
      i += stride
    i = N
    after = i
  }

end VeriTile.Tests.HandwrittenWhileShape
