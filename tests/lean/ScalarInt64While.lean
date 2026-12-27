import tests.lean.ScalarInt64WhileReference
import VeriTile.Triton.DSL.ScalarInt64While
import VeriTile.Triton.Float.ScalarInt64While
namespace VeriTile.Tests.ScalarInt64While
open VeriTile.Triton

def signature : CallSignature where
  scalars := [("n_rows",.i64)]

def source : ComputeKernel :=
  with_triton_signature signature pointer_offsets [] in triton {
    n_rows = tl.cast(n_rows, tl.int64)
    row = tl.full((), 0, tl.int64)
    while row < tl.cast(n_rows, tl.int64):
      row += tl.full((), 1, tl.int64)
  }

/-- Whole-program equality preserves initialization, signed bound, source
counter increment, zero iterations and the final counter for every input. -/
theorem complete_program : source=ScalarInt64WhileReference.source := by rfl

/-- A float counter, a bound read from memory, an update in the middle of the
body, a changing bound and another step are `while` loops like any other. -/
example : ComputeKernel :=
  with_triton_signature signature pointer_offsets [] in triton {
    row = tl.full((), 0.0, tl.float32)
    while row < tl.cast(n_rows, tl.int64):
      row += tl.full((), 1, tl.int64)
  }

example (X : RegionName) : ComputeKernel :=
  with_triton_signature { signature with pointers := [("X", .i64)], readPorts := ["X"] }
    pointer_offsets [] in triton {
    row = tl.full((), 0, tl.int64)
    while row < tl.load(X):
      row += tl.full((), 1, tl.int64)
      n_rows += tl.full((), 1, tl.int64)
      row += tl.full((), 2, tl.int64)
  }

#axiomsClean complete_program
end VeriTile.Tests.ScalarInt64While
