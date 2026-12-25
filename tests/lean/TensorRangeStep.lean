import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Source

/-!
A `range` step that is a tensor. Triton 3.7.1 counts down only for a step
that is a negative Python integer; for a tensor step `t` it emits
`for (i = a; i < b; i += t)` whatever the sign of `t`. On an RTX 4090
`range(0, 16, s)` with `s = 4` loaded from memory visits 0, 4, 8, 12, and
`range(16, 0, -s)`, `range(16, 0, s)` with `s = -4` and `range(16, 0, -N)`
for a runtime argument `N = 4` visit nothing.
-/
namespace VeriTile.Tests.TensorRangeStep
open VeriTile.Triton
set_option linter.unusedVariables false

def sig : CallSignature where
  pointers := [("A", .i32), ("I", .i32)]
  scalars := [("N", .i32)]
  readPorts := ["A", "I"]
  writePorts := ["A", "I"]

/-- A step loaded from memory. -/
def loadedStep (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    s = tl.load(I)
    for i in range(0, 16, s):
        tl.store(A + i, i)
  }

/-- The negation of a loaded step is a tensor: the loop counts up by it. -/
def negatedLoadedStep (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    s = tl.load(I)
    for i in range(16, 0, -s):
        tl.store(A + i, i)
  }

/-- The negation of a runtime argument is a tensor too. This used to count
down from 16. -/
def negatedArgument (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    for i in range(16, 0, -N):
        tl.store(A + i, i)
  }

def expressionStep (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    for i in range(0, 16, tl.program_id(0) + 1):
        tl.store(A + i, i)
  }

/-- A negative Python integer still counts down. -/
def literalDown (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    for i in range(16, 0, -4):
        tl.store(A + i, i)
  }

end VeriTile.Tests.TensorRangeStep
