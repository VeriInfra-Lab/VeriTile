import VeriTile.Triton

/-!
A kernel with a statement the Algorithm layer cannot express has no Algorithm
execution: its Algorithm kernel must not be the empty program. The DSL emits
no such statement for Triton 3.7.1 source; the kernel here is built directly.
-/

namespace VeriTile.Tests.UnprojectableKernel

open VeriTile.Triton

def asyncCopy (X Y : RegionName) : ComputeKernel :=
  .mk [Y] [X] [ComputeStmt.effectMarker "tl.async_copy"]

/-- The source has no Algorithm projection. -/
example (X Y : RegionName) : (asyncCopy X Y).toAlgKernel = ComputeKernel.unprojectable := rfl

/-- Its Algorithm kernel is not the empty program. -/
example (X Y : RegionName) : (asyncCopy X Y).toAlgKernel.body ≠ [] := by
  simp [show (asyncCopy X Y).toAlgKernel = ComputeKernel.unprojectable from rfl,
    ComputeKernel.unprojectable]

/-- A kernel without a projection has no execution, in any state. -/
theorem unprojectable_has_no_execution (s : BlockState) :
    exec ComputeKernel.unprojectable s = none := by
  simp [exec, ComputeKernel.unprojectable, stepStmts, stepStmt, evalOp]

/-- The coercion used by `Kernel`-typed definitions inherits this. -/
example (X Y : RegionName) (s : BlockState) :
    exec ((asyncCopy X Y : ComputeKernel) : Kernel) s = none := by
  rw [show ((asyncCopy X Y : ComputeKernel) : Kernel) = ComputeKernel.unprojectable from rfl]
  exact unprojectable_has_no_execution s

end VeriTile.Tests.UnprojectableKernel
