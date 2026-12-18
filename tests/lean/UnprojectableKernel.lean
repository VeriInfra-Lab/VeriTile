import VeriTile.Triton

/-!
A source with an operation the Algorithm layer cannot express has no Algorithm
execution. Triton 3.7.1 compiles `tl.atomic_and` and changes memory; the
Algorithm kernel of such a source must not be the empty program.
-/

namespace VeriTile.Tests.UnprojectableKernel

open VeriTile.Triton

def bitwiseAtomic (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(X + o)
  tl.atomic_and(X + o, x)
}

/-- The source has no Algorithm projection. -/
example (X : RegionName) : (bitwiseAtomic X).toAlgKernel = ComputeKernel.unprojectable := rfl

/-- Its Algorithm kernel is not the empty program. -/
example (X : RegionName) : (bitwiseAtomic X).toAlgKernel.body ≠ [] := by
  simp [show (bitwiseAtomic X).toAlgKernel = ComputeKernel.unprojectable from rfl,
    ComputeKernel.unprojectable]

/-- A kernel without a projection has no execution, in any state. -/
theorem unprojectable_has_no_execution (s : BlockState) :
    exec ComputeKernel.unprojectable s = none := by
  simp [exec, ComputeKernel.unprojectable, stepStmts, stepStmt, evalOp]

/-- The coercion used by `Kernel`-typed definitions inherits this. -/
example (X : RegionName) (s : BlockState) :
    exec ((bitwiseAtomic X : ComputeKernel) : Kernel) s = none := by
  rw [show ((bitwiseAtomic X : ComputeKernel) : Kernel) = ComputeKernel.unprojectable from rfl]
  exact unprojectable_has_no_execution s

end VeriTile.Tests.UnprojectableKernel
