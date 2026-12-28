import tests.lean.PythonShapeTupleReference
import VeriTile.Meta.StatementAudit
namespace VeriTile.Tests.PythonShapeTuples
open VeriTile.Triton PythonShapeTupleReference
noncomputable section

def original (Out : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    values = tl.full((B,), value=0, dtype=Out.dtype.element_ty)
    tl.store(Out + tl.arange(0, B), values)
  }

theorem complete_program : original=reference := rfl
#axiomsClean complete_program
end
end VeriTile.Tests.PythonShapeTuples
