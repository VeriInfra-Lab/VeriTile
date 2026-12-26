import VeriTile.Triton.DSL
import tests.lean.LoweredSource
namespace VeriTile.Tests.PythonConditionGroupingReference
open VeriTile.Triton
/-- Independently written, already grouped typed source. Runtime integer
inputs remain free. Both stored values are fp32 already, as in Triton, where a
variable assigned a Python float is an fp32 tensor. -/
def source (Y : RegionName) : ComputeKernel := ComputeKernel.withPorts [] [Y] <| lowered triton (Y : *fp32, a : i64, b : i64, c : i64) {
  tl.call_signature
  if ((a > 0 and b > 1) and c > 2) {
    value = 11.0
  } else {
    value = 13.0
  }
  other = (17.0 if a > 0 else 19.0)
  tl.store(Y, value)
  tl.store(Y + 1, other)
}
end VeriTile.Tests.PythonConditionGroupingReference
