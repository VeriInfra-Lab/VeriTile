import VeriTile.Triton.DSL
import tests.lean.LoweredSource
namespace VeriTile.Tests.SingleAssignmentPointerOffsetReference
open VeriTile.Triton
/-- Independent typed address, combining the caller base and complete signed
first displacement before conversion to a physical cell coordinate. -/
def source (X Y : RegionName) (base : Nat) (delta : Int) : ComputeKernel := ComputeKernel.withPorts [X] [Y] <| lowered triton (X : *fp32, Y : *fp32) {
  tl.call_signature
  X = (X + $((base : Nat))) + $((delta : Int))
  value = tl.load(X)
  tl.store(Y, value)
}
/-- Runtime displacements remain actual integer inputs, rather than caller
constants. The caller base is combined before the physical address conversion. -/
def runtime (X Y : RegionName) (base : Nat) : ComputeKernel := ComputeKernel.withPorts [X] [Y] <| lowered triton (X : *fp32, Y : *fp32, delta : i64) {
  tl.call_signature
  X = (X + $((base : Nat))) + delta
  value = tl.load(X)
  tl.store(Y, value)
}
end VeriTile.Tests.SingleAssignmentPointerOffsetReference
