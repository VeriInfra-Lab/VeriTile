import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.DSL.PythonFullConstructors
open VeriTile.Triton

/-! A pass that writes the body of a call anew keeps the places: an error stands
at the author's text, not at the text that the pass made. -/
namespace VeriTile.TritonTest.PastedErrorPlaces

def signature : CallSignature := {pointers := [("X", .fp32)], constexpr := ["A"]}

/--
@ +4:16...36
error: Triton rejects tl.load from a pointer to fp32 with mask=the Python float 1.0: the mask is the Python float 1.0, and it must be int1
-/
#guard_msgs (positions := true) in
example (X : RegionName) (A : Nat) : ComputeKernel := with_triton_call signature call_args [] in triton {
  x = tl.load(X)
  # A suite on the line of its header becomes a block.
  if x > 1: x = tl.load(X, mask=1.0)
  tl.store(X, x)
}

/--
@ +4:6...62
error: arithmetic: the shapes [8] and [16] do not broadcast
-/
#guard_msgs (positions := true) in
example (X : RegionName) (A : Nat) : ComputeKernel := with_triton_call signature call_args [] in triton {
  x = tl.load(X)
  if A > 1: x = 2.0
  y = tl.zeros((8,), tl.float32) + tl.zeros((16,), tl.float32)
  tl.store(X, x)
}

/--
@ +3:14...21
error: tl.mean: Triton 3.7.1 has no such function
-/
#guard_msgs (positions := true) in
example (X : RegionName) (A : Nat) : ComputeKernel := with_triton_signature signature in triton {
  if A > 1: x = 2.0
  tl.store(X, tl.mean(x, 0))
}

/-! The value of a store is the place of an error about it, though the store
converts it. -/

def oneWrite : CallSignature := {pointers := [("X", .fp32)]}
/--
@ +3:16...17
error: tl.store value: a scalar is needed here, got a tensor of shape [8]
-/
#guard_msgs (positions := true) in
example (X : RegionName) : ComputeKernel := with_triton_signature oneWrite in triton {
    x = tl.load(X + tl.arange(0, 8))
    tl.store(X, x)
  }

end VeriTile.TritonTest.PastedErrorPlaces
