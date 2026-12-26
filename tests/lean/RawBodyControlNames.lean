import VeriTile.Triton.DSL.CallSignature
import tests.lean.LoweredSource

namespace VeriTile.Tests.RawBodyControlNames
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("x",.fp32),("y",.fp32)]
  scalars := []
  constexpr := ["N","B"]

/-- Both `_` and `do` are ordinary Python identifiers. The final return is
copied verbatim and ends the same function as falling through its last store. -/
def copied (x y : RegionName) (N B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    do = tl.load(x)
    for _ in range(0, tl.cdiv(N, B)):
        do = do + 1.0
    tl.store(y, do)
    return
  }

/-- The explicit DSL spelling exposes the same register names and loop bound. -/
def explicitKernel (x y : RegionName) (N B : Nat) : ComputeKernel :=
  lowered triton (x : *fp32, y : *fp32) {
    tl.call_signature
    «do» = tl.load(x)
    for «_» in range($(0), $(((N+B-1)/B : Nat)), $(1)) {
      «do» = «do» + 1.0
    }
    tl.store(y, tl.implicit_store_cast(«do», tl.float32))
  }

example (x y : RegionName) (N B : Nat) : copied x y N B = explicitKernel x y N B := by rfl

/- The statements after a `return` are not compiled by Triton. -/
set_option linter.unusedVariables false in
def returnFirst (x y : RegionName) (N B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    return
    tl.store(y, tl.load(x))
  }
example (x y : RegionName) (N B : Nat) : (returnFirst x y N B).surfaceBody = [] := rfl

end VeriTile.Tests.RawBodyControlNames
