import VeriTile.Triton.DSL.PythonTensorTuples

/-! A pasted body that assigns the name of a constexpr argument. As in Python,
the name is a variable from there on, so no pass may put the argument's value
in its place. -/
namespace VeriTile.Tests.AssignedConstexpr
open VeriTile.Triton

/-- The pass for pasted reshapes reads a call signature only where it is asked to. -/
@[term_elab VeriTile.Triton.DSL.CallSignature.withCall]
def pastedCall : Lean.Elab.Term.TermElab := DSL.PythonTensorTuples.elaborateInvocation

noncomputable section

def signature : CallSignature where
  pointers := [("X",.fp32),("Y",.fp32)]
  constexpr := ["N"]

/-- The division reads 4, whatever `N` the caller gives. -/
def divided (X Y : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    N = 4
    x = tl.load(X)
    tl.store(Y, x.to(tl.float32) / N)
  }
example (X Y : RegionName) (N M : Nat) : divided X Y N = divided X Y M := rfl

/-- Before the assignment the same name is the caller's constant. -/
def before (X Y : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    x = tl.load(X)
    tl.store(Y, x.to(tl.float32) / N)
  }
example (X Y : RegionName) (N : Nat) :
    (before X Y N).surfaceBody.getLast? = some (.store .real [] (.region Y (.constNat 0))
      (.compute (.alg .fp32 (.div .real .nil
        (.castFloat .real .real (.ref .real [] "x")) (.const (N : ℝ))))) .none) := rfl

/-- A run-time argument is no constexpr although the caller gives it as a Lean
number: the product is an fp32 multiplication, not a number computed exactly. -/
def scaled (Y : RegionName) (x : ℝ) : ComputeKernel :=
  with_triton_signature ({pointers := [("Y",.fp32)], scalars := [("x",.fp32)]} : CallSignature) in triton {
    z = x * 2.0
    tl.store(Y, z)
  }
example (Y : RegionName) (x : ℝ) : (scaled Y x).surfaceBody.head? = some
    (.assign .real [] "z" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "x") (.const 2.0))))) := rfl

/-- An integer literal is converted as an integer. As an fp32 value 16777217
would be 16777216. -/
def largeLiteral (Y : RegionName) : ComputeKernel := triton (Y : *i32) {
  z = tl.cast(16777217, tl.int32)
  tl.store(Y, z)
}
example (Y : RegionName) : (largeLiteral Y).surfaceBody.head? = some
    (.assign .int [] "z" (.alg (.intToSigned 32 (.castNatToInt (.constNat 16777217))))) := rfl

end
end VeriTile.Tests.AssignedConstexpr
