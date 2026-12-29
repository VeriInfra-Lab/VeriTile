import VeriTile.Triton.DSL
import VeriTile.Triton.Float.Structural

/-! `tl.sqrt_rn`. Triton 3.7.1 emits `sqrt.rn.f32`, the correctly rounded
root, and accepts fp32 only; `tl.sqrt` is `sqrt.approx.ftz.f32` ("square
roots" in `experiments/floating_point/triton_source_facts/report.txt`). The two
are different operations in the model. -/
namespace VeriTile.Tests.RoundedSquareRoot
open VeriTile.Triton FP.Structural
noncomputable section

def roots (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = tl.sqrt_rn(x)
  s = tl.sqrt(x)
}

example (X : RegionName) :
    (roots X).surfaceBody[1]? = some (.assign .real [] "r"
      (.compute (.alg .fp32 (.sqrtRN (.ref .real [] "x"))))) := rfl

example (X : RegionName) :
    (roots X).surfaceBody[2]? = some (.assign .real [] "s"
      (.compute (.alg .fp32 (.sqrt (.ref .real [] "x"))))) := rfl

/-- Without a rounded root in the model the operation has no value. -/
example {α : Type} [Inhabited α] (rest : Algebra α) (s : State α) :
    FP.Structural.evalOp {rest with sqrtRN := none} (some .fp32)
      (.sqrtRN (.const 2)) s = none := by
  simp [evalOp_unfold]

/-- The model's rounded root supplies the result; the unspecified `sqrt`
function is not consulted. -/
example {α : Type} [Inhabited α] (rest : Algebra α) (f : α → α) (s : State α) :
    FP.Structural.evalOp {rest with sqrtRN := some f} (some .fp32)
      (.sqrtRN (.const 2)) s =
      some (fun _ => f (rest.literal (some .fp32) .real 2)) := by
  simp [evalOp_unfold]
  rfl

/-- error: Triton rejects tl.math.sqrt_rn on bf16: a tensor operand must be fp32 -/
#guard_msgs in
def narrowRoot (X : RegionName) : ComputeKernel := triton (X : *bf16) {
  x = tl.load(X)
  r = tl.sqrt_rn(x)
}

end
end VeriTile.Tests.RoundedSquareRoot
