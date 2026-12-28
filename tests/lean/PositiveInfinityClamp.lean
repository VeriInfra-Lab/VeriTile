import VeriTile.Triton.DSL
import VeriTile.Triton.Float.Structural
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Semantics
import VeriTile.Meta.StatementAudit

/-! Positive infinity is supported as the right operand of a minimum.
The real projection is identity; the FP operation and precision are retained.
The FP equation below holds for every backend, including one where this
operation changes its operand. No identity axiom is introduced. -/
namespace VeriTile.Tests.PositiveInfinityClamp
open VeriTile Triton
noncomputable section

private def source : ComputeKernel :=
  let x : RegionName := "x"
  let y : RegionName := "y"
  triton (x : *bf16, y : *fp32) {
    v = tl.load(x + 0).to(tl.float32)
    capped = tl.minimum(v, float("inf"))
    tl.store(y + 0, capped)
  }

/-- The source retains a distinct operation after the explicit fp32 cast. -/
theorem source_precision :
    source.surfaceBody[1]? = some (.assign .real [] "capped"
      (.compute (.alg .fp32 (.minPosInf (.ref .real [] "v"))))) := by rfl

/-- Real semantics: `min(x, +inf)` is `x`, except that NaN gives `+inf`
(Triton's minimum returns the operand that is a number). -/
theorem real_minimum (e : Op .real sh) (s : BlockState) :
    evalOp (.minPosInf e) s =
      (evalOp e s).map (Tile.uop fun x => if x = Ext.nan then Ext.posInf else x) := by
  simp only [evalOp]
  cases h : evalOp e s with
  | none => rfl
  | some v =>
      refine congrArg some (Tile.ext fun i => ?_)
      show Ext.minNum (v.data i) Ext.posInf =
        if v.data i = Ext.nan then Ext.posInf else v.data i
      generalize v.data i = x
      cases x <;> simp [Ext.minNum, Ext.lt]

/-- FP evaluation calls the backend's minimum-with-infinity interpretation;
this intentionally does not assert that its output equals the input. -/
theorem fp_minimum {F : Type} [Inhabited F] (M : FP.Structural.Algebra F) (p : Option ComputeDType)
    (s : FP.Structural.State F) (v : FP.Structural.Values F .real sh)
    (h : s.regs .real sh "v" = some v) :
    FP.Structural.evalOp M p (.minPosInf (.ref .real sh "v")) s =
      some ((M.unary p .minPosInf) ∘ v) := by
  simp [FP.Structural.evalOp,h]


private def source64 : ComputeKernel :=
  let x : RegionName := "x"
  let y : RegionName := "y"
  triton (x : *bf16, y : *fp64) {
    v = tl.load(x + 0).to(tl.float64)
    capped = tl.minimum(v, float("inf"))
    tl.store(y + 0, capped)
  }

theorem source_fp64_precision :
    source64.surfaceBody[1]? = some (.assign .real [] "capped"
      (.compute (.alg .fp64 (.minPosInf (.ref .real [] "v"))))) := by rfl

/-- Triton makes the infinity an fp32 constant, so a narrow operand is widened. -/
private def sourceFP16 : ComputeKernel :=
  let x : RegionName := "x"
  triton (x : *fp16) {
    v = tl.load(x + 0)
    capped = tl.minimum(v, float("inf"))
  }

example : sourceFP16.surfaceBody[1]? = some (.assign .real [] "capped"
    (.compute (.alg .fp32 (.minPosInf (.castFloat .fp16 .real (.ref .fp16 [] "v")))))) := by rfl

private def sourceBF16 : ComputeKernel :=
  let x : RegionName := "x"
  triton (x : *bf16) {
    v = tl.load(x + 0)
    capped = tl.minimum(v, float("inf"))
  }

example : sourceBF16.surfaceBody[1]? = some (.assign .real [] "capped"
    (.compute (.alg .fp32 (.minPosInf (.castFloat .bf16 .real (.ref .bf16 [] "v")))))) := by rfl

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Tests.PositiveInfinityClamp
