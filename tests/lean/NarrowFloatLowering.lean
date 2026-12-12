import VeriTile.Triton
import VeriTile.Triton.Float.Structural
import VeriTile.Meta.StatementAudit
namespace VeriTile.Tests.NarrowFloatLowering
open VeriTile.Triton FP.Structural
set_option maxHeartbeats 1000000
set_option linter.unusedSimpArgs false

/-- Arithmetic on two bf16 values is fp32 arithmetic between two casts, for
each of the four operations and every backend. -/
theorem numeric_bf16 {α : Type} (M : Algebra α) (p : Option ComputeDType) (op : Binary) (a b : α) :
    numeric M p op .bf16 a b =
      M.cast p .real .bf16 (M.binary p .real op (M.cast p .bf16 .real a) (M.cast p .bf16 .real b)) :=
  rfl

/-- The same holds at fp16. -/
theorem numeric_fp16 {α : Type} (M : Algebra α) (p : Option ComputeDType) (op : Binary) (a b : α) :
    numeric M p op .fp16 a b =
      M.cast p .real .fp16 (M.binary p .real op (M.cast p .fp16 .real a) (M.cast p .fp16 .real b)) :=
  rfl

/-- `tl.maximum` at bf16 and fp16 is the fp32 maximum between two casts. -/
theorem maximum_narrow {α : Type} (M : Algebra α) (p : Option ComputeDType) (a b : α) :
    floatMaximum M p .bf16 a b =
        M.cast p .real .bf16 (M.binary p .real .max (M.cast p .bf16 .real a) (M.cast p .bf16 .real b)) ∧
      floatMaximum M p .fp16 a b =
        M.cast p .real .fp16 (M.binary p .real .max (M.cast p .fp16 .real a) (M.cast p .fp16 .real b)) :=
  ⟨rfl, rfl⟩

/-- `tl.minimum` at bf16 uses the fp32 minimum of the backend. -/
theorem minimum_bf16 {α : Type} (M : Algebra α) (p : Option ComputeDType) (least : α → α → α)
    (h : M.minimum p .real = some least) :
    floatMinimum M p .bf16 = some fun a b =>
      M.cast p .real .bf16 (least (M.cast p .bf16 .real a) (M.cast p .bf16 .real b)) := by
  simp [floatMinimum, h, widenNarrow]

/-- A comparison at bf16 or fp16 is the fp32 comparison of the widened values. -/
theorem compare_narrow {α : Type} (M : Algebra α) (p : Option ComputeDType) (lt : α → α → Bool)
    (h : M.compareLt p .real = some lt) :
    numericLt M p .bf16 = some (fun a b => lt (M.cast p .bf16 .real a) (M.cast p .bf16 .real b)) ∧
      numericLt M p .fp16 = some (fun a b => lt (M.cast p .fp16 .real a) (M.cast p .fp16 .real b)) := by
  simp [numericLt, narrowCompare, h, widenNarrow]

/-- Other floating types still call the backend at their own type. -/
theorem numeric_fp32 {α : Type} (M : Algebra α) (p : Option ComputeDType) (op : Binary) (a b : α) :
    numeric M p op .fp32 a b = M.binary p .fp32 op a b := rfl

def source (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = x * y
}

/-- A product of two bf16 tiles in source: the backend's bf16 multiplication
is not called. -/
theorem source_product {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (s : State α) :
    ∃ t, FP.Structural.exec M (source X Y) s = some t ∧
      t.regs .bf16 [2] "result" = some (fun i =>
        M.cast none .real .bf16
          (M.binary none .real .mul
            (M.cast none .bf16 .real ((s.mem X i.1.val).read .bf16))
            (M.cast none .bf16 .real ((s.mem Y i.1.val).read .bf16)))) := by
  simp [source, FP.Structural.exec, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, ofFloat, toFloat,
    Region.cast, ComputeDType.eraseDType, bop, numeric, narrowBinary, widenNarrow, Option.bind,
    Broadcast.leftIndex, Broadcast.rightIndex]
  rfl

#axiomsClean numeric_bf16
#axiomsClean numeric_fp16
#axiomsClean maximum_narrow
#axiomsClean minimum_bf16
#axiomsClean compare_narrow
#axiomsClean source_product
end VeriTile.Tests.NarrowFloatLowering
