import VeriTile.Triton
import VeriTile.Triton.Float.Structural
import VeriTile.Triton.Float.WordBackend
import VeriTile.Meta.StatementAudit
namespace VeriTile.Tests.NarrowFloatLowering
open VeriTile.Triton FP.Structural
set_option maxHeartbeats 1000000
set_option linter.unusedSimpArgs false

/-! ## The scalar definitions -/

/-- bf16 addition, subtraction and multiplication are the fp32 operation
between two casts. Without an explicit ComputeOp tag the widening casts and the
operation carry the explicit fp32 precision, and the narrowing the untagged
context: the terms `(a.to(tl.float32) op b.to(tl.float32)).to(tl.bfloat16)`
produces. Every backend. -/
theorem numeric_bf16 {α : Type} (M : Algebra α) (op : Binary) (a b : α)
    (hop : op = .add ∨ op = .sub ∨ op = .mul) :
    numeric M none op .bf16 a b =
      M.cast none .real .bf16 (M.binary (some .fp32) .real op
        (M.cast (some .fp32) .bf16 .real a) (M.cast (some .fp32) .bf16 .real b)) := by
  rcases hop with rfl | rfl | rfl <;> rfl

/-- An explicit ambient ComputeOp tag is kept for the operation and the casts. -/
theorem numeric_bf16_tagged {α : Type} (M : Algebra α) (q : ComputeDType) (op : Binary)
    (a b : α) (hop : op = .add ∨ op = .sub ∨ op = .mul) :
    numeric M (some q) op .bf16 a b =
      M.cast (some q) .real .bf16 (M.binary (some q) .real op
        (M.cast (some q) .bf16 .real a) (M.cast (some q) .bf16 .real b)) := by
  rcases hop with rfl | rfl | rfl <;> rfl

/-- bf16 division and maximum, which do not arise from source (their results
have the type fp32), keep the earlier definition. -/
theorem numeric_bf16_other {α : Type} (M : Algebra α) (p : Option ComputeDType) (op : Binary)
    (a b : α) (hop : op = .div ∨ op = .max ∨ op = .pow) :
    numeric M p op .bf16 a b =
      M.cast p .real .bf16 (M.binary p .real op (M.cast p .bf16 .real a) (M.cast p .bf16 .real b)) := by
  rcases hop with rfl | rfl | rfl <;> rfl

/-- fp16 addition, subtraction and multiplication take the same form as at bf16:
`(a.to(tl.float32) op b.to(tl.float32)).to(tl.float16)`. Every backend. -/
theorem numeric_fp16 {α : Type} (M : Algebra α) (op : Binary) (a b : α)
    (hop : op = .add ∨ op = .sub ∨ op = .mul) :
    numeric M none op .fp16 a b =
      M.cast none .real .fp16 (M.binary (some .fp32) .real op
        (M.cast (some .fp32) .fp16 .real a) (M.cast (some .fp32) .fp16 .real b)) := by
  rcases hop with rfl | rfl | rfl <;> rfl

theorem numeric_fp16_tagged {α : Type} (M : Algebra α) (q : ComputeDType) (op : Binary)
    (a b : α) (hop : op = .add ∨ op = .sub ∨ op = .mul) :
    numeric M (some q) op .fp16 a b =
      M.cast (some q) .real .fp16 (M.binary (some q) .real op
        (M.cast (some q) .fp16 .real a) (M.cast (some q) .fp16 .real b)) := by
  rcases hop with rfl | rfl | rfl <;> rfl

/-- fp16 division, maximum and power keep the ambient context. -/
theorem numeric_fp16_other {α : Type} (M : Algebra α) (p : Option ComputeDType) (op : Binary)
    (a b : α) (hop : op = .div ∨ op = .max ∨ op = .pow) :
    numeric M p op .fp16 a b =
      M.cast p .real .fp16 (M.binary p .real op (M.cast p .fp16 .real a) (M.cast p .fp16 .real b)) := by
  rcases hop with rfl | rfl | rfl <;> rfl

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

/-! ## Source programs

Each operation is written twice: on the bf16 tiles, and with explicit
`.to(tl.float32)` widenings and a final `.to(tl.bfloat16)`. -/

def plainSum (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = x + y
}

def wideSum (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = (x.to(tl.float32) + y.to(tl.float32)).to(tl.bfloat16)
}

def plainDiff (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = x - y
}

def wideDiff (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = (x.to(tl.float32) - y.to(tl.float32)).to(tl.bfloat16)
}

def source (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = x * y
}

def wideProduct (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = (x.to(tl.float32) * y.to(tl.float32)).to(tl.bfloat16)
}

/-- The common result of an operation on the 16-bit type `d` and its explicit
widened spelling. -/
abbrev widened {α : Type} (M : Algebra α) (d : FloatDType) (op : Binary) (a b : α) : α :=
  M.cast none .real d (M.binary (some .fp32) .real op
    (M.cast (some .fp32) d .real a) (M.cast (some .fp32) d .real b))

/-- The result register of a two-input program, at every lane. -/
abbrev Computes {α : Type} [Inhabited α] (M : Algebra α) (K : ComputeKernel) (s : State α)
    (f : TileIndex [2] → α) : Prop :=
  ∃ t, FP.Structural.exec M K s = some t ∧ t.regs .bf16 [2] "result" = some f

/-- Inputs of lane `i`. -/
abbrev lhs {α : Type} [Inhabited α] (s : State α) (X : RegionName) (i : TileIndex [2]) : α :=
  (s.mem X i.1.val).read .bf16

macro "run_source" : tactic => `(tactic| (
  simp [Computes, FP.Structural.exec, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, ofFloat, toFloat,
    Region.cast, ComputeDType.eraseDType, bop, numeric, narrowFP32Binary, resolvePrecision,
    widenNarrow, Option.bind, Broadcast.leftIndex, Broadcast.rightIndex]
  try rfl))

theorem plainSum_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    Computes M (plainSum X Y) s fun i => widened M .bf16 .add (lhs s X i) (lhs s Y i) := by
  simp only [plainSum]; run_source

theorem wideSum_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    Computes M (wideSum X Y) s fun i => widened M .bf16 .add (lhs s X i) (lhs s Y i) := by
  simp only [wideSum]; run_source

theorem plainDiff_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    Computes M (plainDiff X Y) s fun i => widened M .bf16 .sub (lhs s X i) (lhs s Y i) := by
  simp only [plainDiff]; run_source

theorem wideDiff_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    Computes M (wideDiff X Y) s fun i => widened M .bf16 .sub (lhs s X i) (lhs s Y i) := by
  simp only [wideDiff]; run_source

/-- A product of two bf16 tiles in source: the backend's bf16 multiplication
is not called, and the fp32 multiplication carries the fp32 precision. -/
theorem source_product {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (s : State α) :
    Computes M (source X Y) s fun i => widened M .bf16 .mul (lhs s X i) (lhs s Y i) := by
  simp only [source]; run_source

theorem wideProduct_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    Computes M (wideProduct X Y) s fun i => widened M .bf16 .mul (lhs s X i) (lhs s Y i) := by
  simp only [wideProduct]; run_source

/-- Acceptance A: on every backend and every input state, each bf16 operation
in source gives the same result as its explicit widened spelling. -/
theorem plain_eq_wide {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    (∃ t t', FP.Structural.exec M (plainSum X Y) s = some t ∧
      FP.Structural.exec M (wideSum X Y) s = some t' ∧
      t.regs .bf16 [2] "result" = t'.regs .bf16 [2] "result") ∧
    (∃ t t', FP.Structural.exec M (plainDiff X Y) s = some t ∧
      FP.Structural.exec M (wideDiff X Y) s = some t' ∧
      t.regs .bf16 [2] "result" = t'.regs .bf16 [2] "result") ∧
    (∃ t t', FP.Structural.exec M (source X Y) s = some t ∧
      FP.Structural.exec M (wideProduct X Y) s = some t' ∧
      t.regs .bf16 [2] "result" = t'.regs .bf16 [2] "result") := by
  obtain ⟨a, ha, ra⟩ := plainSum_computes M X Y s
  obtain ⟨a', ha', ra'⟩ := wideSum_computes M X Y s
  obtain ⟨b, hb, rb⟩ := plainDiff_computes M X Y s
  obtain ⟨b', hb', rb'⟩ := wideDiff_computes M X Y s
  obtain ⟨c, hc, rc⟩ := source_product M X Y s
  obtain ⟨c', hc', rc'⟩ := wideProduct_computes M X Y s
  exact ⟨⟨a, a', ha, ha', ra.trans ra'.symm⟩, ⟨b, b', hb, hb', rb.trans rb'.symm⟩,
    ⟨c, c', hc, hc', rc.trans rc'.symm⟩⟩

/-! ## fp16 source programs

The same three operations at fp16. No backend here models fp16 numerics; the
theorems fix the operations and casts the source reaches, for every backend. -/

/-- The fp16 result register of a two-input program, at every lane. -/
abbrev HalfComputes {α : Type} [Inhabited α] (M : Algebra α) (K : ComputeKernel) (s : State α)
    (f : TileIndex [2] → α) : Prop :=
  ∃ t, FP.Structural.exec M K s = some t ∧ t.regs .fp16 [2] "result" = some f

abbrev halfLane {α : Type} [Inhabited α] (s : State α) (X : RegionName) (i : TileIndex [2]) : α :=
  (s.mem X i.1.val).read .fp16

macro "run_half_source" : tactic => `(tactic| (
  simp [HalfComputes, FP.Structural.exec, ComputeKernel.surfaceBody, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, ofFloat, toFloat,
    Region.cast, ComputeDType.eraseDType, bop, numeric, narrowFP32Binary, resolvePrecision,
    widenNarrow, Option.bind, Broadcast.leftIndex, Broadcast.rightIndex]
  try rfl))

def halfPlainSum (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  tl.region Y = tl.float16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = x + y
}

def halfWideSum (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  tl.region Y = tl.float16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = (x.to(tl.float32) + y.to(tl.float32)).to(tl.float16)
}

theorem halfPlainSum_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    HalfComputes M (halfPlainSum X Y) s fun i =>
      widened M .fp16 .add (halfLane s X i) (halfLane s Y i) := by
  simp only [halfPlainSum]; run_half_source

theorem halfWideSum_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    HalfComputes M (halfWideSum X Y) s fun i =>
      widened M .fp16 .add (halfLane s X i) (halfLane s Y i) := by
  simp only [halfWideSum]; run_half_source

def halfPlainDiff (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  tl.region Y = tl.float16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = x - y
}

def halfWideDiff (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  tl.region Y = tl.float16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = (x.to(tl.float32) - y.to(tl.float32)).to(tl.float16)
}

theorem halfPlainDiff_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    HalfComputes M (halfPlainDiff X Y) s fun i =>
      widened M .fp16 .sub (halfLane s X i) (halfLane s Y i) := by
  simp only [halfPlainDiff]; run_half_source

theorem halfWideDiff_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    HalfComputes M (halfWideDiff X Y) s fun i =>
      widened M .fp16 .sub (halfLane s X i) (halfLane s Y i) := by
  simp only [halfWideDiff]; run_half_source

def halfPlainProduct (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  tl.region Y = tl.float16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = x * y
}

def halfWideProduct (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  tl.region Y = tl.float16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  result = (x.to(tl.float32) * y.to(tl.float32)).to(tl.float16)
}

theorem halfPlainProduct_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    HalfComputes M (halfPlainProduct X Y) s fun i =>
      widened M .fp16 .mul (halfLane s X i) (halfLane s Y i) := by
  simp only [halfPlainProduct]; run_half_source

theorem halfWideProduct_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    HalfComputes M (halfWideProduct X Y) s fun i =>
      widened M .fp16 .mul (halfLane s X i) (halfLane s Y i) := by
  simp only [halfWideProduct]; run_half_source

/-- On every backend and every input state, each fp16 operation in source gives
the same result as its explicit widened spelling. -/
theorem half_plain_eq_wide {α : Type} [Inhabited α] (M : Algebra α) (X Y : RegionName)
    (s : State α) :
    (∃ t t', FP.Structural.exec M (halfPlainSum X Y) s = some t ∧
      FP.Structural.exec M (halfWideSum X Y) s = some t' ∧
      t.regs .fp16 [2] "result" = t'.regs .fp16 [2] "result") ∧
    (∃ t t', FP.Structural.exec M (halfPlainDiff X Y) s = some t ∧
      FP.Structural.exec M (halfWideDiff X Y) s = some t' ∧
      t.regs .fp16 [2] "result" = t'.regs .fp16 [2] "result") ∧
    (∃ t t', FP.Structural.exec M (halfPlainProduct X Y) s = some t ∧
      FP.Structural.exec M (halfWideProduct X Y) s = some t' ∧
      t.regs .fp16 [2] "result" = t'.regs .fp16 [2] "result") := by
  obtain ⟨a, ha, ra⟩ := halfPlainSum_computes M X Y s
  obtain ⟨a', ha', ra'⟩ := halfWideSum_computes M X Y s
  obtain ⟨b, hb, rb⟩ := halfPlainDiff_computes M X Y s
  obtain ⟨b', hb', rb'⟩ := halfWideDiff_computes M X Y s
  obtain ⟨c, hc, rc⟩ := halfPlainProduct_computes M X Y s
  obtain ⟨c', hc', rc'⟩ := halfWideProduct_computes M X Y s
  exact ⟨⟨a, a', ha, ha', ra.trans ra'.symm⟩, ⟨b, b', hb, hb', rb.trans rb'.symm⟩,
    ⟨c, c', hc, hc', rc.trans rc'.symm⟩⟩

def halfPlainChain (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  tl.region Y = tl.float16
  tl.region Z = tl.float16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  z = tl.load(Z + i)
  t = x + y
  result = t - z
}

def halfWideChain (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  tl.region Y = tl.float16
  tl.region Z = tl.float16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  z = tl.load(Z + i)
  t = x.to(tl.float32) + y.to(tl.float32)
  result = (t - z.to(tl.float32)).to(tl.float16)
}

/-- The fp16 chain narrows `x + y` to fp16 and widens it again for the
subtraction: two fp16 roundings, not one. -/
theorem halfPlainChain_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y Z : RegionName)
    (s : State α) :
    HalfComputes M (halfPlainChain X Y Z) s fun i =>
      widened M .fp16 .sub (widened M .fp16 .add (halfLane s X i) (halfLane s Y i))
        (halfLane s Z i) := by
  simp only [halfPlainChain]; run_half_source

/-- The explicit fp32 chain narrows once, at the end. -/
theorem halfWideChain_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y Z : RegionName)
    (s : State α) :
    HalfComputes M (halfWideChain X Y Z) s fun i =>
      M.cast none .real .fp16 (M.binary (some .fp32) .real .sub
        (M.binary (some .fp32) .real .add
          (M.cast (some .fp32) .fp16 .real (halfLane s X i))
          (M.cast (some .fp32) .fp16 .real (halfLane s Y i)))
        (M.cast (some .fp32) .fp16 .real (halfLane s Z i))) := by
  simp only [halfWideChain]; run_half_source

/-! ## The strict mixed backend -/

section Mixed
open FP.Software FP.CastExact

abbrev Word := FP.Value .fp32
abbrev Half := FP.Value .bf16

/-- `x` is stored as the exact widened words of bf16 values `v`. -/
abbrev Encodes (s : State Word) (X : RegionName) (v : Nat → Half) : Prop :=
  ∀ k, (s.mem X k).read .bf16 = widenBits (v k)

/-- The bf16 result of the strict fp32 operation `f` on widened operands. -/
abbrev narrowed (f : Word → Word → Word) (x y : Half) : Word :=
  widenBits (FP.cast .bf16 .ieeeValue (f (FP.cast .fp32 .ieeeValue x) (FP.cast .fp32 .ieeeValue y)))

private theorem mixed_widened (rest : Algebra Word) (op : Binary) (x y : Half) :
    widened (mixedFP32 rest) .bf16 op (widenBits x) (widenBits y) =
      widenBits (FP.cast .bf16 .ieeeValue ((mixedFP32 rest).binary (some .fp32) .real op
        (FP.cast .fp32 .ieeeValue x) (FP.cast .fp32 .ieeeValue y))) := by
  simp only [widened, mixedFP32_cast_widen_real, mixedFP32_cast_narrow_real]

/-- Acceptance B: on `mixedFP32 rest`, for every `rest`, the source bf16
addition is the strict fp32 addition of the widened operands, rounded once to
bf16. Nothing of `rest` is used. -/
theorem mixed_sum (rest : Algebra Word) (X Y : RegionName) (s : State Word)
    (x y : Nat → Half) (hx : Encodes s X x) (hy : Encodes s Y y) :
    Computes (mixedFP32 rest) (plainSum X Y) s fun i =>
      narrowed (FP.add .ieeeValue) (x i.1.val) (y i.1.val) := by
  obtain ⟨t, ht, r⟩ := plainSum_computes (mixedFP32 rest) X Y s
  refine ⟨t, ht, r.trans (congrArg some (funext fun i => ?_))⟩
  rw [lhs, lhs, hx, hy, mixed_widened, mixedFP32_add _ _ _ _ _ rfl]

theorem mixed_diff (rest : Algebra Word) (X Y : RegionName) (s : State Word)
    (x y : Nat → Half) (hx : Encodes s X x) (hy : Encodes s Y y) :
    Computes (mixedFP32 rest) (plainDiff X Y) s fun i =>
      narrowed (FP.sub .ieeeValue) (x i.1.val) (y i.1.val) := by
  obtain ⟨t, ht, r⟩ := plainDiff_computes (mixedFP32 rest) X Y s
  refine ⟨t, ht, r.trans (congrArg some (funext fun i => ?_))⟩
  rw [lhs, lhs, hx, hy, mixed_widened, mixedFP32_sub _ _ _ _ _ rfl]

theorem mixed_product (rest : Algebra Word) (X Y : RegionName) (s : State Word)
    (x y : Nat → Half) (hx : Encodes s X x) (hy : Encodes s Y y) :
    Computes (mixedFP32 rest) (source X Y) s fun i =>
      narrowed (FP.mul .ieeeValue) (x i.1.val) (y i.1.val) := by
  obtain ⟨t, ht, r⟩ := source_product (mixedFP32 rest) X Y s
  refine ⟨t, ht, r.trans (congrArg some (funext fun i => ?_))⟩
  rw [lhs, lhs, hx, hy, mixed_widened, mixedFP32_mul _ _ _ _ _ rfl]

/-! ## Regression: a `rest` whose untagged arithmetic returns zero -/

def bf (bits : Nat) : Half := FP.Value.ofBits .bf16 bits
def zero : Word := FP.Value.zero .fp32

/-- Every operation this backend supplies returns zero, in particular
`rest.binary none .real` addition, subtraction and multiplication. -/
def zeroRest : Algebra Word where
  literal := fun _ _ _ => zero
  negInf := zero
  binary := fun _ _ _ _ _ => zero
  unary := fun _ _ _ => zero
  cast := fun _ _ _ _ => zero
  fromNat := fun _ _ => zero
  fromInt := fun _ _ => zero
  fp32Bits := fun _ => zero
  fp32Load := fun _ => zero
  reduceMax := fun _ {_} _ _ _ _ => zero
  reduceSum := fun _ {_} _ _ _ _ => zero

/-- Memory holding the bf16 value `v r` at every address of region `r`. -/
def constant (v : RegionName → Half) : State Word where
  mem := fun r _ => .mk .bf16 (widenBits (v r))
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem constant_encodes (v : RegionName → Half) (X : RegionName) :
    Encodes (constant v) X (fun _ => v X) := fun _ => by simp [constant]

/-- The untagged fp32 path of the earlier definition (`narrowBinary` with no
precision) reaches `rest` and loses the result: this backend detects it. -/
theorem untagged_lowering_loses (op : Binary) :
    narrowBinary (mixedFP32 zeroRest) none .bf16 op (widenBits (bf 0x4000))
      (widenBits (bf 0x3f80)) = widenBits (bf 0) := by
  cases op <;> decide +kernel

/-- Acceptance C: through the actual source programs, 2 + 1 = 3, 2 - 1 = 1 and
1 * 1 = 1 in bf16, although `rest` returns zero for every untagged operation. -/
theorem zero_rest_values :
    Computes (mixedFP32 zeroRest) (plainSum "X" "Y")
        (constant fun r => if r = "X" then bf 0x4000 else bf 0x3f80)
        (fun _ => widenBits (bf 0x4040)) ∧
      Computes (mixedFP32 zeroRest) (plainDiff "X" "Y")
        (constant fun r => if r = "X" then bf 0x4000 else bf 0x3f80)
        (fun _ => widenBits (bf 0x3f80)) ∧
      Computes (mixedFP32 zeroRest) (source "X" "Y")
        (constant fun _ => bf 0x3f80) (fun _ => widenBits (bf 0x3f80)) := by
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨t, ht, r⟩ := mixed_sum zeroRest "X" "Y" _ _ _ (constant_encodes _ "X")
      (constant_encodes _ "Y")
    exact ⟨t, ht, r.trans (congrArg some (funext fun _ => by decide +kernel))⟩
  · obtain ⟨t, ht, r⟩ := mixed_diff zeroRest "X" "Y" _ _ _ (constant_encodes _ "X")
      (constant_encodes _ "Y")
    exact ⟨t, ht, r.trans (congrArg some (funext fun _ => by decide +kernel))⟩
  · obtain ⟨t, ht, r⟩ := mixed_product zeroRest "X" "Y" _ _ _ (constant_encodes _ "X")
      (constant_encodes _ "Y")
    exact ⟨t, ht, r.trans (congrArg some (funext fun _ => by decide +kernel))⟩

/-! ## Regression: each bf16 operation rounds to bf16

The fix runs one bf16 operation in fp32; it must not run a chain of them in
fp32. With x = 256, y = 1, z = 256, `x + y` rounds 257 to 256 in bf16, so the
chain of two bf16 operations gives 0, while the explicit fp32 chain gives 1. -/

def plainChain (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  tl.region Z = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  z = tl.load(Z + i)
  t = x + y
  result = t - z
}

def wideChain (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.bfloat16
  tl.region Z = tl.bfloat16
  i = tl.arange(0, 2)
  x = tl.load(X + i)
  y = tl.load(Y + i)
  z = tl.load(Z + i)
  t = x.to(tl.float32) + y.to(tl.float32)
  result = (t - z.to(tl.float32)).to(tl.bfloat16)
}

theorem plainChain_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y Z : RegionName)
    (s : State α) :
    Computes M (plainChain X Y Z) s fun i =>
      widened M .bf16 .sub (widened M .bf16 .add (lhs s X i) (lhs s Y i)) (lhs s Z i) := by
  simp only [plainChain]; run_source

theorem wideChain_computes {α : Type} [Inhabited α] (M : Algebra α) (X Y Z : RegionName)
    (s : State α) :
    Computes M (wideChain X Y Z) s fun i =>
      M.cast none .real .bf16 (M.binary (some .fp32) .real .sub
        (M.binary (some .fp32) .real .add
          (M.cast (some .fp32) .bf16 .real (lhs s X i)) (M.cast (some .fp32) .bf16 .real (lhs s Y i)))
        (M.cast (some .fp32) .bf16 .real (lhs s Z i))) := by
  simp only [wideChain]; run_source

/-- 256, 1 and 256 in regions X, Y and Z. -/
def chainInput : State Word :=
  constant fun r => if r = "Y" then bf 0x3f80 else bf 0x4380

private theorem chainInput_lane (X : RegionName) (i : TileIndex [2]) :
    lhs chainInput X i = widenBits (if X = "Y" then bf 0x3f80 else bf 0x4380) :=
  constant_encodes _ X i.1.val

/-- The bf16 chain rounds `x + y` to bf16 before the subtraction and gives 0;
the explicit fp32 chain gives 1. On `mixedFP32 rest`, for every `rest`. -/
theorem rounded_chain (rest : Algebra Word) :
    Computes (mixedFP32 rest) (plainChain "X" "Y" "Z") chainInput
        (fun _ => widenBits (bf 0)) ∧
      Computes (mixedFP32 rest) (wideChain "X" "Y" "Z") chainInput
        (fun _ => widenBits (bf 0x3f80)) := by
  constructor
  · obtain ⟨t, ht, r⟩ := plainChain_computes (mixedFP32 rest) "X" "Y" "Z" chainInput
    refine ⟨t, ht, r.trans (congrArg some (funext fun i => ?_))⟩
    simp only [chainInput_lane, if_neg (by decide : ("X" : RegionName) ≠ "Y"),
      if_neg (by decide : ("Z" : RegionName) ≠ "Y"), if_pos (rfl : ("Y" : RegionName) = "Y")]
    rw [mixed_widened, mixedFP32_add _ _ _ _ _ rfl, mixed_widened, mixedFP32_sub _ _ _ _ _ rfl]
    decide +kernel
  · obtain ⟨t, ht, r⟩ := wideChain_computes (mixedFP32 rest) "X" "Y" "Z" chainInput
    refine ⟨t, ht, r.trans (congrArg some (funext fun i => ?_))⟩
    simp only [chainInput_lane, if_neg (by decide : ("X" : RegionName) ≠ "Y"),
      if_neg (by decide : ("Z" : RegionName) ≠ "Y"), if_pos (rfl : ("Y" : RegionName) = "Y"),
      mixedFP32_cast_widen_real, mixedFP32_cast_narrow_real]
    rw [mixedFP32_add _ _ _ _ _ rfl, mixedFP32_sub _ _ _ _ _ rfl]
    decide +kernel

end Mixed

#axiomsClean numeric_bf16
#axiomsClean numeric_bf16_tagged
#axiomsClean numeric_bf16_other
#axiomsClean numeric_fp16
#axiomsClean numeric_fp16_tagged
#axiomsClean numeric_fp16_other
#axiomsClean half_plain_eq_wide
#axiomsClean halfPlainChain_computes
#axiomsClean halfWideChain_computes
#axiomsClean maximum_narrow
#axiomsClean minimum_bf16
#axiomsClean compare_narrow
#axiomsClean source_product
#axiomsClean plain_eq_wide
#axiomsClean mixed_sum
#axiomsClean mixed_diff
#axiomsClean mixed_product
#axiomsClean untagged_lowering_loses
#axiomsClean zero_rest_values
#axiomsClean plainChain_computes
#axiomsClean wideChain_computes
#axiomsClean rounded_chain
end VeriTile.Tests.NarrowFloatLowering
