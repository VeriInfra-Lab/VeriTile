import VeriTile.Triton.Float.ScalarArithmetic
import VeriTile.Triton.Float.InputBindingIO
import VeriTile.Triton.Float.ProgramEquivalenceSyntax
import VeriTile.Triton.Float.GuardedIO
import VeriTile.Triton.Float.ScalarReduction
import VeriTile.Triton.Float.WordIntegerDot
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Base

/-! The rounded-real model: values are real numbers extended with
+∞, −∞ and NaN; every primitive is its exact function followed by one rounding;
each library function has its own rounding. The rule table is a set of
hypotheses about the rounding. Nothing here modifies an existing definition. -/
namespace VeriTile.Bench.RoundedExt
open VeriTile Triton FP.Structural FP.Guarded FP.ScalarArithmetic
open Classical
noncomputable section

/-- A floating value: a real number, an infinity, or NaN. Signed zeros and NaN
payloads are not distinguished. -/
inductive Ext where
  | fin (x : ℝ) | posInf | negInf | nan

instance : Inhabited Ext := ⟨.fin 0⟩

namespace Ext
def neg : Ext → Ext
  | fin x => fin (-x) | posInf => negInf | negInf => posInf | nan => nan

/-- `true` for a positive value, used for the sign of an infinite product. -/
def positive : Ext → Bool
  | fin x => decide (0 < x) | posInf => Bool.true | _ => Bool.false

def isZero : Ext → Bool
  | fin x => decide (x = 0) | _ => Bool.false

def add : Ext → Ext → Ext
  | nan, _ | _, nan => nan
  | fin a, fin b => fin (a + b)
  | posInf, negInf | negInf, posInf => nan
  | posInf, _ | _, posInf => posInf
  | negInf, _ | _, negInf => negInf

def mul : Ext → Ext → Ext
  | nan, _ | _, nan => nan
  | fin a, fin b => fin (a * b)
  | a, b => if a.isZero || b.isZero then nan
            else if a.positive == b.positive then posInf else negInf

def div : Ext → Ext → Ext
  | nan, _ | _, nan => nan
  | fin a, fin b =>
      if b = 0 then (if a = 0 then nan else if 0 < a then posInf else negInf) else fin (a / b)
  | fin _, _ => fin 0
  | a, fin b => if a.positive == decide (0 ≤ b) then posInf else negInf
  | _, _ => nan

def abs : Ext → Ext
  | fin x => fin |x| | nan => nan | _ => posInf

/-- Ordered comparison; false whenever an operand is NaN. -/
def lt : Ext → Ext → Bool
  | nan, _ | _, nan => Bool.false
  | fin a, fin b => decide (a < b)
  | negInf, negInf => Bool.false
  | negInf, _ => Bool.true
  | _, negInf => Bool.false
  | posInf, _ => Bool.false
  | _, posInf => Bool.true

def eq : Ext → Ext → Bool
  | fin a, fin b => decide (a = b)
  | posInf, posInf | negInf, negInf => Bool.true
  | _, _ => Bool.false

def le (a b : Ext) : Bool := a.lt b || a.eq b

/-- Maximum that ignores a NaN operand when the other is a number. -/
def maxNum : Ext → Ext → Ext
  | nan, b => b
  | a, nan => a
  | a, b => if a.lt b then b else a

def minNum : Ext → Ext → Ext
  | nan, b => b
  | a, nan => a
  | a, b => if b.lt a then b else a

def isFin : Ext → Bool
  | fin _ => Bool.true | _ => Bool.false

/-- Integer power. -/
def powi : Ext → ℤ → Ext
  | nan, _ => nan
  | fin x, n => if x = 0 ∧ n < 0 then posInf else fin (x ^ n)
  | posInf, n => if 0 < n then posInf else if n = 0 then fin 1 else fin 0
  | negInf, n => if 0 < n then (if Even n then posInf else negInf) else if n = 0 then fin 1 else fin 0

/-- Real power, following the usual floating-point conventions at the edges. -/
def pow : Ext → Ext → Ext
  | nan, _ | _, nan => nan
  | fin a, fin b =>
      if 0 < a then fin (a ^ b)
      else if a = 0 then (if 0 < b then fin 0 else if b = 0 then fin 1 else posInf)
      else if b = (⌊b⌋ : ℤ) then fin (a ^ ⌊b⌋) else nan
  | posInf, fin b => if 0 < b then posInf else if b = 0 then fin 1 else fin 0
  | fin a, posInf => if 1 < |a| then posInf else if |a| = 1 then fin 1 else fin 0
  | fin a, negInf => if 1 < |a| then fin 0 else if |a| = 1 then fin 1 else posInf
  | posInf, posInf => posInf
  | posInf, negInf => fin 0
  | negInf, _ => nan
end Ext

/-- Exact (unrounded) result of each two-operand primitive. -/
def binaryExact : Binary → Ext → Ext → Ext
  | .add, a, b => a.add b
  | .sub, a, b => a.add b.neg
  | .mul, a, b => a.mul b
  | .div, a, b => a.div b
  | .max, a, b => a.maxNum b
  | .pow, a, b => a.pow b

/-- The error function, from its integral definition. -/
def erfReal (x : ℝ) : ℝ := 2 / Real.sqrt Real.pi * ∫ t in (0 : ℝ)..x, Real.exp (-(t ^ 2))

/-- Exact value of a library function at a finite argument, including the
arguments where the value is infinite or undefined. -/
def unaryFin : Unary → ℝ → Ext
  | .neg _, x => .fin (-x)
  | .abs _, x => .fin |x|
  | .minPosInf, x => .fin x
  | .exp, x | .libdeviceExp, x => .fin (Real.exp x)
  | .exp2, x => .fin ((2 : ℝ) ^ x)
  | .libdeviceExpm1, x => .fin (Real.exp x - 1)
  | .log, x | .libdeviceLog, x =>
      if x < 0 then .nan else if x = 0 then .negInf else .fin (Real.log x)
  | .log2, x => if x < 0 then .nan else if x = 0 then .negInf else .fin (Real.logb 2 x)
  | .libdeviceLog1p, x =>
      if x < -1 then .nan else if x = -1 then .negInf else .fin (Real.log (1 + x))
  | .sqrt, x => if x < 0 then .nan else .fin (Real.sqrt x)
  | .rsqrt, x | .libdeviceRsqrt, x =>
      if x < 0 then .nan else if x = 0 then .posInf else .fin (1 / Real.sqrt x)
  | .sigmoid, x => .fin (1 / (1 + Real.exp (-x)))
  | .tanh, x | .libdeviceTanh, x => .fin (Real.tanh x)
  | .sin, x => .fin (Real.sin x)
  | .cos, x => .fin (Real.cos x)
  | .tan, x => .fin (Real.tan x)
  | .atan, x => .fin (Real.arctan x)
  | .sinh, x => .fin (Real.sinh x)
  | .cosh, x => .fin (Real.cosh x)
  | .erf, x => .fin (erfReal x)

/-- Value of a library function at `+∞` (`positive = true`) or `−∞`. -/
def unaryInf : Unary → Bool → Ext
  | .neg _, s => if s then .negInf else .posInf
  | .abs _, _ => .posInf
  | .minPosInf, s => if s then .posInf else .negInf
  | .exp, s | .libdeviceExp, s | .exp2, s => if s then .posInf else .fin 0
  | .libdeviceExpm1, s => if s then .posInf else .fin (-1)
  | .log, s | .libdeviceLog, s | .log2, s | .libdeviceLog1p, s | .sqrt, s =>
      if s then .posInf else .nan
  | .rsqrt, s | .libdeviceRsqrt, s => if s then .fin 0 else .nan
  | .sigmoid, s => if s then .fin 1 else .fin 0
  | .tanh, s | .libdeviceTanh, s | .erf, s => if s then .fin 1 else .fin (-1)
  | .sin, _ | .cos, _ | .tan, _ => .nan
  | .atan, s => if s then .fin (Real.pi / 2) else .fin (-(Real.pi / 2))
  | .sinh, s => if s then .posInf else .negInf
  | .cosh, _ => .posInf

/-- Operations that are not correctly rounded, each with its own rounding. -/
inductive Fn where
  /-- a library function -/
  | lib (f : Unary)
  /-- fp32 division: Triton emits PTX `div.full.f32`, which is not IEEE rounded -/
  | divFull
  /-- conversion of a matrix-product input to TF32 (10 fraction bits) -/
  | tf32
  /-- a product or accumulation step inside a tensor-core matrix multiply -/
  | mma
  /-- a product formed by a multi-pass scheme (`tf32x3`, `bf16x3`, `bf16x6`) -/
  | multipass
  /-- an accumulation step allowed to be imprecise -/
  | imprecise
  /-- integer power -/
  | powi
  deriving DecidableEq

/-- Which rounding applies: `none` for the correctly rounded operations
(arithmetic, literals, conversions); `some f` otherwise. -/
abbrev Kind := Option Fn

/-- The parameters of a binary floating format that the axioms refer to:
significand width, largest exponent, and an absolute error allowance for the
subnormal range. -/
structure Format where
  prec : ℕ
  emax : ℤ
  tinyExp : ℤ

/-- The format in force for a computation-precision tag and a value type. An
untyped (`.real`) value takes the format of the computation precision. -/
def format : Option ComputeDType → FloatDType → Format
  | _, .fp32 => ⟨24, 127, -150⟩
  | _, .fp16 => ⟨11, 15, -25⟩
  | _, .bf16 => ⟨8, 127, -134⟩
  | _, .f8e4 => ⟨4, 8, -10⟩
  | _, .f8e5 => ⟨3, 15, -17⟩
  | some .fp64, .real => ⟨53, 1023, -1075⟩
  | _, .real => ⟨24, 127, -150⟩

theorem format_prec_pos (p d) : 1 ≤ (format p d).prec := by
  cases d <;> first | decide | (rcases p with _ | p <;> first | decide | (cases p <;> decide))

/-- Unit roundoff `2^(-prec)`. -/
def roundoff (p : Option ComputeDType) (d : FloatDType) : ℝ := (2 : ℝ) ^ (-((format p d).prec : ℤ))
/-- Magnitudes up to `2^emax` never overflow. -/
def safeMax (p : Option ComputeDType) (d : FloatDType) : ℝ := (2 : ℝ) ^ (format p d).emax
/-- Absolute error allowance near zero. -/
def tiny (p : Option ComputeDType) (d : FloatDType) : ℝ := (2 : ℝ) ^ (format p d).tinyExp

/-- Published error of each library function, as a multiple of the unit
roundoff. A function documented as within `E` ulp of the correctly rounded
result is within `(2E + 1)` unit roundoffs of the exact value. Sources: the
CUDA maximum-ulp table for the `libdevice` functions (2 ulp for most, 1 for the
logarithms and `expm1`, 3 for `sinh`, 4 for `tan`); the PTX reference for
`ex2.approx` (2 ulp), `rsqrt.approx` (relative `2^-22.9`) and `sqrt.approx`
(relative `2^-23`). `tanh` is given the PTX `tanh.approx` bound (relative
`2^-11`) because which implementation Triton selects was not confirmed. The
published bounds come from testing and are not guarantees. -/
def libSlack : Unary → ℝ
  | .tan => 9
  | .sinh => 7
  | .tanh => 8192
  | .libdeviceExpm1 | .log | .libdeviceLog | .log2 | .libdeviceLog1p | .sqrt | .rsqrt => 3
  | _ => 5

/-- Error allowance relative to one correctly rounded operation.

* `divFull`: PTX `div.full.f32`, maximum error 2 ulp.
* `tf32`: 11 significant bits; Triton documents that inputs "may be truncated
  ... without rounding", so the bound covers truncation (`2^-10` relative).
* `mma`: tensor cores round toward zero, so one step is within 1 ulp.
* `multipass`, `imprecise`: no published bound was found; eight unit roundoffs
  is an assumption.
* `powi`: the 9 ulp bound published for `powf`. -/
def slack : Kind → ℝ
  | none => 1
  | some (.lib f) => libSlack f
  | some .divFull => 4
  | some .tf32 => 16384
  | some .mma => 2
  | some .multipass => 8
  | some .imprecise => 8
  | some .powi => 19

theorem slack_ge_one (k : Kind) : 1 ≤ slack k := by
  rcases k with _ | f
  · simp [slack]
  · cases f with
    | lib f => cases f <;> norm_num [slack, libSlack]
    | _ => norm_num [slack]

/-- The free part of an interpretation, constrained by what every real
floating-point rounding satisfies.

* `grid p d` is the set of representable finite values; every finite result
  lies on it, and a correctly rounded operation returns a representable exact
  result unchanged.
* `near`: a finite result is within the format's relative error of the exact
  value (plus a small absolute allowance near zero).
* `finite`: an exact value of moderate magnitude does not overflow.
* `odd`, `mono`: correctly rounded operations are symmetric and order preserving. -/
structure Rounding where
  grid : Option ComputeDType → FloatDType → Set ℝ
  round : Kind → Option ComputeDType → FloatDType → ℝ → Ext
  into : ∀ k p d x y, round k p d x = .fin y → y ∈ grid p d
  exactOn : ∀ p d x, x ∈ grid p d → round none p d x = .fin x
  near : ∀ k p d x y, round k p d x = .fin y →
    |y - x| ≤ slack k * (roundoff p d * |x| + tiny p d)
  finite : ∀ k p d x, |x| ≤ safeMax p d → ∃ y, round k p d x = .fin y
  odd : ∀ p d x, round none p d (-x) = (round none p d x).neg
  mono : ∀ p d x x' y y', x ≤ x' → round none p d x = .fin y → round none p d x' = .fin y' → y ≤ y'

theorem allowance_nonneg (k p d) (x : ℝ) : 0 ≤ slack k * (roundoff p d * |x| + tiny p d) := by
  have s : 0 ≤ slack k := le_trans (by norm_num) (slack_ge_one k)
  have r : 0 ≤ roundoff p d := (zpow_pos (by norm_num) _).le
  have t : 0 ≤ tiny p d := (zpow_pos (by norm_num) _).le
  positivity

/-- Round a finite exact result; infinities and NaN pass through. -/
def Rounding.apply (r : Rounding) (k : Kind) (p : Option ComputeDType) (d : FloatDType) : Ext → Ext
  | .fin x => r.round k p d x
  | e => e

/-- How one entry of a matrix product is accumulated over its `k` terms.
`tree`: each product is rounded, then the products are added along the given
tree, rounding at every node. `fusedChain`: the terms are taken in the given
order and each step is one fused multiply-add, `acc ← round(acc + x·y)`, with a
single rounding. Hardware may use either; statements quantify over the choice. -/
inductive DotPlan (k : Nat) where
  | tree (plan : FP.Equational.ReductionPlan k)
  | fusedChain (order : List (Fin k)) (perm : order.Perm (List.finRange k))

/-- The schedule choices hardware is free to make: addition trees for sums,
the accumulation of each matrix product, and the trees of running sums. -/
structure Plans where
  sums : FP.Equational.Schedules
  dots : (k : Nat) → DotPlan k
  /-- the tree combining the first `n` elements of a running sum or product -/
  scans : (n : Nat) → FP.Equational.ReductionPlan n

def treeSum (r : Rounding) (p : Option ComputeDType) (d : FloatDType) (kind : Kind) {k : Nat}
    (term : Fin k → Ext) : FP.Equational.ReductionTree k → Ext
  | .input i => term i
  | .zero => r.round none p d 0
  | .add l rt => r.apply kind p d ((treeSum r p d kind term l).add (treeSum r p d kind term rt))

/-- The elements along one axis, for either reduction shape. -/
def axisLanes {β : Type} (shape : TileShape) (axis : Fin shape.length) (keepDims : Bool)
    (xs : TileIndex shape → β) :
    TileIndex (TileShape.reduceShape shape axis keepDims) → Fin (TileShape.axisDim shape axis) → β :=
  match keepDims with
  | false => fun i k => xs (TileShape.insertAxisIndex shape axis i k)
  | true => fun i k => xs (TileShape.replaceAxisIndex shape axis i k)

/-- How the options of a matrix product change its arithmetic. -/
structure DotSpec where
  /-- applied to every input element first -/
  pre : Ext → Ext
  /-- rounding of each product -/
  product : Kind
  /-- rounding of each accumulation step -/
  accumulate : Kind
  /-- format of products and partial sums -/
  dtype : FloatDType

def floatOf : TileDType → Option FloatDType
  | .real => some .real | .fp32 => some .fp32 | .fp16 => some .fp16 | .bf16 => some .bf16
  | .f8e4 => some .f8e4 | .f8e5 => some .f8e5 | _ => none

/-- Interpret the options, following Triton's documentation of `tl.dot`.

For fp32 inputs (`single`), `input_precision` selects how tensor cores are
used: `"tf32"` (the default when the option is absent, also selected by the
deprecated `allow_tf32`) first converts each input to TF32; `"tf32x3"`,
`"bf16x3"` and `"bf16x6"` form each product by a multi-pass scheme; `"ieee"`
(or `allow_tf32 = false`) computes with correctly rounded fused multiply-adds
and no tensor cores. For narrower inputs the option is ignored and tensor
cores are used directly. Tensor-core steps are not correctly rounded. A
positive `max_num_imprecise_acc` lets accumulation be imprecise. An unknown
precision name or a non-floating output type fails. -/
def dotSpec (r : Rounding) (p : Option ComputeDType) (d : FloatDType) (single : Bool)
    (o : DotOptions) : Option DotSpec :=
  let out : Option FloatDType := match o.outDType with
    | none => some d
    | some t => floatOf t
  let imprecise : Bool := decide (o.maxNumImpreciseAcc.getD 0 ≠ 0)
  let acc : Kind → Kind := fun k => if imprecise then some .imprecise else k
  match out with
  | none => none
  | some d' =>
    if single then
      match o.inputPrecision, o.allowTF32 with
      | some "ieee", _ => some ⟨id, none, acc none, d'⟩
      | some "tf32", _ => some ⟨r.apply (some .tf32) p d', some .mma, acc (some .mma), d'⟩
      | some "tf32x3", _ => some ⟨id, some .multipass, acc (some .mma), d'⟩
      | some "bf16x3", _ => some ⟨id, some .multipass, acc (some .mma), d'⟩
      | some "bf16x6", _ => some ⟨id, some .multipass, acc (some .mma), d'⟩
      | some _, _ => none
      | none, some false => some ⟨id, none, acc none, d'⟩
      | none, _ => some ⟨r.apply (some .tf32) p d', some .mma, acc (some .mma), d'⟩
    else some ⟨id, some .mma, acc (some .mma), d'⟩

/-- One entry of a matrix product, starting the accumulation from `seed`. -/
def dotEntry (r : Rounding) (p : Option ComputeDType) (spec : DotSpec) {k : Nat} (plan : DotPlan k)
    (seed : Option Ext) (x y : Fin k → Ext) : Ext :=
  match plan with
  | .tree pl =>
      let body := treeSum r p spec.dtype spec.accumulate
        (fun t => r.apply spec.product p spec.dtype ((spec.pre (x t)).mul (spec.pre (y t)))) pl.tree
      match seed with
      | none => body
      | some acc => r.apply spec.accumulate p spec.dtype (acc.add body)
  | .fusedChain order _ =>
      let kind : Kind := if spec.accumulate = none then spec.product else spec.accumulate
      order.foldl (fun acc t =>
          r.apply kind p spec.dtype (acc.add ((spec.pre (x t)).mul (spec.pre (y t)))))
        (seed.getD (r.round none p spec.dtype 0))

/-- Entrywise matrix product over any leading batch dimensions. -/
def dotValues (r : Rounding) (p : Option ComputeDType) (spec : DotSpec) (plans : (k : Nat) → DotPlan k) :
    (batch : TileShape) → {m k n : Nat} →
    (TileIndex (batch ++ [m,k]) → Ext) → (TileIndex (batch ++ [k,n]) → Ext) →
    Option (TileIndex (batch ++ [m,n]) → Ext) → TileIndex (batch ++ [m,n]) → Ext
  | [], _, k, _, a, b, acc => fun (i,j,_) =>
      dotEntry r p spec (plans k) (acc.map fun c => c (i,j,PUnit.unit))
        (fun t => a (i,t,PUnit.unit)) (fun t => b (t,j,PUnit.unit))
  | _ :: batch, _, _, _, a, b, acc => fun (i,rest) =>
      dotValues r p spec plans batch (fun t => a (i,t)) (fun t => b (i,t))
        (acc.map fun c => fun t => c (i,t)) rest

/-- Combine leaves along a tree with an arbitrary operation. -/
def treeFold (op : Ext → Ext → Ext) (unit : Ext) {k : Nat} (term : Fin k → Ext) :
    FP.Equational.ReductionTree k → Ext
  | .input i => term i
  | .zero => unit
  | .add l rt => op (treeFold op unit term l) (treeFold op unit term rt)

/-- Fold a selection over a list, starting from its first element. -/
def pickFold (pick : Ext → Ext → Ext) (empty : Ext) : List Ext → Ext
  | [] => empty
  | x :: xs => xs.foldl pick x

/-- Running sum, product, maximum or minimum along an axis. Triton implements
running sums and products as an associative scan, whose combination order is
not specified: each output element combines its prefix (forward) or suffix
(reverse) along a tree chosen by the schedule. Maximum and minimum do not
depend on the order. -/
def scanValues (r : Rounding) (p : Option ComputeDType) (trees : (n : Nat) → FP.Equational.ReductionPlan n)
    (op : ScanOp) {shape : TileShape} (axis : Fin shape.length) (dir : ScanDirection)
    (xs : Values Ext .real shape) : Values Ext .real shape :=
  fun i =>
    let c := TileShape.axisCoord shape axis i
    let all : List (Fin (TileShape.axisDim shape axis)) := List.finRange _
    let ks : List (Fin (TileShape.axisDim shape axis)) := match dir with
      | .forward => all.filter (fun k => decide (k.val ≤ c.val))
      | .reverse => (all.filter (fun k => decide (c.val ≤ k.val))).reverse
    let vals : List Ext := ks.map fun k => xs (TileShape.replaceAxisCoord shape axis i k)
    let term : Fin vals.length → Ext := fun j => vals.get j
    match op with
    | .sum => treeFold (fun a b => r.apply none p .real (a.add b)) (r.round none p .real 0) term
        (trees vals.length).tree
    | .prod => treeFold (fun a b => r.apply none p .real (a.mul b)) (r.round none p .real 1) term
        (trees vals.length).tree
    | .max => pickFold Ext.maxNum .nan vals
    | .min => pickFold Ext.minNum .nan vals

/-- `tl.exp` on fp32: Triton multiplies by `log2 e` in fp32 and applies the
PTX `ex2.approx` instruction. -/
def expSingle (r : Rounding) (p : Option ComputeDType) (a : Ext) : Ext :=
  let c := r.round none p .real 1.4426950408889634
  match r.apply none p .real (a.mul c) with
  | .fin t => r.round (some (.lib .exp)) p .real ((2 : ℝ) ^ t)
  | .posInf => .posInf
  | .negInf => .fin 0
  | .nan => .nan

/-- The exponential at a given computation precision. -/
def expOf (r : Rounding) (p : Option ComputeDType) (a : Ext) : Ext :=
  if (format p .real).prec = 24 then expSingle r p a
  else match a with
    | .fin x => r.round (some (.lib .libdeviceExp)) p .real (Real.exp x)
    | .posInf => .posInf
    | .negInf => .fin 0
    | .nan => .nan

/-- `tl.sigmoid` is defined in Triton as `1 / (1 + exp(-x))`, with the ordinary
exponential, addition and division. -/
def sigmoidOf (r : Rounding) (p : Option ComputeDType) (a : Ext) : Ext :=
  let one := r.round none p .real 1
  let s := r.apply none p .real (one.add (expOf r p a.neg))
  r.apply (if (format p .real).prec = 24 then some .divFull else none) p .real (one.div s)

/-- Decode an 8-bit E5M2 pattern: sign, 5 exponent bits (bias 15), 2 fraction bits. -/
def decodeE5 (b : Float8E5Bits) : Ext :=
  let s := decide (128 ≤ b.val)
  let e := (b.val / 4) % 32
  let m := b.val % 4
  if e = 31 then (if m = 0 then (if s then .negInf else .posInf) else .nan)
  else
    let mag : ℝ := if e = 0 then (m : ℝ) / 4 * (2 : ℝ) ^ (-14 : ℤ)
      else (1 + (m : ℝ) / 4) * (2 : ℝ) ^ ((e : ℤ) - 15)
    .fin (if s then -mag else mag)

def fusedTag : IndexComputePrecision → Option ComputeDType
  | .fp32 => some .fp32 | .fp64 => some .fp64

/-- Maximum or minimum along an axis. Triton reduces with the NaN-ignoring
combine, so a NaN is returned only when every element is NaN. -/
def reduceWith (pick : Ext → Ext → Ext) (empty : Ext) {shape : TileShape}
    (axis : Fin shape.length) (keepDims : Bool) (xs : Values Ext .real shape) :
    Values Ext .real (TileShape.reduceShape shape axis keepDims) :=
  fun i => pickFold pick empty
    ((List.finRange (TileShape.axisDim shape axis)).map (axisLanes shape axis keepDims xs i))

def algebraOf (r : Rounding) (plans : Plans) : Algebra Ext where
  literal p d x := r.round none p d x
  negInf := .negInf
  /- Arithmetic is correctly rounded, except fp32 division (`div.full.f32`). -/
  binary p d op a b :=
    r.apply (if op = .div ∧ (format p d).prec = 24 then some .divFull else none) p d
      (binaryExact op a b)
  /- Sign operations are exact. Every other function is its exact value followed
  by that function's rounding; values at an infinity are not rounded. -/
  unary p op a := match op with
    | .neg _ => a.neg
    | .abs _ => a.abs
    | .minPosInf => a
    | .exp => expOf r p a
    | .sigmoid => sigmoidOf r p a
    | op => match a with
      | .fin x => r.apply (some (.lib op)) p .real (unaryFin op x)
      | .posInf => unaryInf op Bool.true
      | .negInf => unaryInf op Bool.false
      | .nan => .nan
  cast p _ dst a := r.apply none p dst a
  fromNat p n := r.round none p .real n
  fromInt p n := r.round none p .real n
  fp32Bits w := match (FP.Value.mk w.bits : FP.Value .fp32).decode with
    | .finite s m => .fin (if s then -(m : ℝ) else (m : ℝ))
    | .infinity s => if s then .negInf else .posInf
    | .nan _ _ _ => .nan
  fp32Load a := r.apply none (some .fp32) .fp32 a
  compareLt _ _ := some Ext.lt
  compareLe _ _ := some Ext.le
  compareEq _ _ := some Ext.eq
  isFinite _ := some Ext.isFin
  minimum _ _ := some Ext.minNum
  reduceMax _ {_} axis keepDims xs := reduceWith Ext.maxNum .negInf axis keepDims xs
  reduceMin _ {_} axis keepDims xs := some (reduceWith Ext.minNum .posInf axis keepDims xs)
  /- Sums follow the explicit addition tree chosen for them. (The fp32 case is
  supplied by `ScalarReduction.algebra` with the same trees.) -/
  reduceSum p {shape} axis keepDims xs := fun i =>
    treeSum r p .real none (axisLanes shape axis keepDims xs i) (plans.sums p shape axis keepDims i).tree
  reduceSumTyped p dtype {shape} axis keepDims xs := some fun i =>
    ofFloat dtype (treeSum r p dtype none
      (fun k => toFloat dtype (axisLanes shape axis keepDims xs i k))
      (plans.sums p shape axis keepDims i).tree)
  reduceMaxTyped _ dtype {shape} axis keepDims xs := some fun i =>
    ofFloat dtype (pickFold Ext.maxNum .negInf ((List.finRange (TileShape.axisDim shape axis)).map
      fun k => toFloat dtype (axisLanes shape axis keepDims xs i k)))
  scan p {_} op axis dir xs := some (scanValues r p plans.scans op axis dir xs)
  libdevicePowi p := some fun a n => r.apply (some .powi) p .real (a.powi n)
  divRN := some fun a b => r.apply none (some .fp32) .real (a.div b)
  float8E5Bits := some fun _ b => decodeE5 b
  /- Signed 8-bit products accumulated in 32-bit wrap-around arithmetic. -/
  integerDot o {batch} {_} {_} {_} a b :=
    if FP.IntegerDot.supported o ∧ FP.IntegerDot.valid a ∧ FP.IntegerDot.valid b then
      some (fun i => (FP.IntegerDot.wordDot batch a b i).toInt) else none
  /- Largest element along an axis and the leftmost index holding it. Triton
  takes the NaN-ignoring maximum and then the smallest matching index; when
  every element is NaN the value is NaN and the index is 0. -/
  indexedMax _ dtype {shape} axis xs := some
    (fun i => ofFloat dtype (pickFold Ext.maxNum .nan
        ((List.finRange (TileShape.axisDim shape axis)).map fun k =>
          toFloat dtype (xs (TileShape.insertAxisIndex shape axis i k)))),
     fun i =>
      let lanes := (List.finRange (TileShape.axisDim shape axis)).map fun k =>
        toFloat dtype (xs (TileShape.insertAxisIndex shape axis i k))
      let best := pickFold Ext.maxNum .nan lanes
      (lanes.findIdx? (fun x => x.eq best)).getD 0)
  /- Conversion to an integer truncates toward zero and fails outside the range. -/
  floatToInt _ _ width := some fun a => match a with
    | .fin x =>
        let z : ℤ := if 0 ≤ x then ⌊x⌋ else ⌈x⌉
        if -(2 : ℤ) ^ (width - 1) ≤ z ∧ z < (2 : ℤ) ^ (width - 1) then some z else none
    | _ => none
  floatToNat _ _ width := some fun a => match a with
    | .fin x => if 0 ≤ x ∧ ⌊x⌋.toNat < 2 ^ width then some ⌊x⌋.toNat else none
    | _ => none
  /- Fused multiply-add: exact `a·b + c`, one rounding. -/
  fma pr := some fun a b c => r.apply none (fusedTag pr) .real ((a.mul b).add c)
  fmaTyped d := some fun a b c => r.apply none none d ((a.mul b).add c)
  atomicAdd d := some fun a b => r.apply none none d (a.add b)
  dot p {batch} {_} {_} {_} a b :=
    (dotSpec r p .real (decide ((format p .real).prec = 24)) {}).map fun spec =>
      dotValues r p spec plans.dots batch a b none
  dotWithOptions p o {batch} {_} {_} {_} a b :=
    (dotSpec r p .real (decide ((format p .real).prec = 24)) o).map fun spec =>
      dotValues r p spec plans.dots batch a b none
  dotTyped p left right out o {batch} {_} {_} {_} a b :=
    (dotSpec r p out (decide ((format p left).prec = 24 ∧ (format p right).prec = 24))
      {o with outDType := none}).map fun spec => fun i =>
      ofFloat out (dotValues r p spec plans.dots batch
        (fun j => toFloat left (a j)) (fun j => toFloat right (b j)) none i)
  /- Matrix product accumulated onto an existing value (e.g. a bias). -/
  dotAcc p left right out o {batch} {_} {_} {_} a b acc :=
    (dotSpec r p out (decide ((format p left).prec = 24 ∧ (format p right).prec = 24))
      {o with outDType := none}).map fun spec => fun i =>
      ofFloat out (dotValues r p spec plans.dots batch
        (fun j => toFloat left (a j)) (fun j => toFloat right (b j))
        (some fun j => toFloat out (acc j)) i)

/-- Rule guards: a finite operand is a representable fp32 value. -/
def guards (r : Rounding) : Domain Ext
  | .finite, x => ∃ y, y ∈ r.grid (some .fp32) .real ∧ x = .fin y
  | .nonzero, x => x ≠ .fin 0
  | .positive, x => ∃ y, 0 < y ∧ x = .fin y

/-- The rounding admits the rule table. -/
def Admits (r : Rounding) : Prop :=
  ∀ atom : Atom, atom.Available → ∀ a b c, Inputs (guards r) a b c atom →
    ∀ dots, leftValue (algebraOf r dots) a b c atom = rightValue (algebraOf r dots) a b c atom

/-- The compiler may merge a multiplication and a following addition into one
fused multiply-add (PTX: instructions with the default rounding "may be
optimized aggressively"). The model rounds the two operations separately; that
the merged form may be used instead is the rule `FMA-CONTRACT`, accepted by the
experiments in every precision profile. Stated for fp32 on finite operands. -/
def FmaContract (r : Rounding) : Prop :=
  ∀ (plans : Plans) (a b c : Ext), guards r .finite a → guards r .finite b → guards r .finite c →
    add (algebraOf r plans) (mul (algebraOf r plans) a b) c =
      r.apply none (some .fp32) .real ((a.mul b).add c)

/-- A tensor-core accumulation step that adds only zero products leaves its
accumulator unchanged, and a tensor-core step on zero products gives `0`
(PTX: padded K lanes and zero operands). That this holds is the rule
`MMA-ADD-ZERO`, accepted by the two-gates experiment recorded in
`RoundedKernelPair.mmaZeroEntry`. It is stated on values: the accumulator is
the output of an earlier tensor-core step, and zero signs are not modelled. -/
def MmaAddZero (r : Rounding) : Prop :=
  (∀ p d x y, r.round (some .mma) p d x = .fin y → r.round (some .mma) p d y = .fin y) ∧
  (∀ p d, r.round (some .mma) p d 0 = .fin 0)

/-- The rounding admits the whole rule table: the scalar rules, fused
multiply-add contraction and zero accumulation in tensor cores. -/
def AdmitsTable (r : Rounding) : Prop := Admits r ∧ FmaContract r ∧ MmaAddZero r

/-- A correctly rounded value is rounded to itself, and `0` to `0`. -/
theorem Rounding.round_none_zero (r : Rounding) (p d) : r.round none p d 0 = .fin 0 := by
  obtain ⟨y, hy⟩ := r.finite none p d 0 (by
    simp only [abs_zero, safeMax]; exact (zpow_pos (by norm_num) _).le)
  have h := r.odd p d 0
  rw [neg_zero, hy] at h
  simp only [Ext.neg, Ext.fin.injEq] at h
  have : y = 0 := by linarith
  rw [hy, this]

/-- A rounding whose tensor-core steps round like its correctly rounded
operations satisfies `MMA-ADD-ZERO`. -/
theorem mmaAddZero_of_none (r : Rounding)
    (h : ∀ p d, r.round (some .mma) p d = r.round none p d) : MmaAddZero r :=
  ⟨fun p d _ y hy => by
      rw [h] at hy ⊢; exact r.exactOn p d y (r.into _ _ _ _ _ hy),
    fun p d => by rw [h]; exact r.round_none_zero p d⟩

end
end VeriTile.Bench.RoundedExt
