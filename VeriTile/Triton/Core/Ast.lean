/-
VeriTile.Triton.Core.Ast

Typed expression, statement, and kernel AST definitions for the Triton core.
-/

import Mathlib.Data.Rat.Defs
import VeriTile.Triton.Core.Shape
import VeriTile.Triton.Core.Float8
import VeriTile.Triton.Random.SourceProfile
import VeriTile.Triton.Random.DirectProfile

namespace VeriTile.Triton

set_option linter.unusedVariables false

/-- Source options selecting a dot implementation. The real interpreter ignores
these precision choices; the floating interpreter must pass them to its opaque
dot backend. `none` preserves a source default, rather than guessing a backend
or equating it with an explicitly selected mode. -/
structure DotOptions where
  outDType : Option TileDType := none
  allowTF32 : Option Bool := none
  inputPrecision : Option String := none
  maxNumImpreciseAcc : Option Nat := none
  deriving DecidableEq, Repr, Inhabited

/-
P1 Triton expressions.

Each constructor models one Triton expression or block-level reduction.
Statement-level constructs (assignment, control flow, memory writes) live
in `Stmt`.

Notes on individual constructors:
* `const c`     produces an `ℝ`-valued data scalar.
* `constNat n`  produces a `Nat`-valued address/size scalar (used in
                offset arithmetic, tile lengths, and program-id-derived
                indices). See RP2 for the rationale behind separating the
                `ℝ` and `Nat` channels.
* `negInf` is a sentinel for `tl.full((), -float("inf"), dtype=tl.float32)` used in
  `tl.full(... -float("inf"))`.
* `programId axis` returns the current `tl.program_id(axis)` as a `Nat`
                    scalar. Out-of-range axes evaluate to `0` per the
                    `BlockState.pids` total-function model.
* `numPrograms axis` returns the launch-grid dimension `tl.num_programs(axis)`
                    as a `Nat` scalar. Out-of-rank axes evaluate to `1` per
                    the `BlockState.numPids` total-function model (#92).
* `arange n` produces a length-`n` `Nat`-valued tile `[0, 1, ..., n-1]`.
* `broadcast e n` lifts a scalar to a length-`n` tile.
* `full n e` fills a length-`n` tile with the scalar value of `e`.
* `reduceMax`/`reduceSum` are block-level reductions along an arbitrary
  Triton axis. The `keepDims` flag controls whether the reduced rank dim is
  stripped (`false`) or collapsed to `1` (`true`), matching Triton's
  `tl.sum / tl.max` `keep_dims=` kwarg.
* `natToReal` lifts a `Nat`-channel value (`scalarNat` / `tileNat`) into
  the `ℝ` channel. Used by kernels that mix loop counters / sizes with
  ℝ data (e.g. Welford's `delta / (i + 1)`, division by block size).
* `intToReal` is the signed sibling: it lifts an `Int`-channel value into
  the `ℝ` channel. Used by dequantization kernels whose zero-point
  subtraction produces signed values that then multiply ℝ scales
  (e.g. `(int_b - int_bzp) * scale`).
* `sqrt` applies `Real.sqrt` pointwise on the `ℝ` channel. Used by
  LayerNorm's `1 / √(var + ε)` and similar normalization kernels.
* `lt`/`le`/`eq`/`gt`/`ge`/`ne` are pointwise comparison operators
  producing values in the **Bool channel** (`scalarBool` / `tileBool`).
  Both `Nat × Nat → Bool` and `ℝ × ℝ → Bool` carriers are supported via
  typed constructors; mixed-channel comparison rejects at elaboration time.
  Shape semantics follow Triton: `()×()→()`, `(n)×()→(n)`, `()×(n)→(n)`,
  `(n)×(n)→(n)` (length match required for tile×tile).
* `load dtype mem mask padding` reads from a `MemAccess`: named-region plus `.nat`
  offsets, first-class pointer values, or block pointers with checked axes.
  Scalar offset = single-cell read; tile offset = gather. With `MaskOpt.mask`,
  masked-off lanes use the state's `undef` oracle; with `MaskOpt.maskOther`,
  masked-off lanes use the supplied `other` value. For checked block pointers,
  `padding` distinguishes explicit zero from an unspecified value. The raw AST
  constructor keeps its historical zero default; this is not Triton's default.
-/
inductive ScanOp where
  | sum
  | prod
  | max
  | min
  deriving Repr, BEq

/-- The bitwise operation an integer reduction folds with: Triton's
`tl.xor_sum` and `tl.reduce_or`. Both are commutative and associative with
identity 0, so the fold order is immaterial. -/
inductive BitReduceOp where
  | xor
  | or
  deriving Repr, BEq

/-- One step of a bitwise reduction on natural numbers. -/
def BitReduceOp.eval : BitReduceOp → Nat → Nat → Nat
  | .xor, a, b => a ^^^ b
  | .or, a, b => a ||| b

/-- Direction of a scan (#94). `forward` folds the lanes at coordinates `≤`
the output coordinate on the scanned axis (Triton's default, a prefix scan);
`reverse` folds the lanes at coordinates `≥` it (`reverse=True`, a suffix
scan). Every `ScanOp` is commutative and associative, so a direction is the
only order information a scan needs. -/
inductive ScanDirection where
  | forward
  | reverse
  deriving Repr, BEq

/-- Read-modify-write operation tag shared by algorithm AST and traces. -/
inductive RMWOp where
  | add
  | max
  | min
  | xchg
  | cas
  | and
  | or
  | xor
  deriving DecidableEq, BEq, Repr

/-- Explicit precision for indexed reductions returning natural coordinates.
These cannot be wrapped by floating-only `ComputeOp.alg`. -/
inductive IndexComputePrecision where
  | fp32 | fp64
  deriving DecidableEq, Repr

/-- A Triton integer type: its signedness and bit width (8, 16, 32 or 64). -/
structure IntType where
  signed : Bool
  width : Nat
  deriving DecidableEq, Repr

namespace IntType

abbrev i8 : IntType := ⟨Bool.true, 8⟩
abbrev i16 : IntType := ⟨Bool.true, 16⟩
abbrev i32 : IntType := ⟨Bool.true, 32⟩
abbrev i64 : IntType := ⟨Bool.true, 64⟩
abbrev u8 : IntType := ⟨Bool.false, 8⟩
abbrev u16 : IntType := ⟨Bool.false, 16⟩
abbrev u32 : IntType := ⟨Bool.false, 32⟩
abbrev u64 : IntType := ⟨Bool.false, 64⟩

/-- The least value of the type. -/
def lo (t : IntType) : Int := if t.signed then -(2 ^ (t.width - 1) : Int) else 0

/-- The greatest value of the type. -/
def hi (t : IntType) : Int := if t.signed then 2 ^ (t.width - 1) - 1 else 2 ^ t.width - 1

/-- The value `v` keeps in this type: its low `width` bits, read as signed or
unsigned. Opaque, so that the kernel never unfolds the modular formula on a
symbolic value (that adds a literal such as 2^31 one successor at a time);
`wrap_def` states it. -/
opaque wrapImpl : { f : IntType → Int → Int // f = fun t v =>
    if t.signed then (v + 2 ^ (t.width - 1)) % 2 ^ t.width - 2 ^ (t.width - 1)
    else v % 2 ^ t.width } := ⟨_, rfl⟩

@[inherit_doc wrapImpl] def wrap (t : IntType) (v : Int) : Int := wrapImpl.1 t v

theorem wrap_def (t : IntType) (v : Int) : t.wrap v =
    if t.signed then (v + 2 ^ (t.width - 1)) % 2 ^ t.width - 2 ^ (t.width - 1)
    else v % 2 ^ t.width := by
  rw [wrap, wrapImpl.2]

end IntType

/-- What Triton 3.7.1 does with an integer result outside its type. -/
inductive FitKind where
  /-- `+`, `-` and `*`: with `debug=True` a result below 64 bits outside its
  type stops the program (`binary_op_sanitize_overflow_impl`); otherwise, and
  at 64 bits, it keeps its low bits (LLVM `add`, `sub`, `mul`). -/
  | checked
  /-- `<<`: never checked; the result keeps its low bits (LLVM `shl`). -/
  | wraps
  /-- No value in any machine configuration. Undefined in LLVM: `sdiv`/`srem`
  of the least value by -1, and a shift count of the width or more. Rejected
  by Triton 3.7.1 when it compiles: a Python integer that the type of the
  tensor beside it cannot hold (`binary_op_type_checking_impl`). -/
  | undefined
  deriving DecidableEq, Repr

/-- How integer results are read. `exact` is the mathematical semantics of
`exec`: signed results are exact integers and unsigned results are reduced
modulo `2^width`. `wrap` is Triton 3.7.1's default (`debug=False`) and `trap`
its `debug=True`. `strict` gives a value only when every result lies in its
type; it states the hypothesis of the simulation theorem, under which all
modes agree. -/
inductive IntMode where
  | exact | wrap | trap | strict
  deriving DecidableEq, Repr

/-- An integer result's Triton type and what an out-of-range result is. -/
structure IntCheck where
  ty : IntType
  kind : FitKind := .checked
  deriving DecidableEq, Repr

instance : Coe IntType IntCheck := ⟨fun t => ⟨t, .checked⟩⟩

namespace IntCheck

/-- The value of an exact result `v` in mode `m`; `none` when it has none. -/
def fit (m : IntMode) (c : IntCheck) (v : Int) : Option Int :=
  let inRange : Option Int :=
    if 0 < c.ty.width ∧ c.ty.lo ≤ v ∧ v ≤ c.ty.hi then some v else none
  match m, c.kind with
  | .exact, .undefined => some v
  | .exact, _ => some (if c.ty.signed then v else v % 2 ^ c.ty.width)
  | .strict, _ | .wrap, .undefined | .trap, .undefined => inRange
  | .trap, .checked => if c.ty.width < 64 then inRange else some (c.ty.wrap v)
  | .wrap, _ | .trap, .wraps => some (c.ty.wrap v)

/-- `fit` on the natural carrier, which holds nonnegative values only: a
negative value has no representation there. -/
def fitNat (m : IntMode) (c : IntCheck) (n : Nat) : Option Nat :=
  match c.fit m n with
  | some r => if 0 ≤ r then some r.toNat else none
  | none => none

/-- `fitNat` on every element: no value unless every element has one. -/
def fitNatAll {shape : TileShape} (m : IntMode) (c : IntCheck) (v : TileIndex shape → Nat) :
    Option (TileIndex shape → Nat) :=
  if (TileShape.allIndices shape).all (fun i => (c.fitNat m (v i)).isSome) then
    some (fun i => (c.fitNat m (v i)).getD 0)
  else none

/-- `fit` on every element: no value unless every element has one. -/
def fitAll {shape : TileShape} (m : IntMode) (c : IntCheck) (v : TileIndex shape → Int) :
    Option (TileIndex shape → Int) :=
  if (TileShape.allIndices shape).all (fun i => (c.fit m (v i)).isSome) then
    some (fun i => (c.fit m (v i)).getD 0)
  else none

end IntCheck

mutual

inductive Op : TileDType → TileShape → Type where
  | const     : ℝ → Op .real []
  | constFloat : (dtype : FloatDType) → ℝ → Op dtype.toTileDType []
  | constNat  : Nat → Op .nat []
  | constInt  : Int → Op .int []
  | constBool : Bool → Op .bool []
  | negInf    : Op .real []
  | programId : (axis : Nat) → Op .nat []
  /-- `tl.num_programs(axis)`: the launch-grid dimension along `axis` (#92).
  Reads `BlockState.numPids`, the grid-dimension counterpart of `pids`
  (out-of-rank axes are `1`). -/
  | numPrograms : (axis : Nat) → Op .nat []
  | ref       : (dtype : TileDType) → (shape : TileShape) → RegName → Op dtype shape
  | arange    : (n : Nat) → Op .nat [n]
  /-- Deterministic Philox random generation with its actual two fp32 rounding
  stages. Source integer widths remain explicit even under precision erasure.
  The seed is scalar; the offsets determine the result shape. -/
  | rand : Random.SourceProfile → Op .int [] → Op .int shape → Op .real shape
  /-- Same-shape per-lane Philox seeds and offsets. Both children are evaluated
  even for empty tiles; source integer profiles validate all original lanes.
  No implicit seed/offset broadcasting is performed. -/
  | randTensor : Random.SourceProfile → Op .int shape → Op .int shape → Op .real shape
  /-- A field of a direct Philox4x32 call, retaining all five source operands
  and their original shapes. Tuple lowering must capture the operands first. -/
  | philox4x32 {ins outs : Random.Direct.Shapes} {rounds : Nat} :
      Random.Direct.Profile → Random.Direct.Plan ins rounds outs →
      (field : Random.Direct.Field) → Op .int [] →
      Op .int ins.c0 → Op .int ins.c1 → Op .int ins.c2 → Op .int ins.c3 →
      Op .nat (outs.at field)
  /-- The canonical two-rounding uint32-to-fp32 uniform helper. -/
  | uniform32 : Op .nat shape → Op .real shape
  | broadcast : Op dtype [] → (shape : TileShape) → Op dtype shape
  | full      : (shape : TileShape) → Op dtype [] → Op dtype shape
  /-- Evaluate a floating subtree at its own arithmetic precision. This preserves
  nested source precision when an enclosing operation promotes its result. -/
  | withPrecision : (dtype : FloatDType) → IndexComputePrecision →
      Op dtype.toTileDType shape → Op dtype.toTileDType shape
  | castFloat : (src dst : FloatDType) → Op src.toTileDType shape → Op dst.toTileDType shape
  /-- Toward-zero narrowing conversion, `x.to(dst, fp_downcast_rounding="rtz")`.
  It is kept apart from `castFloat`, which rounds to nearest even. The exact
  semantics crosses the value exactly as `castFloat` does; rounding models and
  floating execution apply a separate toward-zero rounding, and floating
  execution fails when no such conversion is supplied. -/
  | castFloatTowardZero : (src dst : FloatDType) → Op src.toTileDType shape →
      Op dst.toTileDType shape
  /-- Source negation `-a` at a floating type. The exact semantics negates the
  value; the floating semantics follows Triton, which emits `0 - a` at that
  type, so the negation of `+0` is `+0`. -/
  | negFloat : (dtype : FloatDType) → Op dtype.toTileDType shape → Op dtype.toTileDType shape
  /-- Floating absolute value clears the sign bit, including negative zero
  and negative NaNs; it is not a comparison followed by subtraction. -/
  | absFloat : (dtype : FloatDType) → Op dtype.toTileDType shape → Op dtype.toTileDType shape
  /-- Explicit toward-zero floating conversion. Source precision and format,
  signedness, and destination width are retained; unavailable or out-of-domain
  conversions fail in the floating interpreter. -/
  | floatToInt : Option IndexComputePrecision → (src : FloatDType) → Nat →
      Op src.toTileDType shape → Op .int shape
  | floatToNat : Option IndexComputePrecision → (src : FloatDType) → Nat →
      Op src.toTileDType shape → Op .nat shape
  | castNatToInt : Op .nat shape → Op .int shape
  | castIntToNat : Op .int shape → Op .nat shape
  | castRealToInt8 : Op .real shape → Op .int shape
  /-- Interpret signed int8 byte payloads as E5M2 values. The source frontend
  uses `.f8e5`; precision erasure uses `.real`. This is a representation
  operation, not an integer-to-float numerical conversion. -/
  | decodeFloat8E5 : (dst : FloatDType) → Op .int shape → Op dst.toTileDType shape
  | add       : NumericDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op dtype out
  | sub       : NumericDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op dtype out
  | mul       : NumericDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op dtype out
  | div       : NumericDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op dtype out
  /-- Precise FP32 source division (`tl.div_rn`), kept separate from ordinary
  division and its rewrite rules. The mathematical interpreter uses real
  division; FP execution requires the dedicated primitive callback. -/
  | divRN : Broadcast a b out → Op .real a → Op .real b → Op .real out
  | floorDiv  : IntegralDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op dtype out
  | mod       : IntegralDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op dtype out
  | bitAnd    : Broadcast a b out → Op .nat a → Op .nat b → Op .nat out
  | bitOr     : Broadcast a b out → Op .nat a → Op .nat b → Op .nat out
  | bitXor    : Broadcast a b out → Op .nat a → Op .nat b → Op .nat out
  | shiftLeft : Broadcast a b out → Op .nat a → Op .nat b → Op .nat out
  | shiftRight : Broadcast a b out → Op .nat a → Op .nat b → Op .nat out
  | exp       : Op .real shape → Op .real shape
  /-- CUDA libdevice exp. Real semantics is exp, but FP interpretation must
  retain its identity separately from Triton's approximate `tl.exp`. -/
  | libdeviceExp : Op .real shape → Op .real shape
  | libdeviceLog : Op .real shape → Op .real shape
  | libdeviceExpm1 : Op .real shape → Op .real shape
  | libdeviceLog1p : Op .real shape → Op .real shape
  /-- Device-library tanh remains distinct from the intrinsic FP backend. -/
  | libdeviceTanh : Op .real shape → Op .real shape
  | exp2      : Op .real shape → Op .real shape
  | log       : Op .real shape → Op .real shape
  | log2      : Op .real shape → Op .real shape
  | sigmoid   : Op .real shape → Op .real shape
  | sqrt      : Op .real shape → Op .real shape
  /-- The correctly rounded square root (`tl.sqrt_rn`). `sqrt` is Triton's
  approximate instruction; this one is `sqrt.rn.f32`. -/
  | sqrtRN      : Op .real shape → Op .real shape
  | rsqrt     : Op .real shape → Op .real shape
  /-- Device-library rsqrt has an independent opaque FP interpretation. -/
  | libdeviceRsqrt     : Op .real shape → Op .real shape
  | tanh      : Op .real shape → Op .real shape
  | sin       : Op .real shape → Op .real shape
  | cos       : Op .real shape → Op .real shape
  | tan       : Op .real shape → Op .real shape
  | atan      : Op .real shape → Op .real shape
  | cosh      : Op .real shape → Op .real shape
  | sinh      : Op .real shape → Op .real shape
  | erf       : Op .real shape → Op .real shape
  /-- The complete operation `tl.minimum(a, +∞)`. The real projection is
  identity; the FP interpretation remains a distinct opaque operation. -/
  | minPosInf : Op .real shape → Op .real shape
  | lt        : ComparableDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op .bool out
  | le        : ComparableDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op .bool out
  | eq        : ComparableDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op .bool out
  | gt        : ComparableDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op .bool out
  | ge        : ComparableDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op .bool out
  | ne        : ComparableDType dtype → Broadcast a b out → Op dtype a → Op dtype b → Op .bool out
  | boolAnd   : Broadcast a b out → Op .bool a → Op .bool b → Op .bool out
  | boolOr    : Broadcast a b out → Op .bool a → Op .bool b → Op .bool out
  | boolNot   : Op .bool shape → Op .bool shape
  | max2      : Broadcast a b out → Op .real a → Op .real b → Op .real out
  /-- Floating elementwise maximum, preserving its storage channel and
  broadcasting. This is an independent floating primitive: default Triton
  maximum is not equivalent to an ordered comparison followed by selection
  when a NaN occurs. The surrounding precision context is retained. -/
  | maximumFloat : (dtype : FloatDType) → Broadcast a b out →
      Op dtype.toTileDType a → Op dtype.toTileDType b → Op dtype.toTileDType out
  /--
  Element-wise power (`tl.extra.cuda.libdevice.pow(base, exponent)`) on the
  ℝ channel, modeled by Mathlib's `Real.rpow`. For base > 0 this matches
  CUDA `pow` exactly; for a negative base with non-integer exponent
  Mathlib's `rpow` returns its junk-value convention where CUDA returns
  NaN — the usual real-semantics modeling boundary, consistent with how
  the rest of VeriTile models floats as ℝ. Shapes broadcast like the other
  binary arithmetic ops, so the common scalar-base × tensor-exponent form
  (e.g. RoPE's `pow(theta, freqs)`) is a `Broadcast [] s s` instance. -/
  | pow       : Broadcast a b out → Op .real a → Op .real b → Op .real out
  /-- CUDA libdevice integer power (`__nv_powif` / `__nv_powi`). The exponent
  remains an integer; a compute precision scope selects the floating overload.
  The FP backend is independent of both multiplication and floating power. -/
  | libdevicePowi : Broadcast a b out → Op .real a → Op .int b → Op .real out
  /--
  Element-wise select (`tl.where(cond, a, b)`): pick `a` where the bool
  tile `cond` is `true`, else pick `b`. All three arguments share the
  same shape; broadcasting (e.g., scalar `-inf`) is handled at the DSL
  layer by lifting through `Op.broadcast` / `Op.full` before this node
  is constructed. -/
  | where     : {dtype : TileDType} → {shape : TileShape} →
                Op .bool shape → Op dtype shape → Op dtype shape →
                Op dtype shape
  /--
  Lazy scalar-condition expression select for Python's ternary expression
  `a if cond else b`. Unlike `Op.where`, only the selected branch is
  evaluated, matching Triton constexpr-branch use sites.
  -/
  | ite       : {dtype : TileDType} → {shape : TileShape} →
                Op .bool [] → Op dtype shape → Op dtype shape →
                Op dtype shape
  /--
  A natural value that exists only when every element of the condition holds:
  the evaluation has no value otherwise. It states a source-domain obligation
  inside the term, such as a shift count below the operand's bit width, whose
  violation is undefined in Triton's generated code.
  -/
  | natRequire : {shape : TileShape} → Op .bool shape → Op .nat shape → Op .nat shape
  /-- The signed counterpart of `natRequire`. -/
  | intRequire : {shape : TileShape} → Op .bool shape → Op .int shape → Op .int shape
  /-- An integer result as a value of its Triton type `c.ty`. The argument is
  the exact result. `exec` reads it exactly (`IntCheck.exactNat`); the machine
  modes of `evalOpR` apply `IntCheck.fit`. -/
  | natFit : {shape : TileShape} → IntCheck → Op .nat shape → Op .nat shape
  /-- The signed counterpart of `natFit`. -/
  | intFit : {shape : TileShape} → IntCheck → Op .int shape → Op .int shape
  /-- Block-level floating minimum, independent of maximum and negation. -/
  | reduceMin : (axis : Fin shape.length) → (keepDims : Bool) →
                Op .real shape →
                Op .real (TileShape.reduceShape shape axis keepDims)
  /-- Block-level reduce-max along an arbitrary axis. -/
  | reduceMax : (axis : Fin shape.length) → (keepDims : Bool) →
                Op .real shape →
                Op .real (TileShape.reduceShape shape axis keepDims)
  /-- Nat-valued reduce-max along an arbitrary axis. -/
  | reduceMaxNat : (axis : Fin shape.length) → (keepDims : Bool) →
                Op .nat shape →
                Op .nat (TileShape.reduceShape shape axis keepDims)
  /-- Signed integer reduce-max along an arbitrary axis. Empty axes fail in execution. -/
  | reduceMaxInt : (axis : Fin shape.length) → (keepDims : Bool) →
                Op .int shape →
                Op .int (TileShape.reduceShape shape axis keepDims)
  /-- Signed integer reduce-sum along an arbitrary axis. Integers are
  unbounded: a sum that leaves the storage width is outside the model. -/
  | reduceSumInt : (axis : Fin shape.length) → (keepDims : Bool) →
                Op .int shape →
                Op .int (TileShape.reduceShape shape axis keepDims)
  /-- Block-level reduce-sum along an arbitrary axis. -/
  | reduceSum : (axis : Fin shape.length) → (keepDims : Bool) →
                Op .real shape →
                Op .real (TileShape.reduceShape shape axis keepDims)
  /-- Bool sum with Triton's default uint32 accumulator and result. The Nat
  carrier is bounded modulo 2^32; no floating reduction participates. -/
  | reduceSumBool : (axis : Fin shape.length) → (keepDims : Bool) →
                Op .bool shape →
                Op .nat (TileShape.reduceShape shape axis keepDims)
  /-- Bitwise reduction of natural numbers along an axis, starting from 0:
  `tl.xor_sum` and `tl.reduce_or`. A signed operand is given as its bits in
  the element type (`Op.intToUnsigned`) and the result read back. -/
  | reduceBitNat : (op : BitReduceOp) → (axis : Fin shape.length) → (keepDims : Bool) →
                Op .nat shape →
                Op .nat (TileShape.reduceShape shape axis keepDims)
  /-- A floating sum that retains its input/accumulator/output channel.
  Unlike an explicit cast followed by a real/fp32 sum, a half-precision sum
  selects its own opaque FP reduction. Precision erasure still yields the
  ordinary real sum used by mathematical correctness proofs. -/
  | reduceSumTyped : (dtype : FloatDType) → (axis : Fin shape.length) → (keepDims : Bool) →
                Op dtype.toTileDType shape →
                Op dtype.toTileDType (TileShape.reduceShape shape axis keepDims)
  /-- A floating maximum that preserves the source and result dtype. The FP
  interpreter keeps this operation opaque; real projection is ordinary max. -/
  | reduceMaxTyped : (dtype : FloatDType) → (axis : Fin shape.length) → (keepDims : Bool) →
                Op dtype.toTileDType shape →
                Op dtype.toTileDType (TileShape.reduceShape shape axis keepDims)
  /-- Directed scan along an axis: prefix fold when `dir = .forward`, suffix
  fold when `dir = .reverse` (`reverse=True`). `tl.cumsum` and `tl.cumprod`
  lower to this node with `.sum` / `.prod`. -/
  | scan      : (op : ScanOp) → (axis : Fin shape.length) → (dir : ScanDirection) →
                Op .real shape → Op .real shape
  /-- Axis index of the maximum value, with ties resolved toward the smallest
  axis coordinate. -/
  | argMax    : (axis : Fin shape.length) → Op .real shape →
                Op .nat (TileShape.eraseAxis shape axis)
  /-- Exact signed integer argmax with smallest-index ties. -/
  | argMaxInt : (axis : Fin shape.length) → Op .int shape →
                Op .nat (TileShape.eraseAxis shape axis)
  /-- Selected value of a paired indexed maximum. Unlike ordinary maximum,
  this retains the indexed combine operation and its special-value semantics. -/
  | indexedMaxValue : (dtype : FloatDType) → (axis : Fin shape.length) →
                Op dtype.toTileDType shape → Op dtype.toTileDType (TileShape.eraseAxis shape axis)
  /-- Dtype-preserving floating argmax, with the same leftmost tie policy. -/
  | argMaxTyped : (dtype : FloatDType) → (axis : Fin shape.length) →
                Op dtype.toTileDType shape → (precision : Option IndexComputePrecision := none) →
                Op .nat (TileShape.eraseAxis shape axis)
  /-- Axis index of the minimum value, with ties resolved toward the smallest
  axis coordinate. -/
  | argMin    : (axis : Fin shape.length) → Op .real shape →
                Op .nat (TileShape.eraseAxis shape axis)
  /-- Sort values along `axis` in ascending order. -/
  | sort      : (axis : Fin shape.length) → Op .real shape → Op .real shape
  /-- `Op.scan` on exact integers: `tl.cumsum` and `tl.cumprod` of an
  integer tile. The model integer is unbounded; the DSL records the Triton
  result type on the node around it. -/
  | scanInt   : (op : ScanOp) → (axis : Fin shape.length) → (dir : ScanDirection) →
                Op .int shape → Op .int shape
  /-- `Op.sort` on exact integers. -/
  | sortInt   : (axis : Fin shape.length) → Op .int shape → Op .int shape
  /-- `tl.bitonic_merge` along `axis`: Triton's fixed compare-and-swap
  network (`Tile.bitonicMergeAxis`), ascending or `descending`. -/
  | bitonicMerge : (descending : Bool) → (axis : Fin shape.length) →
                Op .real shape → Op .real shape
  /-- `Op.bitonicMerge` on exact integers. -/
  | bitonicMergeInt : (descending : Bool) → (axis : Fin shape.length) →
                Op .int shape → Op .int shape
  /-- `tl.gather(src, index, axis)`: output lane `i` reads the source lane
  `map i (index i)`. The DSL generates `map`, which puts the index value on
  the gathered axis and answers `none` outside it; the gather then has no
  value. -/
  | gather   : {dtype : TileDType} → (outShape : TileShape) →
                (TileIndex outShape → Int → Option (TileIndex shape)) →
                Op dtype shape → Op .int outShape → Op dtype outShape
  /--
  Block-level (possibly batched) matrix multiply (`tl.dot` in Triton):
  `c[…, m, n] = ∑_k a[…, m, k] * b[…, k, n]`.

  Operates on the **last two dims** of each operand; any leading batch
  prefix (`batch : TileShape`) is broadcast pointwise. Two-arg
  `tl.dot(a, b)` is the rank-2 case `batch = []`; FA-2 / grouped-GEMM
  kernels use a non-empty batch prefix.

  Both operands must agree on the batch prefix and on the shared inner
  dim `K`. The explicit floating accumulator form uses `Op.dotAcc`. -/
  | dot       : {batch : TileShape} → {M K N : Nat} →
                Op .real (batch ++ [M, K]) → Op .real (batch ++ [K, N]) →
                (options : optParam DotOptions ({} : DotOptions)) → Op .real (batch ++ [M, N])
  /-- A floating dot with explicit operand and result channels. The result is
  produced by this operation in `out`; it is not a default dot followed by a
  numeric cast. Keeping operand channels also distinguishes fp16/bf16 products
  from fp32 input-precision modes. -/
  | dotTyped  : (left right out : FloatDType) →
                {batch : TileShape} → {M K N : Nat} →
                Op left.toTileDType (batch ++ [M, K]) →
                Op right.toTileDType (batch ++ [K, N]) →
                (options : optParam DotOptions ({} : DotOptions)) →
                Op out.toTileDType (batch ++ [M, N])
  /-- Dot with an explicit accumulator. The FP interpreter treats this as one
  opaque operation; it does not assume equality with a separately rounded dot
  followed by addition. All three input channels and dot options are retained. -/
  | dotAcc : (left right out : FloatDType) →
                {batch : TileShape} → {M K N : Nat} →
                Op left.toTileDType (batch ++ [M, K]) →
                Op right.toTileDType (batch ++ [K, N]) →
                Op out.toTileDType (batch ++ [M, N]) →
                (options : optParam DotOptions ({} : DotOptions)) →
                Op out.toTileDType (batch ++ [M, N])
  /--
  Integer matrix multiply: Triton's `tl.dot` on two int8/int32 tiles
  accumulates in int32 (`acc = tl.zeros(..., dtype=tl.int32);
  acc += tl.dot(a, b)` in `int8_dequant_matmul`, the first consumer). On
  the DSL's `.int` channel (carrier ℤ) this is the exact integer
  sum-product `c[…, m, n] = ∑_k a[…, m, k] * b[…, k, n]`, with no
  rounding obligations. Batch/shape discipline is identical to `Op.dot`. -/
  | dotInt    : {batch : TileShape} → {M K N : Nat} →
                Op .int (batch ++ [M, K]) → Op .int (batch ++ [K, N]) →
                (options : optParam DotOptions ({} : DotOptions)) → Op .int (batch ++ [M, N])
  /--
  Trailing-two-axes transpose (`x.T` in Triton, mirrors how `Op.dot`
  treats the trailing two dims as the matrix and any leading dims as a
  passthrough `batch` prefix). For 2D this is the standard `.T`; for
  rank ≥ 3 it transposes the inner matrix at every batch coordinate.

  Arbitrary axis permutations (e.g. swapping leading axes or cyclic
  reorderings) are *not* expressible by this constructor alone. They
  can be composed from multiple `transpose`s in some — but not all —
  cases; a fully general `Op.permuteAxes` is left as a future
  follow-up issue. -/
  | transpose : {dtype : TileDType} → {batch : TileShape} → {M N : Nat} →
                Op dtype (batch ++ [M, N]) →
                Op dtype (batch ++ [N, M])
  /-- Generic row-major reshape/view. The DSL checks obvious literal element
  count mismatches; the total semantics defaults out-of-range remaps to the
  dtype default carrier so this node remains total on symbolic shapes. -/
  | reshape  : {dtype : TileDType} → (outShape : TileShape) →
                Op dtype shape → Op dtype outShape
  /-- Generic pure index-remap view. Used by surface `tl.flip` and
  `tl.permute`, where the macro can generate a typed `TileIndex` map. -/
  | remap    : {dtype : TileDType} → (outShape : TileShape) →
                (TileIndex outShape → TileIndex shape) →
                Op dtype shape → Op dtype outShape
  /-- Join two same-shaped tensors by adding a final minor axis of size 2. -/
  | join     : {dtype : TileDType} → {shape : TileShape} →
                Op dtype shape → Op dtype shape → Op dtype (shape ++ [2])
  /-- Project one side of a final size-2 minor axis. This is the expression
  form used by the DSL for `tl.split(x, 0)` / `tl.split(x, 1)`. -/
  | split    : {dtype : TileDType} → {shape : TileShape} →
                (side : Fin 2) → Op dtype (shape ++ [2]) → Op dtype shape
  /--
  Insert a unit-size axis at position `axis` of `shape`. Models Triton's
  `tl.expand_dims(e, axis = K)` and the slicer surface forms `e[:, None]`
  / `e[None, :]`. Fully ND: `axis` ranges over `Fin (shape.length + 1)`,
  one slot more than the input rank. -/
  | expandDim : {dtype : TileDType} → {shape : TileShape} →
                (axis : Fin (shape.length + 1)) →
                Op dtype shape →
                Op dtype (TileShape.insertAxis shape axis 1)
  | ptrBase   : {d : TileDType} → (region : Region d) → Op .ptr []
  | ptrAdd    : Broadcast a b out → Op .ptr a → Op .nat b → Op .ptr out
  | ptrSub    : Broadcast a b out → Op .ptr a → Op .nat b → Op .ptr out
  /-- A pointer moved by a signed offset. The offset of a pointer value is an
  integer: `X - 1` is a pointer, and only an access through it is checked. -/
  | ptrAddInt : Broadcast a b out → Op .ptr a → Op .int b → Op .ptr out
  | makeBlockPtr : {d : TileDType} → (region : Region d) → (baseOffset : Nat) →
                (parentShape : List Nat) → (blockShape : TileShape) →
                (strides offsets : List Nat) →
                Op .blockPtr blockShape
  | makeBlockPtrDyn : (region : RegionName) → (baseOffset : Op .nat []) →
                (parentShape : List Nat) → (blockShape : TileShape) →
                (strides offsets : List Nat) →
                Op .blockPtr blockShape
  | makeBlockPtrDynOffsets : (region : RegionName) → (baseOffset : Op .nat []) →
                (parentShape : List Nat) → (blockShape : TileShape) →
                (strides : List Nat) → (offsets : List (Op .nat [])) →
                Op .blockPtr blockShape
  /-- Block pointer layout operands supplied at runtime, evaluated in source
  order. Parent/block extents remain static; the base, the strides and the
  offsets are signed scalar expressions, as Triton's are: a block pointer may
  start or move before its tensor, and only an access reads memory. -/
  | makeBlockPtrDynMetadata : (region : RegionName) → (baseOffset : Op .int []) →
                (parentShape : List Nat) → (blockShape : TileShape) →
                (strides offsets : List (Op .int [])) → Op .blockPtr blockShape
  /-- A block pointer with a runtime entry in `shape=`: the parent extents are
  signed scalar expressions too, evaluated after the base. Triton widens each
  to int64 and compares a coordinate with it as a signed number, so an extent
  of zero or below leaves no coordinate in bounds. -/
  | makeBlockPtrDynShape : (region : RegionName) → (baseOffset : Op .int []) →
                (parentShape : List (Op .int [])) → (blockShape : TileShape) →
                (strides offsets : List (Op .int [])) → Op .blockPtr blockShape
  | advanceBlockPtr : Op .blockPtr shape → (offsetDeltas : List Int) → Op .blockPtr shape
  /-- Runtime signed offsets for `tl.advance`; all coordinates must evaluate. -/
  | advanceBlockPtrDyn : Op .blockPtr shape → List (Op .int []) → Op .blockPtr shape
  | load      : (dtype : TileDType) → MemAccess dtype shape →
                MaskOpt dtype shape → (padding : PaddingOption := .zero) → Op dtype shape
  | natToReal : Op .nat shape → Op .real shape
  | intToReal : Op .int shape → Op .real shape
  /-- Default Triton floating minimum, retaining its storage channel and
  broadcasting. Its FP backend is independent of comparisons and maximum;
  NaN, signed-zero and payload behavior come from the selected profile. -/
  | minimumFloat : (dtype : FloatDType) → Broadcast a b out →
      Op dtype.toTileDType a → Op dtype.toTileDType b → Op dtype.toTileDType out

/-- Memory address form shared by load and store nodes.

The `d` index records the access's element dtype (the channel `Op.load`
returns / `Stmt.store` writes). Direct regions carry the same phantom dtype.
Pointer and block-pointer carriers keep their flat runtime dtype tags, but
their constructors carry the element dtype as an implicit phantom argument. -/
inductive MemAccess : (d : TileDType) → TileShape → Type where
  | region : (region : Region d) → (offset : Op .nat shape) → MemAccess d shape
  | ptr : {d : TileDType} → Op .ptr shape → MemAccess d shape
  | blockPtr : {d : TileDType} → Op .blockPtr shape → (boundaryCheck : List Nat) → MemAccess d shape

/-- Optional mask/other clause for Triton memory operations. -/
inductive MaskOpt : TileDType → TileShape → Type where
  | none : MaskOpt dtype shape
  | mask : Op .bool shape → MaskOpt dtype shape
  | maskOther : Op .bool shape → Op dtype shape → MaskOpt dtype shape

end

namespace Op

/-- Ergonomic constructor for the common unmasked Real region load. -/
def load' (region : RegionName) (off : Op .nat shape) : Op .real shape :=
  .load .real (.region region off) .none

end Op

/--
P1 Triton statements (mutating constructs).

* `assign name e` defines or updates the register `name` to the value of `e`.
* `store region offset value mask` writes `value` to `region` at `offset`. If
  `value` is a tile and `offset` is a scalar, the tile is written contiguously
  starting at `offset`. With `mask = none`, every lane is written. With
  `mask = some m`, lanes where `m` evaluates `false` are **left untouched**
  (Triton `tl.store` semantics — no `other` parameter on store side).
* `atomicAdd h mem value mask width` is a proof-facing read-modify-write marker
  for `tl.atomic_add`. It is restricted by `NumericDType` so non-additive
  channels such as Bool and pointers cannot be represented as atomic additions.
  `width = some c` records the integer element type of the memory the sum is
  written to. The exact semantics ignores it; the machine layer's wrap, trap
  and strict modes use it (see `stepStmtR`).
* `atomicRMW op dtype mem input extra mask dest` is the return-valued
  order-sensitive RMW marker for operations such as `tl.atomic_xchg` and
  `tl.atomic_cas`. `dest = some name` records the returned old value; `none`
  is the discarded-return form. Execution semantics are added by the
  concurrency trace layer, not by pretending these operations are commutative.
* `forLoop i n body` runs `body` `n` times, with the scalar register `i` bound
  to the iteration index.
  start+2*step, ...` while `i < stop`. This models Python
  `for i in range(start, stop, step)`.
* `ifThen cond body` runs `body` when the scalar `cond` evaluates `true`, and
  is a no-op when `false`.
* `ifThenElse cond thenBody elseBody` runs one of two scalar-gated statement
  blocks. This models Triton block-level `if ... else ...` control flow without
  early-exit effects such as `break` or `continue`.
-/
inductive Stmt : Type where
  | assign  : (dtype : TileDType) → (shape : TileShape) → RegName → Op dtype shape → Stmt
  | store   : (dtype : TileDType) → (shape : TileShape) →
              MemAccess dtype shape → (value : Op dtype shape) →
              (mask : MaskOpt dtype shape) → Stmt
  | atomicAdd : NumericDType dtype → (shape : TileShape) →
              MemAccess dtype shape → (value : Op dtype shape) →
              (mask : MaskOpt dtype shape) →
              (width : Option IntCheck := none) → Stmt
  | atomicRMW : RMWOp → (dtype : TileDType) → (shape : TileShape) →
              MemAccess dtype shape → (input : Op dtype shape) →
              (extraInput : Option (Op dtype shape)) →
              (mask : MaskOpt dtype shape) → (dest : Option RegName) → Stmt
  | forLoop : (idx : RegName) → (n : Nat) → (body : List Stmt) → Stmt
  | forRange : (idx : RegName) → (start stop step : Nat) → (body : List Stmt) → Stmt
  | forRangeDyn : (idx : RegName) → (start stop step : Op .nat []) → (body : List Stmt) → Stmt
  /-- Signed bounds and index, with a nonnegative stride evaluated once on entry.
  A zero stride has no execution, as in `forRangeDyn`. -/
  | forRangeInt : (idx : RegName) → (start stop : Op .int []) →
      (step : Op .nat []) → (body : List Stmt) → Stmt
  /-- A loop that runs while `cond` holds. It has an execution exactly when it
  ends (`firstValue`), so a loop that runs forever has no value. -/
  | whileLoop : (cond : Op .bool []) → (body : List Stmt) → Stmt
  | ifThen  : (cond : Op .bool []) → (body : List Stmt) → Stmt
  | ifThenElse : (cond : Op .bool []) → (thenBody elseBody : List Stmt) → Stmt

instance : Inhabited Stmt :=
  ⟨.assign .real [] "" (.const 0)⟩

namespace Stmt

/-- Ergonomic constructor for the common unmasked Real region store. -/
def store' (region : RegionName) (shape : TileShape)
    (off : Op .nat shape) (value : Op .real shape) : Stmt :=
  .store .real shape (.region region off) value .none

end Stmt

/--
A complete Triton kernel.

* `inputs` / `outputs` are the names of memory regions referenced by the kernel.
  These are metadata only; the operational semantics treats memory as a single
  global region map.
* `body` is the sequence of statements executed for each `program_id`.
-/
structure Kernel where
  inputs  : List RegionName
  outputs : List RegionName
  body    : List Stmt
  deriving Inhabited

/-! ## Compute-facing kernel wrapper -/

/-- Long-term name for the algorithm-layer dtype universe. -/
abbrev AlgDType := TileDType

/-- Long-term name for the algorithm-layer expression AST. -/
abbrev AlgOp := Op

/-- Long-term name for the algorithm-layer kernel AST. -/
abbrev AlgKernel := Kernel

/-- Validate all source integer inputs before the generator's modular
conversions. This does not assert that earlier source arithmetic was free of
overflow; that is a separate source-domain obligation. -/
def Random.SourceProfile.inputsValid {shape : TileShape}
    (cfg : Random.SourceProfile) (seed : Int) (offsets : TileIndex shape → Int) : Bool :=
  cfg.seedType.inRange seed &&
    (TileShape.allIndices shape).all (fun i => cfg.offsetType.inRange (offsets i))

@[simp] theorem Random.SourceProfile.inputsValid_iff {shape : TileShape}
    (cfg : Random.SourceProfile) (seed : Int) (offsets : TileIndex shape → Int) :
    cfg.inputsValid seed offsets = true ↔
      cfg.seedType.inRange seed = true ∧ ∀ i, cfg.offsetType.inRange (offsets i) = true := by
  simp [Random.SourceProfile.inputsValid, TileShape.mem_allIndices]

/-- Validate both same-shaped source operands before canonical modular RNG
conversions. Empty tensors still require both operand evaluations to succeed. -/
def Random.SourceProfile.tensorInputsValid {shape : TileShape}
    (cfg : Random.SourceProfile) (seeds offsets : TileIndex shape → Int) : Bool :=
  (TileShape.allIndices shape).all (fun i => cfg.seedType.inRange (seeds i)) &&
    (TileShape.allIndices shape).all (fun i => cfg.offsetType.inRange (offsets i))

@[simp] theorem Random.SourceProfile.tensorInputsValid_iff {shape : TileShape}
    (cfg : Random.SourceProfile) (seeds offsets : TileIndex shape → Int) :
    cfg.tensorInputsValid seeds offsets = true ↔
      (∀ i, cfg.seedType.inRange (seeds i) = true) ∧
        (∀ i, cfg.offsetType.inRange (offsets i) = true) := by
  simp [Random.SourceProfile.tensorInputsValid, TileShape.mem_allIndices]

/-- Error type for compute-kernel features that cannot be projected into the
algorithm layer. -/
inductive EraseDTypeError where
  | requiresComputeSemantics (op : String)
  | requiresEffectProjection (op : String)
  | unsupportedBitcast (reason : String)
  deriving Repr, BEq

/-! ## Compute-facing dtype/op skeleton -/

structure UInt32Bits where
  bits : BitVec 32
  deriving Repr, BEq, DecidableEq

structure Int32Bits where
  bits : BitVec 32
  deriving Repr, BEq, DecidableEq

structure Float32Bits where
  bits : BitVec 32
  deriving Repr, BEq, DecidableEq

namespace UInt32Bits

def toNat (x : UInt32Bits) : Nat :=
  x.bits.toNat

end UInt32Bits

namespace Int32Bits

/-- The native signed int32 operand domain. Values outside it are invalid
typed inputs; integer-power evaluation must fail instead of wrapping them. -/
def inRange (n : Int) : Bool := decide (-(2147483648 : Int) ≤ n ∧ n < 2147483648)

/-- Check all exponent lanes before calling a native int32 backend. -/
def valuesValid {shape : TileShape} (values : TileIndex shape → Int) : Bool :=
  (TileShape.allIndices shape).all (fun i => inRange (values i))

@[simp] theorem valuesValid_const {shape : TileShape} (n : Int)
    (hn : inRange n = true) : valuesValid (shape := shape) (fun _ => n) = true := by
  simp [valuesValid, hn]

@[simp] theorem inRange_two : inRange 2 = true := rfl


def toInt (x : Int32Bits) : Int :=
  let n := x.bits.toNat
  if n < 2^31 then
    Int.ofNat n
  else
    Int.ofNat n - Int.ofNat (2^32)

end Int32Bits

namespace Float32Bits

private def pow2 (n : Nat) : Rat :=
  (2 : Rat) ^ n

private def scalePow2 (q : Rat) (e : Int) : Rat :=
  if _h : 0 ≤ e then
    q * pow2 e.toNat
  else
    q / pow2 (-e).toNat

/--
Computable finite IEEE-754 binary32 decode to `Rat`.

Signed zeros project to rational zero and subnormals use their exact dyadic
value. Infinities and NaNs return `none`; bit-pattern semantics retains their
payloads separately from this real-valued projection.
-/
def decodeRat (x : Float32Bits) : Option Rat :=
  let n := x.bits.toNat
  let sign := n / 2^31
  let exp := (n / 2^23) % 256
  let frac := n % 2^23
  if exp = 0 then
    let significand : Rat := (frac : Nat)
    let signed := if sign = 0 then significand else -significand
    some (scalePow2 signed (-149))
  else if exp = 255 then
    none
  else
    let significand : Rat := (2^23 + frac : Nat)
    let signed := if sign = 0 then significand else -significand
    some (scalePow2 signed (Int.ofNat exp - 150))

/-- The value of a binary32 bit pattern: a real number, an infinity or NaN. -/
noncomputable def decodeReal (x : Float32Bits) : Ext :=
  match decodeRat x with
  | some q => .fin (q : ℝ)
  | none =>
      let n := x.bits.toNat
      if n % 2^23 = 0 then (if n / 2^31 = 0 then .posInf else .negInf) else .nan

end Float32Bits

/-- Binary64 payloads remain separate from binary32, including at projection. -/
structure Float64Bits where
  bits : BitVec 64
  deriving Repr, BEq, DecidableEq

namespace Float64Bits

/-- Finite-normal binary64 projection; exponent-zero encodings remain unsupported. -/
def decodeRat (x : Float64Bits) : Option Rat :=
  let n := x.bits.toNat
  let sign := n / 2^63
  let exp := (n / 2^52) % 2048
  let frac := n % 2^52
  if exp = 0 ∨ exp = 2047 then none else
    let significand : Rat := (2^52 + frac : Nat)
    let signed := if sign = 0 then significand else -significand
    let e := Int.ofNat exp - 1075
    some (if 0 ≤ e then signed * (2 : Rat)^e.toNat
          else signed / (2 : Rat)^(-e).toNat)

end Float64Bits

inductive ComputeDType where
  | uint32
  | int32
  | fp32
  | fp64
  deriving Repr, BEq, DecidableEq

namespace ComputeDType

def eraseDType : ComputeDType → AlgDType
  | .uint32 => .nat
  | .int32 => .int
  | .fp32 | .fp64 => .real

def width : ComputeDType → Nat
  | .uint32 => 32
  | .int32 => 32
  | .fp32 => 32
  | .fp64 => 64

end ComputeDType

def ComputeCarrier : ComputeDType → Type
  | .uint32 => UInt32Bits
  | .int32 => Int32Bits
  | .fp32 => Float32Bits
  | .fp64 => Float64Bits

inductive ComputeOp : ComputeDType → TileShape → Type where
  | alg : (dtype : ComputeDType) →
      Op dtype.eraseDType shape →
      ComputeOp dtype shape
  | const : ComputeCarrier dtype → ComputeOp dtype []
  | full : (shape : TileShape) → ComputeOp dtype [] → ComputeOp dtype shape
  | load :
      (dtype : ComputeDType) →
      MemAccess dtype.eraseDType shape →
      MaskOpt dtype.eraseDType shape →
      (padding : PaddingOption := .zero) →
      ComputeOp dtype shape
  | bitcast :
      (src dst : ComputeDType) →
      src.width = dst.width →
      ComputeOp src shape →
      ComputeOp dst shape

/-- `+inf` on the real channel, written `0 - (-inf)`: no separate constant. -/
abbrev Op.posInf : Op .real [] :=
  Op.sub NumericDType.real Broadcast.nil (Op.const 0) Op.negInf

/-- NaN on the real channel, written `(-inf) - (-inf)`: no separate constant. -/
abbrev Op.nan : Op .real [] :=
  Op.sub NumericDType.real Broadcast.nil Op.negInf Op.negInf

namespace ComputeOp

def bitcastPayload (src dst : ComputeDType) :
    ComputeCarrier src → Option (ComputeCarrier dst) :=
  match src, dst with
  | .uint32, .uint32 => fun x => some x
  | .uint32, .int32 => fun x => some ({ bits := x.bits } : Int32Bits)
  | .uint32, .fp32 => fun x => some ({ bits := x.bits } : Float32Bits)
  | .int32, .uint32 => fun x => some ({ bits := x.bits } : UInt32Bits)
  | .int32, .int32 => fun x => some x
  | .int32, .fp32 => fun x => some ({ bits := x.bits } : Float32Bits)
  | .fp32, .uint32 => fun x => some ({ bits := x.bits } : UInt32Bits)
  | .fp32, .int32 => fun x => some ({ bits := x.bits } : Int32Bits)
  | .fp32, .fp32 => fun x => some x
  | .fp64, .fp64 => fun x => some x
  | .fp64, _ | _, .fp64 => fun _ => none

def constPayload? : ComputeOp dtype [] → Option (ComputeCarrier dtype)
  | .alg _ _ => none
  | .const value => some value
  | .full _ _ => none
  | .load _ _ _ padding => none
  | .bitcast src dst _ e =>
      match constPayload? e with
      | some value => bitcastPayload src dst value
      | none => none

def constToAlgorithm? :
    (dtype : ComputeDType) → ComputeCarrier dtype →
      Except EraseDTypeError (Op dtype.eraseDType [])
  | .uint32, value => Except.ok (Op.constNat value.toNat)
  | .int32, value => Except.ok (Op.constInt value.toInt)
  | .fp32, value =>
      match Float32Bits.decodeRat value with
      | some q => Except.ok (Op.const (q : ℝ))
      | none =>
          -- Exponent field 255: an infinity when the fraction is zero, else NaN.
          let n := value.bits.toNat
          Except.ok (if n % 2^23 = 0 then (if n / 2^31 = 0 then Op.posInf else Op.negInf)
            else Op.nan)

  | .fp64, value =>
      match Float64Bits.decodeRat value with
      | some q => Except.ok (Op.const (q : ℝ))
      | none => Except.error (.unsupportedBitcast "unsupported fp64 decode")

def constOpToAlgorithm? (op : ComputeOp dtype []) :
    Except EraseDTypeError (Op dtype.eraseDType []) :=
  match constPayload? op with
  | some value => constToAlgorithm? dtype value
  | none => Except.error (.requiresComputeSemantics "runtime bitcast")

def toAlgorithm? : (op : ComputeOp dtype shape) →
    Except EraseDTypeError (Op dtype.eraseDType shape)
  | .alg _ e => Except.ok e
  | .const value => constToAlgorithm? _ value
  | .full shape value =>
      match toAlgorithm? value with
      | Except.ok value' => Except.ok (Op.full shape value')
      | Except.error err => Except.error err
  | .load dtype mem mask padding => Except.ok (Op.load dtype.eraseDType mem mask padding)
  | .bitcast src dst h e =>
      match shape with
      | [] => constOpToAlgorithm? (.bitcast src dst h e)
      | _ => Except.error (.requiresComputeSemantics "non-scalar runtime bitcast")

@[simp] theorem toAlgorithm?_full_alg
    (dtype : ComputeDType) (shape : TileShape)
    (value : Op dtype.eraseDType []) :
    ComputeOp.toAlgorithm?
        (ComputeOp.full shape (ComputeOp.alg dtype value)) =
      Except.ok (Op.full shape value) := rfl

@[simp] theorem toAlgorithm?_load
    (dtype : ComputeDType) (mem : MemAccess dtype.eraseDType shape)
    (mask : MaskOpt dtype.eraseDType shape) (padding : PaddingOption := .zero) :
    ComputeOp.toAlgorithm? (ComputeOp.load dtype mem mask padding) =
      Except.ok (Op.load dtype.eraseDType mem mask padding) := rfl

end ComputeOp

/-! ## Compute-facing dtype and bit-payload examples -/

namespace Float32Bits

/-- `0x3f800000` is the binary32 encoding of `1`.

Proved without `native_decide` (which would put `Lean.ofReduceBool` in the
axiom footprint of every consumer): the sign/exponent/fraction split and the
`scalePow2` branch all reduce by `rfl`, leaving a single `Rat` division that
the kernel cannot normalize — `Nat.gcd` is well-founded recursion — and
`div_self` closes that. -/
theorem decodeRat_one : decodeRat { bits := 0x3f800000#32 } = some 1 := by
  have h : decodeRat { bits := 0x3f800000#32 }
      = some (((8388608 : ℕ) : ℚ) / (2 : ℚ) ^ 23) := rfl
  rw [h]
  congr 1
  rw [show ((2 : ℚ) ^ 23) = 8388608 from rfl,
    show ((8388608 : ℕ) : ℚ) = 8388608 from rfl]
  exact div_self (by decide)

end Float32Bits

namespace Int32Bits

/-- `0xffffffff` is the two's-complement encoding of `-1`. Proved by `simp`
rather than `native_decide`, for the same axiom-footprint reason as
`Float32Bits.decodeRat_one`. -/
theorem toInt_negOne : toInt { bits := 0xffffffff#32 } = -1 := by
  simp [toInt]

end Int32Bits

namespace ComputeOp

def oneBits : UInt32Bits :=
  { bits := 0x3f800000#32 }

def oneBitcast : ComputeOp .fp32 [] :=
  ComputeOp.bitcast .uint32 .fp32 rfl (ComputeOp.const oneBits)

def minusOneBits : UInt32Bits :=
  { bits := 0xffffffff#32 }

def minusOneBitcast : ComputeOp .int32 [] :=
  ComputeOp.bitcast .uint32 .int32 rfl (ComputeOp.const minusOneBits)

example :
    constOpToAlgorithm? oneBitcast = Except.ok (Op.const 1) := by
  have hdecode :
      Float32Bits.decodeRat ({ bits := 0x3f800000#32 } : Float32Bits) = some 1 :=
    Float32Bits.decodeRat_one
  simp [constOpToAlgorithm?, oneBitcast, oneBits, constPayload?, bitcastPayload,
    constToAlgorithm?]
  change
    (match Float32Bits.decodeRat ({ bits := 0x3f800000#32 } : Float32Bits) with
      | some q => Except.ok (Op.const (q : ℝ))
      | none => Except.ok Op.posInf) =
    Except.ok (Op.const 1)
  rw [hdecode]
  norm_num

theorem oneBitcast_toAlgorithm :
    constOpToAlgorithm? oneBitcast = Except.ok (Op.const 1) := by
  have hdecode :
      Float32Bits.decodeRat ({ bits := 0x3f800000#32 } : Float32Bits) = some 1 :=
    Float32Bits.decodeRat_one
  simp [constOpToAlgorithm?, oneBitcast, oneBits, constPayload?, bitcastPayload,
    constToAlgorithm?]
  change
    (match Float32Bits.decodeRat ({ bits := 0x3f800000#32 } : Float32Bits) with
      | some q => Except.ok (Op.const (q : ℝ))
      | none => Except.ok Op.posInf) =
    Except.ok (Op.const 1)
  rw [hdecode]
  norm_num

theorem minusOneBitcast_toAlgorithm :
    constOpToAlgorithm? minusOneBitcast = Except.ok (Op.constInt (-1)) := by
  have hsigned :
      Int32Bits.toInt ({ bits := 0xffffffff#32 } : Int32Bits) = -1 :=
    Int32Bits.toInt_negOne
  simp [constOpToAlgorithm?, minusOneBitcast, minusOneBits, constPayload?, bitcastPayload,
    constToAlgorithm?]
  change Except.ok (Op.constInt (Int32Bits.toInt ({ bits := 0xffffffff#32 } : Int32Bits))) =
    Except.ok (Op.constInt (-1))
  rw [hsigned]

end ComputeOp

/-- The two source libdevice finite classifiers have different input widths.
This tag never inherits the surrounding default arithmetic precision. -/
inductive FinitePrecision where
  | fp32 | fp64
  deriving Repr, BEq, DecidableEq

inductive ComputeExpr : AlgDType → TileShape → Type where
  | alg : Op dtype shape → ComputeExpr dtype shape
  | compute : ComputeOp cdtype shape → ComputeExpr cdtype.eraseDType shape
  | opaque : (op : String) → ComputeExpr dtype shape
  | llrint : ComputeExpr .real shape → ComputeExpr .int shape
  /-- IEEE finite classification is a compute-only Bool operation. The child
  retains every source load/cast and its independent arithmetic precision. -/
  | isFinite : FinitePrecision → ComputeExpr .real shape → ComputeExpr .bool shape
  /-- Explicit fused multiply-add. The operands keep their individual compute
  graphs and are broadcast before a single precision-selected FMA. Its Real
  projection is mathematical multiplication plus addition; FP execution must
  retain this node and must never substitute separately rounded operations.
  See https://triton-lang.org/main/python-api/generated/triton.language.fma.html. -/
  | fma : IndexComputePrecision → Broadcast a b ab → Broadcast ab c out →
      ComputeExpr .real a → ComputeExpr .real b → ComputeExpr .real c →
      ComputeExpr .real out
  /-- Storage-typed fused multiply-add. All operands and the result retain the
  same floating dtype, including FP16. This is one primitive operation; the
  mathematical projection does not assert equality with rounded mul/add. -/
  | fmaTyped : (dtype : FloatDType) → Broadcast a b ab → Broadcast ab c out →
      ComputeExpr dtype.toTileDType a → ComputeExpr dtype.toTileDType b →
      ComputeExpr dtype.toTileDType c → ComputeExpr dtype.toTileDType out

namespace ComputeExpr

def toAlgorithm? : ComputeExpr dtype shape → Except EraseDTypeError (Op dtype shape)
  | .alg e => Except.ok e
  | .compute e => ComputeOp.toAlgorithm? e
  | .opaque op => Except.error (.requiresComputeSemantics op)
  | .llrint _ => Except.error (.requiresComputeSemantics "runtime CUDA llrint")
  | .isFinite _ _ => Except.error (.requiresComputeSemantics "libdevice finite classification")
  | .fma _ bcAB bcC a b c => do
      let a' ← a.toAlgorithm?
      let b' ← b.toAlgorithm?
      let c' ← c.toAlgorithm?
      return Op.add NumericDType.real bcC (Op.mul NumericDType.real bcAB a' b') c'
  | .fmaTyped dtype bcAB bcC a b c => do
      let a' ← a.toAlgorithm?
      let b' ← b.toAlgorithm?
      let c' ← c.toAlgorithm?
      return Op.add dtype.numericDType bcC (Op.mul dtype.numericDType bcAB a' b') c'

@[simp] theorem toAlgorithm?_isFinite (p : FinitePrecision) (e : ComputeExpr .real shape) :
    (ComputeExpr.isFinite p e).toAlgorithm? =
      Except.error (.requiresComputeSemantics "libdevice finite classification") := rfl

@[simp] theorem toAlgorithm?_alg (e : Op dtype shape) :
    (ComputeExpr.alg e).toAlgorithm? = Except.ok e := rfl

@[simp] theorem toAlgorithm?_compute_full_alg
    (cdtype : ComputeDType) (shape : TileShape)
    (value : Op cdtype.eraseDType []) :
    (ComputeExpr.compute
        (ComputeOp.full shape (ComputeOp.alg cdtype value))).toAlgorithm? =
      Except.ok (Op.full shape value) := rfl

end ComputeExpr

inductive ComputeStmt : Type where
  | alg : Stmt → ComputeStmt
  | assign : (dtype : AlgDType) → (shape : TileShape) → RegName →
      ComputeExpr dtype shape → ComputeStmt
  | store : (dtype : AlgDType) → (shape : TileShape) →
      MemAccess dtype shape → ComputeExpr dtype shape → MaskOpt dtype shape → ComputeStmt
  | atomicAdd : NumericDType dtype → (shape : TileShape) →
      MemAccess dtype shape → ComputeExpr dtype shape → MaskOpt dtype shape →
      (width : Option IntCheck := none) → ComputeStmt
  | atomicRMW : RMWOp → (dtype : AlgDType) → (shape : TileShape) →
      MemAccess dtype shape → ComputeExpr dtype shape →
      Option (ComputeExpr dtype shape) → MaskOpt dtype shape →
      Option RegName → ComputeStmt
  | effectMarker : (op : String) → ComputeStmt
  | forLoop : (idx : RegName) → (n : Nat) → (body : List ComputeStmt) → ComputeStmt
  | forRange : (idx : RegName) → (start stop step : Nat) → (body : List ComputeStmt) → ComputeStmt
  | forRangeDyn : (idx : RegName) → (start stop step : Op .nat []) →
      (body : List ComputeStmt) → ComputeStmt
  /-- Signed range; floating operations inside the body retain their precision. -/
  | forRangeInt : (idx : RegName) → (start stop : Op .int []) →
      (step : Op .nat []) → (body : List ComputeStmt) → ComputeStmt
  /-- A loop that runs while `cond` holds. -/
  | whileLoop : (cond : Op .bool []) → (body : List ComputeStmt) → ComputeStmt
  | ifThen : (cond : Op .bool []) → (body : List ComputeStmt) → ComputeStmt
  | ifThenElse : (cond : Op .bool []) →
      (thenBody elseBody : List ComputeStmt) → ComputeStmt

namespace ComputeStmt

mutual

def toAlgorithm? : ComputeStmt → Except EraseDTypeError Stmt
  | .alg st => Except.ok st
  | .assign dtype shape name e => do
      Except.ok (.assign dtype shape name (← e.toAlgorithm?))
  | .store dtype shape mem value mask => do
      Except.ok (.store dtype shape mem (← value.toAlgorithm?) mask)
  | .atomicAdd h shape mem value mask width => do
      Except.ok (.atomicAdd h shape mem (← value.toAlgorithm?) mask width)
  | .atomicRMW op dtype shape mem input extraInput mask dest => do
      let input' ← input.toAlgorithm?
      let extraInput' ←
        match extraInput with
        | none => Except.ok none
        | some extra => Except.ok (some (← extra.toAlgorithm?))
      Except.ok (.atomicRMW op dtype shape mem input' extraInput' mask dest)
  | .effectMarker op =>
      -- `tl.debug_barrier` is an intra-program memory fence. VeriTile's
      -- algorithm layer executes one program's statements **sequentially**,
      -- so the fence imposes no ordering beyond what the semantics already
      -- guarantee: it erases to a no-op statement. Every other effect
      -- marker (`tl.async_copy`, `tl.async_wait`, …) still requires an
      -- explicit effect projection before lowering.
      if op = "tl.debug_barrier" then
        Except.ok (.ifThen (Op.constBool Bool.false) [])
      else
        Except.error (.requiresEffectProjection op)
  | .forLoop idx n body => do
      Except.ok (.forLoop idx n (← listToAlgorithm? body))
  | .forRange idx start stop step body => do
      Except.ok (.forRange idx start stop step (← listToAlgorithm? body))
  | .forRangeDyn idx start stop step body => do
      Except.ok (.forRangeDyn idx start stop step (← listToAlgorithm? body))
  | .forRangeInt idx start stop step body => do
      Except.ok (.forRangeInt idx start stop step (← listToAlgorithm? body))
  | .whileLoop cond body => do
      Except.ok (.whileLoop cond (← listToAlgorithm? body))
  | .ifThen cond body => do
      Except.ok (.ifThen cond (← listToAlgorithm? body))
  | .ifThenElse cond thenBody elseBody => do
      Except.ok (.ifThenElse cond (← listToAlgorithm? thenBody) (← listToAlgorithm? elseBody))

def listToAlgorithm? : List ComputeStmt → Except EraseDTypeError (List Stmt)
  | [] => Except.ok []
  | st :: rest => do
      let st' ← toAlgorithm? st
      let rest' ← listToAlgorithm? rest
      Except.ok (st' :: rest')

end

@[simp] theorem toAlgorithm?_alg (st : Stmt) :
    ComputeStmt.toAlgorithm? (ComputeStmt.alg st) = Except.ok st := rfl

@[simp] theorem toAlgorithm?_assign_alg
    (dtype : AlgDType) (shape : TileShape) (name : RegName)
    (e : Op dtype shape) :
    ComputeStmt.toAlgorithm?
        (ComputeStmt.assign dtype shape name (ComputeExpr.alg e)) =
      Except.ok (Stmt.assign dtype shape name e) := rfl

@[simp] theorem toAlgorithm?_store_alg
    (dtype : AlgDType) (shape : TileShape)
    (mem : MemAccess dtype shape) (value : Op dtype shape) (mask : MaskOpt dtype shape) :
    ComputeStmt.toAlgorithm?
        (ComputeStmt.store dtype shape mem (ComputeExpr.alg value) mask) =
      Except.ok (Stmt.store dtype shape mem value mask) := rfl

@[simp] theorem toAlgorithm?_atomicAdd_alg
    {dtype : AlgDType} (h : NumericDType dtype) (shape : TileShape)
    (mem : MemAccess dtype shape) (value : Op dtype shape) (mask : MaskOpt dtype shape)
    (width : Option IntCheck) :
    ComputeStmt.toAlgorithm?
        (ComputeStmt.atomicAdd h shape mem (ComputeExpr.alg value) mask width) =
      Except.ok (Stmt.atomicAdd h shape mem value mask width) := rfl

@[simp] theorem toAlgorithm?_atomicRMW_alg
    (op : RMWOp) (dtype : AlgDType) (shape : TileShape)
    (mem : MemAccess dtype shape) (input : Op dtype shape)
    (extraInput : Option (Op dtype shape)) (mask : MaskOpt dtype shape)
    (dest : Option RegName) :
    ComputeStmt.toAlgorithm?
        (ComputeStmt.atomicRMW op dtype shape mem (ComputeExpr.alg input)
          (extraInput.map ComputeExpr.alg) mask dest) =
      Except.ok (Stmt.atomicRMW op dtype shape mem input extraInput mask dest) := by
  cases extraInput <;> rfl

/-- `tl.debug_barrier` erases to a no-op at the algorithm layer (see the
`effectMarker` case of `toAlgorithm?`). -/
@[simp] theorem toAlgorithm?_effectMarker_debug_barrier :
    ComputeStmt.toAlgorithm? (ComputeStmt.effectMarker "tl.debug_barrier") =
      Except.ok (Stmt.ifThen (Op.constBool Bool.false) []) := rfl

@[simp] theorem listToAlgorithm?_nil :
    ComputeStmt.listToAlgorithm? [] = Except.ok [] := rfl

@[simp] theorem listToAlgorithm?_cons_effectMarker_debug_barrier
    (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm? (ComputeStmt.effectMarker "tl.debug_barrier" :: rest) =
      match ComputeStmt.listToAlgorithm? rest with
      | Except.ok rest' => Except.ok (Stmt.ifThen (Op.constBool Bool.false) [] :: rest')
      | Except.error e => Except.error e := by
  change Except.bind (Except.ok (Stmt.ifThen (Op.constBool Bool.false) []))
      (fun st' => Except.bind (ComputeStmt.listToAlgorithm? rest)
        (fun rest' => Except.ok (st' :: rest'))) =
    match ComputeStmt.listToAlgorithm? rest with
    | Except.ok rest' => Except.ok (Stmt.ifThen (Op.constBool Bool.false) [] :: rest')
    | Except.error e => Except.error e
  cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_alg (st : Stmt) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm? (ComputeStmt.alg st :: rest) =
      match ComputeStmt.listToAlgorithm? rest with
      | Except.ok rest' => Except.ok (st :: rest')
      | Except.error e => Except.error e := by
  change Except.bind (Except.ok st)
      (fun st' => Except.bind (ComputeStmt.listToAlgorithm? rest)
        (fun rest' => Except.ok (st' :: rest'))) =
    match ComputeStmt.listToAlgorithm? rest with
    | Except.ok rest' => Except.ok (st :: rest')
    | Except.error e => Except.error e
  cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_assign_alg
    (dtype : AlgDType) (shape : TileShape) (name : RegName)
    (e : Op dtype shape) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.assign dtype shape name (ComputeExpr.alg e) :: rest) =
      match ComputeStmt.listToAlgorithm? rest with
      | Except.ok rest' => Except.ok (Stmt.assign dtype shape name e :: rest')
      | Except.error e => Except.error e := by
  change Except.bind (Except.ok (Stmt.assign dtype shape name e))
      (fun st' => Except.bind (ComputeStmt.listToAlgorithm? rest)
        (fun rest' => Except.ok (st' :: rest'))) =
    match ComputeStmt.listToAlgorithm? rest with
    | Except.ok rest' => Except.ok (Stmt.assign dtype shape name e :: rest')
    | Except.error e => Except.error e
  cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_assign_compute
    (dtype : AlgDType) (shape : TileShape) (name : RegName)
    (e : ComputeExpr dtype shape) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.assign dtype shape name e :: rest) =
      match e.toAlgorithm?, ComputeStmt.listToAlgorithm? rest with
      | Except.ok e', Except.ok rest' => Except.ok (Stmt.assign dtype shape name e' :: rest')
      | Except.error err, _ => Except.error err
      | _, Except.error err => Except.error err := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases e.toAlgorithm? <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_store_alg
    (dtype : AlgDType) (shape : TileShape)
    (mem : MemAccess dtype shape) (value : Op dtype shape) (mask : MaskOpt dtype shape)
    (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.store dtype shape mem (ComputeExpr.alg value) mask :: rest) =
      match ComputeStmt.listToAlgorithm? rest with
      | Except.ok rest' => Except.ok (Stmt.store dtype shape mem value mask :: rest')
      | Except.error e => Except.error e := by
  change Except.bind (Except.ok (Stmt.store dtype shape mem value mask))
      (fun st' => Except.bind (ComputeStmt.listToAlgorithm? rest)
        (fun rest' => Except.ok (st' :: rest'))) =
    match ComputeStmt.listToAlgorithm? rest with
    | Except.ok rest' => Except.ok (Stmt.store dtype shape mem value mask :: rest')
    | Except.error e => Except.error e
  cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_store_compute
    (dtype : AlgDType) (shape : TileShape)
    (mem : MemAccess dtype shape) (value : ComputeExpr dtype shape)
    (mask : MaskOpt dtype shape) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.store dtype shape mem value mask :: rest) =
      match value.toAlgorithm?, ComputeStmt.listToAlgorithm? rest with
      | Except.ok value', Except.ok rest' =>
          Except.ok (Stmt.store dtype shape mem value' mask :: rest')
      | Except.error err, _ => Except.error err
      | _, Except.error err => Except.error err := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases value.toAlgorithm? <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_atomicAdd_alg
    {dtype : AlgDType} (h : NumericDType dtype) (shape : TileShape)
    (mem : MemAccess dtype shape) (value : Op dtype shape) (mask : MaskOpt dtype shape)
    (width : Option IntCheck) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.atomicAdd h shape mem (ComputeExpr.alg value) mask width :: rest) =
      match ComputeStmt.listToAlgorithm? rest with
      | Except.ok rest' => Except.ok (Stmt.atomicAdd h shape mem value mask width :: rest')
      | Except.error e => Except.error e := by
  change Except.bind (Except.ok (Stmt.atomicAdd h shape mem value mask width))
      (fun st' => Except.bind (ComputeStmt.listToAlgorithm? rest)
        (fun rest' => Except.ok (st' :: rest'))) =
    match ComputeStmt.listToAlgorithm? rest with
    | Except.ok rest' => Except.ok (Stmt.atomicAdd h shape mem value mask width :: rest')
    | Except.error e => Except.error e
  cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_atomicAdd_compute
    {dtype : AlgDType} (h : NumericDType dtype) (shape : TileShape)
    (mem : MemAccess dtype shape) (value : ComputeExpr dtype shape)
    (mask : MaskOpt dtype shape) (width : Option IntCheck) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.atomicAdd h shape mem value mask width :: rest) =
      match value.toAlgorithm?, ComputeStmt.listToAlgorithm? rest with
      | Except.ok value', Except.ok rest' =>
          Except.ok (Stmt.atomicAdd h shape mem value' mask width :: rest')
      | Except.error err, _ => Except.error err
      | _, Except.error err => Except.error err := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases value.toAlgorithm? <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_atomicRMW_alg
    (op : RMWOp) (dtype : AlgDType) (shape : TileShape)
    (mem : MemAccess dtype shape) (input : Op dtype shape)
    (extraInput : Option (Op dtype shape)) (mask : MaskOpt dtype shape)
    (dest : Option RegName) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.atomicRMW op dtype shape mem (ComputeExpr.alg input)
          (extraInput.map ComputeExpr.alg) mask dest :: rest) =
      match ComputeStmt.listToAlgorithm? rest with
      | Except.ok rest' =>
          Except.ok (Stmt.atomicRMW op dtype shape mem input extraInput mask dest :: rest')
      | Except.error e => Except.error e := by
  cases extraInput <;>
    change Except.bind
      (Except.ok (Stmt.atomicRMW op dtype shape mem input _ mask dest))
      (fun st' => Except.bind (ComputeStmt.listToAlgorithm? rest)
        (fun rest' => Except.ok (st' :: rest'))) =
        match ComputeStmt.listToAlgorithm? rest with
        | Except.ok rest' =>
            Except.ok (Stmt.atomicRMW op dtype shape mem input _ mask dest :: rest')
        | Except.error e => Except.error e
    <;> cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_atomicRMW_compute
    (op : RMWOp) (dtype : AlgDType) (shape : TileShape)
    (mem : MemAccess dtype shape) (input : ComputeExpr dtype shape)
    (mask : MaskOpt dtype shape) (dest : Option RegName) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.atomicRMW op dtype shape mem input none mask dest :: rest) =
      match input.toAlgorithm?, ComputeStmt.listToAlgorithm? rest with
      | Except.ok input', Except.ok rest' =>
          Except.ok (Stmt.atomicRMW op dtype shape mem input' none mask dest :: rest')
      | Except.error err, _ => Except.error err
      | _, Except.error err => Except.error err := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases input.toAlgorithm? <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_atomicRMW_compute_extra
    (op : RMWOp) (dtype : AlgDType) (shape : TileShape)
    (mem : MemAccess dtype shape) (input extra : ComputeExpr dtype shape)
    (mask : MaskOpt dtype shape) (dest : Option RegName) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.atomicRMW op dtype shape mem input (some extra) mask dest :: rest) =
      match input.toAlgorithm?, extra.toAlgorithm?, ComputeStmt.listToAlgorithm? rest with
      | Except.ok input', Except.ok extra', Except.ok rest' =>
          Except.ok (Stmt.atomicRMW op dtype shape mem input' (some extra') mask dest :: rest')
      | Except.error err, _, _ => Except.error err
      | _, Except.error err, _ => Except.error err
      | _, _, Except.error err => Except.error err := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases input.toAlgorithm? <;> cases extra.toAlgorithm? <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_ifThen
    (cond : Op .bool []) (body : List ComputeStmt) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm? (ComputeStmt.ifThen cond body :: rest) =
      match ComputeStmt.listToAlgorithm? body, ComputeStmt.listToAlgorithm? rest with
      | Except.ok body', Except.ok rest' => Except.ok (Stmt.ifThen cond body' :: rest')
      | Except.error e, _ => Except.error e
      | _, Except.error e => Except.error e := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases ComputeStmt.listToAlgorithm? body <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_forRangeDyn
    (idx : RegName) (start stop step : Op .nat [])
    (body : List ComputeStmt) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.forRangeDyn idx start stop step body :: rest) =
      match ComputeStmt.listToAlgorithm? body, ComputeStmt.listToAlgorithm? rest with
      | Except.ok body', Except.ok rest' =>
          Except.ok (Stmt.forRangeDyn idx start stop step body' :: rest')
      | Except.error e, _ => Except.error e
      | _, Except.error e => Except.error e := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases ComputeStmt.listToAlgorithm? body <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_ifThenElse
    (cond : Op .bool []) (thenBody elseBody : List ComputeStmt)
    (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm? (ComputeStmt.ifThenElse cond thenBody elseBody :: rest) =
      match ComputeStmt.listToAlgorithm? thenBody,
            ComputeStmt.listToAlgorithm? elseBody,
            ComputeStmt.listToAlgorithm? rest with
      | Except.ok thenBody', Except.ok elseBody', Except.ok rest' =>
          Except.ok (Stmt.ifThenElse cond thenBody' elseBody' :: rest')
      | Except.error e, _, _ => Except.error e
      | _, Except.error e, _ => Except.error e
      | _, _, Except.error e => Except.error e := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases ComputeStmt.listToAlgorithm? thenBody <;>
      cases ComputeStmt.listToAlgorithm? elseBody <;>
      cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_forLoop
    (idx : RegName) (n : Nat) (body : List ComputeStmt) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm? (ComputeStmt.forLoop idx n body :: rest) =
      match ComputeStmt.listToAlgorithm? body, ComputeStmt.listToAlgorithm? rest with
      | Except.ok body', Except.ok rest' => Except.ok (Stmt.forLoop idx n body' :: rest')
      | Except.error e, _ => Except.error e
      | _, Except.error e => Except.error e := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases ComputeStmt.listToAlgorithm? body <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_cons_forRange
    (idx : RegName) (start stop step : Nat)
    (body : List ComputeStmt) (rest : List ComputeStmt) :
    ComputeStmt.listToAlgorithm?
        (ComputeStmt.forRange idx start stop step body :: rest) =
      match ComputeStmt.listToAlgorithm? body, ComputeStmt.listToAlgorithm? rest with
      | Except.ok body', Except.ok rest' =>
          Except.ok (Stmt.forRange idx start stop step body' :: rest')
      | Except.error e, _ => Except.error e
      | _, Except.error e => Except.error e := by
  simp only [ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?]
  cases ComputeStmt.listToAlgorithm? body <;>
    cases ComputeStmt.listToAlgorithm? rest <;> rfl

@[simp] theorem listToAlgorithm?_append :
    ∀ xs ys : List ComputeStmt,
      ComputeStmt.listToAlgorithm? (xs ++ ys) =
        match ComputeStmt.listToAlgorithm? xs, ComputeStmt.listToAlgorithm? ys with
        | Except.ok xs', Except.ok ys' => Except.ok (xs' ++ ys')
        | Except.error e, _ => Except.error e
        | _, Except.error e => Except.error e
  | [], ys => by
      cases hys : ComputeStmt.listToAlgorithm? ys <;> simp [hys]
  | x :: xs, ys => by
      cases hx : ComputeStmt.toAlgorithm? x <;> simp [ComputeStmt.listToAlgorithm?, hx]
      · rfl
      · rw [listToAlgorithm?_append xs ys]
        cases ComputeStmt.listToAlgorithm? xs <;>
          cases ComputeStmt.listToAlgorithm? ys <;> rfl

@[simp] theorem listToAlgorithm?_map_alg :
    ∀ body : List Stmt,
      ComputeStmt.listToAlgorithm? (body.map ComputeStmt.alg) = Except.ok body
  | [] => rfl
  | st :: rest => by
      change (do
          let st' ← ComputeStmt.toAlgorithm? (ComputeStmt.alg st)
          let rest' ← ComputeStmt.listToAlgorithm? (rest.map ComputeStmt.alg)
          Except.ok (st' :: rest')) = Except.ok (st :: rest)
      rw [toAlgorithm?_alg, listToAlgorithm?_map_alg rest]
      rfl

end ComputeStmt

/--
Compute-facing kernel surface.

Pure algorithm statements are represented as `ComputeStmt.alg`; compute-only
statements use the other `ComputeStmt` constructors. Every kernel projects
through the same `ComputeStmt.listToAlgorithm?` traversal.
-/
inductive ComputeKernel where
  | mk : (inputs outputs : List RegionName) → (body : List ComputeStmt) → ComputeKernel
  deriving Inhabited

namespace ComputeKernel

/-- Build a compute-facing kernel from an already-constructed algorithm body. -/
def fromKernelBody (inputs outputs : List RegionName) (body : List Stmt) : ComputeKernel :=
  ComputeKernel.mk inputs outputs (body.map ComputeStmt.alg)

/-- The kernel with a stated ordered interface, for regions the body does not
access or an order other than the order of its accesses. A Triton body has no
such declaration, so it stands outside:
`ComputeKernel.withPorts [X] [Y] <| triton (X : *fp32, Y : *fp32) { … }`. -/
@[reducible] def withPorts (inputs outputs : List RegionName) : ComputeKernel → ComputeKernel
  | .mk _ _ body => .mk inputs outputs body

/-- Fallible projection from the compute-facing kernel surface to the algorithm
kernel surface. -/
def toAlgorithm? : ComputeKernel → Except EraseDTypeError AlgKernel
  | .mk inputs outputs body => do
      Except.ok (Kernel.mk inputs outputs (← ComputeStmt.listToAlgorithm? body))

@[simp] theorem toAlgorithm?_mk
    (inputs outputs : List RegionName) (body : List ComputeStmt) :
    (ComputeKernel.mk inputs outputs body).toAlgorithm? =
      match ComputeStmt.listToAlgorithm? body with
      | Except.ok body' => Except.ok (Kernel.mk inputs outputs body')
      | Except.error e => Except.error e := by
  change Except.bind (ComputeStmt.listToAlgorithm? body)
      (fun body' => Except.ok (Kernel.mk inputs outputs body')) =
    match ComputeStmt.listToAlgorithm? body with
    | Except.ok body' => Except.ok (Kernel.mk inputs outputs body')
    | Except.error e => Except.error e
  cases ComputeStmt.listToAlgorithm? body <;> rfl

@[simp] theorem toAlgorithm?_mk_map_alg
    (inputs outputs : List RegionName) (body : List Stmt) :
    (ComputeKernel.mk inputs outputs (body.map ComputeStmt.alg)).toAlgorithm? =
      Except.ok (Kernel.mk inputs outputs body) := by
  change (do
      let body' ← ComputeStmt.listToAlgorithm? (body.map ComputeStmt.alg)
      Except.ok (Kernel.mk inputs outputs body')) =
    Except.ok (Kernel.mk inputs outputs body)
  rw [ComputeStmt.listToAlgorithm?_map_alg]
  rfl

@[simp] theorem toAlgorithm?_fromKernelBody
    (inputs outputs : List RegionName) (body : List Stmt) :
    (ComputeKernel.fromKernelBody inputs outputs body).toAlgorithm? =
      Except.ok (Kernel.mk inputs outputs body) := by
  simp [ComputeKernel.fromKernelBody]

/-- The Algorithm kernel of a source that has no Algorithm projection. Its one
statement requires `False`, so it has no execution in any state: a source with
an operation the Algorithm layer cannot express is not the empty program. -/
def unprojectable : AlgKernel :=
  { inputs := [], outputs := []
    body := [.assign .int [] "__no_algorithm_projection__"
      (.intRequire (.constBool Bool.false) (.constInt 0))] }

/--
Legacy coercion used by existing examples whose definitions are still annotated
as `Kernel`. New proof-facing code should use `ComputeKernel.toAlgorithm?` or
`ComputeKernel.ComputeCorrect` so failed compute projection is explicit.
-/
def toAlgKernel (ck : ComputeKernel) : AlgKernel :=
  match ck.toAlgorithm? with
  | Except.ok k => k
  | Except.error _ => unprojectable


@[simp] theorem toAlgKernel_mk
    (inputs outputs : List RegionName) (body : List ComputeStmt) :
    (ComputeKernel.mk inputs outputs body).toAlgKernel =
      match ComputeStmt.listToAlgorithm? body with
      | Except.ok body' => Kernel.mk inputs outputs body'
      | Except.error _ => unprojectable := by
  change
    (match Except.bind (ComputeStmt.listToAlgorithm? body)
        (fun body' => Except.ok (Kernel.mk inputs outputs body')) with
      | Except.ok k => k
      | Except.error _ => unprojectable) =
    match ComputeStmt.listToAlgorithm? body with
    | Except.ok body' => Kernel.mk inputs outputs body'
    | Except.error _ => unprojectable
  cases ComputeStmt.listToAlgorithm? body <;> rfl

@[simp] theorem toAlgKernel_mk_map_alg
    (inputs outputs : List RegionName) (body : List Stmt) :
    (ComputeKernel.mk inputs outputs (body.map ComputeStmt.alg)).toAlgKernel =
      Kernel.mk inputs outputs body := by
  simp [toAlgKernel]

@[simp] theorem toAlgKernel_fromKernelBody
    (inputs outputs : List RegionName) (body : List Stmt) :
    (ComputeKernel.fromKernelBody inputs outputs body).toAlgKernel =
      Kernel.mk inputs outputs body := by
  simp [ComputeKernel.fromKernelBody]

instance : Coe ComputeKernel AlgKernel where
  coe := toAlgKernel

/-- Projected algorithm inputs for compatibility with existing proof scripts. -/
abbrev inputs (ck : ComputeKernel) : List RegionName :=
  ck.toAlgKernel.inputs

/-- Projected algorithm outputs for compatibility with existing proof scripts. -/
abbrev outputs (ck : ComputeKernel) : List RegionName :=
  ck.toAlgKernel.outputs

/-- Projected algorithm body for compatibility with existing proof scripts. -/
abbrev body (ck : ComputeKernel) : List Stmt :=
  ck.toAlgKernel.body

@[simp] theorem body_mk
    (inputs outputs : List RegionName) (body : List ComputeStmt) :
    (ComputeKernel.mk inputs outputs body).body =
      match ComputeStmt.listToAlgorithm? body with
      | Except.ok body' => body'
      | Except.error _ => unprojectable.body := by
  cases h : ComputeStmt.listToAlgorithm? body <;>
    simp [ComputeKernel.body, h]

@[simp] theorem body_mk_map_alg
    (inputs outputs : List RegionName) (body : List Stmt) :
    (ComputeKernel.mk inputs outputs (body.map ComputeStmt.alg)).body = body := by
  simp [ComputeKernel.body]

@[simp] theorem body_fromKernelBody
    (inputs outputs : List RegionName) (body : List Stmt) :
    (ComputeKernel.fromKernelBody inputs outputs body).body = body := by
  simp [ComputeKernel.fromKernelBody]

@[simp] theorem toAlgKernel_body_mk_map_alg
    (inputs outputs : List RegionName) (body : List Stmt) :
    (ComputeKernel.mk inputs outputs (body.map ComputeStmt.alg)).toAlgKernel.body =
      body := by
  exact body_mk_map_alg inputs outputs body

/-! ### n-ary pipeline concatenation (#447 Phase C.5)

`seq` is `fromKernelBody`'s n-ary sibling: it concatenates the (projected)
bodies of the stage kernels into one kernel, with explicitly given port
lists. It is a purely *syntactic* combinator — concatenation lets register
bindings flow across the stage seams, which no real multi-launch execution
allows. The honest per-launch semantics (`execPipelineR`, registers reset
between launches) and the bridge discharging the register-leakage gap live
in `VeriTile.Triton.Float.Pipeline`. -/

/-- The original compute statements, before fallible algorithm projection. -/
def surfaceBody : ComputeKernel → List ComputeStmt
  | .mk _ _ body => body

/-- Concatenate the original compute-stage bodies. Unsupported effects remain
in the result, so its checked projection fails rather than dropping a stage. -/
def seq (inputs outputs : List RegionName) (ks : List ComputeKernel) : ComputeKernel :=
  .mk inputs outputs (ks.flatMap surfaceBody)

private theorem project_surfaceBody (k : ComputeKernel)
    (hk : k.toAlgorithm? = Except.ok k.toAlgKernel) :
    ComputeStmt.listToAlgorithm? k.surfaceBody = Except.ok k.body := by
  cases k with
  | mk inputs outputs body =>
    cases hb : ComputeStmt.listToAlgorithm? body <;>
      simp_all [surfaceBody, ComputeKernel.body, toAlgKernel]

private theorem project_stage_bodies (ks : List ComputeKernel)
    (hks : ∀ k ∈ ks, k.toAlgorithm? = Except.ok k.toAlgKernel) :
    ComputeStmt.listToAlgorithm? (ks.flatMap surfaceBody) =
      Except.ok (ks.flatMap ComputeKernel.body) := by
  induction ks with
  | nil => rfl
  | cons k ks ih =>
    simp only [List.flatMap_cons, ComputeStmt.listToAlgorithm?_append,
      project_surfaceBody k (hks k List.mem_cons_self),
      ih (fun k hk => hks k (List.mem_cons_of_mem _ hk))]

@[simp] theorem toAlgorithm?_seq
    (inputs outputs : List RegionName) (ks : List ComputeKernel)
    (hks : ∀ k ∈ ks, k.toAlgorithm? = Except.ok k.toAlgKernel) :
    (ComputeKernel.seq inputs outputs ks).toAlgorithm? =
      Except.ok (Kernel.mk inputs outputs (ks.flatMap ComputeKernel.body)) := by
  simp [ComputeKernel.seq, project_stage_bodies ks hks]

@[simp] theorem toAlgKernel_seq
    (inputs outputs : List RegionName) (ks : List ComputeKernel)
    (hks : ∀ k ∈ ks, k.toAlgorithm? = Except.ok k.toAlgKernel) :
    (ComputeKernel.seq inputs outputs ks).toAlgKernel =
      Kernel.mk inputs outputs (ks.flatMap ComputeKernel.body) := by
  simp only [toAlgKernel, toAlgorithm?_seq inputs outputs ks hks]

@[simp] theorem body_seq
    (inputs outputs : List RegionName) (ks : List ComputeKernel)
    (hks : ∀ k ∈ ks, k.toAlgorithm? = Except.ok k.toAlgKernel) :
    (ComputeKernel.seq inputs outputs ks).body = ks.flatMap ComputeKernel.body := by
  simp only [ComputeKernel.body, toAlgKernel_seq inputs outputs ks hks]

end ComputeKernel

end VeriTile.Triton
