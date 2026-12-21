---
title: "DType Erasure and Compute Kernel Surface"
---

VeriTile uses two kernel layers:

- `Kernel` / `Op` is the algorithm layer. It carries mathematical dtypes:
  `.real`, `.fp32`, `.fp16`, `.bf16`, `.int`, `.nat`, `.bool`, pointer, and
  block-pointer channels.
- `ComputeKernel` is the compute-facing DSL surface. The `triton { ... }`
  macro always produces a `ComputeKernel`.

The DSL has a single compute-facing surface. Every kernel is emitted as
`ComputeKernel.mk inputs outputs body`, where `body` is a list of
`ComputeStmt`s. Pure algorithm statements are represented as `ComputeStmt.alg`
entries; compute-facing syntax uses the other `ComputeStmt` constructors.

## Algorithm Projection

`ComputeKernel.toAlgorithm?` is the public projection from the compute surface
to the algorithm layer:

```lean
ComputeKernel.toAlgorithm? : ComputeKernel -> Except EraseDTypeError AlgKernel
```

Projection recursively lowers each `ComputeStmt` / `ComputeExpr`;
`ComputeStmt.alg` passes through unchanged. Compute-only features that cannot
be projected must fail this projection instead of inventing fake algorithm
meanings.

`ComputeKernel.ComputeCorrect` is the public proof surface and hides the
`Except` plumbing. By default it only requires the projected algorithm proof:

```lean
ComputeKernel.ComputeCorrect ck post (gap := .ignore) :=
  True ∧
    match ck.toAlgorithm? with
    | Except.ok ak => Kernel.Correct_without_Rounding ak post
    | Except.error _ => False
```

When a theorem should record an externally validated compute-to-algorithm
gap, use a required gap contract:

```lean
ComputeKernel.ComputeCorrect ck post (gap := .require contract) :=
  ExternalChecked contract ∧
    match ck.toAlgorithm? with
    | Except.ok ak => Kernel.Correct_without_Rounding ak post
    | Except.error _ => False
```

`ComputeKernel.ComputeRefine` is the corresponding two-kernel surface with the
same optional `GapPolicy`. Internal helper lemmas may still use
`Kernel.Correct_without_Rounding` / `Kernel.Refine` when they are specifically about projected
algorithm kernels.

The transition lemmas are:

```lean
ComputeKernel.computeCorrect_of_toAlgorithm_eq :
  ck.toAlgorithm? = Except.ok ak ->
  Kernel.Correct_without_Rounding ak post ->
  ComputeKernel.ComputeCorrect ck post

ComputeKernel.computeRefine_of_toAlgorithm_eq :
  lhs.toAlgorithm? = Except.ok lhsAlg ->
  rhs.toAlgorithm? = Except.ok rhsAlg ->
  Kernel.Refine lhsAlg rhsAlg rel ->
  ComputeKernel.ComputeRefine lhs rhs rel
```

This keeps projected algorithm proofs reusable while making projection success
explicit.

## DType-Preserving Compute Forms

The DSL keeps concrete Triton dtype facts in the compute-facing term whenever
the current model has a projectable representation for them. The surrounding
`EOut` carries two views:

- `term`: the projected algorithm-side `Op`.
- `computeTerm`: the compute-facing `ComputeExpr` used by `ComputeKernel`.

For fp32 forms that are projectable today, the compute view preserves the fp32
tag while the algorithm view uses `.real`:

- `tl.zeros([N], dtype=tl.float32)` and
  `tl.full([N], value, dtype=tl.float32)` emit `ComputeOp.full` tagged fp32.
- `tl.load(ptr)` from a region declared `tl.float32` emits `ComputeOp.load .fp32 ...` and
  projects to `Op.load .real ...`.
- `tl.cast(e, tl.float32)` and `(e).to(tl.float32)` emit a fp32 compute
  annotation over the projected real cast.
- Local variables assigned from these forms remember their fp32 compute dtype,
  so later identifier references can rehydrate a compute expression.
- Arithmetic over these fp32-annotated values propagates the fp32 annotation
  through the compute surface while leaving the mathematical operation in the
  projected algorithm term.

This is intentionally not a full Triton dtype-promotion table. The current
Lean model tracks the fp32 accumulator/typed-load cases needed by the
formalized kernels and projects them to Real for proofs. Wider promotion
semantics, fp16/bf16 rounding behavior, integer-width overflow, and hardware
dot accumulator precision remain compute-layer gap contracts unless modeled by
future `ComputeOp` constructors.

A definition-unfolding lemma is provided for the projection:

```lean
ComputeKernel.eval_eq_exec_of_toAlgorithm? :
  ck.toAlgorithm? = Except.ok ak ->
  ∀ s, ck.eval s = exec ak s
```

This is **not** a soundness theorem. `ComputeKernel.eval` is *defined* as
`match ck.toAlgorithm? with | Except.ok ak => exec ak s | Except.error _ => none`,
so the lemma above is the definition unfolded for the success case. It is a
convenience for `simp` chains, not a claim about compute-vs-algorithm
semantics.

**By design: there is no internal Lean theorem connecting bit-level compute
execution to algorithm execution.** `ComputeKernel.ComputeCorrect` is a
statement about the projected algorithm kernel plus an optional external gap
obligation. The formal compute-to-algorithm bridge is
`ComputeKernel.toAlgorithm?` / `eraseDType`: it maps compute-facing syntax to
the Real / Int / Nat algorithm layer where Lean proofs run. Numeric
compute-layer behavior — IEEE rounding, NaN propagation, denormals,
hardware-dot precision, fast-math, etc. — is validated empirically through the
external gap checker (see PLAN.md "Verification architecture" and #1), not
through a Lean theorem.

Users reading a `ComputeCorrect` Lean certificate should interpret it as: "the
projected algorithm structure (over Real / Int / Nat) is Lean-proved correct."
If the theorem uses `gap := .require contract`, it also records the trusted
external validation token for the named compute-to-algorithm gap contract.

## Naming

Two `eraseDType` families exist by design:

- algorithm-layer `Op.eraseDType` / `Kernel.eraseDType` collapses algorithm
  dtype tags such as `.fp32 -> .real`.
- compute-layer `ComputeKernel.toAlgorithm?` projects a compute-facing kernel
  into the algorithm layer and may fail once compute-only operations exist.

`FloatDType.eraseFloat` is intentionally still named `eraseFloat`; it is a
float-only witness operation, not the global dtype-erasure API.

## Integer Width Spellings

Ordinary algorithm arithmetic uses mathematical integer carriers:

- `tl.int8`, `tl.int16`, `tl.int32`, `tl.int64` map to `.int`
- `tl.uint8`, `tl.uint16`, `tl.uint32`, `tl.uint64` map to `.nat`

No algorithm-layer wraparound, overflow, signed-width, or bit-vector payload
semantics are implied by those spellings.

Explicit casts have separate expressions: `Op.intToUnsigned` preserves low
unsigned bits, and `Op.intToSigned` reinterprets those bits as a signed value.
The DSL's supported signed i64-to-i32 cast uses the latter; negative and
out-of-range inputs are covered by the `BitVec.ofInt` evaluator theorems in
`VeriTile/Triton/Float/SignedCast.lean`. Bool-to-i32 lowers to `Op.boolToInt`
and yields 0/1. These derived expressions survive dtype erasure; they do not
add wraparound to unrelated integer arithmetic or establish native refinement.

## Random primitive boundary

`Op.rand cfg seed offsets` retains `cfg` and recursively erases its two
operands. Erasure preserves its deterministic Philox generator and both
intrinsic binary32 rounding stages. The algorithm result is the exact real
projection of that finite binary32 result, not an unrounded uniform formula.
`evalOpR` uses the same canonical random value independently of its ambient
`R`; surrounding arithmetic and explicit casts retain their usual semantics.
Structural evaluation constructs the generator's actual result bits through
the existing `fp32Bits` interpretation, without an additional RNG callback.

The seed and every offset must fit their explicit int32/int64/uint32/uint64
source profiles. These profiles and range checks survive erasure; the seed
check also runs for empty offset tiles. A source profile does not discharge
overflow of preceding index arithmetic, compiler admission, source translation
or whole-kernel IO/FP proof obligations. This is a deterministic intrinsic,
with no assertion about probability distributions or mutable RNG state.

## Bitcast Policy

A bitcast (`tl.cast(x, dtype, bitcast=True)` or `x.to(dtype, bitcast=True)`,
lowered through the DSL's internal `tl.bitcast` form) is compute-only. It must not be modeled as numeric `tl.cast`, and
it must not become an `AlgOp.bitcast`.

The DSL accepts 32-bit payload reinterpretation among `tl.uint32`, `tl.int32`,
and `tl.float32`. Constant uint32 bit patterns are algorithm-projectable when
the destination can be represented in the mathematical algorithm layer:
`tl.uint32` projects to `.nat`, `tl.int32` projects to `.int`, and `tl.float32`
projects to `.real` when the bits decode to a finite binary32 value, including
signed zeros and subnormals. Both signed zeros project to real zero; the
compute payloads retain their distinct bits. Runtime bitcasts are represented in `ComputeOp.bitcast`, but
`ComputeKernel.toAlgorithm?` returns `Except.error` for them.

### Two views of the same bitcast

The macro emits two parallel terms for one accepted constant `tl.bitcast`:

- **Algorithm view** (`EOut.term`): `Op.const ((Float32Bits.decodeRat
  { bits := BitVec.ofNat 32 <bits> }).get (by decide) : ℝ)`. This is the
  projected algorithm-side term.
- **Compute view** (`EOut.computeTerm`): `ComputeExpr.compute (ComputeOp.bitcast
  ComputeDType.uint32 <dst> rfl (ComputeOp.const ⟨BitVec.ofNat 32 <bits>⟩))`.
  This is what the surrounding kernel uses when it routes to
  `ComputeKernel.mk inputs outputs body`.

The algorithm view and constant-bitcast projection use `Float32Bits.decodeRat`
as their authoritative decoder; the macro does not re-implement decoding in
`MacroM`. The separate software-value decoder agrees on every 32-bit payload,
as proved by `FP.DecoderCompatibility.equals_software_decoder` in
[`DecoderCompatibility.lean`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Float/DecoderCompatibility.lean).
The algorithm view's `Option.get (by decide)`
elaborates the decoder on the concrete `BitVec 32` literal at typechecking
time.

### Macro-time admissibility

`tl.bitcast` accepts only modeled 32-bit payload destinations at macro
expansion time:

- `dst ∉ {tl.uint32, tl.int32, tl.float32}` → `Macro.throwError`.
- numeric literal source must fit `uint32` (`bits < 2^32`).
- literal `dst = tl.float32` with exponent field
  `(bits / 2^23) % 256 = 255` projects to `+inf`, `-inf` or NaN (without
  sign or payload). Exponent-zero patterns project to
  their exact signed fraction divided by `2^149`, including zero.
- non-literal sources are accepted as runtime `ComputeOp.bitcast`; projection
  to the algorithm layer fails with `Except.error (.requiresComputeSemantics
  "runtime bitcast")`.

Any `tl.float32` literal that survives all of the above is a finite
binary32 pattern. For such bits, `Float32Bits.decodeRat` is `some _` by
construction. The `Option.get (by decide)` in the emitted algorithm-side
`Op.const` is therefore a *defense-in-depth* assertion: if the macro-time
admissibility check ever regresses, elaboration fails loudly here rather than
silently substituting a placeholder constant. Runtime bitcasts have no
algorithm fallback constant.

The finite extension preserves every previous nonzero-exponent result.
Binary64 constant projection retains its separate finite-normal domain.
[`Float32FiniteDecode.lean`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/tests/lean/Float32FiniteDecode.lean) checks
the actual scalar and vector DSL paths, including arbitrary vector lengths
and the infinity and NaN patterns.

### Representative theorem

```lean
ComputeOp.oneBitcast_toAlgorithm :
  ComputeOp.constOpToAlgorithm? ComputeOp.oneBitcast = Except.ok (Op.const 1)

ComputeOp.minusOneBitcast_toAlgorithm :
  ComputeOp.constOpToAlgorithm? ComputeOp.minusOneBitcast =
    Except.ok (Op.constInt (-1))
```

Algorithm proofs that do not inspect bitcast values continue to work unchanged;
proofs that inspect a specific decoded value reduce through
`Float32Bits.decodeRat` (e.g., `decide` / `native_decide`).

### Out of scope here

Runtime bitcast is now expressible, but remains compute-only:

- ComputeOp's representation must remain faithful enough that the testing
  pipeline can lift `ComputeKernel` back to Triton source (this is the bridge to
  compute-layer numeric behavior — there is no Lean-internal IEEE soundness
  theorem covering runtime compute behavior);
- unsupported runtime cases make `ComputeKernel.toAlgorithm?` return
  `Except.error`, so `ProjectedCorrect` / `ComputeCorrect` cannot be claimed
  for them in Lean;
- the `Except.error` branch must not be inlined into algorithm-side `Op` terms
  with a fallback constant.
