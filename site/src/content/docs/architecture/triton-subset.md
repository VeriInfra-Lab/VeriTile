---
title: "Supported Triton Subset and Semantic Gaps"
---

This document records the Triton-like surface syntax currently embedded in
Lean by VeriTile, the semantic model behind it, and the gaps that are not yet
modeled. It is an artifact-facing contract: if a kernel uses syntax outside
this subset, either the DSL rejects it or the proof is not claiming Triton
semantic fidelity for that feature.

## Reference Triton version

The source language follows **Triton 3.7.1**
(`experiments/floating_point/triton-reference.txt`). Where this document says
"as in Triton", the claim was checked by compiling source with that release
for an NVIDIA target; the scripts and their recorded output are in
`experiments/floating_point/triton_source_facts/` and
`experiments/floating_point/narrow_float_lowering/`, and they refuse to run on
another release. The checks compare result types, accepted and rejected
source, and emitted PTX. No kernel was executed on a GPU, and other Triton
releases may differ.

### Triton 3.7.1 default compilation settings (NVIDIA CUDA)

These are Triton's own defaults for the NVIDIA CUDA backend, read from the
3.7.1 source. They describe what Triton does when nothing overrides them; they
are not VeriTile's verification premises, which are listed separately below.

| Setting | Default | Source (v3.7.1) |
|---|---|---|
| `num_warps` | 4 | [`CUDAOptions.num_warps`](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/backend/compiler.py#L107) |
| `enable_fp_fusion` | `True` | [`CUDAOptions.enable_fp_fusion`](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/backend/compiler.py#L117), [`knobs.language.default_fp_fusion`](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/backend/compiler.py#L201-L202) |
| fp32 × fp32 `tl.dot` `input_precision` | `"tf32"` | [`CUDAOptions.default_dot_input_precision`](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/backend/compiler.py#L123), [`tl.dot`](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/language/core.py#L2058-L2061) |
| floating `tl.dot` output type | fp32, unless another applicable `out_dtype` is given | [`tl.dot(..., out_dtype=float32)`](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/language/core.py#L2028), [`semantic.dot`](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/language/semantic.py#L1545-L1555) |

Conditions:

- **Explicit arguments win.** `num_warps=` and `enable_fp_fusion=` passed at
  launch or compile time replace the defaults, and an `input_precision=` (or the
  deprecated `allow_tf32=`) on a `tl.dot` replaces its default.
- **Environment variables.** [`TRITON_F32_DEFAULT`](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/knobs.py#L484)
  replaces the default dot input precision for every `tl.dot` without an
  explicit choice. [`TRITON_DEFAULT_FP_FUSION`](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/knobs.py#L485)
  sets `enable_fp_fusion` when the option is not given explicitly.
- **Autotuning.** A `triton.autotune` configuration sets `num_warps`,
  `num_stages` and the block sizes of the variant that is launched, so a tuned
  kernel's layout is the selected configuration's, not the default.
- **Target device.** `input_precision` only applies to fp32 × fp32 and only on
  devices with Tensor Cores; otherwise Triton ignores it. The recorded probes
  compile for an NVIDIA `sm_90` target.
- **`enable_fp_fusion=False` does not turn off TF32.** Fusion controls scalar
  multiply–add contraction; the dot input precision is a separate option.
- **Output type.** fp32 and bf16 operands always produce fp32 (`out_dtype` is
  not consulted), fp64 produces fp64, and fp16 or fp8 operands produce
  `out_dtype`, which defaults to fp32. `out_dtype=tl.bfloat16` is rejected.

### Compilation premises for floating-point results

VeriTile's floating-point reading of a kernel is one correctly rounded
operation per source operation, with `a * b + c` as a rounded product
followed by a rounded sum and `tl.fma` as the only fused form. This is a
verification premise, distinct from Triton's defaults above. Triton 3.7.1
produces that code only under these premises, which a claim about a compiled
kernel must state:

- **`enable_fp_fusion=False`.** With the default (`True`) the compiler fuses
  `a * b + c`, `c - a * b`, a product assigned to a name and added later, and
  the product inside a `tl.sum` step into one `fma`, and emits the remaining
  `mul.f32` / `add.f32` without a rounding modifier, which lets the PTX
  backend fuse further. The fused pattern is chosen by the compiler, so it has
  no source-level description. With the option off every operation is
  `mul.rn` / `add.rn` / `sub.rn`. This premise covers scalar arithmetic only;
  it says nothing about `tl.dot`, which is described below.
- **fp32 `/` is `div.full.f32` on NVIDIA targets** under either setting. That
  instruction is not the correctly rounded quotient; `tl.div_rn` is. Likewise
  `tl.exp`, `tl.sqrt`, `tl.rsqrt` and `tl.exp2` lower to approximate
  instructions and `tl.sqrt_rn` is the rounded root. Theorems that use the
  correctly rounded quotient describe `tl.div_rn`, or `/` on a backend with
  IEEE division.

The recorded instructions are in
`experiments/floating_point/triton_source_facts/report.txt`.

### Reduction order of `tl.sum`

The order in which a floating `tl.sum` adds its elements is chosen by the
compiler from the distributed layout and the launch configuration; the source
does not fix it.

- **The tree depends on the configuration.** In the recorded probe, up to 32
  lanes on one warp use a butterfly with the widest stride first: with lane
  `i` holding element `i`, 8 lanes give `((x0+x4)+(x2+x6)) + ((x1+x5)+(x3+x7))`
  (read off the shuffle strides; the lane assignment itself was not
  observed). More lanes first add within a thread, and with several warps the
  per-warp results are combined through shared memory. The block size,
  `num_warps` and the data layout all change the tree; the report lists the
  sequences for `num_warps=1` and `num_warps=4` at 4 to 256 lanes, and they
  differ from 64 lanes on.
- **There is no default tree.** `num_warps=4` is a default launch setting, but
  the tree it gives still depends on the block size and layout, so there is no
  single reduction order that a default `tl.sum` stands for.
- **VeriTile takes the order as a parameter.** The FP32 scheduled semantics
  ([`ScalarReduction.algebra`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Float/ScalarReduction.lean),
  [`Scheduled.Profile`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Float/ScheduledIO.lean)) expand an
  fp32 `reduceSum` along a [`ReductionPlan`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Float/TermModel.lean):
  an explicit addition tree over the inputs and padding zeros, chosen per
  output position by a `Schedules` function. Equivalence theorems quantify
  over every legal `Schedules` value and give the original and the candidate
  program the same one.
- **Different trees need a further argument.** When the two programs reduce
  in different orders, an equivalence needs an additional justification, such
  as the reassociation rules used by `RowWiseSum`; the shared quantified plan
  does not supply it.
- **Correspondence with the compiled tree is separate.** Applying a theorem to
  a compiled kernel requires showing that the compiler's actual tree for that
  layout and launch is one of the quantified plans. VeriTile does not derive
  the tree from the compiler.
- **Three reduction forms.** On the real (`.real`) channel `reduceSum` is the
  mathematical sum. In the FP interpreter `reduceSum` is an opaque backend
  operation that keeps its computation precision; only the fp32 case is
  expanded along a plan, by the scheduled algebra above. `reduceSumTyped`
  keeps an fp16 or bf16 input/accumulator/output channel and stays a separate
  opaque operation with no plan, widening or fold law. Conclusions proved for
  the fp32 scheduled sum do not carry over to other dtypes. Integer and
  boolean sums (`reduceSumInt`, `reduceSumBool`) are exact and independent of
  the order.

### Precision of `tl.dot`

On NVIDIA devices with TF32 Tensor Cores, Triton 3.7.1 does the following.

- fp32 × fp32 defaults to TF32 input precision (`inputPrecision = tf32` in the
  IR; the recorded `sm_90` PTX uses a `.tf32` MMA).
  `input_precision="tf32"` selects the same mode explicitly, and
  `input_precision="ieee"` keeps fp32 inputs.
- bf16 × bf16 multiplies bf16 values (a `.bf16` MMA). The IR attribute still
  reads `inputPrecision = tf32`, but the option only applies to fp32 operands,
  so a bf16 dot is never a TF32 computation.
- Input precision, accumulation precision and output type are separate. An
  fp32 output does not mean that the products used full fp32 inputs.
- IEEE input precision fixes neither the accumulation order nor whether
  multiply–add is fused. Compiled for `sm_90`, an fp32 dot with
  `input_precision="ieee"` is a sequence of `fma.rn.f32` instructions, with or
  without `enable_fp_fusion`.

VeriTile models these as follows.

- The real semantics use mathematical matrix multiplication of real matrices,
  after the declared operand channels are read as reals.
- The FP semantics keep `dot`, `dotWithOptions`, `dotTyped` and `dotAcc` as
  separate opaque backend primitives with their operand, result and option
  arguments ([`Structural.Algebra`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Float/Structural.lean)).
  `dot` with options is never evaluated by the default `dot`, and `dotAcc` is
  never evaluated as a dot followed by an addition.
- In [`DotOptions`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Core/Ast.lean), `none` means that the
  source gave no value. The concrete backend interprets that default; VeriTile
  does not equate it with an explicitly chosen mode.
- The strict software profile `strictFP32`
  ([`StrictBackend`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Float/StrictBackend.lean)) defines
  scalar arithmetic only. Its dot operations come from the backend it is given;
  it does not supply a Tensor Core dot semantics.
- The accumulation order, internal rounding and subnormal handling of a dot
  are the backend's responsibility.

The opaque primitives stay opaque; VeriTile proves no hardware conformance for
them.

The dot input-precision observations come from compiling with Triton 3.7.1 for
`sm_90`. The fp32 TF32 attribute is in the recorded report. The MMA kinds, the
bf16 case and the IEEE `fma.rn.f32` sequence come from an offline compilation
check and are not part of the recorded probe. No kernel was executed.


## Unsigned integers

The DSL keeps unsigned values on the natural numbers. Triton 3.7.1 converts
an int32 operand beside a uint32 operand to uint32 (`i + u`, `i - u`,
`tl.maximum(i, u)`, `i < u`), wraps unsigned arithmetic modulo 2^32, and
rejects `i // u` and `i % u`.

- A variable assigned from a load of a region declared `tl.uint32`, directly
  or through a pointer variable into that region, is recorded as unsigned
  32-bit. The record follows the value: an expression with a uint32 operand
  in `+ - * // % & | ^ << >>`, unary `-` and `~`, `tl.where`, `tl.maximum`,
  `tl.minimum`, or a conversion to `tl.uint32`, is uint32, and so is a
  variable assigned or updated (`+=`, `-=`, `*=`) from one.
- uint32 `+`, `*` and `<<` are reduced modulo 2^32, and `u - v` is
  `(u + 2^32 - v) mod 2^32`, as the 32-bit instructions leave them. `~u` is
  `2^32 - 1 - u`, `-u` is `(2^32 - u) mod 2^32`, and a uint32 value converts
  to bf16 or fp16 with one rounding.
- A signed integer beside a uint32 expression in arithmetic, `//`, `%`, a
  comparison or `tl.maximum`/`tl.minimum` is rejected: Triton converts it to
  uint32, where a negative value wraps, and the DSL does not model that
  conversion.
- A load used inline in an expression (`tl.load(U) + 1`) reads the declared
  integer type of its region: `tl.uint32` as above, `tl.uint64` as a natural
  number, `tl.int64` and `tl.int8` as signed integers. `tl.load(P).to(dt)` on
  integer storage reads the integer and then converts it; `dt` does not
  retype the storage.
- A negative Python integer beside a nonnegative integer value (`pid + -1`,
  `pid > -1`, `tl.maximum(pid, -1)`, `tl.where(c, pid, -1)`) is a signed
  integer and the operation is signed, as in Triton. It is not a real number.
  Beside a uint32 value it is rejected in arithmetic and as a `tl.where`
  branch, as Triton rejects it; in a comparison, `tl.maximum` and
  `tl.minimum` it is the uint32 value `2^32 - n`, compared unsigned, as in
  Triton.
- A shift count of a uint32 value outside `[0, 32)` has no value.
- Premise that remains: signed integer arithmetic does not leave its type's
  range. The DSL computes signed values on mathematical integers.

Evidence: `experiments/floating_point/triton_source_facts/report.txt`,
"int32 beside uint32" and "uint32 arithmetic".

## Scope Summary

VeriTile models a typed Triton-style kernel language, not Python execution and
not full Triton IR. Kernels are written inside Lean using `triton { ... }` and
lower to typed AST nodes:

```lean
Op   : TileDType → TileShape → Type
Stmt : Type
```

The current shape model is ND tiles with outermost-first shape lists. Scalar
values have shape `[]`; a matrix `[M, D]` has index shape
`TileIndex [M, D]`.

## Supported Surface Syntax

### Source-body entry and control flow

For current authoring, paste the original Python **function body** inside
`triton { ... }`. Input storage types, runtime arguments, constexpr values,
helper bindings and optional `fp32_constants` are declared outside that block.
Reusable bodies have type `SourceProcedure`; standalone instances have type
`ComputeKernel`. The body retains Python indentation, comments, casts, indexing
and statement order. See [AGENTS.md](https://github.com/VeriInfra-Lab/VeriTile/blob/main/AGENTS.md#kernel-源码与文件职责) and the
[translation guide](https://github.com/VeriInfra-Lab/VeriTile/blob/main/site/src/content/docs/cookbook/translating.md).

The frontend supports Python-layout `if`/`elif`/`else`, `for ... in range(...)`
and `while` suites. [PythonBodyParsing.lean](https://github.com/VeriInfra-Lab/VeriTile/blob/main/tests/lean/PythonBodyParsing.lean)
checks comment braces, branches, while suites and adjacent minus operators.
The legacy brace/antiquote forms below remain accepted syntax, not required
changes to copied Python. Parser support does not itself prove termination or
operation/hardware fidelity.

### Control and Program IDs

- `tl.program_id(axis)` and `tl.program_id(axis=axis)` where `axis` is a
  numeric literal or `$(n)`. The runtime state stores `pids : Nat → Nat`,
  so every axis is total.
- `tl.num_programs(axis)` and `tl.num_programs(axis=axis)`: the
  launch-grid dimension along `axis`. The runtime state stores
  `numPids : Nat → Nat` (default `1` on every axis — one program per
  unspanned axis); `BlockState.withGridIndex` sets it to the actual grid
  dimensions when instantiating per-program states, so under an ND launch
  (#1 / `Launch.Grid`) `tl.num_programs` reads the true grid extent.
- `tl.for i in $(n) { ... }` and `tl.for i in N { ... }`.
  The loop is operationally modeled and proved through `forLoop_inv`.
- `tl.static_range i in $(n) { ... }` and `tl.static_range i in N { ... }`
  are surface aliases for the same bounded-loop AST. Unroll and pipeline
  attributes are not modeled.
- Block conditional, in two equivalent surface spellings:
  - `if cond { ... }` and `if cond { ... } else { ... }` (Python-style; the
    `if` token here is the DSL conditional, distinct from Lean's term-level `if`).
  - `tl.if cond { ... }` and `tl.if cond { ... } else { ... }` (explicit
    `tl.` prefix, also accepted).

  The condition must be a scalar boolean (`Op .bool []`). Unsupported `break` or `continue` is a source gap; do not silently
  rewrite the original control flow to bypass it.
  Elementwise conditional selection remains `tl.where`.
- Register assignment:
  - `x = expr` and `x := expr` (single binding)
  - `x, y = e1, e2` and `x, y := e1, e2` (parallel multi-assign);
    the comma-list lengths must match
  - `value, index = tl.max(..., return_indices=True)`
    (tuple-returning op binding)

### Constants and Dtypes

- Real literals: `0`, `1`, `3.5`, etc. lower to the `.real` channel.
- Lean antiquotation: `$(x)` is context-sensitive. Address/shape/index contexts
  lower it to `.nat`; data/scalar contexts lower it to the algorithm data channel.
- `-inf` and the Lean-source spelling `-float("inf")` lower to `Op.negInf`,
  represented internally by `⊥ : WithBot ℝ`.
- `tl.toReal(x)` converts a `.nat` scalar/tile to `.real`.
- `tl.cast(x, tl.float64|tl.float32|tl.float16|tl.bfloat16)` changes the
  floating dtype index. In the current semantic model this preserves the
  underlying `WithBot ℝ` value; it does not model rounding.
- `(x).to(tl.float64|tl.float32|tl.float16|tl.bfloat16)` is accepted as the
  method-style cast spelling. Parentheses around bare identifiers avoid
  Lean's hierarchical-name parser treating `x.to` as one identifier.
- `tl.bitcast(x, tl.uint32|tl.int32|tl.float32)` is modeled in the compute AST
  for 32-bit payload reinterpretation. Constant uint32 bit patterns can project
  to the algorithm layer (`.nat`, `.int`, or finite `.real`, including zeros
  and subnormals); runtime
  bitcasts remain compute-only and make `ComputeKernel.toAlgorithm?` fail.

Supported channels:

- `.real`: modeled as `WithBot ℝ`, mainly to represent `-inf`.
- `.fp32`, `.fp16`, `.bf16`: explicit floating dtype channels, currently
  backed by the same `WithBot ℝ` mathematical carrier as `.real`.
- `.int`: AST-level signed mathematical-integer channel with
  arithmetic/comparison semantics. `tl.int8`, `tl.int16`, `tl.int32`, and
  `tl.int64` all map here. Ordinary arithmetic does not imply fixed-width
  overflow semantics. Explicit signed narrowing to `tl.int32` lowers through
  `Op.intToSigned 32`, whose result is `(BitVec.ofInt 32 value).toInt` in the
  mathematical, rounded and structural evaluators. Same-width i32 casts and
  int8 widening retain their source representability contracts. Bool-to-i32
  conversion produces 0/1. Other signed narrowing and float-to-integer cases
  require their own supported paths and contracts.
- `.nat`: used for offsets, loop counters, sizes, and address arithmetic.
- `.bool`: produced by comparisons and consumed by masks / `tl.where`.

### Tile Construction and Shape Operations

- `tl.arange(n)` and `tl.arange(start, end)`.
  The two-argument form lowers to `start + tl.arange(end - start)`;
  `tl.arange(0, end)` collapses to `tl.arange(end)`.
  Numeric literals and `$(...)` Lean `Nat` meta-expressions are accepted for
  both bounds.
- `tl.full([dims...], value)`.
- `tl.zeros([dims...])`, sugar for `tl.full([dims...], 0)`.
- `e[:, None]` and `e[None, :]` for rank-1 inputs only.
  These lower to `Op.expandDim`.
- `tl.expand_dims(e, axis=N)` and `tl.expand_dims(e, N)` insert a unit axis
  at a literal position for any macro-known rank.
- `tl.trans(e)` swaps the trailing two axes, with any leading axes treated as
  a batch prefix.

### Arithmetic, Comparisons, and Broadcasting

- Arithmetic: `+`, `-`, `*`, `/` on numeric values.
- `/` is true division, as in Triton: on two integer operands (or an integer
  operand and an integer literal) both are converted to fp32 and the quotient
  is an fp32 value.
  Mixed-channel arithmetic is rejected by the DSL.
- A comparison's result is Bool and carries no precision, so an operand
  computed in fp32 or fp64 keeps its own: `x * x < 2.5` compares the fp32
  product. The same holds for the operand of `tl.argmin` and `tl.argmax`,
  whose result is an index.
- An integer beside a Python float or an fp32 value in a comparison,
  `tl.maximum`, `tl.minimum` or `tl.where` is converted to fp32, and the
  extremum or selected value is fp32 (`i < 2.5`, `i < x`,
  `tl.maximum(i, 2.5)`, `tl.where(c, i, 0.5)`).
- A Bool tensor times a Python float (`mask * 0.1`) is an fp32 product: the
  float is an fp32 constant, as in Triton. A Bool tensor times an integer
  literal is a signed integer tensor (int32 in Triton).
- A difference on the natural carrier exists only when it is nonnegative.
  The carrier holds Triton's signed integers that are known nonnegative
  (`tl.program_id`, `tl.arange`, a constexpr count). `1 - pid` is negative in
  Triton when `pid > 1`, and `N - 1` is -1 in Python for `N = 0`; the carrier
  cannot hold either, so `x - y` is `Op.natRequire (x ≥ y) (x - y)` and has no
  value otherwise. A theorem about a kernel with such a difference has to
  establish the order (for example `0 < N` for `N - 1`). Two literals in order
  carry no condition. uint32 differences wrap instead; see "Unsigned
  integers".
- Integer floor division and remainder: `//` and `%` on `.nat` / `.int`.
  Triton's division instructions are undefined for a zero divisor (`x // 0`
  stores `poison`), so the divisor is `Op.natRequire` / `Op.intRequire`: the
  division has no value for a zero divisor, and a theorem has to establish
  that it is nonzero (for example `0 < BLOCK` for `pid // BLOCK`). This covers
  `//`, `%`, `tl.cdiv` and `_div_up`. A nonzero literal divisor carries no
  condition, and neither does a division of two values Python computes before
  compilation, where a zero divisor is a Python error and no kernel exists.
- `tl.cdiv(x, y)` on `.nat`, lowered as `(x + y - 1) / y` with the current
  mathematical `Nat` semantics.
- Pointwise comparisons: `<`, `<=`, `==`, `>`, `>=`, `!=` on `.real` or
  `.nat`, producing `.bool`.
- Boolean ops: `tl.logical_and`, `tl.logical_or`, `tl.logical_not`, plus mask
  operator spellings `a & b`, `a | b`, and `~a` on `.bool` values.
- Nat bitwise ops: `&`, `|`, `^`, `<<`, `>>` on the `.nat` channel. `~` is
  not modeled for `.nat`, because mathematical naturals do not have a finite
  width; signed/fixed-width bitwise semantics is deferred to the fixed-width
  integer model.
- Two-argument `tl.max(a, b)` as pointwise max on `.real`.
- `tl.maximum(a, b)` and `tl.minimum(a, b)` as pointwise select-based sugar
  over comparable channels. Branch broadcasting is currently limited to
  scalar-to-tile lifting, matching `tl.where`.
  Signed integer operands stay signed through min/max, `tl.multiple_of`,
  `tl.max_contiguous` and row/column broadcast views. Compiler-hint arguments
  do not change the value's signedness.
  As in Triton, a Python float beside a bf16, fp16 or fp8 operand makes the
  result fp32, and two bf16 operands also give fp32; operators such as
  `x + 1` keep the operand type.
- fp8 operands: arithmetic, negation, comparison of two values, `tl.maximum`
  of two values and `tl.sum` are rejected, because Triton cannot compile
  them. Widen with `.to(tl.float16)` or `.to(tl.float32)` first.
- `tl.minimum(a, float("inf"))` retains a distinct `Op.minPosInf` operation.
  The operand must use fp32/fp64 computation; lower-precision operands need
  an explicit cast. The DSL rejects an uncast operand instead of silently
  widening the minimum operation.
  Its real projection is identity on `WithBot ℝ`; FP execution calls the
  backend's opaque `minPosInf` unary operation at the expression's compute
  precision. This spelling does not introduce a standalone positive-infinity
  value into the real carrier, or assume an FP identity for the operation.
- Directed scans: `tl.cumsum`, `tl.cumprod`, and `tl.associative_scan(x, op,
  axis=N)` on `.real` tiles, each accepting `reverse=True/False`:
  `forward` is the prefix fold, `reverse` the suffix fold along the scanned
  axis. The supported associative op names are the closed enum `sum`, `prod`,
  `max`, `min`; arbitrary user functions are not embedded in the AST.
- Index/order ops: `tl.argmax`, `tl.argmin`, and `tl.sort` on `.real` tiles
  with static `axis=N`. Arg ties return the smallest axis index; sort is
  ascending along the selected axis.
- Shape/view ops: `tl.reshape`, `tl.view`, `tl.ravel`, `tl.permute`,
  `tl.flip`, `tl.join`, and projection-form `tl.split(x, 0|1)`. Views are
  modeled as row-major reshape or typed index remaps. `tl.split` is exposed
  as two projections because the Lean DSL does not yet have tuple
  destructuring syntax for `a, b = tl.split(x)`.
- Broadcasting is ND and follows the current `Broadcast` witness:
  same dimension, scalar-to-tile, or dimension `1` expanded to the other side.
  The DSL constructs the broadcast proof syntactically, so equivalent but
  non-identical dimension expressions may still need to be written in a
  matching form.
- Elementwise selection: `tl.where(cond, a, b)`.
  The condition must be `.bool`, the branches must have the same dtype, and
  scalar-to-tile lifting is accepted. Non-scalar operands must already have
  the same surface shape; use the supported unit-axis slicers to make shapes
  agree before calling `tl.where`.

### Unary Math

- `tl.exp`
- `tl.log`
- `tl.sigmoid`
- `tl.sqrt`
- `libdevice.tanh`
- `tl.sin`, `tl.math.sin`
- `tl.cos`
- `libdevice.tan`, `libdevice.atan`, `libdevice.cosh`, `libdevice.sinh`
  (the `tl.` spellings do not exist in Triton and are rejected)
- `tl.erf`
- `tl.extra.cuda.libdevice.erf`
- `tl.log2` (Real semantics: `tl.log(x) / log(2)`)
- `tl.exp2` (Real semantics: `tl.exp(x * log(2))`)
- `tl.abs`

These operate on the `.real` channel. `tl.abs(x)` is desugared to
`tl.where(x < 0, 0 - x, x)` in the current real-valued semantics.
The `tl.math.*` namespace and `tl.extra.cuda.libdevice.*` aliases lower to
the same mathematical operator at the algorithm layer; they are not proofs
of CUDA libdevice's bit-level approximation, which belongs to the
ComputeCorrect gap contract path (#1).

### Reductions

- `tl.sum(x)`
- `tl.max(x)`
- `tl.sum(x, axis=N)` and the positional spelling `tl.sum(x, N)`
- `tl.max(x, axis=N)` and the positional spelling `tl.max(x, N)`
- `keep_dims=true|false`
- `tl.max(x, axis=N, return_indices=True)` returns a (value, index) tuple
  consumable only via the multi-assign binding form
  `vmax, imax = tl.max(x, axis=N, return_indices=True)`. Use
  [`ComputeCorrect.OutputPairWhere`](/VeriTile/proofs/correctness-surfaces/) for the
  paired-channel correctness surface.

Omitted `axis` follows Triton's `axis=None` behavior: reduce over all
dimensions. Explicit `axis=N` reduces one axis. A sum on the real channel is
`reduceSum`; an fp16 or bf16 sum keeps its channel as `reduceSumTyped`, and
integer and boolean sums use `reduceSumInt` and `reduceSumBool`. Their real
and FP meanings, and the explicit FP32 reduction plans, are described under
[Reduction order of `tl.sum`](#reduction-order-of-tlsum).

### Matrix Operations

- `tl.dot(a, b)`.
  It operates on the trailing two dimensions:
  `[..., M, K] × [..., K, N] → [..., M, N]`.
- `tl.dot(a, b, acc)` is accepted as the Triton accumulator form. On
  floating operands it lowers to the single primitive `Op.dotAcc`, which keeps
  the operand and accumulator channels and the dot options. On int8 operands
  it lowers to an exact integer addition of `Op.dotInt` and the accumulator.
- `tl.dot(..., out_dtype=..., input_precision=..., allow_tf32=...,
  max_num_imprecise_acc=...)` options are retained in `DotOptions`.
- `tl.trans(e)` is the trailing-two-axis transpose used by `tl.dot(Q, Kᵀ)`.

`acc += tl.dot(a, b)` and `acc = tl.dot(a, b, acc)` are different source
programs, and the three levels have to be kept apart:

1. **Real semantics.** Both denote the same formula, `acc + a·b`, with
   mathematical real matrix multiplication.
2. **VeriTile's FP source semantics.** `acc += tl.dot(a, b)` keeps a separate
   dot and a separate addition (`Op.add` of the accumulator and a dot
   result). `acc = tl.dot(a, b, acc)` is the separate `Op.dotAcc` primitive.
   The FP interpreter does not assume that the two agree
   (`decomposition_is_not_assumed` in `tests/lean/FPDotAccumulator.lean`).
3. **The Triton compiler.** Triton 3.7.1 contracts `acc += tl.dot(a, b)` into
   one dot with `acc` as its accumulator operand, also with
   `enable_fp_fusion=False`; compiled for `sm_90`, neither form keeps a
   separate floating addition.

The two FP forms are therefore not unconditionally equivalent. Relating them
is the experimental `DOT-ADD-TO-DOTACC` rule
([`DotContraction`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Float/DotContraction.lean)), whose
recorded evidence is **REJECT** and whose admission list
([`DotAdmission`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Float/DotAdmission.lean)) is empty; see
[the dot experiment](https://github.com/VeriInfra-Lab/VeriTile/blob/main/experiments/floating_point/dot/README.md) and
[current FP rule usage](https://github.com/VeriInfra-Lab/VeriTile/blob/main/documents/FPRemainingAdmissionGaps.md).

The real `tl.dot` model is mathematical matrix multiplication, not Triton's
hardware-specific dot instruction semantics; the FP primitives are opaque. See
[Precision of `tl.dot`](#precision-of-tldot) for Triton's precision defaults
and how VeriTile represents them.

### Memory Operations

Supported loads:

- `tl.load($(region))`
- `tl.load($(region) + offset)`
- `ptrs := $(region) + offset; tl.load(ptrs)`
- `tl.load(ptr, mask=mask)`
- `tl.load(ptr, mask=mask, other=other)`
- `tl.load(ptr, other=other, mask=mask)`
- `tl.load(ptr, dtype=tl.float32|tl.float16|tl.bfloat16|tl.int8|tl.int16|tl.int32|tl.int64|tl.uint8|tl.uint16|tl.uint32|tl.uint64)`
- `tl.load(ptr, mask=mask, other=other, dtype=...)`
- `bp := tl.make_block_ptr($(region), base=$(base), shape=[...],
  strides=[...], offsets=[...], block_shape=[...])`
- `bp2 := tl.advance(bp, [deltas...])`
- `tl.load(bp, boundary_check=([axes...] : List Nat), padding_option="zero")`

Supported stores:

- `tl.store($(region), value)`
- `tl.store($(region) + offset, value)`
- `ptrs := $(region) + offset; tl.store(ptrs, value)`
- `tl.store(ptr, value, mask=mask)`
- `tl.store(ptr, value)` converts `value` to the element type declared for the
  destination region, as Triton does: a floating value is rounded to a
  narrower floating element type, a floating value stored through an integer
  pointer is truncated, and an integer stored through an fp32 pointer is
  converted to fp32. Integer widths are not modelled, so an integer value in
  an integer region keeps its value. Its carrier follows the region: a
  nonnegative value (a program id, a `tl.arange` index) stored to signed
  storage is written as a signed cell, which a load of that region reads
  back; a signed value stored to unsigned storage is rejected, because
  Triton converts it and it wraps when negative (convert it explicitly with
  `.to(tl.uint32)`). Further, an integer stored through a
  narrow floating pointer is rejected (write the conversion via fp32). A
  Bool stored through an integer pointer is stored as 0 or 1, and through a
  floating pointer as 1.0 or 0.0. A pointer with no declared element type
  takes the value's dtype.
- `.to(tl.uint*)` on a Bool gives the integer 0 or 1.
- `tl.clamp(x, lo, hi)` is `tl.minimum(tl.maximum(x, lo), hi)` with that
  composition's result type, as in Triton. An integer operand is rejected; convert it first.
- `tl.abs` accepts integers (on the mathematical integer carrier).
- `tl.sqrt_rn` on fp32 is the correctly rounded root, a different operation
  from `tl.sqrt` (an unspecified function, since Triton's instruction is
  approximate). Its floating-point value comes from the model's rounded-root
  field, as `tl.div_rn` uses the rounded-quotient field; a model without one
  gives it no value. Other operand types are rejected, as in Triton.
- `tl.floor` and `tl.ceil` on fp32 follow the conversions Triton emits
  (`cvt.rmi.ftz.f32.f32`, `cvt.rpi.ftz.f32.f32`): exact rounding to an integer,
  with a subnormal input flushed to zero first, so the floor of a negative
  subnormal is 0. They are expressed through truncation toward zero and one
  correction step. The truncation goes through a 64-bit integer, so a value
  outside that range has no floating-point value here. bf16 and fp16 operands
  are rejected, as in Triton.
- On int32 values, `<<` and `>>` take a literal, natural or signed count (the
  left shift is reduced to the signed 32-bit range, the right shift is
  arithmetic) and `~x` is `-x - 1`. Triton's result is poison for a count
  that is negative or at least 32, so the count is `Op.natRequire`: the shift
  has no value outside `[0, 32)`, and a theorem about the kernel has to
  establish the range. A literal count below 32 carries no condition. The
  same holds for a shift of a uint32 value. A shift of an integer whose width
  is not retained (a 64-bit value, a Python integer) carries no condition.
  `~u` on a variable read from `tl.uint32` storage is
  `2^32 - 1 - u`.
- An int32 value converts to bf16 or fp16 with one rounding, by `.to` or by a
  store through a narrow pointer. Integers whose width is not retained
  (results of integer arithmetic, 64-bit values) are rejected there.
- fp32 `%` is `fma(-trunc(x / y), y, x)`, as Triton lowers it: the quotient is
  rounded, truncated toward zero, and one fused operation follows. This is not
  the exact remainder. The truncation is modeled through a 64-bit integer, so
  a kernel whose quotient leaves that range has no floating-point value here.
  Triton returns `x` when `y` is infinite; infinities are outside the model.
  bf16 and fp16 operands are widened to fp32 and the result is fp32, as for
  `/`. An integer beside a floating operand is converted to fp32.
- `tl.fma` on three bf16 or three fp16 operands is one fused operation at that
  type, as in Triton. Operands of different types are converted to their
  common type first: fp32 when any operand is fp32, fp16 for bf16 beside fp16.
- An integer tensor (any non-scalar integer value, or a signed integer
  register) combined with a Python float is converted to fp32 and the result
  is fp32. `tl.where` on two Python literals of which one is a float builds an
  fp32 tensor, and on two integer literals an integer tensor.
- **A Python float literal reaches a tensor through a double and fp32.**
  Python reads the decimal as a double; Triton rounds that double to fp32, and
  beside a bf16 or fp16 tensor rounds the fp32 value again to the tensor's
  type. The model rounds a literal once. The DSL computes these roundings at
  expansion time: where the narrow result differs it writes the fp32 value in
  place of the decimal (`1.00390626` beside bf16 becomes `1.00390625`), in
  arithmetic, `tl.where`, `tl.full`, `tl.cast`, `other=` and a stored value, and it
  rejects a literal whose fp32 value depends on the intermediate double. fp8
  literals within the normal range are treated the same way, in the
  positions Triton compiles: `tl.cast`, `other=` and a stored value. An fp8
  fill value of `tl.full` is accepted only when fp8 represents its fp32 value
  exactly, which is when Triton compiles it. A value that is not written out
  (a Lean value `$(c)`, standing for a constexpr float) cannot be rounded at
  expansion time. Beside a bf16, fp16 or fp8 tensor it is a number like a
  literal, on either side of the operator: in `+`, `-`, `*`, `tl.where`,
  `tl.full` and `tl.cast` its term is the fp32 rounding followed by the
  conversion to the narrow type; in `/`, a comparison, `tl.maximum` and
  `tl.minimum` it is an fp32 constant and the tensor is widened.
- **Arithmetic on literals is Python arithmetic.** `x * (0.1 + 0.2)` gives
  Triton one float, the double sum. Before expansion the DSL replaces every
  `+`, `-`, `*`, `/` on literals with a Python float value (a decimal literal
  involved, or `/`) by one literal, wherever it stands in the body. The
  literal is the exact value of the expression where Python's double is the
  double nearest that value and it is a finite decimal (`0.1 * 0.3` reads
  `0.03`), and the double otherwise (`0.1 + 0.2` is `0.30000000000000004`;
  `1 / 3`). An integer operand of a float operation is converted to a double
  first, which rounds it from 2^53 on, as in Python. `+`, `-`, `*`, `//` and
  `%` on integer literals give one integer literal the same way: `h * (1 + 2)`
  is `h * 3`, a bf16 product, and `r = 2 * 3` assigns the integer 6. The DSL
  used to read `1 + 2` as a sum of two real constants, which widened a bf16
  tensor beside it to fp32 and left the product unrounded. `//` and `%`
  round toward minus infinity (`-7 // 2` is `-4`).
- **A float assigned to a variable must lie in the normal fp32 range.**
  Triton 3.7.1 makes `r = 1e-45`, `r = 3e-39` or `r = 1e40` an fp64 tensor,
  and `x * r` is then fp64 arithmetic. The DSL rejects such an assignment;
  zero is accepted. Written inline (`x * 1e40`) the literal is an fp32
  constant and is accepted as before.
- **A bf16 or fp16 tensor is compared in fp32** with a Python number or an
  fp32 tensor: Triton makes the number an fp32 constant and widens the
  tensor.
- **A Python float in a comparison is an fp32 constant.** `x <= 0.3`
  compares with the fp32 value of `0.3`, for an fp32 tensor, a widened bf16
  or fp16 tensor, and an fp64 tensor, where that fp32 value is widened. The
  constant carries the fp32 rounding in the term, so a comparison assigned
  to a variable is the same comparison. `tl.maximum` and `tl.minimum` beside
  an fp64 tensor use the fp32 value too; arithmetic and a `tl.where` branch
  beside an fp64 tensor use the double.
- **`tl.program_id`, `tl.num_programs` and the index of a `range` loop are
  int32 tensors.** Triton keeps a `range` loop as a loop even over
  compile-time bounds, so `j * 0.1` converts `j` to fp32 and multiplies in
  fp32, and likewise `tl.program_id(0) * 0.1`. The DSL records a variable
  assigned from one of these (or copied from such a variable) and expands its
  arithmetic with a Python float that way.
- **A numeric scalar as an `if` condition is compared with zero.** Triton
  3.7.1 emits `cmpi ne` against 0 for an integer and `cmpf une` against 0.0
  for a float; the DSL expands `if x` as `if x != 0`. A tensor with more than
  one element is rejected by both.
- **A variable assigned under a runtime `if` has one type on both paths.**
  Triton 3.7.1 rejects a variable whose dtype or shape differs between the
  two branches, or between a branch and the value from before the `if`. The
  DSL rejects the same programs. A variable assigned on one path only is not
  defined after the `if`. A condition that is a compile-time constant selects
  one branch and is not subject to this.
- **`tl.min` and `tl.max` of integer tiles.** Triton 3.7.1 gives int32 for
  int8 and int32 values and keeps int64 and unsigned values. The integer
  channels have a maximum reduction only, so `tl.min` is the negated maximum
  of the negated values; model integers are unbounded, so this is the
  minimum.
- **`tl.sum` of an integer tile** stays on the integer channel
  (`Op.reduceSumInt`): int32 for int8 and int32 values, int64 kept. Model
  integers are unbounded, so a sum that leaves the storage width is outside
  the model. The sum of `tl.uint32` values wraps modulo 2^32: the exact sum
  is reduced once, which equals Triton's result because modular addition does
  not depend on the order. The sum, maximum and minimum of uint32 values are
  uint32, so later arithmetic on them wraps.
- **A uint32 value stays uint32 through operations that keep its element
  type**: indexing, `tl.abs`, `tl.flip`, `tl.trans`, `tl.expand_dims`,
  reshapes, broadcasts and `tl.zeros_like`. Later arithmetic on the result
  wraps modulo 2^32. A comparison, `tl.argmax`, `tl.argmin` and a conversion
  to another type do not give uint32.
- **uint8, uint16 and uint64 values wrap at their own width**, like uint32:
  `+`, `-`, `*`, `<<`, unary `-` and `~` reduce modulo 2^8, 2^16 or 2^64.
  The width of a result follows Triton 3.7.1: two unsigned operands give the
  wider one; a Python integer takes the tensor's width in arithmetic and
  `tl.where`; an int32 tensor beside uint8 or uint16 gives int32, which does
  not wrap in the model; `tl.sum` of uint8 or uint16 is uint32 and their
  `tl.max`, `tl.min` and `tl.maximum` with a Python integer are int32. A
  signed tensor beside a uint64 value is rejected, as beside uint32.
- **A Python integer must fit the integer tensor beside it** in arithmetic,
  a bitwise operation, a shift and `tl.where`, as in Triton 3.7.1: `b + 256`
  on uint8, `u + -1` on an unsigned value, `i + 2147483648` on int32 and
  `c + 200` on int8 are rejected. The check applies to a literal beside an
  unsigned value or an int8 or int32 variable; a named constant's value is
  not known to the DSL and is not checked. Comparisons and `tl.maximum`
  accept any integer.
- **The operand of an atomic is converted to the pointer's element type**,
  as Triton 3.7.1 does. `tl.atomic_add(X + o, i)` on an fp32 region converts
  the int32 value to fp32 and adds in fp32; on an int32 region a float
  operand is truncated to an integer (`tl.atomic_add(I + o, 1.5)` adds 1);
  on a bf16 region an fp32 operand is rounded to bf16. The DSL used to take
  the type of the atomic from the operand, which added an integer into
  float memory and a real number into integer memory. The same holds for
  `tl.atomic_xchg` and both operands of `tl.atomic_cas`. Element types
  Triton rejects are rejected: 8-bit and 16-bit integers and Bool for every
  atomic, and bf16, fp16 and the 8-bit floats for every atomic but
  `tl.atomic_add`.
- **A bf16 or fp16 tensor beside an integer tensor follows Triton 3.7.1.**
  An integer tensor is a variable or a value with a shape; a literal or a
  named constant is a Python number and keeps the literal rules, so
  `a = 3; h * a` and `h * 3` differ. With bf16, both operands are converted
  to fp32 in `+ - * / %`, comparisons, `tl.maximum`, `tl.minimum` and
  `tl.where`. With fp16, the integer is converted to fp16 and the operation
  is an fp16 one, except in `/` and `%`, where both are converted to fp32.
  The conversion to fp16 needs an integer whose type the DSL has recorded
  (a value loaded from int8, int32 or an unsigned region); beside fp16 a
  variable assigned a literal or a `tl.arange` is rejected: convert it
  explicitly.
- **A variable assigned an integer literal is an int32 tensor**, as in
  Triton 3.7.1, where an assignment converts a Python number to a tensor. A
  use reads the variable: after `a = 1`, `a + i` is integer arithmetic,
  `u8 + a` widens the uint8 value and adds as signed integers, `a * 2.5` and
  `a / 7` convert `a` to fp32 and compute there, and `a = 300; u8 + a` is
  accepted. An earlier version of the DSL read each use as the literal
  itself, which gave `u8 + a` the type uint8 and folded `a * 2.5` as Python
  arithmetic; both were wrong. A use where Triton needs a Python constant
  (`tl.arange(0, a)`, a shape entry) is rejected. Where a runtime `if` or a
  `range` loop carries the variable, Triton rejects a float assigned on the
  other path or in the body (`acc = 0` then `acc += x` in a `range` loop);
  the DSL rejects the same programs. One difference remains: the DSL
  rejects `a = pid` followed by a branch that assigns a literal where the
  types differ.
  The index of a `tl.static_range` loop is different: it is a Python
  integer, and each use is the literal.
- **`tl.full` with an integer type keeps the low bits of its fill value.**
  As in Triton 3.7.1, `tl.full([], 300, dtype=tl.uint8)` is 44. A negative
  fill value with an unsigned type is rejected, as Triton rejects it. A
  fill value that wraps to a negative number in a signed type
  (`tl.full([], 200, dtype=tl.int8)`, which is -56 in Triton) is rejected.
- **An integer literal on one path through `if` joins a program index on
  the other.** After `a = 1`, a branch that assigns `tl.program_id(0)` or
  another natural int32 value is accepted, as in Triton 3.7.1, and `a` is a
  signed integer after the `if`. The other order, `a = tl.program_id(0)`
  followed by a branch that assigns a literal, is rejected although Triton
  accepts it; write the first assignment with `tl.cast(..., tl.int32)`.
- **A load inside a stored value or `other` reads its own region's type.**
  In `tl.store(X + o, tl.load(I + o) + 1)` with `I` declared int32 and `X`
  fp32, the load is an int32 load, the sum is integer, and the result is
  converted to fp32 for the store, as in Triton 3.7.1. The same holds for
  `other=tl.load(...)`. Beside fp32 storage, an `other` of a narrow float or
  integer type is converted to fp32. Beside unsigned storage, an integer
  literal `other` keeps its low bits.
- **`tl.arange` with literal bounds must have a power-of-two length.**
  Triton 3.7.1 rejects other lengths and an end not above the start; so does
  the DSL when both bounds are literals. A symbolic length is not checked.
- **`tl.dot` takes operands of one floating type, or int8.** As Triton
  3.7.1 does, the DSL rejects two operands of different declared floating
  types and an operand loaded from int32 storage. An operand on the default
  carrier with no declared precision is not compared. Triton's CUDA backend
  also requires an inner dimension of at least 16 (32 for int8). That limit
  is not enforced: it restricts which shapes can be launched, not what the
  product is, and the small concrete tiles in the tests depend on it.
- **A variable assigned a Python float is an fp32 value.** After `r = 0.1`
  Triton 3.7.1 holds an fp32 constant in `r`. The DSL gives the variable the
  literal's fp32 value (the decimal rounded to a double, then to fp32; `0.1`
  becomes `0.100000001490116119384765625`) and computes later arithmetic on
  it in fp32: `r * 2.5`, `r += 0.2`, `i * r` with an integer `i`, and
  `r + 1.0` after a loop that updates `r`. All of these used to be exact. A
  literal that fp32 represents exactly, such as `0.0` or `0.5`, is written as
  it stands. A literal outside the normal fp32 range is left unrounded.
  `a if c else b` on two float literals is an fp32 value in the same way.
  This differs from a literal written in place: beside a bf16 tensor
  `h * 0.1` is a bf16 product, and `r = 0.1; h * r` is an fp32 product.
- **An operation that only moves elements keeps the floating precision.**
  After `tl.flip`, `tl.sort`, `tl.join`, `tl.split`, `tl.trans`,
  `tl.permute`, `tl.broadcast_to`, `tl.ravel` or `tl.zeros_like` of an fp32
  value, later arithmetic is fp32 arithmetic, and fp32 arithmetic written
  inside the argument is rounded. Both used to be exact. `tl.cumsum` and
  `tl.cumprod` accumulate in fp32; the order in which Triton combines the
  elements is a compilation result and is not fixed here. On bf16 or fp16,
  `tl.sort` keeps the type, and `tl.cumsum` and `tl.cumprod` widen to fp32
  first, as Triton 3.7.1 does.
- **An extremum of a signed integer and an integer literal is an integer.**
  `tl.minimum(i, 3)`, `tl.maximum(0, i)` and the builtin `min(i, 3)` on a
  signed integer tensor give a signed integer, as Triton 3.7.1's
  `minsi` and `maxsi` do. They used to give a real value.
- **The branches of `a if c else b` are computed at their own precision.**
  With fp32 branches the arithmetic inside them is fp32 arithmetic, as in
  `tl.where`. It used to be exact.
- **`return` inside a `for` or `while` loop is rejected**, as Triton
  rejects it.
- **An update of a variable follows the expression rules.** `v += e`,
  `v -= e`, `v *= e`, `v /= e` and `v = v + e` are the assignment of the
  expression `v + e` and so on, as in Triton 3.7.1. On an integer variable,
  signed or unsigned, an integer literal keeps the type, a Python float or a
  float tensor makes the result fp32, and `/=` is the true division in fp32.
  On a bf16 or fp16 variable a Python number takes the variable's type, so
  `h += 1` is bf16 arithmetic. A parenthesized integer literal is a literal
  in a true division. A value of an unsigned type beside a Python float is
  converted to fp32 and the arithmetic is fp32.
- **A variable assigned an integer literal has an integer register**, read
  at every use: after `a = 1; if c: a = 2`, `a + i` is integer arithmetic
  and `a / 2` is an fp32 division. An int32 tensor on the other path of the
  `if` is the same type and is accepted. One case keeps a floating
  register: a literal of magnitude at most 8 whose next assignment is in a
  `tl.static_range` loop that gives it a floating type in its first
  iteration (`acc = 0`, then `acc += x` in the loop). Triton unrolls that
  loop, so the variable is a float from the first iteration on, and a
  floating register holding the literal exactly lets the loop stay a loop.
- **A signed integer beside a uint32 or uint64 value is converted, as in
  Triton 3.7.1.** Beside uint64 the signed operand becomes uint64; beside
  uint32 an operand recorded as int8 or int32 becomes uint32. A negative
  value wraps, and the operation is the unsigned one: `s < u` compares
  unsigned, `s + u` wraps at the unsigned width, `tl.where` and `tl.maximum`
  give the unsigned type. `s >> u` shifts the signed value arithmetically and
  converts the result. `/`, `//` and `%` between a signed and an unsigned
  integer of any width are rejected, as Triton rejects them. The result of
  integer arithmetic does not record its signed width, and beside uint32
  Triton treats int64 differently (the uint32 is widened), so such an
  operand beside uint32 is rejected until one side is converted explicitly.
- **A `while` counter is defined after the loop; a `range` index is not.**
  The DSL turns `while i < n: ...; i += step` into a `range` loop that starts
  at the counter, and `i` may be read afterwards, as in Triton 3.7.1. The
  same loop written in the source as `for i in range(i, n): ...; i += step`
  is an ordinary `range` loop: Triton leaves `i` undefined after it, and the
  DSL rejects a read of `i` until it is assigned again. The lowering records
  its loops with the internal statement `tl.lowered_while`, which source
  kernels do not write.
- **Bool values in arithmetic follow Triton 3.7.1.** Two Bool values are
  added and subtracted in one bit, which is exclusive or; their product is
  conjunction and the negation of a Bool is itself. A Bool beside an integer
  or a float is converted to it, 1 for true and 0 for false, and the
  operation is the ordinary one. In particular `mask * x` is a product: a
  false mask times an infinity or a NaN is NaN, and times a negative number
  is -0. `x.to(tl.int1)` is `x != 0`, and a Bool converts to any integer or
  floating type as 0 or 1. Comparisons between Bool values compare 0 and 1.
  A Bool beside a value of an unsigned type becomes that type. `True` and
  `False` are Bool constants and follow the same rules, so `i + True` adds 1
  and `c & True` is `c`. `tl.maximum` of two Bool values is disjunction and
  `tl.minimum` conjunction. `tl.max` of a Bool tensor is the int32 maximum of
  its 0 and 1 values. Bool floor division and remainder, and `tl.min` of a
  Bool tensor, are rejected.
- **`tl.static_range` is unrolled in Triton.** The DSL keeps a
  `tl.static_range` loop as a loop over typed registers when every variable
  keeps its type and nothing first assigned in the body, nor the index, is
  read after it. Otherwise, for a literal count of at most 64, it expands
  the iterations one after another with the index bound to 0, 1, ...: a
  variable may then change dtype or shape between iterations and stays
  defined after the loop, as in Triton 3.7.1. A count given by a named
  constant cannot be expanded this way and such a loop is rejected.
- **A loop-carried variable keeps one type.** Triton 3.7.1 rejects a
  variable that enters a `range` loop and leaves its body with another dtype
  or shape; the DSL rejects the same programs. Triton unrolls a
  `tl.static_range` loop and accepts the change there; the DSL then expands
  the iterations when the count is a literal, and rejects the loop when the
  count is a named constant.
- **After a `range` loop its index is undefined.** Triton 3.7.1 leaves the
  name `ub.poison` after the loop, whatever it held before. The DSL rejects a
  read of it until it is assigned again. A `while` loop is different: its
  counter is advanced by the body and keeps its final value. The DSL
  recognises a `while` by its lowered shape (the range starts at the counter
  and the body ends by incrementing it), so a `for` loop written in that
  shape by hand is not rejected.
- **A loop whose step is 0 has no value.** Triton compiles `range(a, b, 0)`
  as it stands and the loop does not terminate. Loop lemmas therefore take a
  nonzero step.
- **A `tl.static_range` index is a Python integer.** Triton unrolls the
  loop, so `j * 0.1`, `j + 0.5` and `j / 3` are Python double arithmetic and
  the result is a Python float. The DSL computes it in double precision and
  then treats it as Triton treats any Python float: an fp32 constant, which
  a bf16 or fp16 tensor beside it in `+ - *` or `tl.where` takes converted to
  its own type, while `/`, `tl.maximum`, `tl.minimum` and a comparison widen
  that tensor to fp32. In arithmetic with an fp64 tensor, as the other
  branch of its `tl.where` and as the fill of an fp64 `tl.full`, the constant
  is the double itself; in a comparison, `tl.maximum`, `tl.minimum` and
  `tl.cast` it is the fp32 constant widened. Such a float assigned to a
  variable (`r = j * 0.1`) is an fp32 tensor in Triton, as any assigned
  float is: the variable holds the fp32 value of the double. Double division is modelled as the
  correctly rounded quotient, which is what Python computes.
- An unsigned scalar whose origin the DSL has not recorded (a `tl.for`
  index, for example) is accepted beside dyadic float literals only (`0.5`,
  `2.0`), and the result is the fp32 tensor reading.
- `tl.store(ptr, value, dtype=...)`, where `dtype` must match the stored dtype.
- `tl.store(bp, value, boundary_check=([axes...] : List Nat))`

Unknown kwargs are rejected. For block pointers, `boundary_check` is supported
only on block-pointer `tl.load` / `tl.store`; it cannot be mixed with `mask` or
`other`. The only modeled `padding_option` is `"zero"`.

The executable checker rejects block-pointer metadata rank mismatches
(`parentShape`, `blockShape`, `strides`, and `offsets` must have the same
rank) and statically visible `tl.advance` underflow. Runtime execution remains
total for unchecked terms; theorem statements should use `BlockPtr.WellFormed`,
`BlockPtr.CheckedAxesValid`, and `BlockPtr.AdvanceNonnegative` when they rely
on Triton-style well-formed block pointers.

Masked load semantics:

- If `mask` is true, read memory.
- If `mask` is false and `other` is supplied, return `other`.
- If `mask` is false and `other` is omitted, Triton leaves the value
  undefined; VeriTile models this through `BlockState.undef`.

Masked store semantics:

- If `mask` is true, write the lane.
- If `mask` is false, leave memory unchanged.

## Memory Model

VeriTile models a limited first-class pointer value as:

```lean
RegionName × Nat
```

The runtime memory model is typed at the cell boundary:

```lean
RegionName → Nat → MemCell
```

The proof-facing Real compatibility API remains `BlockState.readMem` /
`BlockState.writeMem`, so existing mathematical correctness theorems keep their
Real-valued observation surface. In other words, the old theorem-facing
`RegionName → Nat → ℝ` view still exists as an API layer, but it is no longer
the runtime storage representation.

Region dtype contracts are modeled separately in `VeriTile.Triton.Memory.Typing`:

```lean
RegionTyping := RegionName → TileDType
Kernel.RespectsRegionTyping Γ k
```

This is a lightweight static layer. It checks that named-region loads/stores
use the dtype declared by `Γ`, while execution stores typed `MemCell`s. For
pointer-valued loads/stores, statically visible `$(region)` pointer bases are
checked against `Γ`; pointer registers are treated as dynamic/external values
in this layer.

The optional executable checker adds diagnostics and pointer provenance
tracking without replacing the proof-side contract:

```lean
RegionEnv := RegionName → Option TileDType
Kernel.check Γ k
Kernel.checkStrict Γ k
```

`Kernel.check` runs in lax mode and skips undeclared regions; `checkStrict`
reports undeclared regions. The checker tracks register dtype/shape
consistency, pointer and block-pointer provenance through assignments, direct
and pointer-derived load/store dtype mismatches, and basic block-pointer
metadata sanity, including rank equality and static block-pointer advance
underflow. A unified `BlockPtrSummary` carries block-pointer region, optional
parent rank, and optional static offsets through simple expressions and
registers, so checks continue across simple assignment and `tl.advance`
chains. It deliberately does not prove bounds, aliasing,
launch coverage, page ownership, or IEEE/hardware dtype fidelity.
The first proof-facing bridges are available as
`checkBlockPtrMetadata_ok`, `checkBoundaryAxes_ok`, and
`checkStaticAdvanceNonnegative_ok`; summary-level bridges
`BlockPtrSummary.ofStaticChecked_ok`,
`BlockPtrSummary.ofDynamicOffsetsChecked_ok`,
`BlockPtrSummary.checkedAdvance_ok`, and
`BlockPtrSummary.checkBoundary_ok` cover construction and propagation. These
lemmas turn successful local checker calls into the corresponding theorem-side
block-pointer contracts.
The convention for these local obligations is: checker code and decidable
contracts share executable `BlockPtr.*Valid` / axis-level Bool helpers,
theorem statements expose Prop wrappers such as `BlockPtr.WellFormed` and
`BlockPtr.AdvanceNonnegative`, and `_ok` lemmas bridge successful checker
results to those Prop contracts.

Pointer values can be used inline, assigned, and reused:

```lean
ptrs := $(xReg) + offs
x := tl.load(ptrs)
ptrs2 := ptrs + stride
```

This is intentionally narrower than CUDA/Triton pointers: VeriTile supports
pointer base creation from a `RegionName`, pointer plus `.nat` offsets, and
load/store through pointer-valued registers. It also models block pointers as
first-class `.blockPtr` tile values carrying base region, base offset, parent
shape, block shape, strides, and logical offsets. Block-pointer load/store
computes each lane address from that layout; out-of-bounds checked load lanes
return zero, and out-of-bounds checked store lanes leave memory unchanged. It
does not yet model pointer casts, pointer comparison, hardware/TMA block-pointer
behavior, or a typed address space. For proof-facing contracts, use
`BlockPtr.WellFormed` for metadata rank equality, `BlockPtr.CheckedAxesValid`
for `boundary_check` axes, and `BlockPtr.AdvanceNonnegative` for signed
`tl.advance` deltas.

Offsets are explicit `.nat` expressions. For higher-dimensional tensors, the
user supplies strided offset formulas such as:

```lean
b * stride_b + h * stride_h + i * stride_s + d * stride_d
```

Public theorem surfaces use `TensorView.loaded` / `TensorView.observe` to
connect those formulas to mathematical tensor slices. Internally, proofs may
still use the lower-level `InputAt` escape hatch for arbitrary offset maps and
then package the result as a `TensorView`. Aliasing is represented by choosing
equal or distinct `RegionName`s; arbitrary pointer alias analysis beyond those
named regions is not modeled. See
[`GpuMemoryModel.md`](/VeriTile/architecture/gpu-memory-model/) for the GPU memory hierarchy scope
and the sequential-consistency assumptions. See
[`SemanticCaveats.md`](/VeriTile/architecture/semantic-caveats/) for the semantic assumptions that
affect theorem interpretation.

## Floating-Point Model

The exact algorithm layer uses an `ℝ` abstraction:

- Real data is modeled as `WithBot ℝ`.
- `-inf` is modeled exactly as `⊥`.
- `exp ⊥ = 0` and `sigmoid ⊥ = 0` are built into the semantics.
- Memory stores demote `⊥` with a default value; well-formed kernels should not
  store `⊥`.

These algorithm-layer theorems prove real-valued mathematical correctness.
Separate bf16/fp32 software bit-value models, strict certificates and guarded
FP equivalence views are implemented; see [current FP rule use](https://github.com/VeriInfra-Lab/VeriTile/blob/main/documents/FPRemainingAdmissionGaps.md).
Those certificates retain their selected theory, precision and domain rather
than certifying compiler or GPU conformance. Concrete IEEE rounding, NaNs, signed zeros,
overflow, underflow, denormals, exception flags, hardware dot precision, and
fast-math rewrites are not fully modeled. The separate `RoundingModel` layer
applies abstract rounding at explicit float casts and stores, with real-channel
identity (`round_real`) and idempotence (`round_idem`). These contracts do not
establish hardware numerical error bounds. See
[`SemanticCaveats.md`](/VeriTile/architecture/semantic-caveats/) for the review checklist around
partial math functions, fixed-width integers, pointer offsets, and total
memory reads.

The core AST uses one dtype-indexed memory form:

```lean
Op.load    : TileDType → MemAccess shape → MaskOpt dtype shape → Op ...
Stmt.store : TileDType → MemAccess shape → Op ... → MaskOpt dtype shape → Stmt
```

The public DSL defaults `tl.load` to `.real`, but accepts `dtype=...` with
`tl.float32`, `tl.float16`, `tl.bfloat16`, `tl.int32`, `tl.int64`, `tl.uint32`,
or `tl.uint64` to produce typed memory nodes. The narrower spellings
`tl.int8`, `tl.int16`, `tl.uint8`, and `tl.uint16` are also accepted.
All `tl.uint*` spellings map to VeriTile's `.nat` channel for nonnegative
index/block-table values. All `tl.int*` spellings map to VeriTile's `.int`
channel, a mathematical signed-integer abstraction with no bit-width or
overflow semantics. `tl.store`
converts the value to the declared element type of its destination and
otherwise takes the dtype of the value being stored, with optional matching
`dtype=` syntax for Triton-like surface spelling.

Float theorem policy: exact algorithm contracts use mathematical values.
Rounding contracts use `execR` and retain representable cast/store events in
the projected kernel. The compute-facing DSL surface is
`ComputeKernel`; `ComputeKernel.ComputeCorrect` and
`ComputeKernel.ComputeRefine` project successful compute kernels to the
algorithm layer through `toAlgorithm?`, with an optional `GapPolicy` for
recording externally checked compute-to-algorithm gap contracts. Existing
float-facing theorems can still use erasure equations such as
`k.eraseDType = realK` to reuse Real proofs for dtype-annotated algorithm
kernels. FP program views and software scalar models supply separate strict
or experimentally conditional numerical proofs. Connecting those models to
compiler/GPU execution still requires backend contracts or external evidence. These
definitions live in `VeriTile.Triton.Correctness` and `VeriTile.Triton.Float`; see `documents/EraseDType.md` for
the compute/algorithm split and bitcast
policy.

## Deterministic random values

`tl.rand(seed, offsets)` lowers to an explicit `Op.rand` carrying the source
seed/offset integer types and the Philox round count. Supported source types
are int32, int64, uint32 and uint64. The default is ten rounds; a positional
third argument or `n_rounds=` can select a nonnegative constexpr, including
zero. Both operands are evaluated and checked against their declared source
ranges, including the seed when the offset tile is empty.

The primitive computes the actual Philox bits and the canonical binary32
conversion, retaining both the integer-to-float rounding and the subsequent
rounded multiplication. Its finite real projection lies in `[0, 1-2^-24]`.
Both `evalOp` and `evalOpR` use that projection; ambient rounding does not
replace the generator's intrinsic binary32 conversion. Structural FP
evaluation injects the same result bits through `fp32Bits`. A surrounding
cast to fp64 retains the inner binary32 random value.

External scalar seeds require a direct typed binding, for example
`seed_arg = $((seed : Int))`, followed by
`tl.source_integer seed_arg = tl.int32`. This metadata records source
provenance; it does not prove native overflow safety. Symbolic block sizes
use the fully rooted `_root_.VeriTile.Triton.Random.i32ArangeSize` adapter
with an `ArangeSizeDomain` proof: positive, power of two and at most 2^20.
The corresponding rooted `i32NatConstexpr` and `roundsConstexpr` adapters
preserve explicit constexpr values. Unknown source widths or unproved
symbolic arange sizes are rejected. Intermediate source-index arithmetic,
native launch validity and source-to-Lean correspondence require separate
proofs or evidence.

This deterministic primitive supplies the values needed for seeded dropout.
It does not establish dropout's complete execution, IO/frame, source fidelity
or native numerical behavior, and it does not certify probability
distributions, mutable RNG state or a general stochastic program model.

## Operator and Syntax Coverage Checklist

This table is the current operator-coverage contract for GitHub issue #1.
`Supported` means the syntax has a Lean AST constructor or accepted DSL
lowering, operational semantics, and at least the proof surface needed by the
current examples. `Limited` means VeriTile has a deliberately narrow version
of the Triton feature. `Gap` means kernels using the feature are outside the
current semantic contract.

| Area | Status | Coverage |
| --- | --- | --- |
| Scalar/tile constants | Supported | Real literals, context-sensitive `$(x)`, `-inf` / `-float("inf")`, register refs |
| Program IDs | Limited | `tl.program_id(axis)` and `tl.program_id(axis=axis)` for literal or antiquoted `Nat` axes; ND grid quantification is available through `GridIndex` / `Kernel.ForAllPrograms`, but no launch executor is modeled |
| Grid dims | Limited | `tl.num_programs(axis)` / `tl.num_programs(axis=axis)` reading `BlockState.numPids` (default `1`); `withGridIndex` sets it from the launch grid |
| Loops | Supported | Bounded `tl.for`; `tl.static_range` alias backed by the same loop AST |
| Conditionals | Limited | Scalar `if cond { ... }` and `tl.if cond { ... }` (and `... else { ... }`); no `break` or `continue` |
| Multi-assign | Supported | `x, y = e1, e2` parallel binding; `value, index = tl.max(..., return_indices=True)` tuple-op binding |
| Arithmetic | Supported | `+`, `-`, `*`, `/` on same-channel numeric operands; `//`, `%` on integer channels; `tl.cdiv` on `.nat`; `ptr + nat` for pointer offsets |
| Comparisons | Supported | `<`, `<=`, `==`, `>`, `>=`, `!=` on `.real` or `.nat` |
| Boolean ops | Supported | `tl.logical_and`, `tl.logical_or`, `tl.logical_not`, plus `&`, `|`, `~` mask spellings |
| Nat bitwise ops | Limited | `&`, `|`, `^`, `<<`, `>>` on `.nat`; no `.nat ~` and no signed fixed-width bitwise semantics yet |
| Pointwise select | Supported | `tl.where(cond, a, b)` with scalar lifting and matching non-scalar shapes |
| Unary math | Supported | `tl.exp`, `tl.exp2`, `tl.log`, `tl.log2`, `tl.sigmoid`, `tl.sqrt`, `libdevice.tanh`, `tl.sin`, `tl.cos`, `libdevice.tan`, `libdevice.atan`, `libdevice.cosh`, `libdevice.sinh`, `tl.erf`, `tl.extra.cuda.libdevice.erf`; floating dtype tags project to `.real` for algorithm proofs |
| Reductions | Supported | `tl.sum`, `tl.max` with optional `axis=` (or positional axis) and `keep_dims` over `.real` or floating-tagged tiles; floating tags project to `.real`; `tl.max(..., return_indices=True)` returns a value/index tuple via multi-assign |
| Directed scans | Limited | `tl.cumsum`, `tl.cumprod`, `tl.associative_scan(x, sum/prod/max/min, axis=N)` with optional `reverse=True/False` (prefix/suffix fold) over `.real` or floating-tagged tiles; no arbitrary combine functions |
| Index/order ops | Limited | `tl.argmax`, `tl.argmin`, `tl.sort` over `.real` or floating-tagged tiles with static `axis=N`; arg ties return the smallest axis index, sort is ascending |
| Broadcast | Supported | ND same-dim, scalar-to-tile, and dimension-`1` expansion |
| Shape construction | Limited | `tl.arange`, `tl.full`, `tl.zeros`, rank-1 `[:, None]` / `[None, :]`, literal-axis `tl.expand_dims` |
| Shape/view ops | Limited | `tl.reshape`, `tl.view`, `tl.ravel`, `tl.permute`, `tl.flip`, `tl.join`, projection-form `tl.split(x, 0|1)` |
| Transpose | Supported | `tl.trans(e)` swaps trailing two axes; arbitrary static permutations use `tl.permute(e, [axes])` |
| Matrix multiply | Supported | `tl.dot(a, b)` and accumulator form `tl.dot(a, b, acc)`; real semantics is mathematical matrix multiplication over `ℝ`, FP semantics keeps `dot`, `dotWithOptions`, `dotTyped` and `dotAcc` as opaque backend primitives with their options |
| Bitcast | Limited | 32-bit compute payloads `tl.uint32` / `tl.int32` / `tl.float32`; constant uint32 patterns project to algorithm values, runtime bitcast is expressible but compute-only |
| Loads | Limited | Pointer-expression load, optional `mask`, optional `other`, optional `dtype=` for float/int*/uint* spelling-only integer channels; block-pointer load with `boundary_check` and `padding_option="zero"` |
| Stores | Limited | Pointer-expression store, optional `mask`, value converted to the declared element type of the destination (else dtype inferred from value), optional matching `dtype=`; block-pointer store with `boundary_check` |
| Memory bounds safety | Limited | `Kernel.MemorySafe` / `ComputeKernel.MemorySafe` prove active-lane region bounds for direct, pointer, and block-pointer memory operations; no alias, race, frame, or permission model |
| Memory frame contracts | Limited | Predicate-level `WriteFootprint`, `BlockState.WriteWithin`, `Stmt.StoreAddressesWithin`, and `Kernel.ExecFrame` surface for single-program write-frame reasoning; `tileImage` / `activeTileImage` helpers cover common store footprints, and unrelated-region preservation helpers cover common frame readback goals |
| Disjoint grid composition | Limited | `Kernel.GridFrames`, `GridWritesDisjoint`, and `mergeFrames` merge explicit per-program frames with pairwise-disjoint write footprints; no overlapping writes or scheduling semantics |
| Tensor views | Supported | Strided `TensorView.loaded` / `TensorView.observe` wrappers for theorem statements |
| Integer memory | Limited | Typed cells plus typed load/store support Nat/index and mathematical signed-Int HBM values; no richer signed/unsigned width lattice yet |
| Randomness | Limited | Deterministic `tl.rand` with explicit source integer profiles, Philox rounds and canonical binary32 conversion; no mutable RNG or probabilistic model |
| Indirection | Limited | Typed index loads can feed pointer arithmetic for gather/paged-KV style data-dependent addresses (#1); no alias/bounds/page-ownership proof layer yet |
| Block pointers | Limited | `tl.make_block_ptr`, `tl.advance`, block-pointer load/store with checked-axis zero padding / store skip; no hardware/TMA behavior |
| Atomics / async / barriers | Limited | `tl.atomic_add` has an AlgKernel `Stmt.atomicAdd` marker, sequential single-program semantics, trace payload vocabulary, and a Real grid-merge sum theorem. `tl.atomic_xchg` / `tl.atomic_cas` now project to return-valued `Stmt.atomicRMW` markers and have single-cell RMW fold semantics, executable statement semantics, stateful trace emission, and a single-cell grid launcher relation with an explicit linearization witness. Other `tl.atomic_*`, `tl.async_copy`, `tl.async_wait`, and `tl.debug_barrier` lower to compute-facing failure markers only; async/TMA discipline remains documented but not implemented; no full scheduler, executable barriers, executable async copy semantics, TMA AST, or IEEE atomic semantics (#1) |
| Floating point fidelity | Limited | Exact mathematical and abstract cast/store layers, plus separate software bf16/fp32 models and guarded FP proofs; no full compiler/GPU conformance theorem (#1) |

## Expressiveness Matrix

This matrix answers a different question from the operator checklist: if a
user starts with a real Triton kernel, what kind of gap would block writing it
faithfully in the current Lean DSL?

| Pattern | Status | Gap type | Practical impact |
| --- | --- | --- | --- |
| Dense elementwise kernels | Mostly supported | Proof/theorem surface | Pointwise arithmetic, masks, casts, pointer values, and TensorView observation are available; richer dtype/memory claims still use the real abstraction. |
| Softmax / reductions / LayerNorm / Welford | Supported for current examples | Proof engineering | Core reductions, loops, masks, and TensorView wrappers exist; new kernels mainly need invariants and theorem packaging. |
| FlashAttention-style dense tiled kernels | Supported for FA-1 forward and FA-1 backward core surfaces | Proof engineering + limited semantics | Dot, transpose, causal/boundary masks, D-tail, 4D views, Real backward math, atomic-`dQ` launcher composition, strided stripped backward, and a 4D full-sequence backward wrapper are covered; async/shared-memory/hardware dot fidelity remain out of scope. |
| First-class pointer expressions | Limited | Surface + lightweight semantics | `ptrs := $(r) + offs`, pointer registers, pointer load/store, and pointer offset updates work for `RegionName × Nat`; no pointer casts/comparison/alias analysis. |
| Block pointers / `boundary_check` | Limited | Surface + sequential semantics | `tl.make_block_ptr`, `tl.advance`, zero-padded checked loads, and checked store-skip work; no `order`, non-zero padding, TMA, or hardware behavior. |
| Typed floating memory | Limited | Layer-dependent interpretation | Typed floating nodes erase to real for algorithm proofs; FP views retain source precision and casts under their selected numeric theory. This does not prove GPU memory/numeric conformance. |
| Integer / bool tensor memory | Limited | Dtype coverage | Typed cells plus typed load/store support Nat/index and mathematical signed-Int HBM values; no complete Triton integer-width lattice yet. |
| Indirect / gather addressing | Limited | Surface + view semantics (#1) | Typed index tensor loads can drive pointer arithmetic and ordinary masked loads; alias analysis, bounds proof, page ownership, and paged FA-1 equivalence are not modeled yet. |
| Active-lane memory bounds | Limited | Lean proof predicate (#1) | `Kernel.MemorySafe` checks direct region offsets, dynamic pointer addresses, mask activeness, and `boundary_check` block-pointer lanes against `RegionBounds`; no race freedom, frame theorem, or permission accounting. |
| Single-program write footprint/frame | Limited | Predicate-level frame contract + extraction helpers | `WriteFootprint := (RegionName × Nat) → Prop` and `BlockState.WriteWithin` state that an execution only modified cells inside a supplied footprint; `tileImage` / `activeTileImage` helpers extract direct, masked, and checked block-pointer store footprints. |
| RNG / dropout | Limited | Deterministic value semantics | Profiled `tl.rand` is modeled; complete dropout source/IO/FP proofs and state/probabilistic semantics remain separate obligations. |
| Atomics / async / shared memory / barriers | Limited | Atomic-add slice + concurrency boundary (#1) | `tl.atomic_add` has a proof-facing marker and Real trace/grid-sum theorem; `tl.atomic_xchg` / `tl.atomic_cas` have return-valued algorithm markers, single-cell RMW fold semantics, executable statement/trace integration, and a single-cell grid launcher relation; remaining unsupported atomic family members and async/barrier surfaces fail projection explicitly; async/TMA, shared memory, barriers, full scheduling, and IEEE atomic behavior remain gaps. |
| Whole-grid launch semantics | Limited | ND grid theorem surface + disjoint/atomic merge (#1) | `GridIndex`, `BlockState.withGridIndex`, `Kernel.ForAllPrograms`, and `ForAllProgramsSome` quantify per-program correctness; `Kernel.mergeFrames` handles pairwise-disjoint footprints, `Kernel.mergeFramesWithAtomic` handles selected Real atomic-add contributions, and `Kernel.GridLaunchedRMW` handles one order-sensitive RMW cell with an explicit linearization witness. No full race/scheduler/interleaved executor. |
| Python/Triton source ingestion | Gap | Front-end/lifter (#1) | Users must write Lean `triton { ... }`; decorators, Python-side constexpr execution, and general Python control flow are not parsed. |
| Type checking / pointer provenance | Limited | Optional checker (#1) | `Kernel.check` / `checkStrict` track register dtype/shape, pointer and block-pointer provenance, dtype mismatches, and basic block-pointer metadata; no bounds, alias, launch, or page-ownership proof. |

Recommended near-term priority for expressiveness is to remove core semantic
gaps before building a full Python lifter: stateful/probabilistic RNG and dropout integration (#1),
atomics/async/concurrency (#1), and bounds/memory-safety assumptions (#1).
A lifter is only useful for kernels whose operations are already representable.

## Unsupported or Not Yet Faithfully Modeled

- Full IEEE-754 floating-point semantics.
- Block-pointer hardware/TMA behavior and unsupported padding options beyond
  `"zero"`.
- Full CUDA/Triton pointer semantics beyond `RegionName × Nat` pointer values.
- Arbitrary pointer alias analysis beyond named-region equality.
- General Python/Triton JIT semantics, decorators, meta-parameter execution,
  and Python control flow outside the embedded `triton { ... }` block.
- Atomic-family members beyond the current limited `atomic_add` /
  `atomic_xchg` / `atomic_cas` algorithm slices.
- Async copy / TMA / shared-memory staging.
- Barriers and inter-program or inter-warp synchronization.
- Full grid launch execution. `GridIndex` / `Kernel.ForAllPrograms` provide a
  theorem surface for quantifying over every program instance in an ND grid,
  but VeriTile still does not model a sequential or concurrent launch executor,
  overlapping ordinary writes, races, full CUDA atomic memory ordering, or
  scheduling.
- Caches and performance hints such as `cache_modifier`, `eviction_policy`,
  `volatile`, or `is_volatile`.
- Higher-rank bracket slicing beyond the currently supported rank-1
  `[:, None]` / `[None, :]` forms. Use `tl.expand_dims(e, axis=N)` for
  explicit unit-axis insertion.
- Integer widths, overflow, signedness, and signed bitwise behavior. The `.nat`
  channel is mathematical `Nat`.

## Documentation Generation

There is no automatic documentation generator for this subset yet. A useful
future tool would extract the raw DSL syntax / `Op` constructors into a table,
then compare it against this document. That would catch drift such as
"implemented but undocumented" or "documented but no longer accepted".

For now this document is manually maintained because the important artifact
claim is semantic, not just syntactic: the gaps above require human judgment.
