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
source, and emitted PTX. Kernels were also run on an RTX 4090 and compared
with the model (`experiments/triton_differential/`). Other Triton releases
may differ.

### The reference compiler configuration

VeriTile's floating-point reading of a kernel is its meaning under one
configuration of Triton 3.7.1, the one in which the compiler changes the
written floating-point operations least. It is recorded in
`experiments/floating_point/triton-reference.txt`:

| setting | effect | Triton's default |
|---|---|---|
| `TRITON_DEFAULT_FP_FUSION=0` (the `enable_fp_fusion=False` option) | no multiply-add fusion; `--fmad=false` to ptxas | fusion on |
| `TRITON_F32_DEFAULT=ieee` | `tl.dot` on fp32 operands takes fp32 inputs | TF32 inputs |
| `DISABLE_PTXAS_OPT=1` | ptxas runs with `--opt-level 0` | optimized |
| `TRITON_DEBUG=1` (the `debug=True` option) | device assertions are kept, including the signed overflow check | assertions dropped |

A theorem about a kernel is a statement about the kernel compiled this way.
Under Triton's defaults the compiler may fuse, and a result that differs
from the theorem is then an effect of that optimization.

`DISABLE_PTXAS_OPT=1` also matters for integers. With the ptxas optimizer on
(Triton's default), `(-h).to(tl.int64)` and `tl.abs(h).to(tl.int64)` for an
int16 `h` holding -32768 give 32768 on an RTX 4090; the PTX Triton emits
(`neg.s16` or `abs.s16`, then `cvt.s64.s16`) and the model both give -32768,
and so does the GPU with the optimizer off. This is the only difference the
differential test (`experiments/triton_differential`) found between the two
settings.

What the configuration gives, as compiled
(`experiments/floating_point/reference_configuration/report.txt`):

- `a * b + c` is `mul.rn` then `add.rn`; `c - a * b` is `mul.rn` then
  `sub.rn`; `tl.fma` is the only fused form (`fma.rn`). With fusion on, the
  compiler fuses `a * b + c`, `c - a * b`, a product assigned to a name and
  added later, and the product inside a `tl.sum` step, and emits the other
  operations without a rounding modifier.
- The LLVM IR carries no fast-math flags, and `(a + b) - b` keeps both
  operations. `a * 2.0` is emitted as `a + a`, which has the same value.
- `tl.dot` on fp32 operands has no TF32 input precision.
- **Integer overflow depends on `debug`.** For `+`, `-` and `*` below 64
  bits, debug mode computes the result in int64 and asserts that it fits
  (`int32 overflow detected for operation add`); without it the same kernel
  wraps. The DSL states both, as the machine models `MachineModel.tritonDebug R`
  and `triton R` (see "Integer overflow"). Debug mode leaves the
  floating-point instructions unchanged.

LLVM's `O3` pass pipeline has no switch in Triton 3.7.1 and runs under this
configuration too. Without fast-math flags it does not reorder or merge
floating-point operations; the cases above are what was observed.

What the configuration does not settle. These are how Triton lowers the
operation, not optimizations, and no setting changes them:

- **fp32 `/` is `div.full.f32`**, which is not the correctly rounded
  quotient; `tl.div_rn` is `div.rn.f32`. `tl.sqrt` and `tl.rsqrt` are
  `sqrt.approx.ftz` and `rsqrt.approx.ftz`, `tl.exp` goes through
  `ex2.approx`, and `tl.sqrt_rn` is `sqrt.rn.f32`. The rounded-real
  semantics below gives fp32 `/` its own rounding with a wider error bound,
  and no property of it is assumed without evidence.
- `tl.log`, `tl.log2`, `tl.sin`, `tl.cos` and `tl.erf` compile to inline
  polynomial code, which is not correctly rounded either.

### What a floating-point equivalence claims

Floating-point equivalence is read in the rounded-real semantics
(`VeriTile/Triton/Float/Rounded/`):

- A value is a real number, an infinity or NaN. Every primitive is its exact
  function followed by one rounding. The rounding has no definition. It
  satisfies axioms: results lie on the format's grid, the error is bounded
  for each instruction kind (correctly rounded operations, `div.full`,
  each library function, tensor-core steps), and it is monotone and odd.
  No operation has a concrete floating-point definition.
- A rule such as associativity is a hypothesis about the rounding, admitted
  by a two-gates row. It is not an identity of the hardware: the gates bound
  the bias and the peak error of the rewrite, not bit equality.
- No rule is used without a row. Commutation of `+` and `*` holds for every
  rounding (`Rounded.commutation_of_axioms`), and it is still the admitted
  rows `ADD-COMMUTE` and `MUL-COMMUTE`.
  A fact that holds only for IEEE rounding, such as a large number absorbing
  a small one, is not a rule and cannot be combined with an admitted rule.
  `a * 1 = a`, `a / 1 = a`, `exp(0) = 1` and `exp(-∞ - x) = 0` are admitted
  rows (`MUL-ONE`, `DIV-ONE`, `EXP-ZERO`, `EXP-NEG-INF-SUB`).
- The rounding that does not round satisfies the axioms and admits the
  table (`exact_admitsTable`), so the hypotheses are consistent.
- For fp32 the table as a whole forces `+`, `-`, `*` and `/` to be exact
  (`admitted_fp32_exact`, `admitted_fp32_div_exact`): fp32 arithmetic comes
  out as real arithmetic. A conversion to a narrower type, a library
  function such as `exp` and a tensor-core step still round.

A pair of kernels then falls in one of three classes:

| class | what is proved |
|---|---|
| specification | the outputs agree under every rounding that admits the rule table |
| refutation | some rounding that admits the table, by default the one that does not round, and some admissible input give different outputs |
| unknown | neither |

A refutation over the reals is therefore a refutation. A pair that agrees
over the reals and differs only through an effect the table does not cover
is unknown until a finer rounding that still admits the table separates it.
A refutation says the two kernels compute different functions; it does not
say the difference is visible on a GPU.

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

The floating-point reading of a kernel is one correctly rounded operation per
source operation, with `a * b + c` as a rounded product followed by a rounded
sum and `tl.fma` as the only fused form. Triton 3.7.1 produces that code only
under these premises, which a claim about a compiled kernel must state:

- **`enable_fp_fusion=False`.** With the default (`True`) the compiler fuses
  `a * b + c`, `c - a * b`, a product assigned to a name and added later, and
  the product inside a `tl.sum` step into one `fma`, and emits the remaining
  `mul.f32` / `add.f32` without a rounding modifier, which lets the PTX
  backend fuse further. The fused pattern is chosen by the compiler, so it has
  no source-level description. With the option off every operation is
  `mul.rn` / `add.rn` / `sub.rn`. This premise covers scalar arithmetic only;
  it says nothing about `tl.dot`, which is described below.
- **fp32 `/` is `div.full.f32` on NVIDIA targets** under either setting. That
  instruction is not the correctly rounded quotient; `tl.div_rn` is.
  `tl.fdiv(x, y)` is the same instruction as `/`, also with
  `ieee_rounding=True`, which Triton 3.7.1 ignores; it takes two fp32 or two
  fp64 operands (fp16 and bf16 do not compile, integers are rejected). A Python
  float there is an fp32 tensor. A branch of a choice on constexprs whose type is
  not that of the other operand has no value, since Triton rejects the kernel
  there. Likewise
  `tl.exp`, `tl.sqrt`, `tl.rsqrt` and `tl.exp2` lower to approximate
  instructions and `tl.sqrt_rn` is the rounded root. `tl.log`, `tl.log2`, `tl.sin`,
  `tl.cos` and `tl.erf` compile to inline polynomial code (`fma.rn.ftz.f32`
  steps, and `ex2.approx.ftz.f32` inside `tl.erf`), which is not correctly
  rounded either. The `.ftz` forms flush subnormal inputs and results to
  zero. The model's unary functions for these operations are parameters; a
  model of a compiled kernel has to describe these routines.
- **Conversions to fp8 saturate.** On sm_90 Triton 3.7.1 converts fp32,
  fp16 and bf16 (through fp32) to `float8e4nv` and `float8e5` with
  `cvt.rn.satfinite`: round to nearest even, and a finite value beyond the
  range becomes the largest finite value of its sign (448 for e4m3, 57344
  for e5m2) rather than an infinity. A model of these conversions has to
  clamp the same way. int32 has no direct fp8 conversion; integer to fp16
  or bf16 is one `cvt.rn` rounding, which the DSL reproduces by converting
  through fp64, exact for every int32.
- **`tl.softmax` is the source composite.** Triton 3.7.1 defines
  `softmax(x, dim=None, keep_dims=False, ieee_rounding=False)` as
  `exp(x - max(x, dim)) / sum(exp(...), dim)` with `dim` defaulting to 0,
  and it compiles to the same PTX as that composite at fp32, fp16 and bf16.
  The DSL lowers `tl.softmax` to the composite, so each step has the type
  and rounding of the corresponding operation. Its division is
  `div.full.f32` for either `ieee_rounding` value, so the flag is accepted
  and has no effect. With `keep_dims=False` a `dim=1` softmax subtracts a
  rank-reduced maximum, which broadcasts against the last axis as in Triton.
- **`fp_downcast_rounding`.** `x.to(dt, fp_downcast_rounding=m)` and
  `tl.cast(x, dt, fp_downcast_rounding=m)` accept `"rtne"` (the default
  rounding) and `"rtz"`, as Triton 3.7.1 does. Triton allows the option only
  on a narrowing floating conversion; on a same-type cast it returns the
  operand. Of the `"rtz"` conversions only fp32 to fp16 (`cvt.rz.f16.f32`),
  bf16 (`cvt.rz.bf16.f32`) and `float8e5` (`cvt.rz.f16.f32`, then the high
  byte, which truncates) compile for sm_90; fp64 sources and the other fp8
  conversions fail in Triton's backend, and the DSL rejects them, also where the
  operand is a `tl.load` in place. An `"rtz"`
  conversion lowers to `Op.castFloatTowardZero`, which a rounding model rounds
  with `RoundingModel.roundTowardZero` and floating execution with the
  `castTowardZero` callback; execution fails without that callback.
- **`tl.sigmoid` is a composite in Triton.** Triton 3.7.1 defines it as
  `1 / (1 + exp(-x))` (`language/standard.py`), which on fp32 compiles to
  `0 - x`, a multiply by `log2(e)`, `ex2.approx.f32`, an add of `1` and
  `div.full.f32`: five roundings. The DSL keeps `tl.sigmoid` as one
  `Op.sigmoid` node, which the floating-point model evaluates with its
  `.sigmoid` unary function. A model of a compiled kernel has to define that
  function as this composite; a single correctly rounded sigmoid is not
  what the GPU computes.
- **The order of a `tl.sum` is fixed by the launch layout, not by the
  source.** For up to 32 lanes on one warp it is a butterfly tree with the
  widest stride first: with lane `i` holding element `i`, 8 lanes give
  `((x0+x4)+(x2+x6)) + ((x1+x5)+(x3+x7))` (read off the shuffle strides; the
  lane assignment itself was not observed). More lanes first add within a
  thread, and with several warps the per-warp results are combined through
  shared memory, so the tree changes with the lane count and `num_warps`.
  Floating-point theorems therefore take the reduction schedule as an
  explicit parameter; a claim about a compiled kernel has to supply the
  schedule of its layout.
- **The arithmetic inside `tl.dot`.** `acc += tl.dot(a, b)` becomes a dot
  with `acc` as its accumulator operand, with no separate addition, and the
  order and fusion of the products are the hardware's. The DSL keeps the
  written options on the dot node and leaves its arithmetic to the model's
  `dot`.

The fused forms and the reduction trees are recorded in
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

## Source text

The text inside `triton { … }` is Triton source: it can be pasted back into a
Python kernel. It is read as Python, in a handwritten body and in the body of
`with_triton_signature` and `with_triton_call` alike: a suite is `:` and an
indented block, `;` separates two statements on a line, a statement continues
inside brackets or after `\`, and a comment starts with `#`. A tab counts to the
next multiple of 8, as in Python, and tabs and spaces that Python cannot order
are an error. A Lean value is
used by its name: a parameter of the definition, a `let` before the block or a
definition of the file, of type `Nat`, `Int`, `ℝ` or `Bool`, is a constexpr of
the kernel. An expression of such names and numbers is computed as Python
computes it (`k // 2` rounds down for a negative `k`). A length, a shape and a
loop count need a name of type `Nat`.

A name that the kernel assigns is a variable from there on and no longer a
constexpr; `n = n - 1` reads the constexpr on the right. As in Triton, an `if`,
`for` or `while` that is decided at run time cannot make a constexpr a
variable: assign it before the statement. A scalar of the header is an argument
of the call, also where a Lean parameter has the same name. A name that Lean
reserves, such as `partial` or `section`, is written as in Python.

```lean
def kernel (X Y : RegionName) (n B : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  for i in range(0, n):
    x = tl.load(X + i * B + tl.arange(0, B))
    if i > 0:
      x = x + 1.0
    tl.store(Y + i * B + tl.arange(0, B), x)
}
```

Spellings of Lean are rejected with the Triton spelling in the message
(`tests/lean/SourceText.lean`):

| Not accepted | Write |
|---|---|
| `$(K)`, a Lean term | `K`; name another term with `let` before the block |
| `for … { }`, `if … { }`, `while … { }` | `:` and an indented suite |
| `x := …` | `x = …` |
| `tl.for i in n`, `tl.static_range i in n` | `for i in range(n)`, `for i in tl.static_range(n)` |
| `tl.if` | `if` |
| `«name»` | the name |
| `-- comment` | `# comment` |
| `boundary_check=([0] : List Nat)` | `boundary_check=(0,)` |
| `tl.make_block_ptr(X, base=b, …)` | `tl.make_block_ptr(X + b, …)` |

The passes of the DSL write and match an internal form of the body,
`lowered_triton { … }`, which has such marks. A kernel does not use it; a test
or a proof does when it states the program that a kernel becomes, and so does a
Lean `macro` that makes a kernel. `scripts/convert_source_text.py` rewrites
bodies in the older spelling.

### Calls

A call is read as Python reads it, by one reader for a handwritten body and
for the body of a call (`VeriTile/Triton/DSL/PythonReader.lean`).
`VeriTile/Triton/DSL/Signatures.lean` holds
one table with the parameters of every function, method and loop iterator of
Triton 3.7.1 that the DSL supports: their names, order, defaults and the method
form. The arguments of a call are bound to it, so every spelling of a call is
the same kernel, and a wrong call has Python's error: a missing argument, too
many, one given twice, an unknown keyword (`tests/lean/CallSpellings.lean`):

| Also written | Is |
|---|---|
| `tl.sum(m, 1)`, `tl.sum(axis=1, input=m)`, `m.sum(1)`, `m.sum(axis=1, keep_dims=False)` | `tl.sum(m, axis=1)` |
| `m.sum(1).sum(0)`, `(tl.load(X + o)).sum()`, `t[0].sum(0)` | the call with its operand in place |
| `x.reshape(2, 8)`, `tl.reshape(x, (2, 8))` | `tl.reshape(x, [2, 8])` |
| `m.T` | `tl.trans(m)` |
| `tl.math.exp(x)`, `triton.language.exp(x)` | `tl.exp(x)` |
| `tl.extra.cuda.libdevice.tanh(x)` | `libdevice.tanh(x)` |
| `p.load()`, `p.store(x)` | `tl.load(p)`, `tl.store(p, x)` |
| `tl.load(p, None, None)`, `boundary_check=None` | `tl.load(p)` |
| `tl.arange(0, end=8)`, `tl.range(8, step=2)`, `for (i) in range(8):` | `tl.arange(0, 8)`, `tl.range(0, 8, 2)`, `for i in range(8):` |
| `print("x", x)` | `tl.device_print("x", x)`, which has no effect on the result |
| `assert c, "m"` | `tl.device_assert(c, "m")` |
| `max(a, b, c)` | `max(max(a, b), c)`; `tl.maximum` in place of `max` when one of the values is a tensor |
| `tl.sum(m, axis=1 - 0)` | `tl.sum(m, axis=1)` |
| `tl.expand_dims(m, (0, 1))` | `tl.expand_dims(tl.expand_dims(m, 0), 1)` |
| `a, b = m.shape`, `m.shape[-1]`, `len(m.shape)` | the lengths of `m` |
| `t = [a, b]`, `t = (a,)` | a tuple |

A name that `triton.language` does not have, a name that it has and the DSL does
not support, a name that is no method of a tensor and a function of Python each
have their own error. A statement that a kernel cannot have (`try`, `with`,
`break`, `continue`, `def`, `class`, `return x`, an assignment to `x[0]`, …) is
rejected by its name, and a string that is not closed is reported on its line
(`tests/lean/PythonStatements.lean`).

### Spellings that Triton rejects

Spellings that Triton 3.7.1 rejects and that would change the kernel are
rejected here too (`tests/lean/TritonOnlySpellings.lean`):

| Not accepted | Write |
|---|---|
| `tl.toReal(x)` | `x.to(tl.float32)` |
| `tl.zeros(shape)`, `tl.full(shape, v)` without a dtype | `dtype=tl.float32`, or another type |
| `-inf` | `-float("inf")` |
| `tl.split(x, 0)` | `left, right = tl.split(x)` |
| `tl.logical_and`, `tl.logical_or`, `tl.logical_not`, `tl.bitcast` | `a & b`, `a \| b`, `not a`, `tl.cast(x, dtype, bitcast=True)` |
| `true`, `false` | `True`, `False` |
| `(1.0).to(dtype)`, `K.to(dtype)` of a constexpr number | `tl.cast(1.0, dtype)`, `tl.cast(K, dtype)` |
| `x.y = 1` | an assignment to a name |
| `tanh`, `triton_tanh`, `silu`, `leaky_relu`, `_div_up` without a definition | `libdevice.tanh`; `x * tl.sigmoid(x)`; `tl.where`; `tl.cdiv`; or pass the helper function to the call |

An operand of a type that Triton 3.7.1 rejects is rejected here as well
(`tests/lean/OperandTypes.lean`):

- `tl.exp`, `tl.log`, `tl.sqrt`, `tl.sin`, `tl.erf`, `tl.floor`, the
  `libdevice` functions and the others of this kind take a floating operand.
  An integer is rejected, also a Python integer: `tl.exp(1)` does not compile.
- `tl.div_rn` takes fp32 tensors; one of the two operands may be a Python
  number. `libdevice.pow` takes no integer base, and no Python float beside an
  fp64 operand. `tl.umulhi` takes 32- and 64-bit integers.
- `tl.join`, `tl.interleave` and `tl.cat` take two tensors; a Python number is
  not a tensor there, and two float types or two widths do not compile.
- `/`, `//`, `%` and `tl.cdiv` reject a signed operand beside an unsigned one.
  A Bool tensor is unsigned for them, and `tl.program_id` is int32.
- A variable keeps one integer type: `r = i` before an `if` or a loop and
  `r = u` inside it is rejected for an int32 `i` and a uint32 `u`.
- A bitcast keeps the size of the type. An integer or a Bool has no conversion
  to an 8-bit float.
- `tl.multiple_of`, `tl.max_contiguous` and `tl.max_constancy` take integers
  known when the kernel is compiled: one value, or a list or tuple with one
  for each axis (`tl.multiple_of(x, [2, 4])`). Another number of values is
  rejected; `tl.multiple_of` takes one on a scalar. The first operand may be a
  pointer argument. `tl.zeros_like` takes a tensor, `tl.assume` a Bool, and
  `tl.reduce_or` needs its `axis`.
- A condition is an integer, a Bool or a tensor, never a Python float: `if 1.5:`
  is rejected, and so is `if n / 2:` for a constexpr `n`. `and` and `or` give the operand at which Triton stops, so
  `if a > 0 and 0.0:` is rejected too, and `if 1.5 and a > 0:` is accepted.
  `if n > 5 and 1.5:` on a constexpr `n` is a float for some values of `n` only:
  the kernel is accepted and has no execution for these.
- The condition of `tl.static_assert` must be known when the kernel is
  compiled. One on constexpr arguments stays in the kernel: for arguments
  that make it false Triton does not compile the kernel, and the kernel has no
  execution here.
- `print`, `tl.device_print` and `tl.static_print` change no value, and
  `tl.device_assert` and `assert` only stop the program. Their arguments are
  evaluated like those of any other call: a load or an atomic among them stays
  in the kernel, and a name that is not defined is an error.
- `tl.device_assert(c, "m", mask=m)` and `assert c, "m"` do nothing without
  `debug=True`. With it, the program stops when `c` is false on a lane where
  `m` is true. The kernel has a statement that has no value exactly then, under
  `MachineModel.tritonDebug R` and in the strict mode, and that changes no
  value otherwise. `c` and `m` are Bools: Triton does not compile another type
  with `debug=True`.

An error stands at the smallest statement or expression that is wrong, in the
text the author wrote (`tests/lean/ErrorMessages.lean`). This holds for
`triton { … }` and for the body of a call, also where a pass writes the body
anew (`tests/lean/PastedErrorPlaces.lean`), and for the text of a helper
function where it is defined; what only a call shows about that text stands at
the name of the function in the call. A function that Triton 3.7.1 does
not have and one that the DSL does not support have different messages.

The types of the arguments and the ports come with the call, not with the
body; see [Argument types](#argument-types). The passes of the DSL also have
names of their own, such as `tl.call_signature` and every
name that starts with `tl.__`. A kernel that writes one is rejected.

## Unsigned integers

The DSL keeps unsigned values on the natural numbers. Triton 3.7.1 converts
an int32 operand beside a uint32 operand to uint32 (`i + u`, `i - u`,
`tl.maximum(i, u)`, `i < u`), checks unsigned `+`, `-` and `*` for overflow
(see "Integer overflow"), and rejects `i // u` and `i % u`.

- A variable assigned from a load of a region declared `tl.uint32`, directly
  or through a pointer variable into that region, is recorded as unsigned
  32-bit. The record follows the value: an expression with a uint32 operand
  in `+ - * // % & | ^ << >>`, unary `-` and `~`, `tl.where`, `tl.maximum`,
  `tl.minimum`, or a conversion to `tl.uint32`, is uint32, and so is a
  variable assigned or updated (`+=`, `-=`, `*=`) from one.
- uint32 `+`, `*`, `u - v` and `-u` are recorded as checked uint32 results
  (see Integer overflow below): `triton R` keeps their low 32 bits, so
  `u - v` with `u < v` is `2^32 + u - v`; `tritonDebug R` has a value only
  for a result in `[0, 2^32)`, as Triton's debug-mode check stops the program
  otherwise; `exec` reduces them modulo 2^32. `<<` is not checked and keeps
  the low 32 bits in every mode. `~u` is
  `2^32 - 1 - u`, and a uint32 value converts to bf16 or fp16 with one
  rounding.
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
- A lane whose shift count is outside `[0, width)` is a poison lane (see
  "Poison lanes" in the memory section). LLVM reads a negative count
  (`l << l`, `l >> -1`) as the width or more.
- Signed integer arithmetic is checked as described in "Integer overflow".
- A computed signed value such as `i - 100` has the mathematical `.int` type.
  `>>` on it is Triton's arithmetic shift (`arith.shrsi`), the floor division
  by `2^count`, and `<<` keeps the low bits of the product with `2^count`. `&`, `|` and `^` act on the
  two's-complement bits at the wider of the two operands' types: the
  operands are read modulo `2^width`, combined, and the result read back as
  signed. An int64 operand makes the width 64, so an int32 value beside it is
  widened as in Triton; a value with no recorded type is int32. A Python
  integer takes the other operand's type and must fit it.
- Premise that remains: signed integer arithmetic does not leave its type's
  range. The DSL computes signed values on mathematical integers.

Evidence: `experiments/floating_point/triton_source_facts/report.txt`,
"int32 beside uint32" and "uint32 arithmetic".

## Integer overflow

Triton 3.7.1 gives integer `+`, `-` and `*` below 64 bits two meanings.
Without `debug=True` they wrap at the operation's type. With `debug=True`,
`binary_op_sanitize_overflow_impl` computes both operands in int64 and
asserts that the result lies in the type's range, signed or unsigned, and
the program stops otherwise. The DSL records each such operation with its
Triton type, and a **machine model** chooses the meaning.

- **The record.** `Op.natFit c e` and `Op.intFit c e` mark an integer result
  with an `IntCheck`: the Triton type (`IntType`: signedness and width) and
  a `FitKind`. `checked` is an operation Triton sanitizes (`+`, `-`, `*`,
  unary `-` as `0 - x`, the updates `+=`, `-=`, `*=`, and these inside jit
  helpers such as `tl.cdiv`). `wraps` is an operation that wraps in every
  configuration (`<<`, `tl.abs`, which is `math.absi`). `undefined` is a
  result LLVM leaves undefined: signed `//` and `%` of the type's least value
  by -1 (`sdiv`, `srem`).
  The type of an operation is the wider operand type, a Python integer
  taking the type of the tensor beside it, and int32 for a value with no
  recorded type (program indices, `tl.arange` and `range` indices). An
  integer call argument is a tensor of its declared type, and the
  declaration is required: Triton 3.7.1 types an unannotated Python integer
  by its value at each call (`mangle_type` gives `i32` up to 2^31 - 1, `i64`
  above it and `u64` from 2^63), so a kernel whose integer argument is not
  annotated is a different program for different calls. The source
  annotates it (`n: tl.int32`, `n: tl.int64`), Triton then uses that type
  for every call, and the call signature repeats it (`.i32`, `.i64`; `.u32`
  and `.u64` through `integer_args`). A signature has no untyped integer,
  and source correspondence rejects an integer argument whose Python
  parameter is not annotated with the same type.
- **Machine models.** `MachineModel` pairs a floating-point `RoundingModel`
  with an `IntMode` (`VeriTile/Triton/Float/MachineModel.lean`), and
  `execR M` runs a kernel under `M`:
  - `.exact`: signed results are mathematical integers and unsigned results
    keep their low bits. This is `exec`, and a rounding model `R` written
    where a machine model is expected means `{ round := R, int := .exact }`,
    so `⊨[R]` keeps its meaning.
  - `triton R` (`.wrap`): Triton 3.7.1 without `debug=True`. Every recorded
    result is reduced to its type, two's complement for signed types; an
    `undefined` result outside its type has no value.
  - `MachineModel.tritonDebug R` (`.trap`): `debug=True`. A `checked` result
    below 64 bits outside its type stops the program; int64 and uint64 and
    `wraps` results wrap; an `undefined` result outside its type has no
    value.
  - `MachineModel.strict R` (`.strict`): every recorded result must lie in
    its type.
- **Simulation.** A run that succeeds in the strict mode gives the same
  final state in every mode (`execR_of_strict`,
  `VeriTile/Triton/Float/IntSimulation.lean`), the state it ends in with
  mathematical integers (`exec_of_strict`). So a kernel whose integers stay in
  their types is correct on Triton, with and without `debug=True`, once it is
  correct over the reals.
- **Standard launches.** `io ⊨[M] f` states that in configuration
  `M : TritonConfig` every standard launch of `io` computes `f` over the reals
  and accesses no memory outside its buffers
  (`VeriTile/Triton/Memory/KernelSpec/StandardLaunch.lean`). A launch is
  standard when Triton accepts every tile shape and integer constant of the
  kernel and every window of the program ends by 2^31. `io ⊨[M, P] f` puts a
  condition `P` on the program index instead. `Kernel.NoOverflow`
  (`VeriTile/Triton/Memory/NoOverflow.lean`) says that a run succeeds in the
  strict mode; `Implements.toTriton` combines it with the real correctness
  theorem. The `TritonCorrect.lean` file of each example in `bench/examples`
  states `io ⊨[M] f` for every kernel of the example.
  A kernel with a loop runs to the same state in the strict mode as with
  mathematical integers, segment by segment
  (`VeriTile/Triton/Memory/StrictLoop.lean`): the loops of OnlineSoftmax,
  Welford and FusedLayerNorm read `pid * stride + i` per iteration, and the
  Sinkhorn loops of the HyperConnections matrix kernels compute no integer.
  In the masked kernels the offsets are computed for every lane before the
  mask, so the whole window is bounded, not only its active lanes.
  In `x + row * nCol + cols` the two offsets are added to the pointer one at
  a time, so only `row * nCol` is an int32 result; the window condition is
  slightly stronger there than the kernel needs.
  These statements are about the kernel with real-valued floats; the fp32
  rounding is not part of them.
- **Equivalence with Triton's integers.** `original ≡[M, R] candidate`
  compares two kernels in configuration `M : TritonConfig` in every standard
  launch of the original, for every program id
  (`VeriTile/Triton/Float/Rounded/KernelPair.lean`). That the candidate
  compiles and that no integer of either kernel leaves its type are proved,
  not assumed (`VeriTile/Triton/Float/Rounded/KernelRun.lean`).
- **Carrier rules stay in every mode.** A loop count or `tl.arange` bound written as a difference of
  int32 indices must not be negative (`Op.natRequire`), signed `%` requires its quotient to be defined, an
  integer `tl.sum` requires its partial sums to be defined (see below), and
  a division by zero has no value. These are conditions of the DSL's value
  representation, not of a Triton configuration; in the exact mode the `%`
  and `tl.sum` conditions always hold.
- **Not recorded, because the result stays in its type**: other `//` and
  `%`, `&`, `|`, `^` and `>>`, and `tl.umulhi`. A conversion to a narrower signed
  type is its own operation (`Op.intToSigned`), which keeps the low bits in
  every mode, as Triton's truncation does. Pointer arithmetic adds an offset
  whose own computation is recorded. The internals of `tl.rand` and the
  Philox functions are not recorded.
- **Loop increments.** Triton 3.7.1 lowers `for i in range(a, b, s)` to
  `scf.for` over the promoted integer type of `a`, `b` and `s`, usually
  int32. Its LLVM form adds `s` with a wrapping `add` and continues while
  `i + s < b`, with no check even with `debug=True` (offline compilation of a
  loop with int32 bounds and step). When the last `i + s` leaves the type it
  wraps, and the loop does not end at `b`. In `triton R`, `tritonDebug R` and
  the strict mode a stepped loop (`forRange`, `forRangeDyn`, `forRangeInt`)
  has a value only when its last index plus the step is below 2^31
  (`MachineModel.LoopEnds`); `exec` and the exact mode end it at `b`.
  `range(n)` (`forLoop`) always ends, as its last index plus 1 is `n`. A loop
  with int64 bounds has an int64 index in Triton, so the condition is
  stronger than it needs to be there.
- **Integer atomics.** Triton 3.7.1 lowers `tl.atomic_add` on integer
  storage to `tt.atomic_rmw` (LLVM `atomicrmw add`), which keeps the low bits
  of the sum at the storage width and is not checked even with `debug=True`.
  The lowering records the element type on the statement
  (`Stmt.atomicAdd … (some c)`): uint32 and uint64 regions, an int32 element,
  and the int64 carrier `.int`. `exec` and the exact mode ignore it. `triton R`
  and `tritonDebug R` both wrap the sum, and the strict mode has no value for
  a sum outside the type (`IntMode.atomicFit?`), so the simulation theorem
  covers atomics too. A `.nat` region declared without an unsigned type
  records no width and is read exactly. `max`, `min`, `xchg` and `cas` never
  leave the range of their operands and need no record.
- **An int8 `tl.dot`** has an int32 result (`semantic.dot`), accumulated
  with no overflow check even with `debug=True`. `triton R` and
  `tritonDebug R` read `Op.dotInt` as an int32 result that keeps its low 32
  bits, the strict mode has no value for a sum outside int32, and `exec`
  keeps the exact sum. The accumulator of `tl.dot(a, b, acc)` is added inside
  the dot, so that sum is recorded as wrapping too; `acc + tl.dot(a, b)` is
  an ordinary checked `+`.
- **An integer `tl.sum`** adds pairwise in a reduction tree whose order is
  not specified. Each partial sum lies between the sum of the negative lanes
  and the sum of the positive lanes, and some order of addition reaches each
  of them. For a signed sum below 64 bits the DSL records the total and
  both of those sums as `checked` results: under `tritonDebug R` the sum has
  a value only when all three lie in the type, and under `triton R` it is the
  total modulo the width, which every order of addition gives. An unsigned
  sum, or a sum of nonnegative indices, records only the total.
- **Lemmas.** `VeriTile/Triton/Core/IntegerFit.lean` states each type's
  range, `IntCheck.fitNatAll_strict_of_forall` and
  `IntCheck.fitAll_strict_of_forall` discharge a strict check from a bound on
  every lane, and `IntCheck.fit_of_strict` gives the other modes. The wrap
  `IntType.wrap` is opaque to the kernel, which would otherwise add 2^63 one
  successor at a time; `IntType.wrap_of_range` states that an in-range
  value is its own wrap.

Evidence: Triton 3.7.1 `language/semantic.py`
(`binary_op_sanitize_overflow_impl`, called by `add`, `sub` and `mul`;
`floordiv` and `mod` call `create_sdiv` and `create_srem`), and offline
compilation with and without `debug=True` of kernels for each operation
above.

### The type of an integer expression

Every integer expression has the type Triton 3.7.1 gives it. One function
of the DSL (`integerTypeIn`) computes it, and a kernel whose integer
expression it cannot type is a defect of the library, reported as such,
never a rejection of the kernel. The rules:

- Every assignment makes a tensor: after `n = 4`, `n` is int32; after
  `n = 3000000000` it is uint32 (the first of int32, uint32, int64 and
  uint64 that holds the value). Only a written integer, a constant of the
  kernel and the index of `tl.static_range` are Python integers.
- A Python integer beside an integer tensor in `+`, `-`, `*`, `/`, `//`,
  `%`, `&`, `|`, `^`, `<<`, `>>`, `tl.where` and `tl.cdiv` takes the
  tensor's type, which must hold it (`binary_op_type_checking_impl`).
- In a comparison, `tl.maximum`, `tl.minimum`, `tl.umulhi` and `tl.abs`, and
  beside a Bool tensor, a Python integer first becomes a tensor of its own
  type, and the two operands are promoted: `l < 2**63` compares an int64
  tensor in uint64, `tl.abs(3)` is an int32 tensor and `tl.umulhi(3, 5)` is
  computed in int32. `tl.where(c, -1, 3000000000)` is rejected, as in Triton:
  the common type of the branches is uint32. Beside an fp64 tensor the integer
  becomes fp64 in one step, so `g == 16777217` compares with that number and
  not with its fp32 value.
- `tl.abs`, `tl.maximum`, `tl.minimum`, `tl.sqrt` and the other float functions
  make tensors of Python numbers: the result of `tl.abs(3.5)` and of
  `tl.maximum(True, 2.5)` is an fp32 tensor, and a loop or an `if` that gives
  the variable another type is rejected. `tl.maximum(True, False)` is a Bool
  tensor (`tests/lean/WrittenIntegerTensors.lean`).
- A Python integer outside 64 bits is rejected wherever it becomes a tensor:
  beside a tensor, assigned, stored, as `other=`, as a pointer offset.
  Python arithmetic on Python integers has no such limit.
- `a //= e`, `%=`, `&=`, `|=`, `^=`, `<<=` and `>>=` are `a = a op e`.

This was compared with Triton 3.7.1 on 271 kernels, each with 23 integers
at the edges of the types (127 to 2^64 and -1 to -2^63 - 1): accepted or
rejected, the DSL agrees with Triton on every kernel except those that use
a form listed in this document as unsupported. `tests/lean/PythonIntegerRange.lean`
and `tests/lean/IntegerTypingAlignment.lean` keep one case of each form that
once differed. The comparison is of acceptance, not of computed values.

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
Parser support does not itself prove termination or operation/hardware
fidelity.

These Python forms are read as Triton 3.7.1 reads them
([AcceptedForms.lean](https://github.com/VeriInfra-Lab/VeriTile/blob/main/tests/lean/AcceptedForms.lean) checks each against
the form written out):

- Statements: `pass`, a docstring, `a; b`, `return` inside an `if`,
  `(a, b) = (x, h)`, `r: tl.constexpr = 4`, and `assert c`. An expression that
  starts with a name may stand alone on its line.
- `a if c else b`, `and`, `or`, `not`, the builtins `max(a, b)` and
  `min(a, b)`, and `x is None`. `max` and `min` of constants are Python's;
  when one value is a tensor they are `tl.maximum` and `tl.minimum`, so of a
  NaN and a number they give the number. `and` and `or` give an operand, as in
  Python: `b and 2.5` is 2.5 or False, `n or 3` is `n` or 3, and only two or
  more tensors are joined to a Bool (`tests/lean/PythonLogicAndIndices.lean`). Under a condition
  that is a tensor, the branches of `a if c else b` must have one shape and
  one type; Triton rejects others. Under a constexpr condition Triton visits the
  chosen branch only; a Python integer there beside an int32 tensor in the other
  branch is int32, and one beside a tensor of another integer type is rejected,
  because the type of the result would depend on the condition.
- A tuple where a list is read (`tl.zeros((4, 2), tl.float32)`), and
  `x.shape`, `x.shape[0]` and `x.T`.
- The parameter names of the functions of `triton.language`
  (`tl.exp(x=a)`, `tl.where(c, x=a, y=b)`, `x.to(dtype=t)`), and its optional
  arguments by position (`tl.load(X, mask, 0.0)`). A name the function does
  not have is rejected.
- `offset + pointer`, which is `pointer + offset`.
- Operands of two types are converted to one type by the rules of
  `computation_type_impl`: a Bool takes the other type; fp16 beside bf16
  gives fp16; the wider integer type wins, and at equal width the unsigned
  one.

### Control and Program IDs

- `tl.program_id(axis)` and `tl.program_id(axis=axis)` where `axis` is a
  numeric literal or a constexpr name. As in Triton 3.7.1, a literal axis other
  than 0, 1 or 2 is rejected (also for `tl.num_programs`); a named axis is not
  checked at expansion time. The runtime state stores `pids : Nat → Nat`,
  so every axis is total.
- `tl.num_programs(axis)` and `tl.num_programs(axis=axis)`: the
  launch-grid dimension along `axis`. The runtime state stores
  `numPids : Nat → Nat` (default `1` on every axis — one program per
  unspanned axis); `BlockState.withGridIndex` sets it to the actual grid
  dimensions when instantiating per-program states, so under an ND launch
  (#1 / `Launch.Grid`) `tl.num_programs` reads the true grid extent.
- `for i in range(n):`, `for i in range(a, b):` and `for i in range(a, b, c):`.
  The index is an int32 tensor. A bound may be a literal, a constexpr name, a
  runtime value or an expression of these. The loop is `Stmt.forRangeDyn`,
  proved through `forRangeDyn_inv`. The body of `with_triton_signature` and
  `with_triton_call` gives `Stmt.forLoop` (`forLoop_inv`) or `Stmt.forRange`
  (`forRange_inv`) when every bound is a constexpr.
- `for i in tl.static_range(n):` is `Stmt.forLoop` with a Python integer as
  its index. Unroll and pipeline attributes are not modeled. The index keeps
  the number of the last iteration after the loop, and the number from before
  where the loop runs no iteration; after a `range` or `while` loop or a
  runtime `if` around the loop it has the number from before that statement.
  The index of a `range` loop is undefined after the loop, and reading it is
  rejected. Where a constexpr decides whether the loop runs (`if b:` around it,
  or `for s in tl.static_range(n):`), the kernel is accepted if the name has a
  value from before; it has no execution for the values with which the loop runs
  (`tests/lean/PythonLogicAndIndices.lean`).
- **A loop that reuses the index name of a loop around it.** For Triton the name is
  one Python variable. After `for h in tl.static_range(5): pass` in the body of
  `for h in tl.static_range(3):`, `h` is 4 in the rest of the iteration, and the next iteration of the outer loop
  gives it the next number. An inner loop without iterations leaves `h` alone. If one of the two loops is a
  `tl.static_range` loop, the kernel has a register `__py_h` for the number, which each of these loops writes, and
  the register `h` for a tensor that the kernel assigns. After a run-time `if` or loop the number from before is
  written back. If both paths of the `if` assign `h`, it is the tensor that they assigned, also where a loop
  over `h` came later on a path. Where `h` is a number for some constants and a tensor for others, or has no value for
  some, a register `__kind_h` says which, and a read of `h` without a value has no execution. The DSL rejects what it
  cannot follow so (`tests/lean/ReusedIndexNames.lean`, [the corner cases](#rejected-corner-cases)). All other kernels
  are as before.
- `for i in range(a, b, -c):` counts down from `a` by `c` while the
  index is above `b` when `c` is a positive Python integer. Triton 3.7.1
  checks the value of the step before reversing the bounds. For a constexpr
  `c = 0`, the loop still tests `a < b` (`tests/lean/TensorRangeStep.lean`).
  A bound that is a signed value (`range(pid - 1)`, an int64 sum) gives a
  signed index of the promoted type of the bounds.
- **A step that is a tensor.** Triton counts down only for a step that is a
  negative Python integer (a written integer or a constant of the kernel).
  For a tensor step `t` (a loaded value, `tl.program_id(0) + 1`, a runtime
  integer argument, and `-t` for any of these) it emits
  `for (i = a; i < b; i += t)` whatever the sign of `t`: nothing runs when
  `a >= b`, and otherwise a step of zero or below never reaches `b`. The DSL
  reads it so: a step that is not positive has no value when `a < b`. `range(16, 0, -N)` for a runtime argument `N`
  therefore runs nothing. On an RTX 4090 `range(0, 16, s)` with `s = 4`
  loaded from memory visits 0, 4, 8, 12; `range(16, 0, -s)`, `range(16, 0, s)`
  with `s = -4` and `range(16, 0, -N)` with `N = 4` visit nothing
  (`tests/lean/TensorRangeStep.lean`).
- **An unsigned bound.** Triton gives the index the promoted type of the three
  bounds and casts each bound to it with the sign of that type, whatever the
  sign of the bound (`visit_For`); the loop then compares the bits as signed
  numbers. A uint8 bound of 200 beside int32 is therefore -56, and an int32
  bound of -1 beside uint64 is 2^32 - 1. `range(n)` runs nothing for a uint32
  `n` of 2^31 or more. The DSL reads each bound as that signed number, going up
  and down. An index of an unsigned type is the number with the same bits. A
  written step that is not positive after the cast is rejected, as the loop
  does not end (`tests/lean/UnsignedRangeBounds.lean`).
- **A variable that a loop does not carry.** Triton carries a variable from one
  iteration to the next when the body leaves it with another object of the
  compiler than before (`_find_carries`), and `z = y` gives `z` the object of
  `y`. After `y = x` and `z = y`, the loop body `z = y` followed by `y = y + 1`
  leaves `z` with the object it had, so each iteration starts with the first
  value of `z`, and `z` has that value after the loop. The DSL follows the
  objects through copies, tuples, pointers, casts to the same type,
  `if`, `tl.static_range` and nested loops, and restores such a variable at the
  end of the body (`VeriTile/Triton/DSL/LoopCarries.lean`,
  `tests/lean/LoopAliases.lean`). A cast to the type of its operand and `tl.abs`
  of an unsigned value return the operand itself. The DSL takes that type from
  the declared arguments, loads, casts and arithmetic; where these do not show
  it, both cases are followed.
- `for i in tl.range(a, b, c, ...):` with one, two or three
  positional arguments is the `range` loop with the same arguments. Triton
  3.7.1 emits the same loop for both; the keywords `num_stages`,
  `loop_unroll_factor`, `flatten`, `disallow_acc_multi_buffer`,
  `warp_specialize` and `disable_licm` only attach scheduling attributes to
  it and are accepted and dropped. An integer keyword takes a literal or
  a constexpr name, a Boolean one `True` or `False`.
- `for i in tl.static_range(a, b):` and
  `for i in tl.static_range(a, b, c):` with integer literal bounds are
  written out as the iterations of Python's `range(a, b, c)`, each starting
  with the index bound to its Python integer; the index keeps its last value
  after the loop; an index value may be negative. At most 64 iterations are
  written out, and a zero step is rejected as Python rejects it.
  `tl.static_range(0, n)` is `tl.static_range(n)`. With
  another bound that is a constant of the kernel, the loop is kept
  and counts from the start by the step below the stop, its index a Python
  integer as in `tl.static_range(n)`. With a negative step the kept loop
  counts down from the start while the index is above the stop: it counts
  the negated index up, as a descending `range` does. A negative literal
  start or stop beside a constant gives an integer index. A bound that is a
  runtime value is rejected, as in Triton.
- Block conditional: `if cond:` with an indented suite, and `elif` and `else`.

  The condition must be a scalar boolean (`Op .bool []`). Unsupported `break` or `continue` is a source gap; do not silently
  rewrite the original control flow to bypass it.
  Elementwise conditional selection remains `tl.where`.
- Register assignment:
  - `x = expr` (single binding)
  - `x, y = e1, e2` (parallel multi-assign);
    the comma-list lengths must match
  - `value, index = tl.max(..., return_indices=True)` and the same with
    `tl.min` (tuple-returning op binding)
  - a tuple assignment from a call is accepted for the functions this
    document lists with tuple results and for a helper function defined in
    the same block; from any other call it is rejected

### Constants and Dtypes

- Real literals: `0`, `1`, `3.5`, etc. lower to the `.real` channel.
- The name of a Lean value outside the block is a constexpr. A `Nat` is a
  Python integer: address, shape and index contexts lower it to `.nat`, data
  contexts to the algorithm data channel. An `Int` is a signed Python integer,
  an `ℝ` a Python float, a `Bool` a Python Boolean.
- `float("inf")`, `-float("inf")` and `float("nan")` are values: a float is
  a real number, `+inf`, `-inf` or NaN (`VeriTile.Triton.Ext` in
  [`Core/FloatValue.lean`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Triton/Core/FloatValue.lean)).
  `-float("inf")` lowers to `Op.negInf`; `+inf` and NaN are the expressions
  `Op.posInf = 0 - (-inf)` and `Op.nan = (-inf) - (-inf)`, so the operation
  set has no new constructor. `float("inf")` assigned or stored alone keeps its
  binary32 encoding, a bitcast of 2139095040.
- An integer converts to a floating type with `x.to(tl.float32)`; there is no
  exact conversion to a real number.
- `tl.cast(x, tl.float64|tl.float32|tl.float16|tl.bfloat16)` changes the
  floating dtype index. In the exact semantic model this preserves the
  underlying value; it does not model rounding.
- `(x).to(tl.float64|tl.float32|tl.float16|tl.bfloat16)` is accepted as the
  method-style cast spelling. Parentheses around bare identifiers avoid
  Lean's hierarchical-name parser treating `x.to` as one identifier.
- A bitcast `tl.cast(x, dtype, bitcast=True)` or `x.to(dtype, bitcast=True)`
  to `tl.uint32|tl.int32|tl.float32` is modeled in the compute AST
  for 32-bit payload reinterpretation. Constant uint32 bit patterns can project
  to the algorithm layer (`.nat`, `.int`, or `.real`, including zeros,
  subnormals, both infinities and NaN; a NaN keeps no sign or payload); runtime
  bitcasts remain compute-only and make `ComputeKernel.toAlgorithm?` fail.
  Inside another expression a bitcast, like `libdevice.llrint`, is assigned to
  a variable first (`tests/lean/InPlaceComputeOperations.lean`).
  Triton 3.7.1 has no function `tl.bitcast`, so that spelling is rejected.

Supported channels:

- `.real`: a real number, `+inf`, `-inf` or NaN (`Ext`).
- `.fp32`, `.fp16`, `.bf16`: explicit floating dtype channels, backed by the
  same `Ext` carrier as `.real`.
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

- `tl.arange(start, end)`.
  It lowers to `start + Op.arange (end - start)`; `tl.arange(0, end)` lowers
  to `Op.arange end`. Where the start cancels from a named end, the length is
  what is left: `tl.arange(n, n + 8)` has 8 lanes and
  `tl.arange(k * B, (k + 1) * B)` has `B`; a number that is left must be a
  power of 2, so `tl.arange(n, n + 3)` is rejected. The index of a
  `tl.static_range` loop may stand in both bounds if it cancels in this way. A
  variable of the kernel and the index of a `range` loop may not, as in Triton.
  A bound is made of numeric literals and constexpr names of type `Nat` with
  `+`, `*`, `//`, `%`, `min`, `max` and `tl.cdiv`.
  As in Triton 3.7.1, literal bounds are rejected when either lies outside
  `[0, 2^32)`, when `end <= start`, or when the length is not a power of 2.
  Symbolic bounds cannot be checked at expansion time; theorems that need a
  nonempty range state it as a premise (for example `0 < S`). Triton has no
  one-argument `tl.arange`, so the DSL rejects `tl.arange(n)`.
- `tl.full([dims...], value, dtype)`, with the dtype as `dtype=...` or positionally
  (`tl.full([dims...], value, tl.float32)`). As in Triton 3.7.1, a literal block shape
  (here, in `tl.zeros` and in `tl.broadcast_to`) is rejected when a
  dimension `d` has `d & (d - 1) != 0` or the element count exceeds
  `2^20`; the same element limit applies to `tl.arange`. Named
  dimensions are not checked at expansion time.
  `tl.TRITON_MAX_TENSOR_NUMEL` is that limit, the Python integer 1048576.
  With `tl.int1` a Python number other than zero is true, and a tensor is
  compared with zero.
- `tl.zeros([dims...], dtype=...)`, sugar for `tl.full([dims...], 0, dtype=...)`.
- Without a dtype, `tl.full([dims...], value)` and `tl.zeros([dims...])` are
  rejected, as in Triton.
- `e[…]` with any number of `:` and `None`, at any rank. As in Triton, the
  entries are read from the left and each `None` inserts a unit axis at its
  position (`Op.expandDim`): on `m` of shape `[2, 4]`, `m[:, None]` is
  `[2, 1, 4]` and `m[:, None, :, None]` is `[2, 1, 4, 1]`. A scalar tensor
  takes its first `None` at any position; on a tensor, a `None` past the last
  axis is rejected (`tests/lean/NoneIndexRank.lean`).
- A compile-time constant is not a tensor until it is assigned to a variable.
  As in Triton, `K[None]`, `(K * 2)[None]`, `tl.reshape(K, …)`,
  `tl.broadcast_to(K, …)`, `tl.broadcast(K, x)`, `tl.unsqueeze(K, 0)` and
  `tl.ravel(K)` are rejected for a Python number, a constexpr parameter and
  the index of `tl.static_range`; `tl.expand_dims(K, 0)` and `a = K; a[None]`
  are accepted. A runtime argument has a type in the call signature and is a
  tensor. `tl.reshape`, `tl.ravel` and `tl.unsqueeze` reject a scalar tensor
  too.
- Small functions that are compositions of the forms above, each lowered as
  Triton 3.7.1 defines it:
  - `tl.unsqueeze(e, dim)` inserts a unit axis. Triton writes
    `x.shape[:dim] + (1,) + x.shape[dim:]`, so a negative `dim` is not the
    axis `tl.expand_dims` would take: `tl.unsqueeze(x, -1)` on `[4]` gives
    `[1, 4]`.
  - `tl.squeeze(e, dim)` drops an axis of size 1 and is rejected on any other
    axis. `dim = -1` is rejected: Triton's slices keep the axis there.
  - `tl.cat(a, b)` and `tl.cat(a, b, dim=N)` join two tensors of one shape
    and type on a new last axis, move it in front of `dim` and merge the
    two, so the lanes of `a` come before those of `b`. `can_reorder=True`
    is rejected: Triton does not keep the element order then.
  - `tl.to_tensor(e)` is `e` for a tensor; a Python integer becomes a
    constant of the first of int32, uint32, int64 and uint64 that holds it
    (`to_tensor_type`), so 2^31 up to 2^32 is uint32 and 2^63 up to 2^64 is
    uint64; a Python float becomes an fp32 constant.
  - `tl.max_constancy(e, values)` is a scheduling hint, as `tl.multiple_of`
    is: its value is `e`. The number of values must be the rank.
  - `tl.umulhi(a, b)` is the high half of the product of the operands' bits
    read as unsigned, at the wider operand type. It takes int32, int64,
    uint32 and uint64, promotes the two as arithmetic does, and takes a
    Python Bool beside an integer. A Bool tensor is rejected, as in Triton.
  - `tl.xor_sum(e, axis, keep_dims)` and `tl.reduce_or(e, axis, keep_dims)`
    fold an integer tensor with `^` or `|` (`Op.reduceBitNat`). An unsigned
    tensor keeps its type; a signed one is folded on its bits in the element
    type; a Bool tensor stays Bool. A floating tensor is rejected, as in
    Triton.
  - `tl.assume(cond)` changes no value. Triton emits `llvm.assume`, so a
    program that reaches it with a false condition has no defined
    behaviour: the statement has no execution then. The condition is a
    scalar.
  - `tl.device_print(prefix, values..., hex=…)` changes no value.
  - `tl.topk(e, k)` gives the `k` largest values of the last dimension,
    largest first: the first `k` lanes of the descending sort. The dimension
    and `k` are powers of two and `k` is at least 2; Triton 3.7.1 rejects
    `k = 1` and silently rounds any other `k` down, so those are rejected.
  - `tl.histogram(e, bins)` and `tl.histogram(e, bins, mask=m)` count, as
    int32, the unmasked lanes of a rank-1 integer tensor equal to each of
    `0 … bins - 1`; `bins` is a power of two. Triton states no meaning for a
    value outside the bins (the code it generates files such a value by its
    low bits), so the expression has no value when an unmasked lane holds
    one.
  - `i, j = tl.swizzle2d(i, j, size_i, size_j, size_g)` is the integer
    arithmetic of Triton's function, written out as its statements under
    `__swizzle_…` names; both results are computed before either name is
    bound.
  - `tl.bitonic_merge(e)`, with `dim=N` and `descending=True` or `False`,
    is Triton's fixed network of compare-and-swap rounds on the last
    dimension (`Op.bitonicMerge`, `Op.bitonicMergeInt`): round `i` pairs the
    lanes whose index differs in bit `i`, from the widest pairing down to
    neighbours. It orders a bitonic row; on any other row it is the same
    network and need not sort. Every dimension is a literal power of two
    and the last is at least 2, as Triton requires; `dim` may only name the
    last dimension by its non-negative index. Floating, integer and Bool
    tensors keep their element type.
  - `tl.gather(src, index, axis)` reads, for each lane of `index`, the
    source lane whose `axis` coordinate is that index value and whose other
    coordinates are the lane's own (`Op.gather`). The index is an integer
    tensor of the source's rank that matches the source outside `axis`; a
    negative `axis` counts from the end; the result has the index's shape
    and the source's element type. Triton states no meaning for an index
    outside the gathered dimension, so the expression has no value when one
    occurs. A Bool index and a pointer source are rejected.
- `tl.expand_dims(e, axis=N)` and `tl.expand_dims(e, N)` insert a unit axis
  at a literal position for any macro-known rank.
- `tl.trans(e)` swaps the trailing two axes, with any leading axes treated as
  a batch prefix.

Triton 3.7.1 compiles a kernel only when every tensor in it has a valid
shape. Each dimension must be a power of 2 and the tensor can have at most
2^20 elements. A kernel that breaks either condition has no execution in the
semantics (`Kernel.ShapesValid`, `ComputeKernel.ShapesValid`). The check
covers the whole function, as Triton's does: both arms of an `if` on a
runtime value are checked, and an arm whose constexpr condition is false is
not. Theorems about a kernel with symbolic block sizes therefore take these
sizes as hypotheses, typically `B.isPowerOfTwo` and `B ≤ 1048576`.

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
  `tl.maximum(i, 2.5)`, `tl.where(c, i, 0.5)`). Beside an fp64 value an
  integer is converted to fp64 in one step (Triton emits `sitofp`/`uitofp`
  to f64), not through fp32, in arithmetic, `/`, comparisons and
  `tl.maximum`/`tl.minimum`.
- A Bool tensor times a Python float (`mask * 0.1`) is an fp32 product: the
  float is an fp32 constant, as in Triton. A Bool tensor times an integer
  literal is a signed integer tensor (int32 in Triton).
- int32 index arithmetic is signed. `tl.program_id`, `tl.num_programs`,
  `tl.arange`, a natural `range` index, an int32 argument and a constexpr
  count are int32 in Triton and are read as natural numbers. Every value
  computed from them by `+`, `-`, `*`, `<<`, `>>` or `tl.cdiv` is a signed int32
  register (`Op.intFit i32 (Op.add .int (castNatToInt x) (castNatToInt y))`),
  a pointer offset included: `1 - pid` is negative when `pid > 1`, and
  `pid + 2147483647` wraps to a negative number for `pid ≥ 1` under
  `triton R`, as on a GPU. An access checks the signed offset
  (`Op.accessOffset`: below zero it has no value), and a pointer variable
  keeps it (`Op.ptrAddInt`). A comparison with a signed operand is the signed
  comparison, and `x.to(tl.float32)` of one is the signed conversion.
  Where two paths of an `if` or a loop give one variable a natural value on
  one path and a computed one on the other, the natural value is converted
  (`tl.cast(x, tl.int32)`), so the variable is one signed register after
  the join. uint32 differences have their own condition; see "Unsigned
  integers".
- A loop bound that is a computed int32 value (`range(pid - k)`,
  `range(a, n * 2)`) is a signed bound, and the loop runs no iteration when
  the stop is not above the start, as in Triton. The bound of `tl.arange`
  is a constant of the kernel, as Triton requires.
- Integer floor division and remainder: `//` and `%` on `.nat` / `.int`.
  Triton's division instructions are undefined for a zero divisor (`x // 0`
  stores `poison`), so the divisor is `Op.natRequire` / `Op.intRequire`: the
  division has no value for a zero divisor, and a theorem has to establish
  that it is nonzero (for example `0 < BLOCK` for `pid // BLOCK`). This covers
  `//`, `%` and `tl.cdiv`. A runtime argument is a tensor, so a division by it
  has the condition too, also where `with_triton_call` gives the argument its
  value (`tests/lean/RuntimeArgumentDivision.lean`). For the same reason a
  runtime argument is no length, axis, round count or bound of `tl.static_range`:
  Triton rejects that, and so does the DSL. It may stand in the shape, strides
  and offsets of a block pointer and in a bound of `range`. A nonzero literal divisor
  needs no check. An explicit conversion such as `tl.cast(7, tl.int64) // n`
  still divides tensors, even if the cast leaves the value unchanged.
  When both operands are constant, the backend can reject this division
  while compiling a runtime branch. The typing check tracks the integer
  value through assignments (including tuple unpacking), `tl.full`, casts
  and integer arithmetic. Each operation uses its own result width. For
  example, `tl.cast(tl.cast(n, tl.int8), tl.int64)` gives zero for
  `n = 256`, −2 for `n = 254` and 2 for `n = 258`. At `n = 255`,
  `tl.cast(n, tl.int8) + 1` gives zero. A cast to `tl.int1` tests whether
  the value at that step is nonzero. After a runtime branch the check
  keeps a constant when both arms give the same value, even when the
  values agree only after specializing a parameter. For example, the arms
  `tl.cast(n, tl.int8)` and `tl.cast(0, tl.int8)` agree at `n = 256`.
  For a repeated runtime test, the check also keeps the two values
  from the last branch that wrote the local. Each arm sees its own
  previous value. Reads outside the test use only the common value.
  This applies to simple arithmetic, comparisons and Boolean tests
  on names, literals and launch indices. The syntax must match,
  including the axis of `tl.program_id`. A write to a test input
  between the two occurrences breaks the match. Two loads are
  independent even when written identically.
  A used integer quotient, remainder or `tl.cdiv` then needs a nonzero
  divisor even on programs that skip the branch. A constexpr branch that
  Triton skips needs no such check. Division of a program id, a load or
  a runtime argument keeps its check at the operation.
  For Python numbers the kernel checks the divisor before execution
  ([examples below](#accepted-with-no-value-where-triton-rejects-them)).
- `tl.cdiv(x, y)` on `.nat`, lowered as `(x + y - 1) / y` with the current
  mathematical `Nat` semantics. Triton 3.7.1 computes `(x + (y - 1)) // y`
  and checks `x + (y - 1)`, so the int32 record is on `x + y - 1`, which is
  that sum for a nonzero divisor.
  mathematical `Nat` semantics. On signed integers it is Triton's own body
  `(x + (y - 1)) // y` ([`cdiv`](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/language/standard.py#L34)),
  whose `//` truncates toward zero: for a negative `x` this is not the
  ceiling (`tl.cdiv(-6, 4)` is 0).
- `tl.add(x, y)`, `tl.sub(x, y)` and `tl.mul(x, y)` are what `+`, `-` and
  `*` call in Triton 3.7.1, so they are rewritten to those operators before
  expansion. A call on two Python numbers is rejected: Triton makes them
  tensors there, while the operators fold them as constants. They take
  `sanitize_overflow=True` or `sanitize_overflow=False` as a third argument.
  `True` is the default. With `False` a result below 64 bits is not checked
  in the debug configuration and keeps its low bits in every configuration
  (`FitKind.wraps`); a 64-bit result, which is never checked, and a
  floating-point one are unchanged.
- Pointwise comparisons: `<`, `<=`, `==`, `>`, `>=`, `!=` on `.real` or
  `.nat`, producing `.bool`.
- Boolean ops: the tensor members `a.logical_and(b)` and `a.logical_or(b)`,
  `not a`, and the mask operator spellings `a & b`, `a | b` and `~a` on
  `.bool` values. Triton 3.7.1 has no functions `tl.logical_and`,
  `tl.logical_or` or `tl.logical_not`, so those spellings are rejected.
- Tensor methods: Triton 3.7.1 defines each tensor member as the `tl`
  function with the tensor as its first argument, so `x.f(args)` is
  `tl.f(x, args)` (for example `m.reshape(2, 8)`, `acc.sum(axis=1)`,
  `k.trans()`, `x.exp().sum(axis=1)`). A method is supported exactly when its
  function form is. The memory members (`x.store`, `x.atomic_add`, ...) are
  statements and are not accepted as methods.
- Nat bitwise ops: `&`, `|`, `^`, `<<`, `>>` on the `.nat` channel. `~` is
  not modeled for `.nat`, because mathematical naturals do not have a finite
  width. On signed values, int64 included, `&`, `|` and `^` are the
  two's-complement operations at the operands' wider type.
- `tl.max(x, n)` with an integer constant `n` is the reduction over axis `n`.
  Triton 3.7.1 reads the second positional argument of `tl.max` as `axis`
  and rejects a tensor or a float there, so `tl.max(a, b)` on two tensors is
  rejected; the element-wise maximum is `tl.maximum(a, b)`.
- `tl.maximum(a, b)` and `tl.minimum(a, b)` as pointwise select-based sugar
  over comparable channels. Branch broadcasting is currently limited to
  scalar-to-tile lifting, matching `tl.where`.
  `propagate_nan`, by keyword or as the last positional argument, is
  `tl.PropagateNan.NONE` (the default: a NaN operand is ignored when the other
  is a number) or `tl.PropagateNan.ALL` (a NaN operand is the result). `ALL`
  is written out as `tl.where(a == a, tl.where(b == b, tl.maximum(a, b), b), a)`;
  on `tl.clamp(x, lo, hi, ...)` it applies to `x` alone, as in Triton.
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
  A bf16 or fp16 operand is widened to fp32 first, as in Triton, and the
  result is fp32.
  Its exact value is the operand, and `+inf` when the operand is NaN
  (Triton's minimum returns the operand that is a number); FP execution calls the
  backend's opaque `minPosInf` unary operation at the expression's compute
  precision. This spelling does not introduce a standalone positive-infinity
  value into the real carrier, or assume an FP identity for the operation.
- Directed scans: `tl.cumsum` and `tl.cumprod` on `.real` and integer tiles, each
  accepting `reverse=True/False`: `forward` is the prefix fold, `reverse` the
  suffix fold along the scanned axis. `tl.cumsum` also accepts `dtype=`, which
  converts the input first, as in Triton 3.7.1; a narrow floating `dtype`
  accumulates in that type and is rejected. `tl.associative_scan` is rejected:
  Triton 3.7.1 takes `(input, axis, combine_fn)` with a `@triton.jit`
  combine function, which is not modelled, and rejects the form
  `tl.associative_scan(x, op, axis=N)`.
- Index/order ops: `tl.argmax`, `tl.argmin` on `.real` tiles and `tl.sort` on
  `.real` and integer tiles.
  As in Triton 3.7.1, `tl.argmax` and `tl.argmin` require an axis (positional
  or `axis=N`); arg ties return the smallest axis index. `tl.sort` follows
  Triton's `sort(x, dim=None, descending=False)`: the keyword is `dim`, it
  defaults to the last dimension, and any other dimension (including `-1`,
  which Triton does not wrap) is rejected. `descending=True` lowers to the
  ascending sort reversed along the last dimension (`tl.flip`); equal values
  are interchangeable, so the result is the same.
- Shape/view ops: `tl.reshape`, `tl.ravel`, `tl.permute`,
  `tl.flip`, `tl.join`, and `left, right = tl.split(x)`. Views are
  modeled as row-major reshape or typed index remaps. `tl.reshape` takes the
  shape as a list, a tuple, separate arguments or one number, with or without
  `can_reorder=False`; `can_reorder=True` is rejected. As in Triton 3.7.1,
  `tl.join` and `tl.interleave` broadcast their operands to a common shape
  first; the operands must have one dtype. `tl.view` is rejected:
  Triton 3.7.1 lowers it to `reshape(..., can_reorder=True)`, which does not
  preserve the element order. `a, b = tl.split(x)` evaluates `x` once and
  binds the two halves of its last axis, which has length 2.
- Broadcasting is ND and follows the current `Broadcast` witness:
  same dimension, scalar-to-tile, or dimension `1` expanded to the other side.
- Two lengths are the same when both have a value and the values are equal
  (`16 - 8` and `8`), or when they are the same sum of products of names
  (`A * B + A` and `A * (1 + B)`). `min(A, B)` and `min(B, A)` are the same,
  `max` likewise, and `2 * A // 2` is `A`. A name that is defined outside the
  kernel is not unfolded, and any other subtraction, division or remainder of
  names is compared as it is written. The rule is one for arithmetic, a store,
  a conditional expression, the two paths of an `if` and a loop
  (`tests/lean/EqualLengths.lean`).
- A value and a mask of `tl.store` are broadcast to the shape of the pointer,
  which never changes. `tl.load` broadcasts the pointer and the mask to each
  other and then `other` to them; a scalar pointer takes a scalar mask only.
  An atomic takes a scalar or a tensor of the pointer's rank, and a store
  through a block pointer a scalar or a tensor of the block's shape. As in
  Triton 3.7.1, anything else is rejected.
- Elementwise selection: `tl.where(cond, a, b)`.
  The condition must be `.bool`, the branches must have the same dtype, and
  scalar-to-tile lifting is accepted. Non-scalar operands must already have
  the same surface shape; use the supported unit-axis slicers to make shapes
  agree before calling `tl.where`.

### Unary Math

- `tl.exp`
- `tl.log`
- `tl.sigmoid`, which lowers to `1 / (1 + tl.exp(-x))`: Triton 3.7.1 defines
  it in `standard.py` as that jit function, so it accepts fp32 and fp64
  operands only and equals the explicit spelling
- `tl.sqrt`
- `libdevice.tanh`, `libdevice.erf`
- `tl.sin`
- `tl.cos`
- `libdevice.tan`, `libdevice.atan`, `libdevice.cosh`, `libdevice.sinh`
  (the `tl.` spellings do not exist in Triton and are rejected)
- `tl.erf`
- `tl.log2` (Real semantics: `tl.log(x) / log(2)`)
- `tl.exp2` (Real semantics: `tl.exp(x * log(2))`)
- `tl.abs`

These operate on the `.real` channel. On a floating input `tl.abs(x)` keeps
the input dtype (an fp16 or bf16 tile stays narrow, as in Triton 3.7.1); on an
integer input it is desugared to `tl.where(x < 0, 0 - x, x)` over exact
integers, so `abs` of the minimum `int32` is not wrapped (see the integer
width note above).
A name of `tl.math` is the name of `tl`. A function of `libdevice` has the
meaning of the mathematical function at the algorithm layer; that is no proof
of CUDA libdevice's bit-level approximation, which belongs to the
ComputeCorrect gap contract path (#1).

### Reductions

- `tl.sum(x)`
- `tl.max(x)`
- `tl.sum(x, axis=N)` and the positional spelling `tl.sum(x, N)`
- `tl.max(x, axis=N)` and the positional spelling `tl.max(x, N)`
- A negative axis (`axis=-1`, or positionally `-1`) of a reduction or scan is
  wrapped by the rank, as Triton 3.7.1's `_wrap_axis` does; an axis outside
  `[-rank, rank)` is rejected. `tl.flip` wraps a negative `dim` the same way,
  and `tl.expand_dims` wraps a negative axis by the result rank (`-1` appends
  a trailing unit axis). As in Triton, `tl.flip(x)` without a dimension is
  rejected, and so is `tl.flip(x, axis=N)`: Triton 3.7.1's `flip(x, dim=None)`
  has no `axis` keyword. A one-dimensional vector of length 1 is rejected
  when the length is written literally. For a named length `B`, the DSL keeps
  the last binary axis of Triton's reversal as a separate dimension. It reads
  the reversed elements in pairs of shape `[B / 2, 2]` and reshapes them to
  `[B]`. At `B = 1` the intermediate shape fails `ShapesValid` and the kernel
  has no execution. A unit axis in a higher-rank tensor is allowed, as is
  `tl.sort(x, descending=True)` on a one-element vector.
- `tl.min(x)` and `tl.min(x, axis=N)`. As in Triton 3.7.1
  ([`min`](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/language/standard.py#L236)),
  an fp16, bf16 or fp8 tile is converted to fp32 before the reduction, the
  same conversion `tl.max` applies; the result is fp32.
- `keep_dims=True|False`, with Python's spelling
- `tl.max(x, axis=N, return_indices=True)` returns a (value, index) tuple
  consumable only via the multi-assign binding form
  `vmax, imax = tl.max(x, axis=N, return_indices=True)`. Use
  [`ComputeCorrect.OutputPairWhere`](/VeriTile/proofs/correctness-surfaces/) for the
  paired-channel correctness surface.
- `vmin, imin = tl.min(x, axis=N, return_indices=True)` is the same form for
  the minimum. Triton 3.7.1 (`standard.min`) promotes bf16 to fp32 and then
  reduces the value with its leftmost index; in the exact model that is
  `tl.min(x, axis=N)` paired with `tl.argmin(x, axis=N)`. Triton keeps an
  fp16 or 8-bit floating operand narrow in this form, which is not modeled,
  so those operands are rejected; convert them with `.to(tl.float32)`.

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
  As in Triton 3.7.1, both operands must be 2D or both 3D.
- `tl.dot(a, b, acc)` is accepted as the Triton accumulator form and lowers to
  `acc + tl.dot(a, b)`.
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

### Argument types

Triton takes the type of an argument from the call, so the kernel text does
not show it. The DSL states it outside the braces, and everything inside them
is the kernel body. Either write it in the header, with the names Triton 3.7.1
prints for the types,

```lean
def scale (X O : RegionName) : ComputeKernel := triton (X : *fp32, O : *fp32, gain : fp32) {
  o = tl.arange(0, 8)
  tl.store(O + o, tl.load(X + o) * gain)
}
```

or in the call signature of a pasted source body (`with_triton_signature`).

- `X : *fp32` is a pointer. The element types are `i1`, `i8`, `i16`, `i32`,
  `i64`, `u8`, `u16`, `u32`, `u64`, `fp16`, `bf16`, `fp32`, `fp64`, `fp8e4nv`
  and `fp8e5`; `*DTYPE` and `*OUT_DTYPE` name a floating type that is a
  parameter of the kernel. A Lean parameter `X : Region .fp32` carries its type
  by itself. A load, store, atomic or block pointer whose pointer has no
  element type is an error. `X : RegionName` alone states none
  (`tests/lean/PointerElementTypes.lean`).
- `gain : fp32` is a scalar whose value the launch supplies: `fp32`, `fp64` or
  `i64` (`tests/lean/RuntimeScalarArgumentDSL.lean`). `seed : i32 := s`
  is an integer argument with the value `s`, a Lean `Int` for `i32` and `i64`
  and a `Nat` for `u32` and `u64`. An int32 or unsigned argument without a
  value is stated in a call signature.

The ordered interface of a kernel is read from its loads and stores. To state
another one, for a pointer the body does not access, write
`ComputeKernel.withPorts [X] [Y] <| triton (…) { … }`, or `readPorts` and
`writePorts` in the call signature.

### Memory Operations

Supported loads:

- `tl.load(X)`
- `tl.load(X + offset)`
- `ptrs = X + offset; tl.load(ptrs)`
- `tl.load(ptr, mask=mask)`
- `tl.load(ptr, mask=mask, other=other)`
- `tl.load(ptr, other=other, mask=mask)`
- The loaded value has the pointer's element type, from the header or the
  call signature. A pointer
  register (`p = R + offs`, `p - n`) and a block pointer keep the element type
  of their base. It belongs to the binding in force: after `X = Y`,
  `p, q = q, p` or `p = X if F else Y` a load through the name has the type of
  the pointer it is bound to there, and so has `p.dtype.element_ty`. That of a
  block pointer is a block type: it equals no scalar type, and a conversion to it
  takes a block of any shape to the element type but no scalar of another type. Two paths
  of a runtime `if`, and the entry and the end of a loop body, must agree on the
  full type (`int8` and `int32` are different), as in Triton. When a constant
  decides, each value of the constant is a program of its own and the rest of
  the kernel is typed for each (`tests/lean/PointerBindingTypes.lean`). Triton 3.7.1's `tl.load` has no `dtype=` argument, and the
  DSL rejects one written in the source.
- `bp = tl.make_block_ptr(X, shape=(...), strides=(...), offsets=(...),
  block_shape=(...), order=(...))`, with or without `base=`, by position, and
  with lists. `order` is required, as in Triton.
  An entry of `shape`, `strides` or `offsets` is a constant or a runtime
  integer scalar. A runtime entry of `shape` is widened to int64, and a
  boundary check compares a coordinate with it as a signed number: with an
  extent of zero or below no coordinate is in bounds
  (`tests/lean/RuntimeBlockPointerShape.lean`).
- `bp2 = tl.advance(bp, [deltas...])`
- `tl.load(bp, boundary_check=[axes...])` and
  `tl.load(bp, boundary_check=[axes...], padding_option="zero")`
  (or `"nan"`)
- `d.load([offsets...])` and `d.gather(rows, column)` on a tensor descriptor
  (see below). `tl.load_tensor_descriptor(d, [offsets...])` and
  `tl.store_tensor_descriptor(d, [offsets...], value)` are the same as
  `d.load([offsets...])` and `d.store([offsets...], value)`; their first
  argument is the name of the descriptor.

Tensor descriptors:

- `d = tl.make_tensor_descriptor(base, shape=[...], strides=[...],
  block_shape=[...])`, also with positional lists and with
  `padding_option="zero"` or `"nan"`. `base` is a pointer expression. Triton
  needs `block_shape` when it compiles the kernel, so a variable, a runtime
  argument or a call of a Triton function in it is rejected. The descriptor is
  not a value: it must be bound to a name of its own. Offsets, `shape` and
  `strides` are integer scalars, and a tensor or a Python float there is
  rejected. The methods of a descriptor are
  resolved by that name. A descriptor passed as a kernel argument is not
  supported.
- A descriptor access is the masked pointer access to the lanes of its block.
  Lane `i` of axis `k` has the int64 coordinate `offset k + i`; the address is
  `base` plus the sum of `coordinate * stride`; a lane is in bounds when
  `0 <= coordinate < shape k` on every axis. `d.load([offsets...])` reads zero
  on a lane outside the tensor, and `d.store([offsets...], value)` skips it. An
  offset may be negative.
- `d.atomic_add`, `d.atomic_min`, `d.atomic_max`, `d.atomic_and`,
  `d.atomic_or` and `d.atomic_xor` take `([offsets...], value)` and are the
  pointer atomics on the in-bounds lanes, with the same model.
- `d.gather(rows, column)` and `d.scatter(value, rows, column)` need a 2D
  descriptor whose block is `[1, C]`. `rows` is a rank-1 integer tensor; the
  access has shape `[rows, C]`, where lane `(r, c)` is row `rows[r]`, column
  `column + c`. A scatter is the masked pointer store to those addresses.
- The checks are the ones Triton 3.7.1 makes when it compiles: 1 to 5
  dimensions, a last stride that is the literal 1, block dimensions that are
  powers of 2, at least 16 bytes in the last block dimension, no Bool element
  type, a stored value of the block shape, an atomic value of the element type
  or an integer of its width (its bits are read with the sign of memory),
  `atomic_add` on uint32, int32, uint64, float32, float16 and bfloat16,
  the other atomics on 32-bit and 64-bit integers, and at least 8 rows and
  `32 // bitwidth * 8` columns for `gather` and `scatter`.
- `padding_option="nan"` reads NaN outside the tensor on a float element
  type. On an integer element type it is rejected, as Triton 3.7.1 rejects
  it at compile time.
- Not supported: `atomic_min` and `atomic_max` on 16-bit floats, which Triton
  accepts only on a target with native TMA support. The alignment and the size
  limits of the hardware copy are not modelled.

Supported stores:

- `d.store`, `d.scatter` and the atomics of a tensor descriptor (see above)

- `tl.store(X, value)`
- `tl.store(X + offset, value)`
- `ptrs = X + offset; tl.store(ptrs, value)`
- `tl.store(ptr, value, mask=mask)`
- `tl.store(ptr, value)` converts `value` to the element type declared for the
  destination region, as Triton does: a floating value is rounded to a
  narrower floating element type, a floating value stored through an integer
  pointer is truncated, and an integer stored through an fp32 pointer is
  converted to fp32. An integer stored to narrower integer storage keeps its
  low bits, as Triton's conversion does: to int8, int16 or int32 storage the
  low 8, 16 or 32 bits are read as a signed number (an int32 300 stored to
  int8 is 44),
  and to uint8, uint16 or uint32 storage the value is reduced modulo 2^8,
  2^16 or 2^32 (-1 stored to uint8 is 255; a signed value stored to uint32
  wraps when negative). An integer literal outside the range is folded the
  same way. A value no wider than the storage is stored as it is. An index
  (a program id, a `tl.arange` value) is an int32 in Triton and is stored
  unchanged to 32-bit and 64-bit storage; its overflow beyond 2^31 is int32
  arithmetic overflow, which the model does not track. int64 storage keeps
  the value: a value beyond 64 bits is overflow the model does not track. A
  uint64 value stored to int64 storage is reinterpreted, so one of 2^63 or
  more is negative. A value stored to fp64 storage is converted to fp64: an
  integer, fp16, bf16 or fp8 value is widened, as Triton's conversion does. The carrier
  follows the region: a nonnegative index stored to signed storage is written
  as a signed cell, which a load of that region reads back. Further, an integer stored through a
  narrow floating pointer is rejected (write the conversion via fp32). A
  Bool stored through an integer pointer is stored as 0 or 1, and through a
  floating pointer as 1.0 or 0.0.
- `.to(tl.uint*)` on a Bool gives the integer 0 or 1.
- `p - q` is `p + (-q)`, as in Triton: `q` is negated in its own integer type
  and then widened to 64 bits; `p -= q` is `p = p - (q)`, and `p += q` is
  `p = p + (q)`. For an int32, int64
  or uint64 value, a program index or a constexpr count this is the plain
  difference. An int32 value of -2^31 that is known only at the launch has no
  negation in int32, and the address has no value. For a uint8, uint16 or uint32
  value other than zero the address is `p + (2^w - q)`, because Triton widens
  the unsigned result with zeros; an int8 or int16 value is negated in its
  width too, where -128 (or -32768) is its own negation. A Python integer that
  the kernel writes has the type of its value: one from 2^31 to 2^32 - 1 is a
  uint32 value, and -2^31 is its own negation. This holds for each value of a
  choice, `p - (4294967290 if b else 3)`, of a computation with such a number,
  `p - max(4294967290, n)`, and of the index of a `tl.static_range` loop
  (`tests/lean/UnsignedPointerSubtraction.lean`). Write `p - q.to(tl.int64)` for
  the difference. A named constexpr integer is int32 here (see
  [What a theorem does not cover](#what-a-theorem-does-not-cover)).
- A pointer plus a Bool is the pointer plus 0 or 1, as Triton extends the Bool
  with zeros. A Bool offset in a block pointer and in `tl.advance` is rejected, as
  in Triton.
- `tl.clamp(x, lo, hi)` is `tl.minimum(tl.maximum(x, lo), hi)` with that
  composition's result type, as in Triton. The two bounds are promoted with
  each other before they meet `x`: beside an fp32 bound the integer bound 2049
  stays 2049 for an fp16 `x`, and beside an fp16 bound it is 2048 for an fp32
  `x`. Of two integer bounds a negative one becomes unsigned where their common
  type is: with the bounds -1 and 3000000000 the lower one is 4294967295 and the
  result is 3000000000 for every `x`. A constexpr name in such a pair is int32,
  and has no value outside it. An integer `x`, also a written one, takes the type
  of the bounds; with only integer bounds it is rejected, as in Triton.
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
  correction step. The truncation goes through a 64-bit integer; a value of
  size 2^63 or more, an infinity and NaN are their own floor and ceiling. On
  fp64 they follow
  `cvt.rmi.f64.f64` and `cvt.rpi.f64.f64`, which flush nothing, so the floor
  of a negative subnormal is -1. bf16 and fp16 operands are rejected, as in
  Triton.
- On int32 values, `<<` and `>>` take a literal, natural or signed count (the
  left shift is reduced to the signed 32-bit range, the right shift is
  arithmetic) and `~x` is `-x - 1`. A lane whose count is negative or at least
  the width is poison in Triton, and the other lanes are not affected
  (`Op.shiftIn`, `tests/lean/ShiftCountRange.lean`; see "Poison lanes"). A literal count below the width needs no
  such condition. The same holds for every integer type; a shift of Python
  integers alone is computed by Python.
  `~u` on a variable read from `tl.uint32` storage is
  `2^32 - 1 - u`.
- An integer of at most 32 bits, read from memory or computed, converts to
  bf16, fp16 or a type parameter (`x.to(DTYPE)`) with one rounding, by `.to`;
  a store through a narrow pointer does the same for a value read from memory.
  That is `cvt.rn.bf16.s32`, which Triton emits for sm_90 and later. A 64-bit
  integer converts to fp16 but not to bf16.
- fp32 `%` is `fma(-trunc(tl.div_rn(x, y)), y, x)`, as Triton lowers it: the
  quotient is the correctly rounded `div.rn.f32`, not the `div.full.f32` of
  `/`, so a model gives `%` a value only with its rounded-quotient field; it
  is truncated toward zero, and one fused operation follows. This is not
  the exact remainder. The truncation is modeled through a 64-bit integer; a
  quotient of size 2^63 or more, an infinity and NaN are their own truncation.
  For an infinite `y` the result is `x`, as in Triton.
  bf16 and fp16 operands are widened to fp32 and the result is fp32, as for
  `/`. An integer beside a floating operand is converted to fp32.
- `tl.fma` on three bf16 or three fp16 operands is one fused operation at that
  type, as in Triton. Operands of different types are converted in the order
  Triton 3.7.1 converts them: the first two to their common type, then the
  third with the first, then the third with the second. A constexpr integer
  beside a float is converted from its own value; only two integers have an
  integer type first, and a named one of `2 ** 63` or more beside a signed
  integer has no value. In
  `tl.fma(h, i, x)` with fp16 `h`, integer `i` and fp32 `x`, `i` is rounded
  to fp16 and then widened to fp32.
  `tl.fma` turns a Python literal into a tensor before promotion, so it is
  not weakly typed as in `x * 2.0`: a float literal is fp32 and makes the
  operation fp32, and an integer literal is int32, which gives fp16 beside
  fp16 and fp32 beside bf16. Beside both, the order of the operands decides,
  as in Triton: `tl.fma(2, bf, h)` is fp32 and `tl.fma(h, bf, 2)` is fp16.
- A `tl.fma` result, or `%` of floats, inside another expression or stored to another
  type is assigned to a variable of its own before the statement:
  `r = tl.fma(a, b, c) * 2.0` is read as `t = tl.fma(a, b, c)`, then
  `r = t * 2.0`. The fused operation is kept as one node, so it is not rewritten
  into separately rounded arithmetic. In a branch of a choice on constexprs
  this is done where that branch is chosen.
- **A Python Bool in arithmetic is the number 0 or 1**: `True * x` and
  `(n > 3) * x` beside a bf16 `x` are bf16, as `1 * x` is, and `b + 0.5` is a
  Python float. A Bool tensor is converted instead: beside a bf16 tensor both become fp32.
- An integer tensor (any non-scalar integer value, or a signed integer
  register) combined with a Python float is converted to fp32 and the result
  is fp32. `tl.where` on two Python literals of which one is a float builds an
  fp32 tensor, and on two integer literals an integer tensor.
- **A Python float beside an fp64 tensor is an fp64 constant** in `+`, `-`,
  `*`, `/` and `tl.where`.
- **A Python number in a choice on constexprs has the type of the number alone
  in that place.** `g + (g if b else 0.1)` with an fp64 `g` adds the double,
  and with an fp16 `g` the fp16 value. A comparison, `tl.maximum`,
  `tl.minimum`, `tl.clamp`, `tl.fma`, a stored value, `other=`, the operand of an
  atomic and `tl.cast` make a tensor of the number first, so
  `tl.store(G, g if b else 0.1)` stores the fp32 value of `0.1` at fp64, and
  `tl.full([], g if b else 0.1, tl.float64)` the double. Arithmetic and
  comparisons on a choice of numbers are Python's, on the chosen number:
  `(0.1 if b else 0.2) * 3` is `0.1 * 3` or `0.2 * 3` in double precision, and
  all choices under one condition are decided together. Under more than eight
  conditions the choices stay in place, and the number is computed exactly and
  rounded once. Where Triton gives the values types that differ
  (`v = g if b else 0.1` with an fp64 `g`, `i * (0.1 if b else 2)`,
  `tl.maximum(h, 0.1 if b else 2)` with an fp16 `h`, a choice of an fp64 and an
  fp32 tensor), the DSL expands the statement once for each value, as under
  `if b:`. It also does where Python computes on one value,
  `(-7 if b else i) // 2`. A later statement is expanded for each type of a
  variable only if it reads the variable, and a statement that meets more than
  two such conditions is split, with its inner operations in variables of their
  own. Many different conditions on constexprs in one statement, or in nested
  `if`s, can still make its expansion slow, since it may be written once for each
  combination of their values; an assignment for each choice before the statement
  avoids most of this. An integer that is a Python number on some paths and a
  tensor on others, beside an integer tensor that is not int32, is rejected when
  the statement has more than six such conditions; assign it to a variable
  first. A path that Triton rejects, or that the DSL cannot expand, has no value,
  and a kernel is rejected when no path can be expanded. Inside an `if` or a loop
  that runs on tensor values, such a path has no value only in the runs that
  reach it
  (`tests/lean/NumbersInChoices.lean`).
- **A comparison of two Python numbers is Python's**: floats are compared in
  double precision, so `if r > 0.3:` for a constexpr float `r` compares with the
  double, and `0.7 if 0.1 * 3 > 0.3 else 0.5` is `0.7`. Arithmetic in it is
  rounded to a double at each operation (`if n * 0.1 > 0.3:`). An integer beside
  a written float of 2^53 or more is compared exactly, as in Python, also where
  the integer or the float is outside 64 bits (`if n < 1e20:`); beside a
  constexpr float `r` it is rounded to a double first.
- **Arithmetic of a constexpr name and a Python float has no rounding of its
  own outside a comparison.** Python rounds `n * 0.1` to a double before Triton
  sees it. The model takes the exact real number and rounds it once, to the type that the tensor
  beside it or `tl.full` gives it. At fp64 the last bit can therefore differ for
  some values of `n`.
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
  exactly, which is when Triton compiles it. A Python integer goes through fp32
  in the same way where it is a constant of the narrow type: beside a narrow
  tensor in `+ - *` and `tl.where`, and in `tl.full`. Where Triton makes a
  tensor of the number and converts that (`tl.cast`, `other=`, a stored value,
  the operand of an atomic), an integer is converted once and a float still
  goes through fp32, for fp64 storage too: `tl.store(D, 0.1)` stores the fp32
  value of `0.1`, and `tl.store(D, 16777217)` the integer itself
  (`tests/lean/LiteralThroughFP32.lean`). A value that is not written out
  (a constexpr float `c`) cannot be rounded at
  expansion time. Beside a bf16, fp16 or fp8 tensor it is a number like a
  literal, on either side of the operator: in `+`, `-`, `*`, `tl.where`,
  `tl.full` and `tl.cast` its term is the fp32 rounding followed by the
  conversion to the narrow type; in `/`, a comparison, `tl.maximum` and
  `tl.minimum` it is an fp32 constant and the tensor is widened. An integer
  literal beside bf16 in `tl.maximum` and `tl.minimum` is an fp32 constant too.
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
  round toward minus infinity (`-7 // 2` is `-4`). `<<`, `>>`, `&`, `|` and
  `^` on non-negative integer literals fold as well (`h * (1 << 3)` is
  `h * 8`).
- **A Python float outside the normal fp32 range is an fp64 tensor** where Triton
  makes a tensor of it alone (`to_tensor_type`): in an assignment (`r = 1e40`,
  after which `x * r` is fp64 arithmetic), a comparison, `tl.maximum`, `tl.clamp`,
  `tl.fdiv` and the like, `tl.cast`, a stored value, `other=` and the operand of an
  atomic. In arithmetic and as a branch of `tl.where` the literal has the type of
  a floating tensor beside it (`x * 1e40`); beside an integer tensor, and in
  `tl.where` beside another number, the result is fp64. Zero is an fp32 tensor.
  This is decided from the written number. A number computed from a constexpr
  counts as an fp32 value, but where one with such a written number in it
  (`n * 1e-50`) meets a type that must be the same, in `tl.fdiv` and in
  `a if t else b` on a tensor `t`, the DSL rejects it: its value decides its type.
- **A bf16 or fp16 tensor is compared in fp32** with a Python number or an
  fp32 tensor: Triton makes the number an fp32 constant and widens the
  tensor.
- **A Python float in a comparison is an fp32 constant** (an integer is not).
  `x <= 0.3`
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
  Triton 3.7.1 rejects a variable whose dtype, shape or floating precision
  differs between the two branches, or between a branch and the value from
  before the `if`; a variable bound before the `if` keeps that type even when
  both branches agree on another. fp32 and fp64 share the DSL's `.real`
  register and differ in their recorded precision, so `a = a.to(tl.float64)`
  under a runtime `if` is rejected. The DSL rejects the same programs. A
  variable assigned on one path only is not defined after the `if`. A
  condition that is a compile-time constant selects one branch and is not
  subject to this: where its paths leave a variable as integers of different
  types, the statements after the `if` that read it are expanded once for each
  path. In a `range` or `while` loop that carries such a variable one type is
  needed, and the kernel is rejected.
- **`tl.min` and `tl.max` of integer tiles.** Triton 3.7.1 gives int32 for
  int8 and int32 values and keeps int64 and unsigned values. The integer
  channels have a maximum reduction only, so `tl.min` is the negated maximum
  of the negated values; model integers are unbounded, so this is the
  minimum.
- **`tl.sum` of an integer tile** stays on the integer channel
  (`Op.reduceSumInt`): int32 for int8, int16 and int32 values, int64 kept,
  uint32 for narrower unsigned values. Its additions are checked for overflow
  (see "Integer overflow"). The sum, maximum and minimum of uint32 values are
  uint32, so later arithmetic on them is checked against uint32.
- **A uint32 value stays uint32 through operations that keep its element
  type**: indexing, `tl.abs`, `tl.flip`, `tl.trans`, `tl.expand_dims`,
  reshapes, broadcasts and `tl.zeros_like`. Later arithmetic on the result
  is checked against uint32. A comparison, `tl.argmax`, `tl.argmin` and a conversion
  to another type do not give uint32.
- **uint8 and uint16 values are checked at their own width**, like uint32:
  `+`, `-`, `*` and unary `-` have a value only inside [0, 2^8) or
  [0, 2^16); `<<` and `~` keep the low bits. uint64 arithmetic is not
  checked and wraps modulo 2^64.
  The width of a result follows Triton 3.7.1: two unsigned operands give the
  wider one; a Python integer takes the tensor's width in arithmetic and
  `tl.where`; a signed tensor beside an unsigned one is converted to the
  unsigned type unless it is wider (`integer_promote_impl`), so `int8 + uint8`
  is a uint8 sum and `int8 < uint8` compares in uint8, while an int32 tensor
  beside uint8 or uint16 gives int32, checked at int32; a uint64 value converted to int64 is reinterpreted, so one of
  2^63 or more is negative; `tl.sum` of uint8 or uint16 is uint32 and their
  `tl.where`; an int32 tensor beside uint8 or uint16 gives int32, which does
  not wrap in the model; an int8 value beside uint8 or uint16 is converted to
  that unsigned type, as C's usual arithmetic conversions give (an int8 -1
  plus a uint8 0 is 255, `a < u` compares unsigned values, and `&`, `|`
  and `^` act on the converted bits; a shift by or of such a value below 32
  bits is not converted). This is
  recognised for an int8 variable, conversion or inline load. An int16 value
  (loaded from int16 storage, an int16 conversion or such a load written
  inline) beside uint16 or uint32 is converted to that unsigned type too,
  and beside uint8 it keeps its type; a uint64 value converted to int64 is reinterpreted, so one of
  2^63 or more is negative; `tl.sum` of uint8, uint16 or Bool is uint32 and their
  `tl.max`, `tl.min` and `tl.maximum` with a Python integer are int32. A
  signed tensor beside a uint64 value is rejected, as beside uint32.
- **A Python integer must fit the integer tensor beside it** in arithmetic,
  a bitwise operation, a shift and `tl.where`, as in Triton 3.7.1: `b + 256`
  on uint8, `u + -1` on an unsigned value, `i + 2147483648` on int32 and
  `c + 200` on int8 are rejected. Comparisons, `tl.maximum` and
  `tl.minimum` accept any integer: Triton makes it a tensor first.
  - An integer written in the kernel is checked when the kernel is written,
    and the kernel is rejected: a literal, and `+`, `-`, `*` on literals (`u + (2 * 200)` on uint8).
  - A named integer has no value when the kernel is written: a constexpr
    parameter, another Lean value, or arithmetic on these such as `S * D`.
    It carries a check to the tensor's type instead, written
    `Op.natFit ⟨ty, FitKind.undefined⟩` or `Op.intFit ⟨ty, FitKind.undefined⟩`
    around it. In `exec` the check is the integer itself. In the integer
    readings `triton R`, `tritonDebug R` and the strict mode it has no value
    when the type cannot hold the integer, so a theorem in those readings
    needs the integer in range: `pid * BLOCK_SIZE` needs
    `BLOCK_SIZE ≤ 2147483647`. It does not wrap, because Triton does not
    compile such a program.
  - Beside a Bool tensor the integer is a tensor of its own type:
    `t + 3000000000` and `t & 3000000000` are uint32, and `t + K` for a named `K` is
    int32. `t // 3000000000` compiles, as both operands are unsigned, and
    `t // 5` does not.
    A negative integer shifted right by a Bool tensor is shifted as its bits
    are, without the sign: `-2 >> t` is 2147483647 where `t` holds
    (`tests/lean/SignedShiftAndComplement.lean`).
- **Bool and integer operands of `tl.where` and `tl.fma` are converted** as
  Triton 3.7.1 converts them. A floating condition of `tl.where` becomes
  Bool by `value != 0`. A Bool branch beside a branch of another type takes
  that type: `tl.where(c, True, 0)` is the int32 tensor `where(c, 1, 0)`,
  `tl.where(c, True, x)` has the fp32 branch 1.0, and a Bool tensor beside
  an integer branch becomes int32. An integer or Bool operand of `tl.fma`
  takes the type of the operand it is converted beside.
- **`tl.broadcast_to` keeps the rank.** Triton 3.7.1 broadcasts a scalar
  tensor to any shape, and any other tensor only to a shape of its own rank:
  `tl.broadcast_to(x, [4, 4])` with `x` of shape `[4]` is rejected, and
  `tl.broadcast_to(x[None, :], [4, 4])` is the way to write it. A Python
  number or bool is rejected too (write the tile with `tl.full`).
- **The operand of an atomic is converted to the pointer's element type**,
  as Triton 3.7.1 does, whatever type the operand has. A signed operand on an
  unsigned pointer keeps its bits, so -1 is the greatest uint32. `tl.atomic_add(X + o, i)` on an fp32 region converts
  the int32 value to fp32 and adds in fp32; on an int32 region a float
  operand is truncated to an integer (`tl.atomic_add(I + o, 1.5)` adds 1);
  on a bf16 region an fp32 operand is rounded to bf16. The same holds for
  `tl.atomic_xchg`. `tl.atomic_cas` converts neither operand: its comparand
  and new value must already have the width and the shape of the pointer's
  elements, integers for an integer element and the same float type for a
  float one, or Triton rejects the kernel, and so does the DSL. An integer of the
  other sign gives its bits, and the result has the type of the new value: on a
  uint32 pointer `tl.atomic_cas(U + 8, 0, 1)` is accepted and returns an int32.
  A written operand has
  its own type: an integer is the first of int32, uint32, int64 and uint64
  that holds it, a float is fp32, and an index value (`tl.program_id`,
  `tl.arange`) is int32; so `tl.atomic_cas(I + 2, 0, pid + 1)` is accepted
  on an int32 pointer and `tl.atomic_cas(L + 2, 3, 5)` is rejected on an
  int64 one. Element types
  Triton rejects are rejected: 8-bit integers, 8-bit floats and Bool for every
  atomic, int16 and uint16 for every atomic but `tl.atomic_cas`, and bf16 and
  fp16 for every atomic but `tl.atomic_add` and `tl.atomic_cas`. `tl.atomic_max`, `tl.atomic_min`, `tl.atomic_and`,
  `tl.atomic_or` and `tl.atomic_xor` are checked the same way and update
  the cell (`RMWOp.update`): the maximum and minimum are signed on a signed
  element, unsigned on an unsigned one and the float maximum and minimum on fp32
  and fp64 (Triton compares the bit patterns, which places a NaN by its
  sign bit; the model has no such bit, so an update with a NaN in the cell
  or as the operand has no value); the bitwise ones act on the two's
  complement form. A Python float
  operand on fp32 or fp64 storage is an fp32 constant first, as in Triton:
  `tl.atomic_xchg(X + o, 0.1)` writes the fp32 value of 0.1, on fp64
  storage too. The operand, the address and the mask of an atomic
  that returns a value are computed first, into variables the DSL names
  (`__atomic_operand_0`, `__atomic_pointer_0`, `__atomic_mask_0`, …), when
  they are computed from a variable; the atomic takes those variables. They
  are so evaluated at the integer width and float precision of the model.
- **The `mask` of an atomic is an int1 tensor.** Triton rejects `True`, a constexpr
  name and a condition made of these, and `a or True` for any `a`. Only
  `tl.atomic_max` and `tl.atomic_min` on a scalar fp32 or fp64 pointer take a
  Python bool, such as `mask=b` or `mask=n > 3` for constexprs `b` and `n`; an
  integer is rejected there too. After `m = b` the variable `m` is a tensor, and
  every atomic takes it. `mask=(m if n > 3 else b)` and `mask=n > 3 and A > 0` are
  accepted at every atomic, and the kernel has no value for the `n` where Triton rejects it
  (`tests/lean/AtomicKeywordArguments.lean`).
- **`mask` on `tl.atomic_xchg` is accepted, with or without a returned
  value.** `tl.atomic_xchg(P, v, mask=m)` exchanges the lanes where `m`
  holds. In the code Triton 3.7.1 generates, the value returned on the other
  lanes is read from shared memory those lanes never wrote, so it is not
  defined. `old = tl.atomic_xchg(P, v, mask=m)` therefore gives `old` the
  cell's previous value where `m` holds and an unspecified value elsewhere,
  drawn from the same oracle as a masked `tl.load` without `other`; a proof
  can use `old` only where `m` holds. An unspecified integer lane is known
  only to fit its element type. `tl.atomic_cas` has no `mask` keyword in
  Triton and none in the DSL. `sem` and `scope` are accepted on both, with or
  without a returned value, and do not change a value.
- **A bf16 or fp16 tensor beside an integer tensor follows Triton 3.7.1.**
  An integer tensor is a value with a shape, or a zero-dimensional runtime
  integer: a variable, a load, `tl.program_id`, a conversion, arithmetic
  on one of them, or another expression of an integer type, such as
  `tl.minimum(2, 3)`, in parentheses or not and on either side. A literal,
  literal arithmetic, a named constant and a `tl.static_range` index are
  Python numbers and keep the literal rules, so `a = 3; h * a` and
  `h * tl.load(I)` are fp32 while `h * 3` and `h * (1 + 2)` stay bf16. With bf16, both operands are converted
  to fp32 in `+ - * / %`, comparisons, `tl.maximum`, `tl.minimum` and
  `tl.where`. With fp16, the integer is converted to fp16 and the operation
  is an fp16 one, except in `/` and `%`, where both are converted to fp32.
  The conversion to fp16 takes an integer of any width up to 64 bits, an
  int64 value and the result of integer arithmetic included. Triton rounds
  once (`sitofp i64 to f16`); the DSL goes through fp64, which gives the same
  value: an integer up to 2^53 in magnitude is exact in fp64, and a larger
  one is still at least 2^53 after the fp64 rounding, past the largest fp16
  value, so both give the same infinity. That argument fails for bf16, whose
  range reaches past 2^64: `.to(tl.bfloat16)` and a store through a bf16
  pointer need an int8, int32 or unsigned value of at most 32 bits.
- **A variable assigned an integer literal is an int32 tensor**, as in
  Triton 3.7.1, where an assignment converts a Python number to a tensor. A
  use reads the variable: after `a = 1`, `a + i` is integer arithmetic,
  `u8 + a` widens the uint8 value and adds as signed integers, `a * 2.5` and
  `a / 7` convert `a` to fp32 and compute there, and `a = 300; u8 + a` is
  accepted. An earlier version of the DSL read each use as the literal
  itself, which gave `u8 + a` the type uint8 and folded `a * 2.5` as Python
  arithmetic; both were wrong. A literal outside int32 has the first of uint32,
  int64 and uint64 that holds it: after `v = 4294967295`, `v * 3` wraps at 32
  bits. A choice of literals on constexprs, `v = 5000000000 if b else 7`, is
  read as an `if` where one of them is outside int32, so each has its own type.
  A use where Triton needs a Python constant
  (`tl.arange(0, a)`, a shape entry) is rejected. Where a runtime `if` or a
  `range` loop carries the variable, Triton rejects a float assigned on the
  other path or in the body (`acc = 0` then `acc += x` in a `range` loop);
  the DSL rejects the same programs.
  The index of a `tl.static_range` loop is different: it is a Python
  integer, and each use is the literal.
- **`tl.full` converts a tensor to its type.** As in Triton 3.7.1, a fill value
  that is a tensor is converted as `tl.cast` converts it: with an fp16 `u`,
  `tl.full([4], u, tl.int32)` is filled with `tl.cast(u, tl.int32)`.
- **`tl.full` with an integer type keeps the low bits of its fill value.**
  As in Triton 3.7.1, `tl.full([], 300, dtype=tl.uint8)` is 44. A negative
  fill value with an unsigned type is rejected, as Triton rejects it. A
  signed type takes negative fill values (`tl.full([4], -1, dtype=tl.int32)`)
  and wraps to its width: `tl.full([], 200, dtype=tl.int8)` is -56. Triton
  passes the fill value through an int64 for a signed type and a uint64 for
  an unsigned one, so a value outside that range is rejected. A float fills
  such a tensor only when it is zero.
  A constexpr name gives the same tensor as the number it stands for.
- **An integer literal on one path through `if` joins a program index on
  the other.** After `a = 1`, a branch that assigns `tl.program_id(0)` or
  another natural int32 value is accepted, as in Triton 3.7.1, and `a` is a
  signed integer after the `if`. The other order, `a = tl.program_id(0)`
  followed by a branch that assigns a literal, is accepted too.
- **A load inside a stored value or `other` reads its own region's type.**
  In `tl.store(X + o, tl.load(I + o) + 1)` with `I` declared int32 and `X`
  fp32, the load is an int32 load, the sum is integer, and the result is
  converted to fp32 for the store, as in Triton 3.7.1. The same holds for
  `other=tl.load(...)`. Beside fp32 storage, an `other` of a narrow float or
  integer type is converted to fp32. Beside unsigned storage, an integer
  literal `other` keeps its low bits. A Python float `other` in the normal
  fp32 range is an fp32 constant first: beside fp64 storage `other=0.1` is
  the fp32 value of 0.1 widened. The type read is that of the pointer in
  every position of a statement (a value, an address, a mask, `other=`, a
  condition, an atomic operation), for a pointer argument and for a variable
  that holds an address.
- **`other=` of another type is converted to the element type**, as in
  Triton 3.7.1. An int1 element is stored as a byte: an integer literal is
  truncated to that byte and the loaded byte is compared with zero, so
  `other=2` and `other=-1` are true and `other=256` is false. A Python float
  beside an integer element type is an fp32 constant truncated toward zero
  (`fptosi`, `fptoui`): 2.5 is 2, -7.9 is -7, -0.5 is 0. A float the element
  type does not hold has no defined conversion (LLVM poison) and is rejected,
  by the bounds of the storage type of the load. A named Python float, such as
  an `ℝ` constexpr, is converted as `tl.cast` converts it. A tensor `other` is
  converted as `tl.cast` to that storage type converts it: an integer to the
  low bits that the type holds or to the nearest float, a Bool to 0 or 1, and
  an fp32 value beside fp64 storage is computed in fp32 before it is widened.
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
  it stands. A literal outside the normal fp32 range is an fp64 value.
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
  `tl.sort` keeps the type. On bf16, `tl.cumsum` and `tl.cumprod` widen to
  fp32 first, as Triton 3.7.1 does. Triton 3.7.1 keeps an fp16 operand of
  `tl.cumsum` or `tl.cumprod`, and any bf16 or fp16 operand of
  `tl.associative_scan`, and accumulates in that narrow type; such a scan is
  rejected, and `.to(tl.float32)` written on the operand gives the fp32 scan.
  A scan of an 8-bit floating operand does not compile in Triton 3.7.1 and
  is rejected.
- **`tl.cumsum`, `tl.cumprod` and `tl.sort` take integer tiles.** As in
  Triton 3.7.1, `tl.cumsum` accumulates an element type narrower than 32
  bits in 32 bits (int8 gives int32, uint8 gives uint32) and keeps int32,
  int64, uint32 and uint64; `tl.cumprod` and `tl.sort` keep the element
  type. The scans and the sort are exact on model integers (`Op.scanInt`,
  `Op.sortInt`), and the result records its Triton type, so a wrapping
  machine model wraps it and a checking one requires it in range. Triton
  does not fix the order in which a scan combines its lanes, so a checking
  model also requires the sum of the positive lanes and the sum of the
  negative lanes of a `tl.cumsum`, and the product of the magnitudes of the
  nonzero lanes of a `tl.cumprod`, in the type. Of a Bool tile,
  `tl.cumsum` counts in uint32, `tl.cumprod` stays Bool, and `tl.sort`
  orders the 0/1 values.
- **An extremum of a signed integer and an integer literal is an integer.**
  `tl.minimum(i, 3)`, `tl.maximum(0, i)` and the builtin `min(i, 3)` on a
  signed integer tensor give a signed integer, as Triton 3.7.1's
  `minsi` and `maxsi` do. They used to give a real value.
- **The branches of `a if c else b` are computed at their own precision.**
  With fp32 branches the arithmetic inside them is fp32 arithmetic, as in
  `tl.where`. It used to be exact.
- **`a if c else b` without parentheses.** In a pasted Python source the
  conditional expression may stand as Python writes it: as a whole assigned
  value (`y = x if p > 0 else x + 1.0`), a whole argument
  (`tl.store(P, x * 2 if c else x)`) and a whole keyword value. It used to
  need its own parentheses when the condition was not a single name.
  Under a condition that is a tensor Triton makes each branch a tensor on its
  own and requires the two types to be one: `8 if n > 2 else 16` is int32
  (it used to be a constant with no integer type, which a pointer could not
  take), and `p if p > 0 else 3000000000` (int32 and uint32) is rejected by
  Triton and by the DSL (`tests/lean/PastedSourceKeywords.lean`).
- **`x.to(y.dtype)` takes the type of `y`,** an integer or Bool type
  included, and so do `x.to(y.type.element_ty)` and
  `x.to(P.dtype.element_ty)` for a pointer `P`, also on a load and written
  `tl.cast(x, y.dtype)`, `x.cast(y.dtype)` or `x.to(dtype=y.dtype)`. A target
  that names no type (`foo.dtype`, `tl.float31`, and `y.type.element_ty` of a
  `y` without dimensions) is rejected, as in Triton
  (`tests/lean/RegisterDTypeWhere.lean`, `tests/lean/NamedCastTargets.lean`).
- **`bitcast=` on `.to`.** `x.to(tl.int32, bitcast=True)` is read in a pasted
  source, and `bitcast=False`, the default, is the plain conversion.
- **Boolean keywords in a pasted source.** `reverse=`, `descending=`,
  `return_indices=False` and the Boolean keywords of `tl.range` are read in
  a pasted Python source as in a kernel written in the DSL. They used to be
  rejected there.
- **`return` inside a `for` or `while` loop is rejected**, as Triton
  rejects it, unless a constexpr condition leaves the `return` out (see
  [the corner cases](#rejected-corner-cases)).
- **`return` inside a `tl.static_range` loop ends the kernel**, also from a
  nested loop or `if`. Triton unrolls the loop, and so does the DSL here: the
  iterations stand one after another, and what follows a `return` is on the
  paths that did not take it (`tests/lean/ReturnInStaticRange.lean`).
- **Arithmetic on a `tl.static_range` index is Python's**, whether the DSL
  writes the iterations out or keeps the loop: `//` rounds toward minus
  infinity, `%` has the sign of the divisor, `tl.cdiv(a, b)` is
  `(a + (b - 1)) // b`, `~a` is `-a - 1`, `<<`, `>>`, `&`, `|` and `^` work on
  two's complement of any length, `a if c else b` with a known `c` is one of the
  two numbers, and no step overflows. A constexpr name in it is a Python integer
  too, and the same rules hold for arithmetic on names and written numbers alone,
  as in `(n - 5) // 2`. The number is checked against a type where it meets a
  tensor: `u + (i - 1)` for an unsigned `u` is rejected when some iteration
  gives a negative number, and so is a division by zero in some iteration
  (`tests/lean/PythonIndexArithmetic.lean`,
  `tests/lean/PythonIntegerOperators.lean`). Where the number depends on a
  constexpr name, one Lean definition covers every value of the name: the
  check is in the term, which has no value for the names that Triton rejects.
  A written division by zero in a path that Triton may not visit, as under
  `if n > 5:` or in `0.1 / (0 if n > 5 else 2)`, has no value either.
- **`tl.sort`, `tl.argmin`, `tl.argmax` and `tl.max(…, return_indices=True)` of an
  8-bit floating tensor are rejected**, as Triton cannot compile them.
- **`tl.advance` alone on a line is rejected**, as Triton rejects it: it gives a
  new block pointer and does not move its argument. `x.sort()` is rejected too;
  the method is empty in Triton 3.7.1 and gives `None`.
- **`s: tl.constexpr = v` where `s` is defined is rejected**, as Triton rejects
  it: for an argument, after an earlier assignment, and in a `tl.static_range`
  body when a second iteration defines `s` again. The two paths of an `if` may
  each define `s`, and a path that a known condition leaves out defines
  nothing.
- **The index of a `tl.static_range` loop keeps its last value after the loop and
  is still a constexpr.** Another assignment to the name makes it a tensor. A
  path of a runtime `if`, or a `for` or `while` loop, may not turn it into a
  tensor, nor turn a tensor into such an index, unless both paths of the `if` do;
  the DSL rejects this, as Triton does (`tests/lean/PythonIntegerOperators.lean`).
- **An `if` whose condition is known when the kernel is written visits one
  path**, as in Triton: `if a or True:` and `if a and 0 > 1:` with a tensor `a`
  too, and `if i == 1:` in an iteration that is written out. The other path is
  not checked. A condition on a constexpr name is not known: see
  [the corner cases](#rejected-corner-cases).
- **A block pointer after a runtime `if`.** Triton 3.7.1 cannot compile a read of
  one that the first path made with `tl.make_block_ptr`, or of one that is either
  of two earlier block pointers, whether an `if` or `a if c else b` chose it; nor
  of one that a `while` loop carries. The DSL rejects the read, and accepts the
  kernel when nothing reads the pointer. Triton removes a load whose result
  nothing uses, and then compiles the kernel; the DSL rejects that load too. One that `tl.advance` moved on either
  path can be read, unless the `if` holds a `return` and both paths go on
  (`tests/lean/ControlFlowRejections.lean`). A loop that carries such a pointer
  to its next iteration is rejected even when nothing reads it: `p` made from
  `p` in a `while` loop, or `p` set under an `if` in a `range` loop. As in
  Triton, a loop without a store or another effect, whose other results nothing
  reads, is accepted (`tests/lean/BlockPointerCopies.lean`).
- **An update of a variable follows the expression rules.** `v += e`,
  `v -= e`, `v *= e`, `v /= e`, `v //= e`, `v %= e`, `v &= e`, `v |= e`,
  `v ^= e`, `v <<= e`, `v >>= e` and `v = v + e` are the assignment of the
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
  unsigned, `s + u` is checked at the unsigned width, `tl.where` and `tl.maximum`
  give the unsigned type. `s >> u` shifts the signed value arithmetically and
  converts the result. `/`, `//` and `%` between a signed and an unsigned
  integer of any width are rejected, as Triton rejects them. The result of
  integer arithmetic does not record its signed width, and beside uint32
  Triton treats int64 differently (the uint32 is widened), so such an
  operand beside uint32 is rejected until one side is converted explicitly.
- **`while tl.condition(c, disable_licm)`** is `while c`. The second
  argument sets a compiler attribute (do not move loop-invariant code out of
  the loop); Triton reads whatever is written there as that hint and no
  value depends on it. The wrapper is read in a pasted Python source, with
  `arg1=` and `disable_licm=` as keywords; anywhere but the condition of a
  `while` it is rejected, as Triton rejects it. On an RTX 4090 the loop
  stores the same values with and without it
  (`tests/lean/PastedSourceKeywords.lean`).
- **A `while` loop is `Stmt.whileLoop`.** It tests its condition before
  every iteration, so the condition may read memory or values the body
  computes, and every variable keeps its own type and its final value. The
  kernel has a result when the loop ends, and none when it does not. Its
  memory accesses are safe when those of every iteration are, whether or not
  the loop ends. `stepWhileR_ends` proves that a loop ends from an invariant
  and a natural number that decreases, `stepWhileR_inv` gives what holds after
  it, and `Stmt.whileTraceSafeR_inv` its memory safety
  (`VeriTile/Triton/KernelLemmas/WhileInvariant.lean`). As Triton 3.7.1 does,
  the DSL rejects `break`, `continue`, `while … else`, a condition known at
  compile time (`while True`), and a condition that is a number or a tensor
  with dimensions (`tests/lean/WhileLoops.lean`).
- **Bool values in arithmetic follow Triton 3.7.1.** Two Bool values are
  added and subtracted in one bit, which is exclusive or; their product is
  conjunction and the negation of a Bool is itself. A Bool beside an integer
  or a float is converted to it, 1 for true and 0 for false, and the
  operation is the ordinary one. In particular `mask * x` is a product: a
  false mask times an infinity or a NaN is NaN, and times a negative number
  is -0. `x.to(tl.int1)` is `x != 0`, also on a load, and a Bool converts to any integer or
  floating type as 0 or 1. Comparisons between Bool values compare 0 and 1.
  A Bool beside a value of an unsigned type becomes that type. A Bool that is
  known when the kernel is compiled (a constexpr, `n > 3`) is Python's: beside
  another constant or an integer tensor it is the integer 0 or 1, so
  `(n > 3) + (n > 5)` may be 2, and beside a Bool tensor it is a Bool. `True` and
  `False` are Bool constants and follow the same rules, so `i + True` adds 1
  and `c & True` is `c`. `tl.maximum` of two Bool values is disjunction and
  `tl.minimum` conjunction. `tl.max` of a Bool tensor is the int32 maximum of
  its 0 and 1 values, and `tl.min` the minimum. `tl.argmax` and `tl.argmin`
  compare the same values, and `tl.abs` of a Bool is the Bool. Bool floor
  division and remainder are rejected.
- **`tl.static_range` is unrolled in Triton.** The DSL keeps a
  `tl.static_range` loop as a loop over typed registers when every variable
  keeps its type and nothing first assigned in the body, nor the index, is
  read after it. Otherwise, for a literal count of at most 64, it expands
  the iterations one after another with the index bound to 0, 1, ...: a
  variable may then change dtype, shape or floating precision between
  iterations, and after the loop it has the type of the last iteration (its
  type before the loop for a count of 0), as in Triton 3.7.1. Nested loops
  are expanded the same way. A count given by a named constant cannot be
  expanded this way and such a loop is rejected.
- **A constexpr argument keeps its value and type through an empty
  `tl.static_range`.** If the body assigns `k = i` and the next statement
  stores `k * 2147483647` to an int64 pointer, an empty loop with `k = 3`
  stores 6442450941. A loop whose last index is 3 stores 2147483645 in
  the default configuration because the assignment made `k` an int32 tensor.
  For symbolic bounds the DSL checks the direction of the range before
  initializing the register and reads the original argument on the empty
  path. Only an assignment in the source turns the argument into a tensor.
  In particular, a runtime `if` in the first iteration cannot make that
  change, even if both branches assign an int32. An earlier assignment
  such as `k = k + 0` makes the change before the branch. In a literal
  `tl.static_range(1)`, `if i == 0: k = i` also makes the change before a
  following runtime branch. The DSL resolves the index and checks the
  assignments in source order, even if both arms overwrite `k`. Changing
  the test to `i == 1` skips the assignment and makes that branch illegal
  (`tests/lean/StaticRangeParameters.lean`).
- **A loop-carried variable keeps one type.** Triton 3.7.1 rejects a
  variable that enters a `range` or `while` loop and leaves its body with
  another dtype, shape or floating precision (fp32 and fp64 are different
  types), or a pointer that leaves it pointing to another element type; the
  DSL rejects the same programs. A conversion that returns to
  the entry type before the end of the body is accepted. Triton unrolls a
  `tl.static_range` loop and accepts the change there; the DSL then expands
  the iterations when the count is a literal, and rejects the loop when the
  count is a named constant. The index of a loop is not such a variable: each
  iteration binds it anew, so the body may give it any type. A loop inside
  the body carries it like any other variable
  (`tests/lean/LoopCarriedVariableTypes.lean`).
- **After a `range` loop its index is undefined.** Triton 3.7.1 leaves the
  name `ub.poison` after the loop, whatever it held before. The DSL rejects a
  read of it until it is assigned again. If only some values of the constexprs lead to such a
  read, the kernel has no value for these. A `while` loop is different: its
  counter is advanced by the body and keeps its final value.
- **A loop that runs with the step 0 has no value.** Triton compiles `range(a, b, 0)`
  as it stands and, when `a < b`, the loop does not terminate. When `a >= b`,
  a zero step leaves the loop empty and execution continues after it.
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
- An unsigned scalar whose origin the DSL has not recorded is accepted beside dyadic float literals only (`0.5`,
  `2.0`), and the result is the fp32 tensor reading.
- `tl.store` has no `dtype=` argument either; the destination's declared
  element type decides the stored type.
- `tl.store(bp, value, boundary_check=[axes...])`

Unknown kwargs are rejected. For block pointers, `boundary_check` is supported
only on block-pointer `tl.load` / `tl.store`; it cannot be mixed with `mask` or
`other`. A block-pointer load accepts `padding_option=""` (the default) and
`"zero"`. As in Triton 3.7.1, where `""` means
[an undefined value](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/language/core.py#L2181),
an omitted or empty option gives out-of-bounds lanes the state's unspecified
value (`PaddingOption.unspecified`), not zero; `"zero"` gives zero and `"nan"`
gives NaN (rejected on an integer element type, as Triton rejects it). On an
integer element type the unspecified value lies in the range of the type
(`PaddingOption.unspecifiedInt`). The flat-memory bridge (`FlattenOk`) excludes `"nan"` padding. A masked pointer load without `other` likewise
leaves masked-off lanes unspecified, on every element type.

The executable checker rejects block-pointer metadata rank mismatches
(`parentShape`, `blockShape`, `strides`, and `offsets` must have the same
rank). The base, strides and offsets of a block pointer are signed, as in
Triton: `tl.advance` is exact, a checked axis compares both ends, and an
accessed lane before the tensor has no value. An offset, also one of
`tl.advance`, is a scalar integer of 32 bits, signed or unsigned, read as
int32; a stride is a scalar integer of any width or a Bool tensor, read as int64,
and no Python Bool
(`tests/lean/BlockPointerEntryTypes.lean`). Theorem statements should use
`BlockPtr.WellFormed` and `BlockPtr.CheckedAxesValid` when they rely on
Triton-style well-formed block pointers.

Masked load semantics:

- If `mask` is true, read memory.
- If `mask` is false and `other` is supplied, return `other`.
- If `mask` is false and `other` is omitted, Triton leaves the value
  undefined, on every element type. The lane then holds an unspecified value
  of the state (`BlockState.undef`, read by `BlockState.unspecifiedValue`),
  never known to be 0: a real number, an infinity or NaN for a float, an
  integer in the range of the element type, or a Bool. An i1 pointer loads a
  byte and compares it with 0, so its undefined lane is either truth value. A
  real number in a float lane is not known to be representable in the element
  type; what holds for all of them holds in Triton. An integer load that
  leaves a lane undefined records its element type
  (`PaddingOption.unspecifiedInt type`), and so does a masked integer atomic
  whose result is used. The value depends on the signed address of the lane,
  so two lanes before the buffer are not known to agree. `io ⊨[M] f` holds for
  every value of these lanes (`tests/lean/UndefinedLoadLanes.lean`,
  `tests/lean/UndefinedValueRange.lean`).

Masked store semantics:

- If `mask` is true, write the lane.
- If `mask` is false, leave memory unchanged.

Poison lanes:

- Triton 3.7.1 converts a float to an integer with `fptosi` or `fptoui`. A lane
  whose float the type does not hold (NaN, an infinity, a number outside the
  range) is poison in LLVM; the other lanes and the run are not affected. A
  shift whose count is outside `[0, width)` is the same.
- An operation on a poison lane is poison again: with `y = pid << 40` the
  condition `(y & 1) < 2` is poison and not true, and a store of
  `tl.where((y & 1) < 2, 7, 8)` writes no known value. So a poison lane is not
  an integer that is merely unknown.
- The public statements exclude it. Every run they speak about has no poison
  lane: each converted float has a value in the type and each shift count lies
  in `[0, width)`. This is part of the safety conclusion of `io ⊨[M] f`
  (`Kernel.TraceSafeR`) and of `≡[M, R]` (`FP.Structural.TraceSafe`), and is
  stated in `Op.SafeAt`, `Op.SafeAtR` and `FP.Structural.Safety.safeOp`. A
  kernel with a poison lane satisfies no `f` (`tests/lean/PoisonLanes.lean`).
- The evaluators themselves give such a lane an unspecified integer in the
  range of the type (`BlockState.poison`, read by `BlockState.toSignedInt`,
  `BlockState.toUnsignedInt` and `BlockState.shiftLane`), so the other lanes
  keep their values. An internal lemma without safety, such as
  `Spec.Real (io ⊨ f)`, holds for each of these integers and says nothing about
  the compiled kernel when there is a poison lane.
- `debug=True` does not check these operations in Triton, so `debug` and
  `default` treat them the same way.
- An integer division by zero, and the least value divided by -1, are undefined
  for the whole program in LLVM and not for one lane, so they have no value here.

## Memory Model

VeriTile models a limited first-class pointer value as:

```lean
RegionName × Int
```

The offset is signed: a pointer below its tensor is a value, as in Triton,
and an access through it at an offset below zero has no value. The runtime
memory model is typed at the cell boundary:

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
pointer-valued loads/stores, statically visible pointer bases are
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
metadata sanity, including rank equality. A unified `BlockPtrSummary` carries block-pointer region, optional
parent rank, and optional static offsets through simple expressions and
registers, so checks continue across simple assignment and `tl.advance`
chains. It deliberately does not prove bounds, aliasing,
launch coverage, page ownership, or IEEE/hardware dtype fidelity.
The first proof-facing bridges are available as
`checkBlockPtrMetadata_ok` and `checkBoundaryAxes_ok`; summary-level bridges
`BlockPtrSummary.ofStaticChecked_ok`,
`BlockPtrSummary.ofDynamicOffsetsChecked_ok`,
`BlockPtrSummary.checkedAdvance_ok`, and
`BlockPtrSummary.checkBoundary_ok` cover construction and propagation. These
lemmas turn successful local checker calls into the corresponding theorem-side
block-pointer contracts.
The convention for these local obligations is: checker code and decidable
contracts share executable `BlockPtr.*Valid` / axis-level Bool helpers,
theorem statements expose Prop wrappers such as `BlockPtr.WellFormed`, and
`_ok` lemmas bridge successful checker
results to those Prop contracts.

Pointer values can be used inline, assigned, and reused:

```lean
ptrs = X + offs
x = tl.load(ptrs)
ptrs2 = ptrs + stride
```

This is intentionally narrower than CUDA/Triton pointers: VeriTile supports
pointer base creation from a `RegionName`, pointer plus natural or signed offsets, and
load/store through pointer-valued registers. It also models block pointers as
first-class `.blockPtr` tile values carrying base region, signed base offset,
parent shape, block shape, signed strides, and signed logical offsets. Block-pointer load/store
computes each lane address from that layout; out-of-bounds checked load lanes
return zero, and out-of-bounds checked store lanes leave memory unchanged; a
checked axis compares both ends, so lanes before the tensor are padded or
skipped too, and an accessed lane before the tensor has no value. It
does not yet model pointer casts, pointer comparison, hardware/TMA block-pointer
behavior, or a typed address space. A tensor descriptor has no value of its own:
each of its accesses is a masked pointer access. For proof-facing contracts, use
`BlockPtr.WellFormed` for metadata rank equality and
`BlockPtr.CheckedAxesValid` for `boundary_check` axes.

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

- A float value is `Ext`: a real number, `+inf`, `-inf` or NaN.
- An infinity or NaN operand follows IEEE 754: `inf - inf`, `0 * inf` and
  `inf / inf` are NaN, NaN propagates through arithmetic, `exp(-inf) = 0`,
  `-(-inf) = +inf`, so `tl.sigmoid(-inf) = 0`.
- A comparison with NaN is false. `tl.maximum`, `tl.minimum`, `tl.max` and
  `tl.min` return the operand that is a number when the other is NaN.
- A finite operand at a singularity gives the IEEE 754 value as well:
  `x / 0` is `+inf` or `-inf` by the sign of `x` and `0 / 0` is NaN; `log`,
  `log2` and `log1p` give `-inf` at the zero of their argument and NaN below
  it; `sqrt` and `rsqrt` of a negative number are NaN and `rsqrt(0)` is
  `+inf`; `pow` of a negative base with a non-integer exponent is NaN and
  zero to a negative power is `+inf`. A zero has no sign, so `x / 0` never
  uses the sign of the zero.
- Every other finite operation is the exact real function. No finite
  operation overflows to an infinity, and `tan` at a pole keeps Mathlib's
  value.
- A row whose keys are all masked to `-inf` gives `exp(-inf - (-inf))`, NaN.
  The streaming-attention theorems for a sliding window therefore assume
  each query row sees a key in the first key block (`FirstBlockVisible`).
- A float memory cell holds an `Ext` value. A store writes an infinity or
  NaN as it is and a load reads it back, so `BlockState.readMem` returns
  `Ext`. A statement `readMem … = x` with a real `x` says the cell is finite
  and equal to `x`; the real-valued observers (`observeTileAt`,
  `TensorView.observe`) give `none` on a cell that holds an infinity or NaN,
  and `observeTileExtAt` returns the cell value itself.
- A float-to-integer conversion of an infinity or NaN is a poison lane (see
  "Poison lanes").

These algorithm-layer theorems prove real-valued mathematical correctness.
Separate bf16/fp32 software bit-value models and guarded
FP equivalence views are implemented; see [current FP rule use](https://github.com/VeriInfra-Lab/VeriTile/blob/main/documents/FPRemainingAdmissionGaps.md).
Those certificates retain their selected theory, precision and domain rather
than certifying compiler or GPU conformance. Concrete IEEE rounding, NaNs, signed zeros,
overflow, underflow, denormals, exception flags, hardware dot precision, and
fast-math rewrites are not fully modeled. The separate `RoundingModel` layer
applies abstract rounding at explicit float casts and stores, with real-channel
identity (`round_real`) and idempotence (`round_idem`); toward-zero
conversions use the separate `roundTowardZero`, with the same two
properties. These contracts do not
establish hardware numerical error bounds. See
[`SemanticCaveats.md`](/VeriTile/architecture/semantic-caveats/) for the review checklist around
partial math functions, fixed-width integers, pointer offsets, and total
memory reads.

The core AST uses one dtype-indexed memory form:

```lean
Op.load    : TileDType → MemAccess shape → MaskOpt dtype shape → Op ...
Stmt.store : TileDType → MemAccess shape → Op ... → MaskOpt dtype shape → Stmt
```

The declared element type of a pointer gives typed memory nodes; a pointer
without one is rejected.
All `tl.uint*` spellings map to VeriTile's `.nat` channel for nonnegative
index/block-table values. All `tl.int*` spellings map to VeriTile's `.int`
channel, a mathematical signed-integer abstraction with no bit-width or
overflow semantics. `tl.store`
converts the value to the declared element type of its destination and
otherwise takes the dtype of the value being stored; as in Triton, it takes
no `dtype=`.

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
ranges, including the seed when the offset tile is empty. A written integer
seed has the type Triton gives it as a tensor: the first of int32, uint32,
int64 and uint64 that holds it.

The primitive computes the actual Philox bits and the canonical binary32
conversion, retaining both the integer-to-float rounding and the subsequent
rounded multiplication. Its finite real projection lies in `[0, 1-2^-24]`.
Both `evalOp` and `evalOpR` use that projection; ambient rounding does not
replace the generator's intrinsic binary32 conversion. Structural FP
evaluation injects the same result bits through `fp32Bits`. A surrounding
cast to fp64 retains the inner binary32 random value.

A seed that is an argument of the kernel has the type its call gives it. State
the type and the value in the header, `triton (seed : i32 := s) { … }`, or use
a call signature. An offset `tl.arange(0, B)` with a symbolic `B` needs a proof
`h : Random.ArangeSizeDomain B` (positive, a power of two and at most 2^20),
which the call supplies:
`with_triton_call … arange_args [B := h] in triton { … }`
(`tests/lean/IntegerCallArguments.lean`). The round count is a number or a
constexpr of type `Nat`, `n_rounds=rounds`. Unknown source widths or unproved
symbolic arange sizes are rejected. Intermediate source-index arithmetic,
native launch validity and source-to-Lean correspondence require separate
proofs or evidence.

### The other functions of `random.py`

Each of these is replaced by its definition in Triton 3.7.1's `random.py`,
so it adds no primitive: the result is built from the Philox words, the
`uint_to_uniform_float` conversion and the arithmetic and math operations
already described.

- `tl.randint(seed, offset)` is the first word of `tl.randint4x`.
- The offset of every random function is a tensor. A Python integer is
  rejected: Triton calls `offset.to(tl.uint32)` on it.
  `a, b, c, d = tl.randint4x(seed, offset)` is
  `philox(seed, offset_lo, offset_hi, _0, _0)` with
  `offset_lo = offset.to(tl.uint32)` and `_0 = offset_lo * 0`; `offset_hi` is
  `(offset >> 32).to(tl.uint32)` for an int64 or uint64 offset and `_0` for
  an int32 or uint32 one. The words are uint32.
- `a, b, c, d = tl.rand4x(seed, offset)` converts the four words with
  `uint_to_uniform_float`.
- `a, b = tl.pair_uniform_to_normal(u1, u2)` is `r * cos(th)` and
  `r * sin(th)` with `r = sqrt(-2.0 * log(maximum(1.0e-7, u1)))` and
  `th = 6.283185307179586 * u2`.
- `tl.randn(seed, offset)` is the first result of the pair made from the
  first two uniform values. `a, b, c, d = tl.randn4x(seed, offset)` is the
  pairs made from values (1, 2) and (3, 4).
- `a, b, c, d = tl.philox_impl(c0, c1, c2, c3, k0, k1)` is the source's
  rounds, statement by statement: `c0 = umulhi(B, c2) ^ c1 ^ k0`,
  `c2 = umulhi(A, c0) ^ c3 ^ k1`, `c1 = B * c2` and `c3 = A * c0` on the
  counters before the round, then `k0 + KEY_A` and `k1 + KEY_B`, the products
  and sums with `sanitize_overflow=False`. The constants are the uint32 set
  when `c0` is uint32 and the uint64 set when it is uint64; any other type of
  `c0` is rejected, as Triton's `static_assert` does. The keys may be scalars
  or tensors. The intermediate values are held in registers named
  `__veritile_random_lib_…`, a prefix source names cannot use.

`tl.randint` and `tl.randn` are values and may appear inside a larger
expression. The others assign a tuple, to four (or two) names or to one
variable: `t = tl.rand4x(seed, offset)`, then `t[0]`. When a target of the tuple also
occurs among the arguments, all results are computed before any target is
assigned.

Every one of these, and `tl.philox`, takes the round count as a last
argument, positional or as `n_rounds=`; the default is ten. It is a literal
or a constexpr of type `Nat`, as for `tl.rand`. With a literal the rounds are listed one by one, so the shapes may
change from round to round. With any other count:

- `tl.randint`, `tl.randint4x`, `tl.rand4x`, `tl.randn` and `tl.randn4x`
  always qualify, since their four counters have one shape and every round is
  the same step (`Random.Direct.samePlan`); so does `tl.philox` when its four
  counters have one shape.
- `tl.philox` on counters of different shapes needs a count known to be at
  least four, written `n_rounds=extra + 4`. Each round broadcasts the counters into one another, so the
  four shapes agree from the fourth round on: the first four rounds are
  listed and the rest repeat the common step. Below four rounds the result
  shapes depend on the count, so an unknown count has no result type and is
  rejected.
- `tl.philox_impl` becomes the source's `tl.static_range` loop, whose body is
  one round on the same six registers; the loop then has to keep their shapes
  and types. With `roundsAtLeast 4 extra` the first four rounds are listed and
  the loop runs the other `extra`: after four rounds every counter has the
  shape all six operands broadcast to, so operands of different shapes are
  accepted.

As for `tl.rand`, the seed and the offsets need a source integer profile. A
scalar argument of a call signature has the profile of its declared type.
A random call may stand in the body of a `for` or `while` loop and in the
condition of a `while`, which is computed before every iteration. A variable
the loop assigns keeps its integer type when every iteration leaves it at that
type, and has no profile otherwise. A variable assigned an integer literal is
an int32 tensor, as in Triton, and may be an offset; the literal itself may
not. A call in the bounds of a loop is expanded before the loop, where Python
evaluates the bounds once. A call may also stand in the conditions and
branches of an `if` with any number of `elif` branches, and in a statement
that is not an assignment, such as `tl.atomic_add(p, tl.rand(seed, offs))`.
A statement the pass does not otherwise know, such as `tl.static_assert`,
removes the profile only of the names it mentions.

The normal values are a fixed function of the seed and the offset. Their
`log`, `sqrt`, `cos` and `sin` follow the rules for those functions above;
nothing is claimed about their distribution.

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
| Scalar/tile constants | Supported | Real literals, names of Lean values, `float("inf")`, `-float("inf")`, `float("nan")`, register refs |
| Program IDs | Limited | `tl.program_id(axis)` and `tl.program_id(axis=axis)` for literal or named `Nat` axes; ND grid quantification is available through `GridIndex` / `Kernel.ForAllPrograms`, but no launch executor is modeled |
| Grid dims | Limited | `tl.num_programs(axis)` / `tl.num_programs(axis=axis)` reading `BlockState.numPids` (default `1`); `withGridIndex` sets it from the launch grid |
| Loops | Supported | `for` over `range`, `tl.range` and `tl.static_range`; `while` |
| Conditionals | Limited | Scalar `if`, `elif`, `else`; no `break` or `continue`, which Triton rejects |
| Arithmetic | Supported | `+`, `-`, `*`, `/` (and `tl.add`, `tl.sub`, `tl.mul`) on same-channel numeric operands; `//`, `%` on integer channels; `tl.cdiv` on integer channels; `ptr + nat` for pointer offsets |
| Multi-assign | Supported | `x, y = e1, e2` parallel binding: every value is computed before a name is assigned, also for the two results of a call, `a, b = tl.broadcast(b, a)`; `value, index = tl.max(..., return_indices=True)` / `tl.min(...)` tuple-op binding |
| Comparisons | Supported | `<`, `<=`, `==`, `>`, `>=`, `!=` on `.real` or `.nat` |
| Boolean ops | Supported | `a.logical_and(b)`, `a.logical_or(b)`, `not a`, plus `&`, `|`, `~` mask spellings; `tl.logical_*` functions do not exist in Triton 3.7.1 |
| Tensor methods | Supported | `x.f(args)` as `tl.f(x, args)` for every `tl.f` the DSL supports |
| Integer bitwise ops | Supported | `&`, `|`, `^`, `~`, `<<`, `>>`; signed `&`, `|`, `^` are two's-complement at the operands' wider type |
| Pointwise select | Supported | `tl.where(cond, a, b)` with scalar lifting and matching non-scalar shapes |
| Unary math | Supported | `tl.exp`, `tl.exp2`, `tl.log`, `tl.log2`, `tl.sigmoid`, `tl.sqrt`, `libdevice.tanh`, `tl.sin`, `tl.cos`, `libdevice.tan`, `libdevice.atan`, `libdevice.cosh`, `libdevice.sinh`, `tl.erf`, `tl.extra.cuda.libdevice.erf`; floating dtype tags project to `.real` for algorithm proofs |
| Directed scans | Limited | `tl.cumsum`, `tl.cumprod` with optional `reverse=True/False` (prefix/suffix fold) over `.real` or floating-tagged tiles; `tl.associative_scan` (combine functions) is not modelled and rejected |
| Reductions | Supported | `tl.sum`, `tl.max` with optional `axis=` (or positional axis) and `keep_dims` over `.real` or floating-tagged tiles; floating tags project to `.real`; `tl.max(..., return_indices=True)` and `tl.min(..., return_indices=True)` return a value/index tuple via multi-assign |
| Index/order ops | Limited | `tl.argmax`, `tl.argmin` with a static axis and `tl.sort` along the last dimension, over `.real` or floating-tagged tiles; arg ties return the smallest axis index, sort is ascending |
| Broadcast | Supported | ND same-dim, scalar-to-tile, and dimension-`1` expansion |
| Shape construction | Limited | `tl.arange`, `tl.full`, `tl.zeros`, `x[…]` of `:` and `None` at any rank, literal-axis `tl.expand_dims`, `tl.unsqueeze`, `tl.squeeze`, `tl.cat`, `tl.to_tensor` |
| Shape/view ops | Limited | `tl.reshape`, `tl.ravel`, `tl.permute`, `tl.flip`, `tl.join`, `left, right = tl.split(x)` |
| Transpose | Supported | `tl.trans(e)` swaps trailing two axes; arbitrary static permutations use `tl.permute(e, [axes])` |
| Matrix multiply | Supported | `tl.dot(a, b)` and accumulator form `tl.dot(a, b, acc)`; real semantics is mathematical matrix multiplication over `ℝ`, FP semantics keeps `dot`, `dotWithOptions`, `dotTyped` and `dotAcc` as opaque backend primitives with their options |
| Bitcast | Limited | 32-bit compute payloads `tl.uint32` / `tl.int32` / `tl.float32`; constant uint32 patterns project to algorithm values, runtime bitcast is expressible but compute-only |
| Loads | Limited | Pointer-expression load, optional `mask`, optional `other`, element type from the region declaration (no `dtype=`, as in Triton); block-pointer load with `boundary_check` and `padding_option="zero"` or `"nan"` |
| Stores | Limited | Pointer-expression store, optional `mask`, value converted to the declared element type of the destination (else dtype inferred from value), no `dtype=`; block-pointer store with `boundary_check` |
| Memory bounds safety | Limited | `Kernel.MemorySafe` / `ComputeKernel.MemorySafe` prove active-lane region bounds for direct, pointer, and block-pointer memory operations; no alias, race, frame, or permission model |
| Memory frame contracts | Limited | Predicate-level `WriteFootprint`, `BlockState.WriteWithin`, `Stmt.StoreAddressesWithin`, and `Kernel.ExecFrame` surface for single-program write-frame reasoning; `tileImage` / `activeTileImage` helpers cover common store footprints, and unrelated-region preservation helpers cover common frame readback goals |
| Disjoint grid composition | Limited | `Kernel.GridFrames`, `GridWritesDisjoint`, and `mergeFrames` merge explicit per-program frames with pairwise-disjoint write footprints; no overlapping writes or scheduling semantics |
| Tensor views | Supported | Strided `TensorView.loaded` / `TensorView.observe` wrappers for theorem statements |
| Integer memory | Limited | Typed cells plus typed load/store support Nat/index and mathematical signed-Int HBM values; no richer signed/unsigned width lattice yet |
| Randomness | Limited | Deterministic `tl.rand`, `tl.philox` and the other functions of `random.py` (`randint`, `randint4x`, `rand4x`, `randn`, `randn4x`, `pair_uniform_to_normal`, `philox_impl`) with explicit source integer profiles, Philox rounds and canonical binary32 conversion; no mutable RNG or probabilistic model |
| Indirection | Limited | Typed index loads can feed pointer arithmetic for gather/paged-KV style data-dependent addresses (#1); no alias/bounds/page-ownership proof layer yet |
| Block pointers | Limited | `tl.make_block_ptr`, `tl.advance`, block-pointer load/store with checked-axis zero padding / store skip; no hardware/TMA behavior |
| Tensor descriptors | Limited | `tl.make_tensor_descriptor` with `load`, `store`, `gather`, `scatter` and the six atomics, as masked pointer accesses with zero or NaN padding; no hardware/TMA behavior |
| Atomics / async / barriers | Limited | `tl.atomic_add` has an AlgKernel `Stmt.atomicAdd` marker, sequential single-program semantics, trace payload vocabulary, and a Real grid-merge sum theorem. `tl.atomic_xchg` / `tl.atomic_cas` now project to return-valued `Stmt.atomicRMW` markers and have single-cell RMW fold semantics, executable statement semantics, stateful trace emission, and a single-cell grid launcher relation with an explicit linearization witness. Other `tl.atomic_*` and `tl.debug_barrier` lower to compute-facing failure markers only; `tl.async_copy` and `tl.async_wait` are rejected, as Triton 3.7.1 has neither; async/TMA discipline remains documented but not implemented; no full scheduler, executable barriers, executable async copy semantics, TMA AST, or IEEE atomic semantics (#1) |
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
| First-class pointer expressions | Limited | Surface + lightweight semantics | `ptrs = X + offs`, pointer registers, pointer load/store, and pointer offset updates work for `RegionName × Nat`; no pointer casts/comparison/alias analysis. |
| Block pointers / `boundary_check` | Limited | Surface + sequential semantics | `tl.make_block_ptr`, `tl.advance`, zero-padded checked loads, and checked store-skip work, with zero or NaN padding; no `order`, TMA, or hardware behavior. |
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

The DSL is meant to be a refinement of Triton 3.7.1:

- Triton rejects a kernel: the DSL rejects it.
- Triton compiles a kernel: the DSL accepts it. A corner case, a form real
  kernels do not use, may be rejected instead, with an error that says so.
- The DSL accepts a kernel: its result is Triton's, or it has no value.

Everything that falls short of this, or that a theorem does not cover, is
listed here with the reason. Whether a form is a corner case was decided by
searching the Python files of VeriTileBench (626 kernels and helper
functions in 220 files, 2026-12-26); a kernel that needs one of these forms
is a reason to support it.

| Group | What it holds |
|---|---|
| [Rejected, used by real kernels](#rejected-used-by-real-kernels) | missing features |
| [Rejected corner cases](#rejected-corner-cases) | Triton compiles them; no kernel found that uses them |
| [Accepted, without a value for some inputs](#accepted-without-a-value-for-some-inputs) | Triton has a result, the model has none |
| [Accepted, although Triton rejects them](#accepted-although-triton-rejects-them) | to be removed or decided |
| [What a theorem does not cover](#what-a-theorem-does-not-cover) | accepted, and outside what is proved |

### Rejected, used by real kernels

| Form | Used by | Why it is not modeled |
|---|---|---|
| `tl.reduce(input, axis, combine_fn)` | 3 kernels of `models/NanoGPT/Track1` | Its argument is a function the user writes, and the DSL has no functions as arguments. |

One rule is the DSL's own and not a gap: an integer argument needs its type, `n: tl.int32`
in the source and the same type in the call signature. `def kernel(X, n)` is rejected. Triton types
such an argument by its value at each call (int32, int64 or uint64), so that text is not one kernel.

### Rejected corner cases

| Form | Why it is not modeled | Write instead |
|---|---|---|
| A constant zero divisor selected by a repeated runtime test | Set `x = tl.cast(n, tl.int8)`, assign `x = tl.cast(0, tl.int8)` under `if tl.program_id(0) > 0:`, then repeat the test to store `7 // x.to(tl.int64)`. On sm_89 Triton 3.7.1 fails to compile at `n = 2` but compiles at `n = 1`. Only zero reaches the division in both cases, so the DSL rejects both. Among 581 JIT functions in VeriTileBench at `b5dd3b05` none used such a division under a repeated test. | Ensure the divisor is nonzero on the arm where it is used. |
| Constant integer tensor `//`, `%` or `tl.cdiv` with a divisor converted from a float, such as `7 // tl.cast(tl.cast(n, tl.float32), tl.int64)` | At `n = 0` Triton 3.7.1 fails during coalescing even in a runtime branch. At `n = 3` it compiles. The typing check cannot decide whether the rounded value converts to zero, so it rejects this form for both inputs. A scan of 581 JIT functions in VeriTileBench at `b5dd3b05` found no such use. Runtime operands keep the check at the division. | Keep the divisor in integer types when the conversion through a float is unnecessary. |
| `can_reorder=True` on `tl.reshape`, `tl.cat`; `tl.view` | Triton does not keep the element order, so the result is not determined by the source. | `tl.reshape(x, shape)` |
| `return_indices_tie_break_left=False`, `tl.argmax(x, 0, tie_break_left=False)` | Of two equal values Triton takes the one that stands second in whichever pair its reduction tree compares, so the index depends on the order of that tree and is neither the first nor the last. On an RTX 4090 the maximum 5 at indices 1, 2, 3, 5, 8, 11, 13, 14 of 16 values gives index 11, and 9 at indices 2, 3, 14 gives 3. | the default, which takes the first |
| `tl.cumsum`, `tl.cumprod` of an fp16 tensor | Triton accumulates in fp16, one rounding for each step; the model accumulates in fp32. A bf16 tensor is widened to fp32 first and is accepted. | convert the operand with `.to(tl.float32)` |
| `tl.min(h, axis, return_indices=True)` on an fp16 tensor | Triton keeps the comparison in the narrow type; only the fp32 form is modeled. | `h.to(tl.float32)` |
| `tl.store(I, libdevice.finitef(x))` | The classifier gives a Bool register, which a store does not hold inside its own statement. | `c = libdevice.finitef(x)`, then `tl.store(I, c)` |
| A loop where a cast, a compile-time condition or the iteration of an outer `tl.static_range` loop decides whether Triton carries a variable (`if b: z = y + 1` before a loop with `z = y` in its body), or that needs more than 1024 such cases | In one case each iteration starts with the first value of `z`, and in the other it does not. A cast to the type that a value has returns the value itself, and the text does not always show that type. | `z = z + 0` before the loop |
| `range(a, b, c)` with an unsigned bound beside one whose type the DSL does not know | The other type decides how Triton extends the unsigned bound. | `b.to(tl.int32)` or `b.to(tl.int64)` |
| `range(a, b, c)` with three tensors of 8 or 16 bits | Triton gives the index that narrow type; the loop statement of the core language has an int32 or an int64 index. | convert a bound with `.to(tl.int32)` |
| `tl.atomic_and`, `tl.atomic_or`, `tl.atomic_xor` on a float element | They update the bit pattern; a float value of the model is a real number, an infinity or NaN. | |
| `tl.maximum(x, float("inf"))` | The operation with a written infinity has no form in the model; `tl.minimum(x, float("inf"))` has one. | `i = float("inf")`, then `tl.maximum(x, i)` |
| A length, a shape or a `tl.static_range` bound that is a subtraction of names or a Lean `Int`: `tl.arange(0, n - 1)`, `tl.zeros([k * 2], …)`, `tl.static_range(n - 1)` | A shape is a list of natural numbers, and such a number may be negative, which Triton rejects as a length. `range(n - 1)` is accepted. | `let m := n - 1` before the block, for natural `n`, and `m` in the kernel |
| `tl.make_block_ptr` on a pointer to Bool memory (`*i1`) | Triton makes the elements of the block int8: a load gives int8 values and a store takes them. A cell of Bool memory holds a Bool here. | `tl.load` and `tl.store` with an offset, or `*i8` |
| `tl.make_block_ptr` on a pointer variable or on an assigned parameter: `p = X + 4; tl.make_block_ptr(p, …)` | A block pointer names its buffer, and the buffer behind a variable may depend on the run. | the offset from the parameter in place: `tl.make_block_ptr(X + 4, …)` |
| `p.dtype.element_ty == T` for a floating `T`, where the element type is a parameter of the kernel (`*DTYPE`) | The answer differs for each value of the parameter, and one Lean definition covers all of them. | A call signature with `floatingPointers` gives one kernel for each answer. |
| `tl.static_range(a, b, s)` with a step that is a name | The loop is counted when the kernel is read. | a number as the step |
| A runtime branch can be the first assignment to a constexpr argument for some values of a symbolic loop bound or flag | Triton rejects the change of type when it visits that branch. The DSL rejects the definition even if a particular bound leaves the loop empty or a flag selects an earlier assignment. | Use a literal bound, or bind the intended tensor before the branch. |
| A conditional first assignment to a constexpr argument that requires more than 64 extra copies of unrolled iterations in one kernel, e.g. `if i == n: k = i` in `tl.static_range(32)` with a constexpr parameter `n` and a later read of `k` | Triton knows `n` at compilation. The DSL must keep both the Python integer and tensor paths for different values of `n`. Copying the remaining iterations at each test can exhaust Lean's elaboration limit. The DSL counts the extra iterations across branches and rejects the kernel before exceeding this budget. | Use an index test decided by literals, or initialize a tensor before the loop if tensor arithmetic is intended even when no assignment runs. |
| A `tl.static_range` with symbolic bounds or more than 64 iterations that reassigns a constexpr argument and reads it before assigning it, or reads it afterwards when an iteration can skip the assignment | The first read can see a Python number and a later one a tensor. A nested empty loop can leave the argument unchanged. The DSL needs to bind these iterations separately. | Use a literal range of at most 64 iterations, or assign the intended tensor before the loop. |
| A constexpr annotation (`s: tl.constexpr = v`) inside a `tl.static_range` loop whose count is a name, or more than 64 | Triton unrolls the loop, and the annotated name has another value and another set of earlier definitions in each iteration; the DSL writes the iterations out, which needs a number. | the value in place of the name; with a written count Triton rejects an annotation that is reached in more than one iteration |
| `return` inside a `tl.static_range` loop whose count is a name, or more than 64 | Triton unrolls the loop and compiles each iteration under the paths that reach it; the DSL writes the iterations out, which needs a number. | a number as the count |
| A number computed from the index of a `tl.static_range` loop of more than 64 iterations, beside a tensor whose type cannot hold it in every iteration, or with a division by zero in one of them | Triton checks each iteration by itself. The DSL checks such a number for the whole loop, and writes out at most 64 iterations. | |
| A read of a block pointer that one path of an `if` moved, when the other path returns and the path that goes on has, after its last `if` with a `return`, no store and no assignment of the pointer | Triton compiles it when that path has some other statement that its intermediate code keeps, and fails otherwise. | assign the moved pointer to another name |
| A load through a block pointer that cannot be read after an `if` or a `while` loop, when nothing uses its result | Triton removes the load before the pass that fails on it. The DSL keeps every load that the kernel writes. | leave the load out |
| A pointer variable that one path of an `if` assigns, when a loop inside that path or around the `if` assigns it too | The element type of a pointer that a loop assigns is not carried to the end of the `if`. | another name for the pointer in the loop |
| A variable that has one type before a run-time `if`, when both paths assign it the very same value of another type, as in `if A > 0: x = y`, `else: x = y` | Triton compares the two values before the types and finds nothing that the `if` changes. The DSL knows the types of the values and not that they are one. | `x = y` without the `if`, or another name |
| A kernel that Triton compiles only if a named integer is outside int32, as `3000000000 * tl.where(c, 2, N)`, which needs an int64 `N` | The DSL reads a named integer as int32, and such a kernel has no value for a larger one. | `tl.cast(N, tl.int64)` |
| `if n > 5:` on a constexpr name `n`, when only one of the two paths assigns a variable, a later part that not every `n` leads to reads it, and Triton compiles the kernel for some `n` with each path | Triton compiles the path that the value of `n` selects. One Lean definition covers every value of `n`. | assign the variable before the `if` too |
| `&`, `\|` and `^` of a Python integer that may be negative and is computed from the index of a `tl.static_range` loop with a named count or more than 64 iterations | The core language has these operations on natural numbers. The DSL computes them on written numbers and constexpr names, and in a loop that it writes out. | a number as the count |
| A read of a block pointer after a runtime `if`, when a constexpr condition inside the `if` decides whether it is made there | Triton rejects the kernel for the values of the constant that make it there and compiles it for the others. One Lean definition covers both. | read the pointer inside the `if` |
| `return` inside a `for` or `while` loop under a constexpr condition | Triton compiles the kernel for the values of the constant that leave the `return` out, and rejects it for the others. One Lean definition covers both. | leave the `return` out |
| More than 1024 `if` statements with a `return`, counted along every path | The statements after such an `if` are written once for each path that goes on. | |
| A variable whose type, or the type it points to, changes in a `tl.static_range` loop with a named count. One that starts as a number the kernel writes (`x = 0`) and becomes fp32 is accepted where the number is at most 8 | Triton unrolls the loop; with an unknown count it cannot be unrolled here, and one register has one type. | a number as the count, or a start value of the final type (`x = 9.0`) |
| An int64 or uint64 value converted to bf16 | Triton rounds it once on sm_90 and later, and twice, through fp32, before. The conversions of the model start from fp64, which does not hold every 64-bit integer. | `x.to(tl.float32).to(tl.bfloat16)` |
| `tl.associative_scan`, `tl.map_elementwise` | They take a function the user writes, as `tl.reduce` does. | |
| `tl.dot_scaled` | Needs the 4-bit format `e2m1`, decoding by bits with an `e8m0` scale, and one definition of the arithmetic: Triton documents the conversion before the product as backend-dependent and experimental. | |
| `tl.float8e4b15` | It has its own exponent bias, so its own set of representable values. A float type is a case of every definition and lemma of the library that splits on types; `tl.float8e4nv` and `tl.float8e5` were added that way, this one has not been. Triton itself rejects `tl.float8e4b8` and `tl.float8e5b16` on NVIDIA GPUs. | |
| An operation that the backend of Triton does not have, such as a cast of fp64 to an 8-bit float, where Triton removes it: arithmetic, comparisons, scans and maxima with indices on 8-bit floats, `tl.full` with a number that the 8-bit float does not have and most casts with `fp_downcast_rounding="rtz"`, if their result is never used; and any of them whose result reaches a write but does not matter there, as the operand of `r * 0` for an integer `r` | Triton compiles the kernel because its optimizer deletes the operation. The DSL has no term for it, and keeps every operation that reaches an effect. | leave the operation out |
| `tl.target_info` | It asks which backend is the target; the model has none to ask. | |
| `tl.pointer_type`, `tl.pi32_t`, `tl.block_type`, `tl.constexpr_type`, `tl.tensor_descriptor`, `tl.tensor`, `tl.tuple`, `tl.slice`, `tl.void` | Type and class names. A pointer's element type is written in the header or the call signature; the others have no use inside a kernel body. | |

One more needs a longer explanation:

- **A tuple index whose value is not known when the kernel is read.** A
  variable may hold a tuple: `t = tl.swizzle2d(...)`, `t = tl.rand4x(...)`
  and the other random functions with several results, `t = tl.max(x, axis,
  return_indices=True)`, `t = a, b`, `t = (a, b)`, `t = helper(...)` for a
  helper that returns several values, and `t = u` for another tuple `u`.
  `t[0]`, `t[-1]` and `t[K]` read a component, `a, b = t` unpacks them, and
  a tuple may be given to a helper function as one argument; the tuple is
  one variable for each component (`__tuple_t_0`, …). All values on the right
  are computed before a component is assigned, so `t = t[1], t[0]` swaps the
  two. `t[K]` needs `K` to
  be a constant with a value, which may be annotated in the kernel
  (`K: tl.constexpr = 1`); for a `K` that is a parameter of the Lean
  definition it is rejected, and so is an expression, `t[n - 7]`. Any other
  assignment to `t`, also as one of several targets or as the index of a loop,
  makes it an ordinary variable. After a run-time `if`, a `range` loop or a
  `while` loop a name has a value when it had one before or every path assigns
  it. Where one path leaves a tuple and another path, or the statements before,
  something else, the kernel is rejected, as in Triton. A condition on constexprs
  chooses the path that Triton compiles: after `if n > 9: t = (a, b, c)` the
  components that `t` has for every `n` can be read, and a statement that Triton
  rejects for some `n` has no value for those `n`. The same holds after a
  `tl.static_range` loop, which may have no iteration.
  Where constexprs decide only some of the paths (`if n > 9 and A > 0`, or
  `if n > 9` inside `if A > 0`), the kernel has no value for the constants for which
  Triton rejects it, and a read of `t` that is not the same component on all paths
  is rejected.
  *Why:* the components of a tuple may differ in type and shape. Triton
  compiles one kernel for each value of a constant; one Lean definition
  covers every value, and the type of `t[K]` would depend on `K`.

Forms with a plain equivalent, found by comparing about 28,000 one-form
kernels with Triton 3.7.1 (2026-12-26). Each is rejected with an error:

| Form | Why it is not modeled | Write instead |
|---|---|---|
| `tl.rand`, `tl.randn` and the other generators with an int8, uint8, int16 or Bool seed or offset, with floating offsets, or with a seed that is a tensor of another shape than the offsets | The seed and offset of the Philox rounds are read as 32-bit or 64-bit integers; the conversions Triton makes for other types are not written down. | a scalar seed that is an argument or a constant of type int32, and offsets from `tl.arange` |
| `tl.uint_to_uniform_float` | An internal part of `tl.rand`, which is modeled as a whole. | `tl.rand`, `tl.rand4x` |
| `tl.cast(x, dtype, bitcast=True)` between two 16-bit or two 64-bit types, and between two 8-bit types | The bit patterns are written down for the 32-bit types, and for int8 to `float8e5`. | |
| `%` on fp64 | The remainder is defined at fp32. | |
| Arithmetic whose operands are all Python constants, written with a function or `**`: `tl.add(1, 1)`, `2 ** 3`, `max(True, 1)`, which is `True`, `int(1.5)`, `float(1.5)`, `math.sqrt(2.0)`; the same with constexpr names (`n ** 2`, `float(n)`, `int(r)`) and `r // 2` and `r % 2` of a constexpr float | Python computes it before the kernel exists. The DSL evaluates `+`, `-`, `*`, `/`, `min` and `max` of numbers and names, `//` and `%` of numbers (a float quotient below 2^51), `tl.cdiv` of integers, and `&`, `\|`, `^`, `~`, `<<` and `>>` of integers; `True` is 1 in them. `r // 2` and `r % 2` jump where a rounding error crosses a whole quotient: `1.0 % 0.1` is 0.0999… on Python's doubles and 0 on the real numbers. | the number, or a `let` before the block; below a call signature `C ** -0.5` and a default value `2.0 ** (127 - 15)` are read |
| `-` and `~` of `c or t` and of `c and t`, for a constexpr Bool `c` and a Bool tensor `t` | Where `c` decides, the value is a Python Bool, whose negation is an integer; elsewhere it is a Bool tensor, whose negation is a Bool. One Lean definition covers both. | `v = c or t`, then `-v`; `-(True and t)` is accepted |
| `<<`, `>>` of a Bool by a Bool | The shifts are defined on the integer types, and a Bool count of `True` is the full width, for which the result is undefined. | the value `.to(tl.int32)` |
| `//` and `%` of two Bools | Arithmetic with a Bool as a number. | `.to(tl.int32)` first |
| A Bool as a bound of `range` | A range counts with an integer. | `.to(tl.int32)` first |
| A choice on constexprs whose values Triton gives types that differ, `tl.maximum(i, 2 if c else 0.5)`, inside the bounds of a loop | A statement is expanded once for each value, and a loop is not. | an assignment before the loop |
| A call of a helper function inside an expression, `tl.store(J, f(x) + 1)`, or as a statement without a result, and a `tl.store` in a helper function | A call is replaced by the statements of the function, which stand before a statement `v = f(x)`. | `v = f(x)` as a statement of its own; the store in the kernel |
| A name of the DSL's own beside the variable that it is made for: `__tuple_t_0` beside a tuple `t` | The reader gives such names to values it holds, such as the components of a tuple. | another name |
| `X and c`, `X or c`, `not X`, `if X:` on a pointer; `tl.to_tensor(X)`; `X.to(tl.int64)`; a pointer stored to int64 memory, `tl.store(L, X)` | A pointer is a region and an offset, not a number. | `X + i` in place |
| `assert c, m` and `tl.static_assert(c, m)` with a message `m` that is not one string or f-string | A message has no meaning in the model, so the reader takes its text only. | one string |
| `min(b, n)`, `max(b, n)` for a constexpr Bool `b` and an integer constexpr or a number `n` | Python gives one of the two, a Bool or a number, and the DSL needs one type for every value of the constexprs. | a conditional expression such as `(n if b else 0)` |
| `range(b or n)` and `tl.static_range(b or n)` for a constexpr Bool `b` | For some values the bound is True, which Triton reads as -1 in `range`. | the integer, `(1 if b else n)` |
| `p.dtype.element_ty` of a block pointer `p` as the `dtype` of `tl.sum` or with `bitcast=True` | It is a block type. The DSL reads it as the target of a plain conversion and in a comparison. | the element type of the pointer to the memory |
| `K and tl.atomic_add(p, 1) > 0` in a helper function, for a parameter `K` | Whether the atomic runs depends on whether the call gives a constant for `K`; one body stands for every call. | an `if` statement |
| `x.shape` and `x.dtype` as a value (`s = x.shape`, `t = x.dtype`), a test of `x.dtype` for a loaded value (`x.dtype == tl.float32`), `x.dtype.is_fp32()`, and the dtype of an integer expression, `(A + 1).dtype` | A shape or a type is known when the kernel is read and is not a value of the model. | `x.shape[0]` or `a, b = x.shape`; `x.to(y.dtype)`; a test of `X.dtype.element_ty` for the pointer `X` |
| `d.dtype` and `d.block_shape` of a tensor descriptor `d` | The model of a descriptor keeps its memory, shape and strides only. | the dtype or the length itself |
| `tl.expand_dims(m, (0, -1))`, several axes of which some are negative and some are not, or that are names | Their order depends on the rank of `m`, which the reader of a call does not know. | one call for each axis |
| `tl.sum(m, axis=n - 6)`, `keep_dims=n > 100`, `return_indices=n > 3` | The shape of the result, or the number of results, depends on the value of a constexpr; one Lean definition covers every value. | the number, `True` or `False` |
| `tl.static_range(len(m.shape))` | The loops are counted before the shapes of the variables are known. | the number |
| `[f(a) for a in (x, y)]` | A list made by a loop has no form in the core language. | `(f(x), f(y))` |
| `*args` in a call | The number of arguments is not in the call. | the arguments |
| `x = None` for a variable that is read later | `None` is a value of Triton's compiler and has no type in the model. | an `if` on the constexprs around the uses |
| `x.sort()`, whose result Triton gives as `None` | The method has no body in Triton 3.7.1. | `tl.sort(x)` |
| `p.advance(d)` as a statement of its own | It has no effect: the call does not move its argument. | delete it, or `p = tl.advance(p, d)` |
| A call of a helper function inside a `while` or a `tl.static_range` loop; in a helper function a `return` before its end or without a value, a `while` or `tl.static_range` loop, an `assert`, `//=`, the bitwise assignments (`&=`, `<<=`) and a call of another helper | A call is replaced by the statements of the function, written once in the kernel. | the statements in the kernel |
| `j += 1` after the loop `for j in range(n)` | The index of a finished loop has no defined value in Triton. | an assignment of `j` before it |
| `j` after a run-time `if` that uses it as the index of a `tl.static_range` loop on both paths, where `j` was a variable before | Triton gives `j` its earlier value after the `if`, not the one that its last loop leaves. | another name for the index |
| Some reads of an index name in a kernel where a loop reuses the index name of a loop around it (`for h in tl.static_range(n):` around `for h in tl.static_range(2):`): a length or a shape that needs a number which is not one constant; a loop, or a run-time `if`, that may leave a tensor for some constants and a Python integer for others; a condition that Triton knows for some constants only, if the loop over the name is under it and the condition is no `and` or `or` of parts; a step that is no written number; `&`, `\|` and `^` of a number that may be negative; a tensor of another type in each assignment; a tuple whose length depends on the number; an index name that is a Bool or float constexpr before the loop; a name after a run-time `if` or loop in which a `range` loop over it has ended for some constants only; and a kernel with so many of these loops in each other that the tables of the types get too large (about half a minute) | The kernel follows the name with a register (`tests/lean/ReusedIndexNames.lean`). Here the DSL would need the number, or which of the two the name is, before the kernel runs. | another name for one of the indices |
| `j` after `for t in tl.static_range(m):` around `if t == n:` around `for j in tl.static_range(3):`, or in a later iteration, where `j` had a value before (`j = A`, `j = 7` or an earlier loop). The same where the test or the count is one that the DSL cannot compute | The iterations decide which loop gives `j` its number. The DSL writes the number in the place of the read, and has no expression for this one. | another name for the index |
| `h` after `for h in tl.static_range(n):` with an assignment to `h` in the body (`if h > 0: h = h + 1`), where `h` was a float or a Bool before | `h` keeps the float if the loop has no iteration and is an integer otherwise. | another name for the index |
| `j` after a run-time `if` around `for j in tl.static_range(n):`, where `j` is a tensor before the `if` for some constants and a Python integer for others. The same after an `if` that Triton decides for some constants only, as `if A > 1 and b:` | Triton makes no tensor of a number at the `if` and keeps the number from before. Whether it does this depends on the constants. | another name for the index |
| A read of `t` that depends on the iterations of a `tl.static_range(n)` loop with a constexpr `n`: `t[0]` in the loop when an iteration makes `t` something other than a tuple, `t[-1]` after the loop when it gives `t` another length | The body is read once for every count. | a written count; another name; `t[1]` for `t[-1]` when the tuples share it |
| `t[-1]` after more than about four `if`s on constexprs that each give `t` another length | The statements after such an `if` are repeated in both of its suites, and the DSL limits the copies. | another name on each path |
| `t = ()`, `t = (a, (b, c))` | A tuple is one variable for each component, and a component is one value. | variables for the inner values |
| A tuple inside a larger right side: `t = (a, b) if c else (b, a)`, `t = t + (a,)`, `t += (a, b)`, `x, t = 1, (a, b)` | A tuple is read as the whole right side of an assignment to one name. | an `if` with an assignment on each path; `t = (t[0], t[1], a)`; one assignment for each name |
| `tl.where(c, X, X + 1)` between pointers | A pointer has one region, known when the kernel is read. | `X + tl.where(c, 0, 1)` |
| `tl.where(X, a, b)` with a pointer as the condition | It tests whether the address is null. A pointer of a kernel is an address in a buffer. | `a` |
| `return_indices=True` on an integer tensor | The reduction that returns both results is defined on floating tensors. | `tl.max(i, axis)` and `tl.argmax(i, axis)` |
| `tl.sum` of integers over every axis with `keep_dims=True` | The integer reductions remove their axis; the added axes are written for one axis. | `tl.expand_dims` on the result |
| A read, after a constexpr `if`, of a name that each path annotates (`if b: s: tl.constexpr = 3` with `else: s: tl.constexpr = 4`) | Triton compiles the chosen path only; one Lean definition covers both values. | use the name inside each path |
| `s: tl.constexpr = v` after a constexpr `if` that defines `s` on one path, under a value of the condition that takes the other path | Triton compiles the chosen path only; one Lean definition covers both. | another name |
| A variable that holds a tuple as an argument of `tl.make_block_ptr` or `tl.advance` (`s = (A, 64)`, then `shape=s`) | The DSL reads such a variable by component. | the tuple in place |
| `tl.unsqueeze(x, dim)` with an axis beyond the rank | Triton appends one axis however large the number is. | the axis `-1` |
| A line that is an expression and starts with a bracket, an operator or a number, `(x + 1)`, `-x`, `5`, `...`, and an annotation without a value, `x: int` | It has no effect. | delete it |
| `r = x,` | A tuple of one element. | `r = (x,)` |
| `a, c = 1.0, 2.0, 3.0`, and `a, b = x.shape` of a tensor of rank 3 | Triton drops the values that have no name. | the same number of names and values |
| `x is 1`, `b is False` | `is` is read before `None` only. | `==` |
| `tl.sum(m, True)`, a Bool as an axis | Python reads it as the axis 1. | the number |
| `range(0, stop=4)`, `range(0, 4, 1, 3)` | Triton ignores the arguments of `range` that it does not know. | one, two or three arguments by position |
| `isinstance`, `getattr`, `hasattr` | They ask Triton's compiler about its own objects. | |
| `math.pi`, `math.ceil(n / 2)` and the other names of `math` in a body | Python computes them before the kernel exists. | the number, or a `let` before the block |
| `tl.inline_asm_elementwise` | Only `add.u32` has a meaning in the model, in the body of `with_triton_signature` and `with_triton_call`. | the operation in Triton |
| `c: tl.constexpr = 4` inside a block and `c` read after it; an annotated name that is assigned again | The DSL replaces a constexpr by its value, in the block that defines it. | drop the annotation |
| The functions of `libdevice` other than `atan`, `cosh`, `erf`, `exp`, `expm1`, `finitef`, `isfinited`, `llrint`, `log`, `log1p`, `pow`, `rsqrt`, `sinh`, `tan` and `tanh` | They have no definition in the model. | |
| `tl.extra.cuda.libdevice.pow` with an integer exponent that is neither a number nor an int32 tensor loaded from memory (`n + 1`, an argument, a constexpr name) | The function reads the exponent as an int32, and the width of such a value is not kept. | `.to(tl.float32)` on the exponent |

Triton 3.7.1 exports 143 names from `triton.language`. A name that is in
neither table nor a section above is meant to be accepted; if the DSL rejects
it, that is a defect to report. A keyword argument the DSL does not know is
rejected, not ignored.

### Accepted, without a value for some inputs

- **A one-element vector reversed inside an empty static loop.** At
  `B = 1` Triton 3.7.1 skips the body of `for i in tl.static_range(B // 2):`
  and compiles a kernel with `tl.flip(x, 0)` there, where `x` has shape
  `[B]`. The DSL checks shapes throughout a retained loop body, including
  the reversal's intermediate shape `[0, 2]`. This launch fails
  `StandardSizes` and has no execution. A search of VeriTileBench at
  `b5dd3b05` found no kernel relying on this combination.
- **Wide integers computed from a constexpr choice.** With `L` pointing to
  int64 and `b = True`, Triton 3.7.1 stores 4000000000 at `L` for
  `tl.atomic_xchg(L, (2000000000 if b else 7) << 1)`. The DSL keeps an
  int32 check on the computed constant. This launch fails `Kernel.ConstantsFit`
  and `execR` has no value. The same limitation applies to the operands
  `max(3000000000 if b else 2, 7)` and `(3000000000 if b else 2) + True`.
  For the shift, write `tl.atomic_xchg(L, 4000000000 if b else 14)`.
  The DSL computes some expressions such as multiplication by 2
  separately for each branch, but does not do so for these forms. A search
  of VeriTileBench at `3e050ecc` found no kernel relying on this implicit
  widening. For example, `triton_argmax` gives its shifted bounds an explicit
  type with `tl.full`.
- **`tl.extra.cuda.libdevice.llrint` and the bits of an fp32 tensor**
  (`x.to(tl.int32, bitcast=True)`, also to `tl.uint32`). The program keeps the
  operation, and a kernel that reaches it has no value in `io ⊨[M] f` and
  `original ≡[M, R] candidate`.
  *Why:* `FP.Structural.Algebra` has no operation from a floating value to an
  integer that rounds to nearest or returns the bits.
  `Float/IntegerStage.lean` executes `llrint` in straight-line kernels, with
  the rounding as a parameter.

### Accepted, with no value where Triton rejects them

One Lean definition covers every value of the constexprs, and Triton compiles one
kernel for each. The DSL types the kernel as Triton does for all values together
(`DSL/Typing/Walk.lean`). It rejects the kernel if every value fails, also where no
single error covers all values (`tl.static_assert(b)`, then `tl.static_assert(not b)`).
If only some values fail, it accepts the text, and the kernel begins with a required
condition, as `tl.static_assert` gives one. The condition has a value for all constants. It
is false for the values that fail, except for the cases under
[Accepted, although Triton rejects them](#accepted-although-triton-rejects-them), and the
kernel has no execution then. A kernel that Triton compiles for all values has no
such condition.

The condition is the answer of `Checked.check` for the constants: the typing rules of Triton,
run on this kernel. In a kernel it is `typesAccepted (n < 6)`, a short formula that Lean has proved equal to
that answer. It is about types only. It does not say that Triton compiles the kernel:

- The shapes of tensors are not in it. The expansion checks them as before.
- `check` computes no doubles. If a test needs one that is computed from constants, such as `n * 0.5 > 1.5`,
  the condition is the one that the DSL finds on its walk through the kernel. No theorem connects it
  with `check`, and it has the mark `conditionNotFromCheck` with the reason. So does a count that divides by a
  constant, `tl.static_range(n // m)`.
- A name that gets its first value under `if q == 5:` or `if q % 2 == 0:`, for the index `q` of a `tl.static_range` loop, has no short
  condition. It is `check` itself then: right, but long.
- A condition that compares a real constant (`r > 0.5` for `r : ℝ`) has no code. The definition of such a kernel needs
  `noncomputable`.

Examples with a constexpr Bool `b` and a natural number `n`:

- `if b: x = 1`, then a read of `x`. The kernel needs `b`.
- `for s in tl.static_range(n): …`, then a read of `s`. The kernel needs `n != 0`, and `s` is
  the Python integer `n - 1` there, also as an argument of a helper function. If `s` has another
  value before the loop, or is itself a constexpr, a read after the loop gives that value for
  `n = 0`. The DSL reads a statement twice, under an `if` on the constexprs, where `s` is a number
  in one case and a tensor in the other (`s = A` before the loop, or `if b: s = 7` after it).
  Where it cannot follow the number, the kernel is rejected and the message asks for another name.
- A question about the index of a `tl.static_range(n)` loop, as in
  `for q in tl.static_range(n):` with an arm `if q * q == m:` that Triton rejects. The condition asks about every
  iteration: `∀ k < n, ¬m = k * k`. A `tl.static_assert(q < m)` in the loop that every run comes to is itself
  such a condition.
- `7 // n`, `7 % n`, `7 / n` and `7.5 / n` need `n != 0` even in a kernel
  with no other condition. This includes `K: tl.constexpr = 7 // n`.
  In `if b: …` Python evaluates the expression only when `b` is true.
  The source reader keeps divisions, remainders and `tl.cdiv` in the bounds
  of `tl.static_range` for this check before lowering the counts to Lean
  numbers. The same applies when a call signature specializes a bound of
  `range`, including the start, stop and step. For example,
  `range(tl.cdiv(K, BK))` requires `BK != 0` even when `K = 0`.
  A zero divisor can therefore stop compilation even for a loop that
  would otherwise have zero iterations.
- `if n > 5 and 5 // 0:`. Python does not read the division for `n ≤ 5`, and the kernel
  needs this. A name that the kernel never defines is such an error too, so a wrong name
  under `if n > 5:` gives no message.
- `mask=b and A > 0` at `tl.atomic_add`. For `b = False` the mask is the constant `False`.
- `if A > 0: return`, then `if b: tl.static_assert(n == 3)`. Triton evaluates the assertion
  while it compiles, so the kernel needs it also for the runs that return before.
- `tl.static_assert(b or A > 0)`. For `b = False` the test is no Python Bool. For `b = True`
  the assertion holds, and it is not in the kernel.
- `for q in tl.static_range(n): …`, then `tl.store(L, q * R)`. The kernel needs `n != 0`, and
  also that `(n - 1) * R` is an integer of 64 bits, since Triton makes a tensor of it. Once the
  DSL gives a kernel a condition, the condition covers each number computed from constexprs that is
  outside its type where it meets a tensor, each named zero that divides, and each negative
  shift count. Python computes with integers of any size, so `(q * R) % 7` needs
  nothing more. In a loop over `tl.static_range` the numbers of every iteration count:
  `∀ k < n, …`. In a marked condition only those of the first and the last iteration do (see the limits below).

An arm or a loop that Triton visits only for the values that fail is not in the kernel,
so it need not have a term. `tests/lean/TypingRequired.lean` and
`tests/lean/CheckedCondition.lean` have these kernels.

### Accepted, although Triton rejects them

- **Values the condition cannot check.**
  - An integer outside 64 bits, such as `x = n` for `n = 2 ** 64`, may be
    absent from the condition if no other error requires one. A
    `tl.static_assert` in the kernel does not itself request this check.
  - The DSL takes a loop count supplied as a Lean term as a value.
    A division already evaluated in Lean can have a value for a zero divisor.
    The ordinary source syntax `tl.static_range(n // m)` retains the Python
    check. The `StaticRangeBound` adapters mark translated source bounds,
    so the DSL checks each divisor before entering the loop there too.
  - Cases of a kernel with the mark `conditionNotFromCheck` only. The walk finds this condition, and it leaves out:
    an error that depends on `**` or on the length of the shape of a tensor, unless the kernel fails for
    every value of these, a number outside 64 bits only in an intermediate iteration
    of a `tl.static_range` loop, and numbers outside their type if the tables
    with them take more than 4000 entries (`largestWork` in `DSL/Typing/Check.lean`, about two seconds).
    A kernel that is accepted only with these numbers in its condition is rejected then, also where
    `check` has an answer.

### What a theorem does not cover

**Numbers**

- **IEEE-754 floating-point arithmetic is not used.** A float operation is
  its exact result followed by an opaque rounding, and a proof of
  floating-point equivalence may use only the rules of the rule table (see
  [What a floating-point equivalence claims](#what-a-floating-point-equivalence-claims)).
  *Why:* the operations are opaque by design; which rules hold for them is
  decided by numerical tests on the GPU, not derived from a bit-level
  definition.
- **A float result too large for its type.** Triton gives an infinity where a
  value is beyond the largest number of its type (`x * 1e30` for a large fp32
  `x`, `tl.cast(1e39, tl.float32)`); the model keeps the real number.
  *Why:* an operation is its exact result followed by an opaque rounding, and
  that rounding has no largest number.
- **A named integer that does not fit the tensor beside it.** For
  `tl.load(C) + K` with an int8 tensor and `K = 300`, Triton does not compile
  the kernel. The DSL accepts the text, since `K` has no value when the kernel
  is read. No public theorem says anything about such a `K`: a standard launch
  of `io ⊨[M] f` and `original ≡[M, R] candidate` requires that every constant
  fits (`Kernel.ConstantsFit`). Only `exec`, the evaluator with exact integers
  that the internal lemmas use, computes a value for it.
  A kernel that has a condition for another reason has this in it too, and `exec`
  has no value there either (see above).
  *Why:* one kernel text covers every value of `K`, so the check belongs to the
  launch and not to the text.
- **A named integer constant has type int32 unless the kernel states another
  one**, where Triton types a constant by its value: in a comparison,
  `tl.maximum`, `tl.minimum`, both branches of `tl.where`, a branch of
  `x if t else y` under a tensor `t`, an operand beside a Bool tensor, the
  argument of `tl.to_tensor`, `tl.abs` and `tl.umulhi`, the operand of an atomic on
  integers, a bound of `tl.arange`, the first bound of `range`, the offset `n` of
  `p - n` for a pointer `p`, and assigned to a variable. A number computed from constexpr names is a named one.
  - In [-2^31, 2^31) Triton chooses int32 too.
  - Outside int32 but in 64 bits, state the type: `tl.full([], K, tl.int64)`
    (or `tl.uint32`, `tl.uint64`), and theorems cover those values as well.
    Without it `io ⊨[M] f` and `original ≡[M, R] candidate` say nothing about
    the value, because it is not a standard launch.
  - Outside 64 bits Triton does not compile the kernel. The DSL rejects a
    written integer there, and a named one is not a standard launch, at any
    place of the kernel (`Kernel.ConstantsFit`,
    `tests/lean/ConstantRange.lean`). The one exception is a named integer
    beside a floating tensor: it enters the model as a real number and is not
    checked.

  *Why:* Triton compiles one kernel for each value of the constant and picks
  the type from that value. Here one kernel and one theorem cover every
  value, so the type is fixed before the value is known.
- **`x.to(tl.bfloat16)` and `x.to(tl.float64).to(tl.bfloat16)` for an int32 or
  uint32 `x`** are one term in the model. On sm_90 and later both round once.
  Before sm_90 Triton rounds the first one twice, through fp32, so for a value
  beyond 2^24 the two can differ there.
  *Why:* the model has one semantics for every GPU, and it follows sm_90.
- **The negation of the least int16 value, widened.** For an int16 tensor
  `h` holding -32768, `-h` and `tl.abs(h)` are -32768 in the model, and
  `(-h).to(tl.int64)` is -32768. That is the value of the LLVM IR Triton
  3.7.1 emits: `sub i16 0, %h` (or `llvm.abs.i16(%h, false)`) followed by
  `sext i16 … to i64`, both defined at -32768. On an RTX 4090 the result
  stored through an int16 pointer is -32768, and the widened one stored
  through an int64 pointer is 32768 under Triton's defaults. The PTX is
  `neg.s16` (or `abs.s16`) followed by `cvt.s64.s16`, whose value is also
  -32768; NVIDIA's assembler, ptxas, changes it when it optimizes. With
  `DISABLE_PTXAS_OPT=1`, one of the settings above that a theorem is
  stated for, the GPU gives -32768 and agrees with the model.
  *Why:* the model follows the program Triton emits, and that program's
  value is -32768; the other value arises below Triton, in the ptxas
  optimizer, and only for this one input.

**Pointers and memory**

- **Pointers as addresses.** A pointer is a region name and an offset.
  Comparing pointers into different regions, converting a pointer to an
  integer and arithmetic that leaves a region have no meaning.
  *Why:* the model has no address space; a region stands for one buffer
  argument.
- **An access past the end of its tensor.** A region has a cell at every
  natural offset, so an access past the end of the buffer reads or writes a
  cell of the model. In Triton it is an access outside the tensor, which
  has no defined result; on a GPU it reads other memory or stops the
  program.
  *Why:* the length of a buffer is the caller's and is not part of a
  kernel. A correctness headline `io ⊨[M] f` and an equivalence
  `original ≡[M, R] candidate` include that no access of a standard launch
  leaves its buffer (`Kernel.TraceSafeR`), so they hold for no kernel that
  does. The internal real-number lemmas (`Spec.Real`) do not say it.
  An access *before* its tensor is not in this list: a load, store or
  atomic at a signed offset below zero has no value, as in Triton, and under
  a mask only the lanes the mask keeps are checked
  (`Op.accessOffset`, `Op.maskedAccessOffset`). `X + a + b` adds its offsets
  first, so `X + -3 + 5` is `X[2]`. A pointer variable carries a signed
  offset (`Op.ptrAddInt`), so a pointer below its tensor is a value and
  only an access through it is checked: after `p = X - 1`, `tl.load(p + 1)`
  reads `X[0]` and `tl.load(p)` has no value
  (`tests/lean/NegativeOffsetAccess.lean`). A block pointer is the same: its
  base, strides and offsets are signed, `tl.advance` is exact, an axis under
  `boundary_check` pads or skips the lanes before the tensor, and an access
  to a lane before the tensor that no check removes has no value.
- **Two reads of one undefined lane.** A masked load without `other` and a
  block-pointer load outside its tensor give an unspecified value that depends
  on the buffer and the signed address, so the same lane loaded twice has the
  same value. Triton does not promise it. A theorem may use it, for example
  that two such integer loads differ by 0.
  *Why:* the undefined values are a function of the state, so that a kernel has
  one result.
- **A poison lane that nothing uses.** Triton computes a kernel that converts a
  masked load to an integer and stores it under the same mask, and the poison
  lanes never reach memory. No public statement holds for it when a masked-off
  lane may be outside the integer type. Give the load an `other=`.
  *Why:* the safety conclusion looks at each conversion and shift, not at the
  uses of its lanes.
- **Undefined lanes under the internal lemmas.** `io ⊨[M] f` and the lemmas
  `Spec.Real (io ⊨ f)` for the same interfaces (`KernelIO₁`, `KernelIO₂`,
  `KernelIO₃`, `KernelIO₁ₓ₂`, `KernelIO₃ₓ₂`, `MaskedKernelIO₁`,
  `MaskedKernelIO₂`, `MaskedKernelIO₃ₓ₂`) hold for every value of the undefined
  lanes. The other interfaces, and the rounded relations `⊨[R]`, take a launch
  state in which every undefined lane is 0 (`s₀.undef = fun _ _ => 0`). A lemma
  about them says nothing about another value.
  *Why:* some of their kernels reduce over lanes the mask turns off, and their
  result holds only when those lanes are 0.
- **Alias analysis.** Regions with different names are different memory.
  *Why:* whether two arguments overlap is the caller's choice and is not
  visible in the kernel.
- **How the hardware fetches a block.** A block pointer and a tensor
  descriptor are modelled by the values they read and write; TMA, async copy
  and shared-memory staging are not.
  *Why:* they change when and how data moves, not which values a program
  reads.

**More than one program at a time**

This group is outside the scope of the library: it proves what one program
instance computes.

- **Running a whole grid.** A theorem is about one program instance;
  `GridIndex` / `Kernel.ForAllPrograms` state it for every instance. There is
  no sequential or concurrent launch executor, and so no overlapping ordinary
  writes, races or scheduling.
  *Why:* the result of two instances writing one cell depends on an order the
  language does not fix.
- **Barriers and synchronization** between programs or warps.
  *Why:* with one program there is nothing to wait for.
- **The value an atomic returns when other programs write the same cell.**
  Every atomic returns the value the cell held: `v = tl.atomic_add(...)`,
  the value inside a larger expression, and the value written as an
  argument of `tl.store` or of another atomic. When an atomic stands inside a
  statement, each memory call of the statement becomes a statement of its own,
  in the order Triton evaluates them: from left to right, the keyword arguments
  of a call before its positional ones, each in the order they are written.
  The bound of `range(e)` and the value of `x: type = e` are evaluated twice.
  A branch of `a if c else b` runs under its condition, and the operands of
  `and` and `or` run up to the first constant that decides the result. The
  condition of a `while` runs before every test. The names of the results,
  `__atomic_value_0` and so on, are variables of the kernel. For `tl.atomic_add` the cell is read
  and then the sum is written, as two statements; the sum keeps the integer
  wrap and float rounding of the statement form. The value is the one this
  program finds; which value a program sees when several race on one cell
  is not modeled.
  *Why:* the execution semantics runs one program at a time; there is no
  scheduler that interleaves programs.
- **The memory order (`sem=`) and scope (`scope=`) of an atomic.** The values
  Triton 3.7.1 accepts are accepted and do nothing.
  *Why:* they order the atomic against other memory operations, which are not
  modelled; they do not change the value it reads or writes.

**Performance hints and Python**

- **`cache_modifier`, `eviction_policy` and `volatile`.** `tl.load` and
  `tl.store` accept `eviction_policy`, the Triton 3.7.1 `cache_modifier`
  values (load: `.ca`, `.cg`, `.cv`; store: `.wb`, `.cg`, `.cs`, `.wt`) and,
  on `tl.load`, `volatile=True/False`. Other values are rejected as Triton
  rejects them, and so is `volatile=True` together with `.ca` or `.cg`: Triton
  writes a load instruction that the NVIDIA assembler `ptxas` rejects.
  *Why:* they tell the hardware how to cache; one program
  reads and writes the same values either way.
- **Python around the kernel:** decorators, meta-parameter execution and
  control flow outside the embedded `triton { ... }` block.
  *Why:* Python runs before Triton compiles; the block is what Triton sees
  after it.

## Documentation Generation

There is no automatic documentation generator for this subset yet. A useful
future tool would extract the raw DSL syntax / `Op` constructors into a table,
then compare it against this document. That would catch drift such as
"implemented but undocumented" or "documented but no longer accepted".

For now this document is manually maintained because the important artifact
claim is semantic, not just syntactic: the gaps above require human judgment.
