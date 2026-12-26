# Worked examples

This checkout contains **18 worked-example groups**. VeriTileBench carries
those 18 groups plus its own TritonBenchVectorAddition. The combined 19-group
collection has checked Python `@triton.jit` bodies in the
[body-source inventory](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/documents/bench/BodySourceCorrespondence.md).
[Source provenance](SOURCE_PROVENANCE.md) identifies examples whose Python
reference was authored from an independent mathematical specification.

The combined collection has **19 example groups and 21 public FP specifications**
(18 groups and 20 FP specifications in core). Every arithmetic rewrite in them is
an admitted rule of `R`; the remaining proofs are structural.

These proofs use **12 of the 36 available empirical instances**, counted with
their full precision and guards; this count predates the use of `ADD-COMMUTE` and
`MUL-COMMUTE` as rows and has not been recomputed. The 183 task main statements add no further
instance. See the [current rule-usage guide](../../documents/FPRemainingAdmissionGaps.md)
for the complete list and proof boundaries; catalogue availability is not proof use.

Each example has its own directory. Start with `Kernels.lean` to read the
Triton programs, then choose the specification you want to inspect.

| File | Purpose |
| --- | --- |
| `<example>.py` | Python Triton sources for the example, with names for the reference and candidate. |
| `Kernels.lean` | Original, optimized and intermediate source programs, including precision, casts, masks and stores. |
| `TritonCorrect.lean` | Public correctness, `io ⊨[M] f`: on every standard launch the kernel computes the mathematical formula with Triton's integers, and every access stays inside its buffer. |
| `FPEquiv.lean` | Public FP statement in the rounded-real semantics: a `specification` (equivalent under every rounding that admits the rule table) or a `refutation`. The problem is defined in `Proofs/FPProblem.lean` and proved in `Proofs/FPProof.lean`. |
| `IO.lean` | Shared port bindings, logical views, memory layout and schedules. |
| `Contract.lean` | Allowed inputs, call constraints and shared mathematical specifications. |
| `Proofs/` | Execution, memory, projection and composition lemmas. `RealCorrect.lean` holds the same formulas with mathematical integers and `NoOverflow.lean` the absence of overflow and of accesses outside the buffers; `TritonCorrect.lean` combines them. Optional applications go in `Proofs/Misc/`. |

Floating-point results, read as in
[the subset reference](../../documents/TritonSubset.md#what-a-floating-point-equivalence-claims):

| Result | Examples |
| --- | --- |
| specification | AdamUpdateGridLaunch, FlatVectorAdd, FloatDTypeAdd, FusedLayerNorm, FusedSiLU, FusedSwiglu, HyperConnectionsDepth, HyperConnectionsWidth, RowWiseMax, RowWiseSum, SoftmaxReciprocal, VectorAdd, Welford |
| refutation | FloatDTypeSoftmax, LogExp, OnlineSoftmax, SoftmaxStable, StableLogSumExp |

`Proofs/LegacyFPEquiv.lean` keeps the earlier statement in the derivation
relation. The new proofs reuse its execution lemmas; the statement itself is
no longer the public one.

The same layout applies to selected TritonBench-G tasks, except that their
public correctness entry is still `RealCorrect.lean`, with mathematical integers. Required proof
helpers use the IO and contract definitions directly. Correctness and FP public
entries remain independent, and cross-example reuse imports the relevant
definition or helper module. StableLogSumExp keeps the historical FP
countermodel in `Proofs/Unconditional.lean` and `Proofs/UnconditionalModel.lean`.

IO windows, masks, scratch regions, precision profiles and numerical domains
determine the statement itself. Scheduled examples assemble their public
contracts from the named definitions. Lean checks their connection to the
execution interfaces used by the proofs.

Reduction examples use `FP.Kernel₁`, `FP.Kernel₁ₓ₂` or `FP.Kernel₃` from
`VeriTile.Triton.Float.Kernel`, according to the number of input/output regions.
Declare the reference with named `io`, `profile` and `domain` fields, then reuse
that configuration for the other source. `FP.Kernel₁` also lists `comparisons`:
`[]` means no comparison support is required; StableLogSumExp lists the two
operations used by its fallback. `FP.Kernel₁.ofExecution` reuses existing
reduction proofs, preserving their execution and memory-frame obligations.
`FP.fp32` names the default precision and sum-tree profile, preserving source casts.

LogExp and the reciprocal examples use `FP.PrefixKernel₁`: their domain checks
the actual registers after an explicit prefix, with `defaultPrecision` stated
in the entry. Pure structural proofs retain `KernelIO…`; local rewrites retain
their `Program` and its named `kernel`/`domain` fields. Their broader execution
scope is preserved. For IO contracts, `withKernel` replaces the source while
Lean checks its projection automatically; changes to scratch or masks remain
explicit. These helpers do not establish numerical equivalence.

`TritonCorrect.lean` and `FPEquiv.lean` reference the same typed source definitions
without importing one another. Names such as `originalKernel` only specialize
region names or the documented scalar slice; they do not duplicate the source.
Correctness uses the real projection of that source, erasing casts when required.
In `FloatDTypeSoftmax`, both proofs retain the separate `x32` load and `x` cast
assignments; only their numerical interpretation differs.

Experiment shape and distribution select atomic assumptions. They do not fix
the dimensions of the subsequent proofs. Precision, intrinsic choice and
required input/intermediate domains remain part of the FP statements.

| Example | Transformation and existing proof scope |
| --- | --- |
| [TritonBenchVectorAddition](https://github.com/VeriInfra-Lab/VeriTileBench/tree/main/bench/examples/TritonBenchVectorAddition) | Masked TritonBench addition; addition commutation by the `ADD-COMMUTE` row. |
| [VectorAdd](VectorAdd) | Aligned addition; addition commutation by the `ADD-COMMUTE` row. |
| [FlatVectorAdd](FlatVectorAdd) | Masked addition; addition commutation by the `ADD-COMMUTE` row. |
| [FloatDTypeAdd](FloatDTypeAdd) | Explicitly typed addition; addition commutation by the `ADD-COMMUTE` row, preserving the output cast. |
| [AdamUpdateGridLaunch](AdamUpdateGridLaunch) | In-place Lion update (the source is named Adam); commute the update's addition by the `ADD-COMMUTE` row. |
| [HyperConnectionsDepth](HyperConnectionsDepth) | Symbolic `S/T/D` and normalization count; commute the final pointwise addition by the `ADD-COMMUTE` row. General real matrix formula with bounded flat memory; contextual FP proof uses the two tactics. |
| [HyperConnectionsWidth](HyperConnectionsWidth) | Scalar specialization commutes two products by the `MUL-COMMUTE` row. The symbolic matrix variant replaces logit division by reciprocal multiplication and retains `R` for `DIV-MUL-RCP`, preserving both matrix products. General real formulas with bounded flat memory; the two tactics compose both FP rewrite sites. |
| [RowWiseMax](RowWiseMax) | Inline the maximum computation; structural FP equivalence without numerical assumptions. |
| [RowWiseSum](RowWiseSum) | Prove reversed reduction lanes using the empirical commutation, association and zero rows, with guarded intermediate operands. |
| [FusedSiLU](FusedSiLU) | Fuse the pipeline; structural FP equivalence without numerical assumptions. |
| [FusedSwiglu](FusedSwiglu) | Fuse the masked pipeline while retaining casts; structural FP equivalence without numerical assumptions. |
| [SoftmaxReciprocal](SoftmaxReciprocal) | Replace per-lane division with reciprocal multiplication; unchanged tl.exp prefix, only div_mul_rcp assumed. |
| [FloatDTypeSoftmax](FloatDTypeSoftmax) | The reciprocal rewrite with fp32 loads/stores and fp64 work; unchanged tl.exp prefix, only the casted div_mul_rcp atom assumed. |
| [SoftmaxStable](SoftmaxStable) | Naive versus max-shifted softmax, derived from scalar assumptions and reduction plans. |
| [OnlineSoftmax](OnlineSoftmax) | Complete two-pass online kernel versus batch softmax; successful executions, stored output rows and memory frames; real correctness includes bounded flat memory. |
| [Welford](Welford) | Two-pass versus online mean/variance of a nonempty row, for every reduction plan. |
| [FusedLayerNorm](FusedLayerNorm) | Two-pass versus Welford-based LayerNorm of a nonempty row, with the stated domains. |
| [LogExp](LogExp) | Eliminate the masked, piecewise libdevice log-exp expression using its admitted atom. |
| [StableLogSumExp](StableLogSumExp) | Fallback-preserving optimized source versus the unchanged direct tl.log reference, proved using `log_mul_split .tl`, `log_exp_cancel .tl`, libdevice exp-sub and arithmetic. Symbolic row size, reduction schedule, bf16 output and frame retained. `Proofs/Unconditional.lean` refutes the historical general FP target: a singleton logical countermodel satisfies all selected rules but stores different results. This does not assert a GPU or two-gates failure. |

Both versions have correctness specifications for vector addition,
the Lion update, general mHC matrices and their scalar specializations, reversed row sum and inlined row max.
Each correctness statement includes successful execution and a memory frame. General mHC and complete online correctness include bounded flat memory: buffer placements are disjoint, both input/output windows are bounded, and all other flat cells are preserved. Empty tiles are covered by the optimized aligned/float/TritonBench adds,
row sum and Lion update; masked FlatVectorAdd and row max retain their stated
positive-block-size conditions. OnlineSoftmax proves actual stored outputs; the recurrence-only helper remains available separately.

The six addition-commutation examples above contain seven public FP
specifications, including scalar and matrix HyperConnectionsDepth. Each takes
the scalar rule table `R : FP.ScalarArithmetic.Rules` and states `≡[M, R]`; the
proof uses the `ADD-COMMUTE` row. Contextual proofs retain source
precision, casts, computed operands, order, and the unchanged surrounding
operations.

HyperConnectionsWidth's scalar `mhc_width_equiv` likewise uses the
`MUL-COMMUTE` row at both sites, preserving
the actual computed exponential operands and their finite domains. Its matrix
`mhc_width_matrix_equiv` performs a division-to-reciprocal rewrite instead and
uses the `DIV-MUL-RCP` row.

The seven local-rewrite examples retain the finite operands of each actual
rewrite in `GuardedRewrite.Program.domain`. The checked contextual lemmas
preserve the whole execution result, including all registers and memory.
They preserve successful runs and also agree on failure; they do not claim
that every possible surrounding instruction can execute. Masked additions
require finite evaluated operands even on inactive lanes, since these statements
still compute the addition before the masked store.

RowWiseSum uses successful execution summaries and explicit reduction trees.
The domain lists the intermediate operands of both normalization paths; finite
input leaves alone are insufficient. The proof uses the empirical
`add_commute`, `add_assoc` and `add_zero` rows, including normalization's zero steps. Padding stays
explicit in the original schedules, and row length/stride remain symbolic.
The generic tactics remain available for syntax derivations and their existing
IO adapter; see [the tactic guide](../../documents/EquivalenceTactics.md).
Both scalar and matrix local rewrites use `split_equiv` and `solve_fp`.
The `GuardedRewrite` and `ProfiledRewrite` adapters retain each actual execution
prefix and compose checked contextual lemmas. Domains locate assignments with
`Source.prefixBefore`, using a zero-based occurrence for repeated writes to the
same register. The proof checks that the selected prefix matches the source;
inserting an unrelated common statement does not require new statement offsets.
The other completed FP examples connect their transformations
to execution or observable outputs. A proof of one stated slice or observation
does not certify a larger kernel or a different precision/intrinsic variant.

Build the 18 core groups with `lake build TritonBenchSpecExamples`.
In a VeriTileBench checkout, `lake build BenchmarkExamples` builds its 19 groups.
For core CI, run `bash scripts/check-core-examples.sh`; source discovery and
both Real/FP entries are checked for VectorAdd, RowWiseSum and LogExp.
`python3 -m unittest scripts.test_example_spec_pairs.ExampleLayoutTests` checks
reader/helper independence across all local groups. The full
`ExamplePairTests` class still assumes corpus-owned fixtures, including
TritonBenchVectorAddition and `tests/lean/OptimizedRealExamples.lean`; run its
complete version in VeriTileBench rather than treating it as a core CI command.
Other `scripts/test_fp_*.py` modules have their own selected fixtures and scope.
