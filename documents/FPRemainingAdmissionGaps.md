# Current FP rule usage and proof boundaries

The FP examples are complete for their stated sources and domains. There are
19 example groups and 21 public FP specifications: 10 groups use experimental
rules and 9 use only strict-model or structural proofs. At specification level,
the split is 10 with experimental rules and 11 without them; HyperConnectionsWidth
has one strict scalar specification and one experimental matrix specification.
See the [example index](../bench/examples/README.md) for the individual entries.

The [task ledger](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/validation/task_progress.json) tracks 184 tasks:
**182 proved actual kernel equivalences and 1 source-model disproof under the
current admission table**. Of those 184 pairs, 179 use strict-model/structural proofs,
4 use the existing FP32 DIV-MUL-RCP admission (`apply_penalty`,
`softmax_triton1`, `softmax_triton2`, `softmax_triton3`), and `matmul_leakyrelu`
depends on the shared `DOT-ADD-TO-DOTACC` rule, with FP32/TF32, K=32 and live
accumulator operands. Its [SM89/Triton 3.5.1 receipt](../experiments/floating_point/dot/report/receipt.json)
records 2^32 independent whole input groups: bias **FAIL** (0.151105 ULP upper
bound against 0.05), magnitude **PASS** (peak ratio 1). The outcome is **REJECT**;
the rule is retained as a candidate and `DotAdmission.all` is empty. The complete
conditional program proof retains its explicit numerical premise and has no
admission from this report. A separate constructive FP32 countermodel now
refutes universal equivalence under the current empty dot admission table.
It connects the unchanged source kernels to legal 1×96 and 96×1 inputs, safe
complete schedules and unequal normal FP16 results (1/32 and 1/64). The
interpreter explicitly truncates inputs to TF32, uses round-toward-zero FP32
fused accumulation and nearest-even scalar addition/output conversion. This
is a result in the public source-model calculus; GPU conformance is outside
its scope. The Real theorem and original conditional FP theorem are retained.
The independent [FP64 control](../experiments/floating_point/dot/fp64/report/receipt.json)
ran 2^32 groups: both Normal statistical gates pass (upper 0.01105494445 ULP,
peak ratio 1). A +0/-0 diagnostic mismatch keeps all-word admission disabled;
this control supplies no FP32 rule. SM89 evidence does not validate an SM90
compiler profile. See the
[shared experiment guide](../experiments/floating_point/dot/README.md) and its
[precision, applicability domain and recorded result](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/validation/tasks/matmul_leakyrelu/NUMERICAL_VALIDATION.md).
The current auxiliary experiment queue is empty. Program-proof gaps cannot be
reclassified as numerical deferrals. The
[source acceptance guide](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/documents/bench/current_source_acceptance.md)
describes the selected source pairs and their validation. Build and replay
results are checked independently by CI.

## Available catalogue and actual use

A rule is used without a row only when the rounding axioms prove it
([StrictRules](../VeriTile/Triton/Float/Rounded/StrictRules.lean)): commutation of `+` and `*`.
The earlier classification of 42 instances as proved in a software IEEE model
is withdrawn; such a proof does not replace a row. 36 admitted
experimental instances remain. The separate rejected matrix candidate is exposed by
[DotAdmission](../VeriTile/Triton/Float/DotAdmission.lean) and is not added to
those 36 admissions. The 36 are a catalogue pool, not a count of relations
used by every proof or enabled by every rule API.

The retained task-pair statements and the 21 example specifications together use
**12 of those 36 admitted experimental instances**, plus the separate unadmitted
local rule above. The four admitted-rule task consumers use the same FP32
DIV-MUL-RCP instance already used by the examples. The other 24 are unused
by these main statements; that does not make them unused throughout the library.
For example, the libdevice LOG-MUL-GUARDED variant has public API and test uses.
Imports, unused `R` fields and complete `Rules.assumptions` lists do not count as
actual proof use. This inventory is not a proof that the used assumptions are minimal.

The following is the complete admitted main-statement relation list; the rejected
dot/add-to-dotAcc relation is listed separately above. P32 means
input/compute/accumulator/output = FP32/FP32/FP32/FP32. These are the local
relation's precision fields; FloatDTypeSoftmax still performs its actual FP32
load before widening to the FP64 operands of its local relation.

| Experimental relation | Precision | Operand guards and implementation |
| --- | --- | --- |
| ADD-ASSOC | P32 | `a`, `b`, `c` finite |
| ADD-ZERO | P32 | `a` finite, including both zero signs |
| CANCEL | P32 | `a`, `b` finite |
| MUL-ASSOC | P32 | `a`, `b`, `c` finite |
| MUL-DISTRIB | P32 | `a`, `b`, `c` finite |
| MUL-RCP-CANCEL | P32 | `a` finite and nonzero |
| DIV-MUL-RCP | P32 | `a`, `b` finite; `b` nonzero; ordinary division |
| DIV-MUL-RCP | FP64/FP64/FP64/FP32 | Same guards; equality includes the final FP32 conversion |
| EXP-SUB | P32 | `a`, `b` finite; `libdevice.exp` |
| LOG-EXP-GUARDED | P32 | `a` finite; `libdevice.log` with `libdevice.exp` |
| LOG-EXP-GUARDED-INTRINSIC | P32 | `a` finite; `tl.log` with `libdevice.exp` |
| LOG-MUL-GUARDED-INTRINSIC | P32 | `a`, `b` finite and positive; `tl.log` |

## Conditions retained by the proofs

- `RealCorrect` proves independent Real formulas using Mathlib. `FPEquiv` preserves
  typed FP operations, casts, FMA distinctions, order, masks and stores.
- Strict certificates apply in their named model and configuration. Empty
  experimental `R` can still use the fixed strict software theory; it does not
  assert the identities for arbitrary opaque operations or prove arbitrary
  `Models` exist. The printer separates strict certificates from experimental use.
- Experimental relations retain their exact precision, implementation and
  operand guards. Their conditional `≡[R]` conclusions are not unconditional
  IEEE bit equalities or whole-kernel error bounds. Finite input leaves alone
  do not establish finite intermediate sums, reciprocals or rewrite operands.
- ADD-ZERO is experimental on the finite domain, including -0: nearest-even
  addition gives `(-0) + (+0) = +0`.
- COUNT-ZERO and bounded COUNT-SUCCESSOR have strict certificates. Welford
  retains `0 < N <= 2^24`; LayerNorm retains `N <= 2^24` and covers empty output
  rows. An unrestricted successor-conversion identity is not available.
- Guarded log-exp returns its input only when `0.5 < abs(a) <= 80`; otherwise it
  keeps the original log-exp computation. Guarded log-product keeps the product
  log when `0.5 <= fp32(a*b) <= 2` and splits outside that interval. These branches
  and inactive-argument masks belong to the candidate program, not extra input
  restrictions or permission to use the corresponding unconditional identity.
- Local relations are connected to successful kernel executions, typed outputs
  and memory frames. Whole softmax, Welford, LayerNorm and reduction equalities
  are derived conclusions, never added as atomic numerical assumptions.

## Unsupported substitutions and evidence scope

The selected LogExp API does not admit its unconditional log-product or log-exp
candidates. Its guarded variants retain their fallbacks. A catalogue
row applies to its recorded backend, domain and candidate graph. The measured
`tl.exp` EXP-SUB and guarded log-exp variants failed the configured bias gate;
the accepted shift/cancellation variants use `libdevice.exp`. Ordinary division
and `div_rn` also remain distinct.

StableLogSumExp is a refutation in the rounded-real semantics
([FPEquiv](../bench/examples/StableLogSumExp/FPEquiv.lean)): a rounding that
admits the table separates the two kernels. The earlier
[countermodel](../bench/examples/StableLogSumExp/Proofs/Unconditional.lean) in the
software model is kept as a second witness.

Use the [rewrite-rule guide](FloatingPointRewriteRules.md) for relation definitions
and the [special-value guide](FloatingPointSpecialValues.md) for model boundaries.

For a changed proof, inspect `#print_fp_assumptions` on its actual public entry,
match each used experimental fragment to its precision/backend/domain evidence,
and retain the kernel connection. Reuse matching strict certificates without
repeating their numerical experiments. Do not delete a retained catalogue
instance merely because these main statements do not use it.
