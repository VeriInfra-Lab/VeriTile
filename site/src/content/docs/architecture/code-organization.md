---
title: "VeriTile Code Organization"
---

VeriTile separates three concerns into three layers. Knowing which layer
something belongs in saves churn when adding new operators, new bridge
lemmas, and new kernel transcriptions.

## Repository entry points

| Directory | Responsibility |
| --- | --- |
| `VeriTile/` | Shared Lean semantics, source DSL, model definitions and proof interfaces |
| `bench/examples/` | The 18 core worked-example groups |
| `library/` | Optional library-only dependency view for downstream packages with their own examples |
| [VeriTileBench](https://github.com/VeriInfra-Lab/VeriTileBench) | Repaired tasks, imported challenges, benchmark examples and per-task validation records |
| `tests/lean/`, `tests/python/` | Lean and Python regressions |
| `scripts/bench/` | Generic source parsers and standalone proof-audit helpers; collection-wide tools live in VeriTileBench |
| `scripts/` | Shared verification and development commands |
| `experiments/floating_point/` | Numerical rule evidence and experiment tooling |
| `documents/`, `site/` | Maintained references and their generated website presentation |
| `documents/archive/` | Past design and implementation plans |
| `verso/` | Independent presentation project and toolchain |
| `Logs/` | Ignored generated output, including current specification cards |

Use [the benchmark index](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/documents/bench/README.md) for task selection and source,
library and corpus validation commands. `scripts/bench/lean_import_scan.py` owns the
shared lexical import mask, while `scripts/spec_sheet.py` owns declaration
extraction. The final inventory and source adapters import those same helpers.
Legacy filename discovery in `scripts/bench/port_layout.py` is not the current revision
selection mechanism.

## The three layers

```
                    ┌─────────────────────────────────────────────┐
                    │  bench/tritonbench_g/<kernel>/X.lean        │  ← per-kernel glue
   per-kernel       │  bench/examples/<example>/*.lean            │
                    │  - kernel definition (`triton { ... }`)     │
                    │  - kernel-specific *Spec, *Load, *Offset    │
                    │  - kernel correctness theorem               │
                    └─────────────────────────────────────────────┘
                                       │ uses
                                       ▼
                    ┌─────────────────────────────────────────────┐
                    │  VeriTile/Triton/Semantics/X.lean           │  ← bridging mechanisms
    bridging        │  - `Tile`, `Ext`, `Option.map₂`         │
                    │  - tiled indexing (lane, validLanes, ...)   │
                    │  - masked reductions (sup', sum, dot)       │
                    │  - kernel-agnostic, but Triton-bound        │
                    └─────────────────────────────────────────────┘
                                       │ uses
                                       ▼
                    ┌─────────────────────────────────────────────┐
                    │  VeriTile/Triton/Math/X.lean                │  ← pure math
   pure math        │  - `(Fin N → ℝ) → ...` operators            │
                    │  - non-trivial mathematical identities      │
                    │  - depends only on Mathlib                  │
                    └─────────────────────────────────────────────┘
```

Each layer can only depend on the layers below it.

## What goes where

### `VeriTile/Triton/Math/`

**Naming**: by mathematical operator. `Math/Activation.lean`,
`Math/Reduction.lean`, `Math/L2Norm.lean`, `Math/LogSumExp.lean`,
`Math/Softmax.lean`, `Math/Loss.lean`.

**Belongs here**:
- A definition that takes `Fin N → ℝ` (or `ℝ → ℝ`, etc.) and returns a real,
  with no `BlockState`, `RegionName`, `Ext`, or `Tile` in the signature.
- An identity over those operators (e.g.
  `naive_softmax = stable_softmax`, `welford_running = twoPass`).

**Inclusion rule**: at least 2 callers (or one caller plus an imminent
second), and the definition is mathematically substantive (not a 1-line
argument-binding wrapper).

**Does not belong here**:
- Kernel layout (`s.pid * stride + i.val`)
- `Ext` / `Tile` / `Option.map₂` — those go to `Semantics/`
- Per-kernel `*Spec` that just binds the math to a kernel's argument tuple

### `VeriTile/Triton/Semantics/`

**Naming**: by **mechanism**, not by operator. `Semantics/TiledIndexing.lean`,
`Semantics/MaskedReduction.lean`, `Semantics/Step.lean`,
`Semantics/State.lean`. (Future candidates: `StreamingAccumulator`,
`AtomicReduction`, `BroadcastReshape`.)

A mechanism is "the way `Tile` / `Ext` / `Option.map₂` interact with a
class of math operators." Each `Semantics/X.lean` file owns one mechanism
and stays kernel-agnostic.

**Belongs here**:
- Lane-and-block indexing primitives, partition lemmas
  (`laneIdx`, `validLanes`, `blockIndex`, `sum_exp_partition`).
- Ext/Tile carrier-bridge lemmas
  (`withBot_sup'_partial`, `reduceSum_masked_sq_eq_some_sum`,
  `reduceSum_masked_dot_eq_some_sum`).
- Anything generic over `(load, active)` or `(load, mask)` that any
  L2-style / softmax-style / reduction-style kernel can plug into.

**Does not belong here**:
- A single kernel's specific `s.pid * stride` math — that's the next layer.
- Non-Triton math — that's `Math/`.
- A mechanism with only one kernel using it: keep it inline in the bench file
  until a second user appears (same "≥ 2 callers" rule as `Math/`).

**Why mechanism-named, not operator-named**: an operator (e.g. softmax)
typically uses several mechanisms (tiled indexing + masked reduction). A
mechanism (e.g. masked reduction) is reused across operators. Mechanism-named
files keep the deduplication right: `MaskedReduction.lean` holds bridges for
softmax / log-sum-exp / L2 / max-with-mask alike.

### Task layout: core examples and VeriTileBench tasks

Paths under `bench/tritonbench_g/` and `validation/` in this section belong to
VeriTileBench; core retains only `bench/examples/`. Both use the same structure.
Follow the [task layout](https://github.com/VeriInfra-Lab/VeriTile/blob/main/AGENTS.md) and the
[worked examples](https://github.com/VeriInfra-Lab/VeriTile/blob/main/bench/examples/README.md).

| Entry | Responsibility |
| --- | --- |
| `<task>.py` | Selected repaired Triton program, comparison candidate where present, and host input checks. |
| `Kernels.lean` | Corresponding `triton { ... }` bodies and their source bindings. |
| `IO.lean` | Typed regions, logical coordinates, layout, masks and scheduling. Each distinct IO view has one definition. |
| `Contract.lean` | Input-domain definitions, call constraints and shared mathematical specifications. |
| `TritonCorrect.lean` | Public correctness `io ⊨[M] f` against independent mathematics, with Triton's integers and memory safety. TritonBench-G tasks that do not state `⊨[M]` yet have `RealCorrect.lean` instead. |
| `FPEquiv.lean` | Public comparison of actual kernels as `original ≡[M, R] candidate`, with applicable rules visible. |
| `Proofs/` | Execution, safety and proof connections, including the lemmas with mathematical integers (`RealCorrect.lean`) and the absence of overflow (`NoOverflow.lean`). Optional native results, host applications and audit entries go under `Proofs/Misc/`. |

Public correctness and FP entries share the kernels and use the relevant IO and
contract definitions. They remain independent of one another. Required proof
helpers import the definitions they need, and optional applications can use the
public results. Cross-task proof reuse imports the applicable helper and
preserves its premises. Keep the input conditions visible in each theorem,
including any bounds supplied by its IO judgment.

The TritonBench-G scope clarified on 2026-10-19 requires kernel correctness and
kernel equivalence; the wrapper supplies input assertions. Allocation, host
launch orchestration and returned-Tensor identity are not per-task proof or
acceptance requirements. Existing host proofs may remain optional helpers,
under `Proofs/Misc/`, outside the current public kernel entries. This organization
does not add FP32-correctness or host-proof acceptance requirements.
See [`documents/bench/TODO.md`](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/documents/bench/TODO.md).

**Belongs here**:
- The `triton { ... }` kernel transcription
- Kernel-local helpers: `*Offset`, `*Load`, `*Carrier`, `*Spec`
- The kernel correctness theorem (algorithm-layer + compute-facing)

**Pattern**: glue code. The `*Spec` reads "this kernel writes
`Triton.TiledX.operator (load_xs ...) ...`" by binding kernel layout to
math operators through the bridge lemmas in `Semantics/`.

### Shared Torch interfaces and current repaired tasks

`VeriTile/Torch/` owns kernel-independent Tensor metadata and its memory/value
binding. It may depend on the shared Triton value types and memory vocabulary,
but never on benchmark modules. A particular kernel's supported shapes, dtypes,
layout checks and launch configuration remain in that kernel's contract.

`bench/tritonbench_g/<kernel>/` holds the single selected repaired Python program,
`Kernels.lean`, `IO.lean`, `Contract.lean`, `RealCorrect.lean` and `FPEquiv.lean`.
Required mathematical and source adapters remain helpers; they are not
separately selected implementations. Prior Python programs and implementation
slots live in Git history. `validation/task_progress.json` selects current entries;
source correspondence and native execution remain independently tracked.

Generic-looking code in an existing task helper need not be promoted before
finishing that task. Extract shared mechanisms when there is a concrete reuse
need; keep source lowering and kernel-specific host composition local.

### Documentation and evidence locations

| Content | Home |
| --- | --- |
| Shared semantics, normative references and trusted-boundary explanations | An existing relevant document under `documents/`, indexed by `documents/README.md`; physical memory requirements belong in `GpuMemoryModel.md`. |
| Meaning and assumptions of a particular definition | Its Lean module/definition documentation, with direct references or links to the shared explanation. |
| Task contract and public theorem entry points | `Contract.lean`, `TritonCorrect.lean` (or `RealCorrect.lean`) and `FPEquiv.lean`; helper notes may live in `Proofs/README.md`. Acceptance records live in VeriTileBench's `validation/`. |
| A kernel's compiler observations and target details | `validation/tasks/<kernel>/`, with the source commit and original evidence scope retained. |
| Benchmark check tools and regressions | `scripts/bench/`, `tests/python/` and `tests/lean/`. Retired validators remain with their original source snapshots in Git. |
| Cross-task scope decisions and deferred work | `documents/bench/TODO.md`; it is not a semantic specification or an acceptance ledger. |

Reusable rules should not acquire their only documentation inside one task's
audit. Task-specific compilation results should not become unconditional claims
in the shared semantic reference. Generated replay artifacts retain the
project's existing evidence/archival policy; reproducible local compiler dumps
need not be copied into every source directory.

## How to add a new piece

When you write a new lemma or definition, ask:

1. **Does it touch `BlockState`, `RegionName`, or kernel layout?**
   → It's per-kernel glue. Put it in the kernel file.

2. **Does it touch `Tile` / `Ext` / `Option.map₂` but is generic over
   the kernel's load function and mask predicate?**
   → It's a mechanism. Put it in the existing `Semantics/X.lean` whose
   theme matches, or open a new `Semantics/<MechanismName>.lean` once a
   second user appears.

3. **Is it purely `(Fin N → ℝ) → ...` and reused by ≥ 2 kernels?**
   → It's a math operator. Put it in `Math/X.lean` named after the operator.

4. **Is it a 1-line composite of Mathlib + the kernel's argument names?**
   → Keep it kernel-local. Don't move it to `Math/`.

## Physical module layout

The three-layer rule above is about *where new math/bridge/glue lives*. The
physical `VeriTile/` tree also carries the semantic, correctness, and
float infrastructure. Current directory map:

```text
VeriTile/
  Torch/                   Shared Torch host API observations and bindings.
    Tensor.lean            Metadata and dynamic argument classification.
    FP32.lean              FP32 storage, Tensor laws and logical-value bridge.
  Triton.lean               Umbrella prelude — `import VeriTile.Triton` pulls
                            the whole subset (Core + Semantics + Memory +
                            KernelLemmas + Correctness + Float + DSL + Math +
                            Launch + Concurrency). Benchmark and showcase modules
                            may instead use focused imports, especially for
                            source-only entries.
  Triton/
    Core/                   AST: the `Kernel` / `ComputeKernel` types and the
                            `ComputeOp` bit constants (the former
                            `Triton/Compute.lean` was folded in here and deleted).
    Semantics/              Typed operational semantics: exec, step, tiled
                            indexing, masked reduction, streaming accumulator, …
    Memory/                 BlockState, tensor views, readback. Also the
                            flat-memory bridge (Flatten*) and KernelSpec/
                            — contract families behind the `⊨` headline surface.
                            KernelSpec.lean remains the compatibility import.
    DSL/                    `triton { ... }` macro front-end.
    Math/                   Pure `(Fin N → ℝ) → ...` operators (see three-layer
                            rule). Math/Erf is split: lightweight
                            `Triton.Math.Erf` (def `realErf`, used by
                            Semantics/TileOps) vs heavy `Math.RealErf` (the
                            Gaussian-integral proofs) — the split keeps the lite
                            build's Mathlib closure small.
    KernelLemmas/           Reusable bench-proof helpers (EvalHelpers,
                            LoopInvariant, Matmul, OffsetInjective, ScatterStore).
                            This directory was renamed from `Triton/Kernel/`; it
                            holds proof lemmas, NOT the `Kernel` type (that is in
                            Core/Ast).
    Correctness.lean        Top-level correctness/refinement surfaces:
                            `Kernel.Correct_without_Rounding`, `ComputeCorrect.*`,
                            `ComputeRefine.*`, `WriteMap`, `OutputReadable`.
                            (Moved out of Float/; was
                            `VeriTile.Triton.Float.Correctness`.)
    Float/                  Floating-dtype machinery only: dtype erasure
                            (Erasure, StateErasure) + the rounding model
                            (RoundingModel, EvalOpR, StepR, Refine, Pipeline).
                            The rounding surfaces `Realizes`/`Refines`/
                            `RefinesAt` live in `Float/Refine.lean`.
      Rounded/              The rounded-real semantics of floating-point
                            equivalence: values are extended reals, every
                            primitive is its exact function followed by one
                            rounding, and a rule table is a set of
                            hypotheses about the rounding. `Core` (values,
                            `Rounding`, instruction kinds, `AdmitsTable`),
                            `Pair` (`Pair.Equivalent`, `Pair.Inequivalent`),
                            `Roundings` (the exact rounding admits the
                            table), `KernelPair` (the public `p ≡[M, R] q`),
                            `KernelRun` (proving it for a pair of
                            kernels, at every program id).
                            The single-kernel rounding surface `Realizes`
                            lives in `Float/Refine.lean`.
    Launch/                 Grid-launch composition: GridWriteFootprint,
                            GridFrames, mergeFrames, GridWritesDisjoint.
    Concurrency/            Grid-wide atomic-add correctness.
```

### Kernel contract families

`Memory/KernelSpec.lean` imports the full contract surface. Focused clients can
instead import a module under `VeriTile.Triton.Memory.KernelSpec`:

| Modules | Responsibility |
| --- | --- |
| `Base` | Shared rounding bridge and scratch-buffer vocabulary |
| `Basic`, `Masked`, `MaskedND`, `BooleanMasked` | Fixed-window and masked IO signatures |
| `Metadata`, `Scatter`, `Gather`, `Grouped` | Metadata-dependent, indirect, and grouped IO |
| `Stream`, `StreamEmit`, `StreamAttention`, `StreamAttentionMetadata` | Streaming reads, emitted writes, and attention contracts |
| `TileIndex` | Shared tile-enumeration bridges |
| `Tile`, `TileND`, `TileMetadata`, `TileGather` | Tile-indexed footprints and their metadata/gather variants |

Each family retains its public `VeriTile.Triton` namespaces and scoped notation.
Its private adapters stay next to the contracts they assemble. The families
depend on `Base`; tile families additionally share `TileIndex`. Adding one
family must not require importing the compatibility module back into it.

### DSL expansion

The modules under `VeriTile/Triton/DSL/Expansion` turn the statements of a
kernel body into the core language:

| Modules | Responsibility |
| --- | --- |
| `Expression` | One expression. The match over the expression forms is a chain of functions, `expandExprCore`, `expandFloatFunction`, …, `expandTensorConstructor`; each hands a form that it does not know to the next |
| `Annotation` | Rewrites before a statement is expanded: storage types of loads, tuples, tensor descriptors |
| `Statement/Site` | `StatementSite`: a statement with what is known at its place, and the helpers that every kind of statement uses |
| `Statement/Assignment`, `Statement/Memory`, `Statement/Check`, `Statement/ControlFlow` | One kind of statement each. The functions form a chain in the order of `expandStmt` |
| `Statement/Sequence` | `expandStmt`, and `expandStmts` for a list of statements |
| `Main` | The elaborator of `lowered_triton` |

Lean compiles one long match much more slowly than several short ones: when
`expandExprCore` and `expandStmt` were one function each, they took 15 and 11
minutes to compile; now each takes about half a minute.
Add a form to the function of its kind, and start a new function when one
grows past a few hundred lines. A form must stand before every form whose
pattern also matches it, in the same function or an earlier one of the chain.

### DSL dtype resolution

`DSL/Expansion/DType.lean` resolves constructor dtype names and cast targets
from syntax. Both `tl.full` and `tl.zeros` use the same exact-name decoder;
`tl.int1` and `tl.int16` are distinct entries. An identifier merely containing
`OUT_DTYPE`, `dtype`, or `element_ty` does not declare a dtype. Attribute casts
inspect their target separately from the expression being cast.

`tests/lean/DTypeResolution.lean` covers accepted spellings, rejected lookalikes,
constructor keyword order, and preservation of the fp32 compute projection.

### DSL typing rules

`DSL/Types.lean` holds the types of Triton 3.7.1 and its typing rules as pure
functions: promotion, conversions, pointer offsets, memory operations,
reductions, ranges, conditions, and the types of names after a branch or loop.
Each rule names its place in the Triton source, and each error names the types
of the operands. `DSL/PythonNumber.lean` and `DSL/PythonFloat.lean` compute with
the numbers that Triton knows while it compiles. The walk below applies the rules to
a kernel. The expansion itself reads only the one for the mask of an atomic
(`Types.atomicMask`, called by `checkAtomicMask` in
`DSL/Expansion/Statement/Sequence.lean`).

The value of a named constant and the dtype of a dtype parameter are not known.
A rule never assumes one: it asks (`DSL/NamedConstant.lean`), and its result
(`Cases`) has an answer for each case. For example, `tl.cast(K, tl.int64,
bitcast=True)` is an error if `K` fits 32 bits and compiles if it needs 64.
`Cases.cases` lists the cases of one rule, each with the facts that it needs, and
says that Triton rejects an operation only if every case is rejected. A caller
cannot take the result without its conditions.

Triton does not look at every part of a kernel, for example at an operand after
a deciding constant. `boolOp`, `branch`, `conditional`, `staticFor` and
`statements` therefore take a function that types an operand and call it only
where Triton looks. They pass the types of the names to every arm and every loop
body, so an arm never starts from what another arm left.

The types of a whole kernel are not listed case by case. `DSL/Typing/Family.lean`
has the table of a value over the named constants, an ordered decision diagram: the
questions stand in one order, equal parts are there once, and a question that does
not matter is left out. All comparisons of one integer constant are one question, with
an answer for each interval between the numbers it is compared with, so a chain
`n == 0`, `n == 1`, … takes one node. `DSL/Typing/State.lean` holds such a table for
each name.
After an `if` on a named constant it joins the two arms name by name, so the rest of
the kernel is visited once, and forty independent conditions do not make 2^40 visits.
An error is a part of the state, in a table for its place, and a kernel is rejected if
every case has one. Only the tables that ask about the same constants are put together.

What bounds the time:

- An operation on two values takes at most the product of the sizes of their tables.
  A table grows with the number of different types, not with the number of constants.
- A Python number with more than 64 values, such as a sum of twenty conditional
  numbers, counts as a constant of its own.
- `tl.static_range` with an unknown count is visited until the types repeat: about three
  visits, and at most 64. `x, y = y, x` repeats after two, and the table then asks
  whether the count is odd. A known count is visited up to that point too. So loops
  around each other multiply by two or three for each level, and by the count if a
  known count is small and the body reads the index or changes a type each time.
- The value of a Lean constant is read with a small part of the usual limits. A value
  that takes longer, such as `(List.range 200).length`, counts as not known.
- A `range` or `while` loop is visited twice at least, for a value that a later
  iteration reads.

A result may depend on an operation that the backend does not have. Triton removes an
operation whose result reaches no effect: a write to memory, an atomic, a volatile
load, `tl.device_print`, `tl.assume`, or a condition or bound that decides whether one
of them runs. So the value carries this limit (`Trace`) through operations, names,
joins and loops, and `TypeState.perform` makes it an error at the effect.

`DSL/Typing/View.lean` says what an expression or a statement means, with one
constructor for each meaning and not for each spelling. It covers every form of
the grammar, also the forms that only the passes in front of the expansion write.

`DSL/Typing/Walk.lean` goes through a kernel with these parts: `typeExpr` gives the
type of an expression by the rule for its view, and `visit` the state after a
statement. `DSL/Typing/Check.lean` reads the types of the names of the Lean context
and throws the error at its place. `Expansion/Main.lean` calls it before the
expansion, for `triton` and for every call form, so a kernel that Triton rejects for
all values of its constants is rejected there and nowhere else. Where Triton rejects
the kernel for some values only, the kernel begins with a `tl.__required`, whose test holds for the other
values. The test comes from `check` (`Checked/`, see below). `DSL/Typing/Required.lean` finds that a
kernel needs one, and a second walk with these cases finds the arms and loops that no other case visits;
they are left out. It also writes a condition from the cases of the walk, for the kernels that `check` does not
answer: `tl.__required_unchecked("reason", …)`, which gives the same statement under the name
`conditionNotFromCheck "reason"`. If such a case is a
question about the index of a loop, the statement stands in a loop with the same range.
`DSL/Typing/LastIndex.lean` follows what the index of a `tl.static_range` loop is after the loop: a
number, a tensor, or one of them for some constants and the other for the rest. It writes the number in the
place of the reads and a constexpr `if` where the two cases differ, and gives the index of the
loop another name if the register of the name is needed for something else. It throws where it does not know
the value. A kernel in which a loop reuses the index name of a loop around it does not come to it.
`markReusedIndices` in `DSL/SourceBinding.lean` finds this in the source, before a loop is written out, if one of the two is
a `tl.static_range` loop, and puts the statement `tl.__python_indices` first. For a kernel with this mark, and for no other,
`DSL/Typing/PythonNames.lean` takes the place of `LastIndex.lean`: it gives each index name a register for its Python integer
(`tl.__python`), so the execution says what the name holds, and it works out only whether the name is a number, a tensor or
nothing at each place. A
rule asks about a zero divisor with `Role.divides`: the walk counts the error only for
the condition of a kernel that has one for another reason (`Fact.allAnswers`). This is
the one way to say that a kernel has no value for some constants: a check in the expansion
rejects only what fails for all of them. Every other kernel stays as it is.
Shapes are not a part of the walk: it asks only that a length or an axis is known while
Triton compiles, and the expansion checks the numbers. A pointer without an element type is an error of the walk where
Triton reads it in every case, and `requirePointerTypes` finds the others.
The walk sees the text before the passes that drop something from it: the tests for
`None` (`PythonForms.lower`), an annotation `K: tl.constexpr = …`, of which
`tl.evaluated …` stays, and a number for an argument that a helper function does not
read (`JitArguments.place`).
The expansion knows these types too. Its environment `Env` (`DSL/Typing.lean`) has the bindings with the notes about
them (`Note`), a field for each fact about the whole kernel, and `types`, the place in the walk
(`DSL/Typing/Position.lean`). Only `visit` changes that place: `expandStmts` takes it over each statement that it
expands, and into the arms and the loop body of the statement with the starts that `visit` notes for them. So
`Env.typeOf env e` gives what the check found, one type for each case. Where the walk has no
answer, for example for a form that a pass wrote and `View` does not know, it gives the reason.
Nothing is computed before somebody asks. The expansion still finds most types itself (`integerTypeIn`,
`floatingType?`, `EOut.computeDType?`). The option `triton.typeReport` compares them with the walk: it
appends a line for each difference to the file that it names (`DSL/Typing/Report.lean`), and
changes no kernel.
`tests/lean/TypingPosition.lean` tests both.
`tests/lean/TypingWalk.lean` tests the walk.
`tests/lean/TypingRequired.lean` tests the condition of the kernels that fail for some values.
`tests/lean/ReusedIndexNames.lean` tests the registers of reused index names.
`tests/lean/TypingFamily.lean` tests the tables and states.
`tests/lean/TypingView.lean` builds an example of every parser of `tritonExpr` and
`tritonStmt` and fails if one has no view. A new parser in the form of a call needs
at most a line in the table `View.functions`.

An error has one of three kinds: Triton rejects the kernel; Triton compiles it
only where its optimizer removes the operation; or it is a limit of the DSL,
which says nothing about Triton. An error that arises for some constants only
says for which.

`tests/lean/TypingRules.lean` compares every rule with Triton's own answers in
`tests/lean/TypingRulesData.lean`. In an environment with Triton 3.7.1,
`python scripts/dsl/typing_table.py --write` rewrites that file and `--check`
verifies it. It needs no GPU. `tests/lean/TypingRulesNamed.lean` puts named
constants into the rules: for each of many values, the case that the value selects
must give what the rule gives for the value itself.

#### The check of a kernel for given constants

`Checked/` has the same rules on a kernel that is data, for constants with a value. `Checked/Kernel.lean`
has the kernel as data (`Kernel`) and `check mode kernel constants`, which runs the
rules of `DSL/Types` as Triton does, one statement after the other. `Accepts` says that it finds no
error in the types that Triton computes. `Lowers` says so for the lowered kernel, where a name of
a constexpr has one type for all values. `check` computes no doubles and sees no shapes, so neither says that Triton
compiles the kernel.

- `Checked/Env.lean` has the values of the constants and the answers to the questions of the rules;
  `Checked/Program.lean` how a run goes through statements and loops.
- `Checked/Table.lean` runs the same program for all values, with a table for each result. `Checked/Form.lean`
  reads off a formula, and `Checked/Sound.lean` proves that both agree with `check` for every
  value. `Checked/Short.lean` has the formula in short (`condition`, `accepts_iff`).
- `Checked/Read.lean` makes the data from the syntax of a kernel, `Checked/Quote.lean` a Lean term of it.
- `typed_kernel foo …` (`Checked/Command.lean`) defines a kernel and its data `foo.typed`, and the tactics
  in `Checked/Tactic.lean` prove `Accepts foo.typed … ↔ P`. No kernel needs them today: only the tests use
  them, to compare a condition that a person wrote with `check`. They stay for statements that name `check`
  themselves.

`DSL/Typing/Condition.lean` makes the condition of a kernel. It reads the formula of the data, writes it
with the operations of Lean (`n < 6 ∧ b = false`) and proves
`formula ↔ Accepts data constants ∧ Lowers data constants`. The proof is a theorem of its own in the
environment. If an elaborator that tries a kernel in vain takes this theorem away, the proof stands in
the kernel itself. The test of the kernel is `typesAccepted P` (`DSL/Typing/Accepted.lean`): it is `decide P`, and
it carries `check` and the proof, so no short condition is assumed. There are four results:

| Result | Kernel |
|---|---|
| The formula is `True`, proved | no condition |
| It is `False`, proved | the DSL rejects the kernel |
| There is a formula | the condition is the formula, proved |
| The table does not settle, for example with three names that change places in nested loops or with a name that gets its first value under `if q == 5:` for the index `q` of a static loop, or a name depends on more than 216 cases (a chain of casts to four dtype parameters) | the condition is `check` itself |

In the last case the condition is right too, but it is long, and `decide +kernel` decides it only for given constants.

`check` has no answer where a test needs the value of a double computed from constants (`n * 0.5 > 1.5`), where a
number that Triton computes divides by a constant (`range(n // m)`; `n // 2` is no such case), or where a part
of the kernel has no data. Then the condition is the marked one of the walk, and the mark has the reason. Where the
condition would be `check` itself, `runsWithoutAnswer` looks for such a place in every run of `check`, because its answer
there is no error of Triton. It may name a place that no run reaches; the condition is marked then too. The same happens if
Lean does not accept the proof; `set_option trace.triton.condition true` shows the message then.

A kernel comes here only if the walk finds an error for some values. The walk does not see each of them, so
the first row can occur too. A kernel in which the walk finds no error has no trace of the check in its term. `tests/lean/CheckedKernels.lean`, `CheckedExamples.lean` and `CheckedCondition.lean` test this part.

### Dependency direction

`Concurrency/Atomic` depends on `Launch.Composition` (it reuses
GridWriteFootprint / GridFrames / GridWritesDisjoint), and `Launch` never
imports `Concurrency` — so the edge is one-way, no cycle. Place
**Concurrency/Atomic *above* Launch** in any layer diagram: grid-wide
atomic-add correctness is an application layer built on top of grid-launch, not
below it.

## See also

- [`ProofConventions.md`](/VeriTile/proofs/proof-conventions/) — proof-tactic conventions,
  including the `erw` carrier-bridge fallback.
- [`CorrectnessSurfaces.md`](/VeriTile/proofs/correctness-surfaces/) — the user-facing
  theorem surfaces (`Realizes`, `Refines`, `WriteMap`, `OutputReadable`).
