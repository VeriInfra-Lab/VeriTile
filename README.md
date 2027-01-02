# VeriTile

📖 **Docs site:** [veriinfra-lab.github.io/VeriTile/](https://veriinfra-lab.github.io/VeriTile/) (bench cookbook, status, architecture). Run locally: `./site/scripts/dev.sh`.

VeriTile embeds a typed Triton-style kernel DSL in Lean 4 and proves
correctness or refinement of those kernels against mathematical
specifications or against each other. The implementation embeds the kernel
language with `triton { ... }` syntax, defines an operational semantics over
typed `Op : TileDType → TileShape → Type` terms, and exposes
`ComputeCorrect` / `ComputeRefine` theorem surfaces for end users.

Algorithmic proofs run over the erased `.real` (mathematical) channel; the
optional `GapPolicy` records — but does not internally prove — the
compute-to-algorithm gap (IEEE-754 / PTX / TMA / concurrency), which stays
externally checked. See [Triton subset and gaps](documents/TritonSubset.md).

## What VeriTile Does

- **DSL**: typed Triton subset with `triton { ... }` macro, ND tile shapes,
  reductions, masks (`mask=`/`other=`), block-pointer ops, and bare
  `if`/`for` control flow.
- **Theorem surfaces**: `ComputeCorrect.Realizes_without_Rounding` for *one kernel vs a math
  specification*, `ComputeRefine.Refines_without_Rounding` for *one kernel refining another*
  under exact semantics (writes-equality: the two final memories agree at every cell outside the
  declared scratch regions). Both project through `toAlgorithm?` and run on
  `Kernel.Correct_without_Rounding` / `Kernel.Refine` underneath.
- **Public specifications**: correctness is `io ⊨[M] formula`: the real-valued result with Triton's integers
  and memory safety;
  implementation equivalence uses `original ≡[M, R] candidate` (`open scoped VeriTile.Spec`).
  Two-gates admits atomic rewrite assumptions; Lean checks their composition.
  The [current experiment guide](experiments/floating_point/README.md) uses fixed
  total sample budgets, a shared sample bank and independent CPU replay:
  `python3 scripts/check_two_gates.py check` shows the effective plan.
  `R` bundles the rule table and admissions; experiment bookkeeping stays there.
  `#print_fp_assumptions name` lists only the rules a proof uses, for
  `original ≡[M, R] candidate` and for a derivation `lhs ≡[R] rhs`;
  `#print_spec` lists the whole rule table. The GPU runner and report exporters are available. The
  TritonBench vector-add example has separate [correctness](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/bench/examples/TritonBenchVectorAddition/RealCorrect.lean)
  and [FP equivalence](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/bench/examples/TritonBenchVectorAddition/FPEquiv.lean) specifications.
  See [specification meanings](documents/CorrectnessSurfaces.md#public-specification-meanings).
- **Narrow-float / rounding-model layer** (#1): an abstract `RoundingModel`
  (`round : FloatDType → ℝ → ℝ`, fields `round_real` (real-channel identity) and `round_idem` (idempotence)) threads a
  black-box rounding function through the semantics (`evalOpR` / `stepStmtR` /
  `execR`). `ComputeRefine.Realizes` (single kernel vs an R-annotated spec)
  runs under a `RoundingModel R`; the exact-ℝ idealization is the qualified
  `*_without_Rounding` name, which the bridge `Realizes.toRealizes_without_Rounding`
  degenerates out to (as `ComputeCorrect.Realizes_without_Rounding`) at the
  trivial model. Kernel-pair equivalence is never stated under a `RoundingModel`:
  every example proves it in `FPEquiv.lean` as `original ≡[M, R] candidate` over
  the `VeriTile.Spec` rule table, for example the fused-vs-unfused
  [SwiGLU FP equivalence](bench/examples/FusedSwiglu/FPEquiv.lean).
- **Worked examples and benchmarks**: this repository retains 18 worked-example
  groups, including the small core regression set. [VeriTileBench](https://github.com/VeriInfra-Lab/VeriTileBench)
  owns the 184 selected repaired TritonBench-G tasks, the 334 imported challenge
  interfaces, and a 19-group example collection that also includes
  TritonBenchVectorAddition. Its source inventories and proof receipts are
  separate from the core library's checks. See the
  [example index](bench/examples/README.md) and
  [benchmark validation guide](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/documents/bench/current_source_acceptance.md).
- **CI gates**: [core.yml](.github/workflows/core.yml) builds the library, the
  `CoreRegressions` parser/type regressions, and the Real/FP entries for
  VectorAdd, RowWiseSum and LogExp on pull requests and main pushes that change
  more than documentation or the website. Every regression file
  (`FinalRegressions`), the full library build and the artifact audit run
  nightly at 03:00 Asia/Singapore (19:00 UTC) and on manual dispatch. The artifact
  gate independently replays the proven library-manifest targets and their
  dependencies; it does not select every unreferenced theorem in the repository.
  [Targeted comparator tests](.github/workflows/proof-comparator.yml) and
  [guarded-program replay](.github/workflows/guarded-program-io.yml) have their own
  path filters. [site.yml](.github/workflows/site.yml) checks documentation and
  builds the website; main-branch push/manual runs can deploy it, while scheduled
  runs only check it. VeriTileBench's
  [separate workflow](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/.github/workflows/bench-audit.yml)
  runs its complete retained-corpus audit daily at 04:00 Asia/Singapore
  (20:00 UTC) and on manual full-audit dispatch. PRs check changed cases and affected proof dependencies; the 334 pending
  challenge interfaces have a separate workflow.
  See [verification setup and scope](scripts/README.md#shared-comparator-gate).

Pending for complete kernel verification: concrete floating-point execution
(the bf16/fp32 scalar foundation is implemented), PTX-level codegen,
detailed concurrency (atomics / async-copy serialization, beyond the
projection boundary), Python wrapper execution.

## Quick Start

### Run a checked example

Install Git and [Lean's toolchain manager (`elan`)](https://lean-lang.org/install/),
then run:

```bash
git clone https://github.com/VeriInfra-Lab/VeriTile.git
cd VeriTile
lake exe cache get
lake build bench.examples.VectorAdd.TritonCorrect bench.examples.VectorAdd.FPEquiv
lake env lean bench/examples/VectorAdd/TritonCorrect.lean
```

The repository pins the Lean and Mathlib versions. The cache command downloads
precompiled dependencies; `lake build` builds the example and its dependencies.
The last command compiles the complete vector-add example and checks its
proofs in Lean. For the additional official comparator audit, follow the
[verification setup](scripts/README.md#setup). An agent CLI is optional.

The steps below show the vector-add body and its public real-correctness
specification from the complete example.

### 1. Write a `ComputeKernel`

Kernels are region-polymorphic: memory regions arrive as `RegionName`
parameters; `tl.load` / `tl.store` use first-class pointer expressions.

```lean
import VeriTile.Triton.DSL.CallSignature
open VeriTile Triton

def callSignature : CallSignature where
  pointers := [("x_ptr", .fp32), ("y_ptr", .fp32), ("out_ptr", .fp32)]
  scalars := []
  constexpr := ["BLOCK_SIZE"]
  readPorts := ["x_ptr", "y_ptr"]
  writePorts := ["out_ptr"]

def add_kernel (x_ptr y_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) : ComputeKernel :=
  with_triton_call callSignature call_args [] in triton {
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    output = x + y
    tl.store(out_ptr + offsets, output)
  }
```

The body copies the registered [Python function](bench/examples/VectorAdd/VectorAdd.py).
Pointer types and constexpr parameters stay outside it. Reusable bodies use
`def nameSource : SourceProcedure := with_triton_params ... in triton { ... }`;
see the [source-authoring standard](AGENTS.md#kernel-源码与文件职责).

### 2. Choose a theorem surface

For new public headlines, state correctness against the mathematical formula as
`io ⊨[M] formula`, with `M : TritonConfig`; use `original ≡[M, R] candidate` in the `VeriTile.Spec` scope
for implementation equivalence using strict model certificates or explicitly admitted experimental rules. Both keep the `specification` keyword.
After importing `VeriTile.Meta.StatementAudit`, `#print_fp_assumptions name`
reports the rules used by the proof of `original ≡[M, R] candidate` or of a derivation `lhs ≡[R] rhs`;
`#print_spec name` reports the claim, premises and rule table of an `≡[M, R]` headline.

| Goal | Use |
|---|---|
| Kernel matches an independent mathematical formula | `io ⊨[M] fun ... => formula` |
| Original and candidate implementations are equivalent with Triton configuration `M`, under rules `R` | `original ≡[M, R] candidate` |

Full surface guide: [CorrectnessSurfaces.md](documents/CorrectnessSurfaces.md).

### 3. State and prove the public specification

The example's `IO.lean` binds the input/output windows. `Proofs/RealCorrect.lean`
proves the formula with mathematical integers, and `Proofs/NoOverflow.lean` proves
that no integer overflows and no access leaves its buffer. `TritonCorrect.lean`
combines the two:

```lean
import bench.examples.VectorAdd.Proofs.RealCorrect
import bench.examples.VectorAdd.Proofs.NoOverflow
open VeriTile Triton
open VeriTile.Bench.Examples.VectorAdd
open scoped VeriTile.Triton.KernelIO₂

specification add_kernel_triton (B : Nat) (M : TritonConfig) :
    addIO B ⊨[M] fun xs ys i => xs i + ys i :=
  KernelIO₂.Implements.toTriton (fun _ h => add_kernel_correctness B (add_standard h).1)
    (add_runsSafely B) M
```

The statement is about every standard launch: Triton accepts the shapes (here,
`B` is a power of two no larger than 1048576) and the integer constants, and
every window ends by 2^31. These conditions are computed from the kernel and
its windows, so they are not premises of the theorem.

The standard pattern: `ComputeKernel.computeCorrect_of_toAlgKernel rfl`
discharges the projection, then `simp` reduces `exec` to the body
recurrence; the algebraic content closes by `simp` on the spec or by
invoking a math identity from `Mathlib`. For equivalence proofs, `split_equiv`
isolates changed statements and `solve_fp` applies checked rules and discharges
their premises. See [the tactic guide](documents/EquivalenceTactics.md) for
options and guarded examples. The LLM proof wrapper
`scripts/prove.sh` automates this loop and uses the official comparator to judge
the targets selected with `--theorem` against the original task.
See [setup and usage](scripts/README.md).
The artifact and bench check scripts also require comparator proof replay;
see [the shared verification gate](scripts/README.md#shared-comparator-gate).

### 4. Register in the kernel manifest

For a shared-library theorem selected by the artifact gate, add a proven row
under `VeriTile/` to [`scripts/kernel-manifest.tsv`](scripts/kernel-manifest.tsv).
Standalone worked examples use `check_comparator.py --file ... --trust`;
benchmark selections and receipts belong to VeriTileBench. A source match or a
manifest row alone is not proof acceptance. Schema and naming conventions: [KernelManifest.md](documents/KernelManifest.md),
[TheoremSurfaces.md](documents/TheoremSurfaces.md).

See the [worked-example index](bench/examples/README.md) for the shared-source directory layout and proof scopes.

## Minimal Example

Elementwise vector add against the `addSpec xs ys i = xs i + ys i` math
spec — see [`bench/examples/VectorAdd/TritonCorrect.lean`](bench/examples/VectorAdd/TritonCorrect.lean).

## Floating-Point Equivalence Example

Vector addition with swapped operands — see
[`VectorAdd/FPEquiv.lean`](bench/examples/VectorAdd/FPEquiv.lean), alongside
[`VectorAdd/TritonCorrect.lean`](bench/examples/VectorAdd/TritonCorrect.lean). The FP proof
uses `original blockSize ≡[M, R] optimized blockSize` with the admitted
`ADD-COMMUTE` row of the scalar rule table `R`. It retains the source
precision and finite-operand domain at the rewrite site. The correctness theorem states the pointwise formula
independently. `#print_spec` prints the claim with its rule table.

Other examples, such as [LogExp](bench/examples/LogExp/FPEquiv.lean) and
[SoftmaxReciprocal](bench/examples/SoftmaxReciprocal/FPEquiv.lean), use explicitly
admitted experimental rules in `R`. The
[current rule-usage guide](documents/FPRemainingAdmissionGaps.md) distinguishes
the retained experimental catalogue and actual proof use.
The [experiment guide](experiments/floating_point/README.md) describes GPU
collection and CPU replay. Each report binds its measured sources, configuration
and acceptance scope. See the [worked proof/evidence example](experiments/floating_point/EXAMPLE.md)
and [specification coverage](documents/ExampleSpecificationMigration.md).

## Documentation Map

Task-oriented:

| Question | Doc |
|---|---|
| Which Triton constructs are supported? | [TritonSubset.md](documents/TritonSubset.md) |
| What semantic caveats affect theorem interpretation? | [SemanticCaveats.md](documents/SemanticCaveats.md) |
| Where does my new lemma / definition belong? | [CodeOrganization.md](documents/CodeOrganization.md) |
| Tactic conventions (incl. `erw` carrier-bridge) | [ProofConventions.md](documents/ProofConventions.md) |
| Which theorem surface should I use? | [CorrectnessSurfaces.md](documents/CorrectnessSurfaces.md) |
| How does dtype erasure work? | [EraseDType.md](documents/EraseDType.md) |
| How does memory safety / framing work? | [MemorySafety.md](documents/MemorySafety.md) |
| What's the GPU memory model? | [GpuMemoryModel.md](documents/GpuMemoryModel.md) |
| How are atomics / async copies modeled? | [ConcurrencySemantics.md](documents/ConcurrencySemantics.md) |
| How does the kernel manifest work? | [KernelManifest.md](documents/KernelManifest.md) |
| Naming conventions for theorem surfaces | [TheoremSurfaces.md](documents/TheoremSurfaces.md) |
| LLM proof wrapper | [scripts/README.md](scripts/README.md) |

## Repository Layout

[VeriTileBench](https://github.com/VeriInfra-Lab/VeriTileBench) hosts TritonBench-G, the
bug-detection and pretraining challenges, and their per-task validation records.
It builds against a locked VeriTile revision. Downstream checkouts that own
copies of the worked examples use the optional [library-only dependency view](library/README.md)
to avoid duplicate `bench.examples.*` module providers. The ordinary root
package retains its examples and core CI.

```text
VeriTile/
  Triton.lean              Umbrella prelude (`import VeriTile.Triton`)
  Triton/
    Core/                  AST (Kernel/ComputeKernel type, ComputeOp bits)
    Semantics/             Typed operational semantics (exec, execR)
    Memory/                BlockState, tensor views, readback
    DSL/                   `triton { ... }` front-end
    Math/                  Pure `(Fin N → ℝ) → ...` operators (+ Math/Erf)
    KernelLemmas/          Reusable bench-proof helpers (was Triton/Kernel/)
    Correctness.lean       Top-level correctness/refinement surfaces
                           (Kernel.Correct_without_Rounding, ComputeCorrect.*, ComputeRefine.*)
    Float/                 Floating-dtype machinery: dtype erasure +
                           the rounding model (RoundingModel, execR, Refine,
                           Pipeline)
    Launch/                Grid-launch composition / write footprints
    Concurrency/           Grid-wide atomic-add correctness (above Launch)
  Examples/                Worked correctness/refinement proofs
bench/examples/            Worked examples with source, Real and FP entry points
tests/lean/               Lean regressions
documents/                 Design notes, subset spec, surface guide
documents/archive/         Design notes and implementation plans
scripts/                   CI gate, kernel manifest, LLM proof wrapper
  bench/                   Source parsers and standalone trust-audit helpers
site/                      Documentation website and generated reference pages
verso/                     Slide deck / overview
```

## Verification

- `python3 scripts/check_docs.py` — tracked Markdown links and reference-copy freshness
- `lake build` — build the default `VeriTile` library target; standalone
  benchmarks/showcases and the GeLU/trust-report target are separate
- `lake build VeriTile VeriTileFull` — also build the full analysis and library trust report
- `lake build TritonBenchSpecExamples` — build the 18 worked-example groups in this
  repository, including their independent Real/FP pairs. In VeriTileBench,
  `lake build BenchmarkExamples` builds all 19 groups.
- `bash scripts/check-core-examples.sh` — check Python/Triton source correspondence and build
  `TritonCorrect` and `FPEquiv` for `VectorAdd` (addition), `RowWiseSum` (reduction order),
  and `LogExp` (guarded numerical rewriting)
- `scripts/check-artifact.sh` — `lake build` ∧ `no sorry` ∧ axiom
  whitelist ∧ kernel-manifest schema ∧ README/doc-term drift
- The VeriTile workflow runs the library and three Real/FP examples for each pull request.
  It runs the full library and comparator audit nightly and on manual dispatch.
  Run the separate benchmark audit with the release candidate pinned before tagging.

## Environment

- Lean 4 and Mathlib (both `v4.37.1`)
- Optional, for agent-assisted proof automation: [Claude Code CLI](https://docs.claude.com/en/docs/claude-code) +
  [`lean4-skills`](https://github.com/lean4-skills/lean4-skills)
- Artifact verification, benchmark audits and proof automation use Python 3 and
  `lake comparator` on Linux with bubblewrap and a systemd user service. See
  [installation instructions](scripts/README.md#setup).

## Roadmap

Long-running project. Goal: bring real Triton kernels (forward, backward,
concurrency, production layouts / autograd) into Lean's proof scope with
minimal modification. Live roadmap:
[#1](https://github.com/VeriInfra-Lab/VeriTile/issues/1). Architecture and
decision log: [PLAN.md](PLAN.md).

## Team

VeriTile is a collaboration between Zenan Li, Kaiyu Yang, Ziran Yang,
Zhaoyu Li, Mike He, and Aarti Gupta.

## License

[MIT](LICENSE) © 2026 Zenan Li.
