---
title: "Trust Audit — how to use"
---

Machine-checkable gates that prove a theorem has no hidden `sorry`, no smuggled
axiom, and no self-referential spec. A theorem's soundness depends only on its
*statement* and its *axiom footprint* — never on the lemmas its proof uses — and
these commands check exactly that.

## Run the gates

```bash
# Install bubblewrap on Linux, then set up the pinned Lake comparator.
scripts/setup-comparator.sh /tmp/veritile-proof-tools
export PATH="/tmp/veritile-proof-tools/bin:$PATH"

# comparator replay of all proven LIBRARY manifest targets
python3 scripts/check_comparator.py --library

# audit a core worked example, including retained helper theorem dependencies
python3 scripts/check_comparator.py --file bench/examples/VectorAdd/TritonCorrect.lean --trust
```

Core PR/main CI builds the library and source/Real/FP pairs for VectorAdd,
RowWiseSum and LogExp. Nightly at 03:00 Asia/Singapore (19:00 UTC), and on manual
dispatch, it runs the full library artifact checker. The library comparator
selects proven manifest rows under `VeriTile/` and their recursive theorem
dependencies; it does not inventory every unused library theorem.

In a **VeriTileBench checkout**, run:

```bash
# build and audit all retained corpus modules
bash scripts/bench/audit_trust.sh --final-inventory
# source inventories, imported interfaces, complete build and proof audits
bash scripts/bench/audit_tritonbench_g.sh
```

Its PR/main gates check source/smoke and public entries. Daily at 04:00
Asia/Singapore (20:00 UTC), and on manual dispatch with `full_audit=true`, it
also builds all 334 imported challenge interfaces and builds/replays every
retained corpus module, including helper theorems, in 64 shards. The final
gate requires every selected shard to pass; one shard or a global-only result
does not establish full corpus acceptance. Before merging proof changes, run
the complete applicable checks locally. See the
[CI stage commands](https://github.com/VeriInfra-Lab/VeriTile/blob/main/scripts/README.md#shared-comparator-gate).

Independent mathematical reference modules can use `@[standalone_spec]` without a kernel in scope. The audit still rejects any reachable kernel dependency, including one outside the selected source modules. Core-only Lean `module` helpers retain their module headers and private imports; their complete theorem dependencies are checked against the standard axiom base and replayed by the official comparator.

Each exits `0` only after every selected file reports a result and all checks
pass. Invalid concurrency, a launcher failure, and missing/duplicate results
are gate failures too. An `#axiomsClean` rejection on a `proven` theorem means
an unapproved axiom reached the proof; an infrastructure failure is reported
separately and does not establish a bad proof.

All three entrypoints require the official comparator. Library targets come
from the proven `VeriTile/` manifest rows and their theorem dependencies;
standalone files export all retained theorem
declarations, including private and macro-generated ones. Comparator checks
their axiom dependencies and replays the proofs in Lean's kernel. Routine
audits use a frozen current-source snapshot, not an old Git specification;
`scripts/prove.sh` additionally compares an agent's edits against the pre-agent
task. Definition-only fixtures explicitly report zero original theorem targets.
See [setup, scope, and recorded evidence](https://github.com/VeriInfra-Lab/VeriTile/blob/main/scripts/README.md#shared-comparator-gate).

The bench audit appends `#auditModuleAxioms` and `#auditModuleSpecs`.
`specification` registers its theorem in Lean's environment; the axiom gate
checks every registered headline and legacy `*_correct` / `*_output_summary`
theorem, including multiline, private, and Unicode declarations. Exact names
from the library manifest supplement this inventory. Each file reports its
actual headline count; zero means no headline axiom checks were performed.

Lean discovers compute kernels
from their elaborated result types (including multiline and parameterized
definitions), and checks every `*Spec` definition against them. Use
`@[kernel_spec]` to register independent mathematical specs with other names.
Use `@[kernel_denotation]` on execution denotations, including declarations
written with `denotation`; these are inventoried separately because they
intentionally depend on the kernel. Do not use that attribute to exempt a
mathematical correctness target. The per-file inventory reports kernel, spec,
and denotation counts; zero independent specs means no independence check was
performed for that file. Discovered specs without any kernel are an error.

For a split example, the external audit uses
`#auditModuleSpecs from [bench.examples.ExampleName.Kernels]` to include kernels
from the explicitly imported source module. It still checks only the current
file's specifications, against both local and shared kernels.

## Audit one theorem yourself

`import VeriTile.Meta.StatementAudit`, then:

```lean
#axiomsClean my_theorem
-- ✓ my_theorem: axiom footprint ⊆ standard base
```

The commands:

| Command | Checks |
|---|---|
| `#axiomsClean T` | footprint ⊆ `{propext, Classical.choice, Quot.sound}` — the main gate |
| `#auditModuleAxioms` | discover registered headlines and legacy theorem suffixes in Lean; check their axiom footprints |
| `#stmtSurfaceSubset T ⊆ [a, b, …]` | `T`'s statement mentions no project constant outside the list |
| `#specNonCircular s avoiding [k, …]` | spec `s`'s definition never references a kernel `k` |
| `#auditStmt T` | inspection — lists the project constants in `T`'s statement |
| `#print_spec T` | inspection — public kind, assumptions, transitive primitive/rule dependencies, model fields, numerical configuration/evidence, and axioms |
| `#print_spec T full` | the same report plus all reached project declarations and trusted-library boundaries |
| `#auditModuleSpecs` | discover current-module kernels/specs in Lean, check transitive independence, and report coverage |

## Add a self-audit to a file

Put the checks at the end of the file (see
[`bench/examples/FusedSwiglu/TritonCorrect.lean`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/bench/examples/FusedSwiglu/TritonCorrect.lean)
for a public entry that ends with `#auditModuleAxioms`). They run at compile time, so the file stops compiling if
any gate is violated:

```lean
#axiomsClean my_main_theorem
#stmtSurfaceSubset my_main_theorem ⊆ [my_kernel, InputLoadedAt, ComputeRefine.Refines_without_Rounding]
#specNonCircular my_spec avoiding [my_kernel]
```

## Where things live

- Commands: [`VeriTile/Meta/StatementAudit.lean`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Meta/StatementAudit.lean).
- Library driver (generated): [`VeriTile/Meta/TrustReport.lean`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/VeriTile/Meta/TrustReport.lean)
  — regenerate from the manifest with `python3 scripts/gen_trust_report.py`.
- Standalone trust driver: [`scripts/bench/audit_trust.sh`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/scripts/bench/audit_trust.sh);
  corpus selection and batch orchestration live in VeriTileBench.
- Shared comparator driver: [`scripts/check_comparator.py`](https://github.com/VeriInfra-Lab/VeriTile/blob/main/scripts/check_comparator.py).

`TrustReport` lives in the `VeriTileFull` lakefile lib (it audits `ApproxGeLU`,
which pulls the heavy analysis chain), so a routine lite `lake build` stays fast.
Besides the manifest rows it audits the ApproxGeLU theorems listed in
`SUPPLEMENTARY` in `scripts/gen_trust_report.py`, and it checks which of them
state the GeLU remainder hypothesis (see [GeLU remainder hypothesis](#gelu-remainder-hypothesis)).

## Audit boundary

`#print_spec` follows elaborated declaration types **and** proof/definition
bodies through project helpers. Raw structure projections are included, so a
model law such as `RoundingModel.round_idem` cannot vanish just because Lean
represents its use as `Expr.proj`. Top-level parameters/hypotheses and reachable
proposition-valued structure/class fields are reported separately from axioms:
`#print axioms` alone does not list a theorem's explicit assumptions.

The dependency report is conservative and syntactic. A reachable generic
evaluator can mention operations on unexecuted branches. Declared hypotheses
may be unused. Tagged rules/primitives come from the elaborated dependency
graph, not a manually supplied per-theorem list; the tags identify categories,
not semantic validity. Untagged project declarations are available in `full`
output. It stops at trusted library declarations, whose names are also listed
in `full` output; it does not claim a minimal proof slice or a GPU trace.

For `original ≡[M, R] candidate`, and for `lhs ≡[R] rhs` between scalar terms or
program syntax (`Spec.FloatingPoint`), both in the `VeriTile.Spec` scope,
the report expands the rule model `R`, showing both implementations and the declared
atom table, including each atom's configuration, NOT_RUN status and missing
artifacts (symbolic fields remain symbolic). The table is a conservative scope,
not an exact used-atom trace. `AcceptedAtom`, `AcceptedAssumptions` and their
`EvidenceValidated` premises remain obligations. Evidence is attached to each
atom; the public theorem is a derivation, not a whole-kernel gate receipt. This
command does not run two-gates, import trusted receipts, infer population
guarantees, or convert a conditional theorem into an unconditional result.
Nonstandard transitive axioms are explicitly reported; `#axiomsClean` remains
the failing gate. The standard-base whitelist is unchanged.

The statement surface excludes declarations originating in the trusted `Init`,
`Std`, `Lean`, and `Mathlib` modules. Origin comes from Lean's environment,
not from a declaration's name: project definitions named `Nat.wrapper`,
`Real.wrapper`, or `instSomething` are still audited, including after import.
Spec traversal stops at those trusted dependencies; it follows project aliases.

`#axiomsClean` checks transitive axiom dependencies. The statement and spec
checks constrain referenced constants; they do not replace reviewing whether
a specification expresses the intended behavior under appropriate assumptions.
The project axiom whitelist used by `scripts/check-artifact.sh` is a separate
check: it builds every module under `VeriTile/` and enumerates actual axiom
declarations from Lean's environment, including private and macro-generated
declarations. Comments, strings, and source formatting do not affect discovery.
A whitelisted axiom is not thereby allowed in a theorem checked by `#axiomsClean`.

### GeLU remainder hypothesis

The project declares no axioms, so the whitelist is empty. The Taylor-20
remainder bound for the approximate-GeLU error on `[0.83, 3.8]` is the
proposition `VeriTile.Math.GeluTaylor20Remainder`. It is not proved in Lean.
Theorems that use it take `(hrem : GeluTaylor20Remainder)` as an explicit
hypothesis, which the caller must supply. All four results below compare real
functions; none of them concerns floating-point execution error.

1. **The kernel computes the approximate-GeLU formula.** Proved without the
   hypothesis: `approx_gelu_kernel_correct`, `approx_gelu_kernel_correct_exec_view`
   and `approx_gelu_kernel_correct_view`.
2. **The Taylor polynomial is bounded by `5e-4` on `[0.83, 3.8]`.** Proved
   without the hypothesis: `geluError_mid_taylor20_bound`. The other pieces of
   the global bound are proved too: `approx_gelu_error_bound_083` for
   `|x| ≤ 0.83`, `approx_gelu_error_bound_tail_19_5` for `|x| ≥ 3.8`, and the
   linear bound `approx_gelu_kernel_approximates_linearly`.
3. **The Taylor remainder is at most `1e-5` on `[0.83, 3.8]`.** This is
   `GeluTaylor20Remainder`, an explicit mathematical hypothesis.
4. **The global `1e-3` error bound holds for every real input, given the
   hypothesis.** `geluError_mid_taylor20_cert_standalone`,
   `geluError_mid_taylor20_cert`, `approx_gelu_error_bound_midrange_taylor20`,
   `approx_gelu_error_bound_medium_taylor20`, `approx_gelu_error_bound_medium`,
   `approx_gelu_error_bound_large`, `approx_gelu_error_bound` and
   `approx_gelu_kernel_approximates_exact` take `hrem`.

`VeriTile/Meta/TrustReport.lean` runs `#axiomsClean` on all of these theorems
and checks that the theorems in item 4 state `GeluTaylor20Remainder` while those
in items 1 and 2 do not. Numerical samples are checkpoint evidence for the
hypothesis only. In particular, extrema of the polynomial need not be extrema of
the residual, so checking those points cannot certify the whole interval, and no
checked interval certificate for the residual is included. The
[research note](/VeriTile/proofs/approx-gelu-phi-strategy/) describes possible ways to prove it.
