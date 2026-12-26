---
title: "Examples Theorem Surface Style"
---

Correctness against a formula is `io ⊨[M] formula`: real values, Triton's
integers and memory safety. `Spec.Real (io ⊨ formula)`, with mathematical
integers, is an internal lemma of its proof.
Implementation equivalence uses `original ≡[M, R] candidate`
(`open scoped VeriTile.Spec`), with `M : TritonConfig` as in `⊨[M]`:
strict model certificates and two-gates-admitted experimental assumptions
justify the numerical steps, and Lean checks their composition.
The rule model `R` holds the experiment configuration and admission records;
those records are not separate public theorem parameters.
Both use `specification`; `#print_spec` exposes the implementations and atom
records. See [CorrectnessSurfaces.md](/VeriTile/proofs/correctness-surfaces/).

Existing unwrapped/abstract-rounding headlines retain their historical meaning;
they are not automatically admitted FP rules. Exact FP facts remain internal
helper lemmas. The library vocabulary below describes legacy mathematical and
abstract-rounding reasoning, which is distinct from the new equivalence calculus.

User-facing theorem surfaces in `VeriTile/Examples/` should start from the
public compute-facing APIs. See
[`CorrectnessSurfaces.md`](/VeriTile/proofs/correctness-surfaces/) for the full user guide.

- **Worked-example and benchmark headlines** use `io ⊨[M] formula`
  for independent mathematical correctness (TritonBench-G tasks that are not
  converted yet use `Spec.Real (io ⊨ formula)`) and `original ≡[M, R] candidate` for
  FP equivalence. IO judgments retain addressing, execution and frame conditions;
  FP views retain precision, domains and experimental `R`.
  Historical `⊨[R]` uses with `RoundingModel` retain their cast/store meaning.
  TritonBench-G sources and acceptance records live in VeriTileBench. See
  [CorrectnessSurfaces.md](/VeriTile/proofs/correctness-surfaces/) and its
  [main theorem conventions](https://github.com/VeriInfra-Lab/VeriTileBench/blob/main/documents/bench/MAIN_THEOREM_CONVENTIONS.md).
- Single-kernel correctness against a mathematical or algorithmic spec uses
  `ComputeCorrect.Realizes_without_Rounding` (*a kernel realizes a spec*), `ComputeCorrect.Post`,
  or `ComputeCorrect.General`.
- Exact two-kernel rewrite refinement uses
  `ComputeRefine.Refines_without_Rounding` (*a kernel refines another* —
  writes-equality on the two final memories outside declared scratch regions),
  the pointwise `ComputeRefine.RefinesAt_without_Rounding`,
  `ComputeRefine.Post`, or `ComputeRefine.General`. Floating-point kernel
  equivalence uses only `original ≡[M, R] candidate` from `VeriTile.Spec`.
- Rounding-aware single-kernel claims use `ComputeRefine.Realizes`, whose
  expected outputs depend on `RoundingModel`. No two-kernel claim is stated
  under a `RoundingModel`. These abstract cast/store contracts do not imply
  full IEEE-754 semantics.

Projected algorithm lemmas may still mention `Kernel.Correct_without_Rounding`
or `Kernel.Refine` when they are explicitly internal bridge lemmas. Those lemmas
should not be the exported example theorem named in
`scripts/kernel-manifest.tsv`.

## Naming

- Single-kernel correctness theorem: `<name>_correct_view`
- Two-kernel refinement theorem: `<name>_refinement_view`

Execution-only helper lemmas may use an `_exec_view` suffix and can state direct
`exec` equalities. The public theorem should wrap that helper in
`ComputeCorrect.Realizes_without_Rounding` (single-kernel spec) or
`ComputeRefine.Refines_without_Rounding` (two-kernel writes-equality) when it is an output observation theorem.

Domain-specific theorem surfaces that are not ordinary single-kernel or
two-kernel example views, such as whole-grid launch facts or specialized
FlashAttention math/trace statements, may keep established descriptive names.
When a public artifact theorem is renamed to follow this style,
`scripts/kernel-manifest.tsv` must be updated in the same commit.
