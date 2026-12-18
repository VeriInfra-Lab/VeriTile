/-
VeriTile.Math.GeluTaylor20Cert

Standalone target for the midrange approximate-GeLU Taylor-20 certificate.

Two halves:
  * `geluError_mid_taylor20_bound` — `|polynomial| ≤ 5e-4` on `[83/100, 19/5]`.
    Proven internally via case-split + `nlinarith` in `GeluTaylor20PolyBound`
    (driver) plus `GeluTaylor20PolyLowerCases` / `GeluTaylor20PolyUpperCases`
    (4 cases, ~500K–700K heartbeats each).
  * `GeluTaylor20Remainder` — the proposition `|geluError − polynomial| ≤ 1e-5`
    on the same interval. It is not proved here and is not an axiom: theorems
    that need it take it as an explicit hypothesis (see its docstring).

`geluError_mid_taylor20_cert_standalone` packages the remainder hypothesis
and the proved polynomial bound into the shape consumed by
`Examples.ApproxGeLU`. Both are statements about real functions; floating-point
execution error is not involved. This file intentionally avoids
importing `VeriTile.Examples.ApproxGeLU` so the math content stays
self-contained; `approxGeLUScalarForCert` mirrors the kernel-side
`approxGeLUScalar` and must be kept in sync if the kernel formula changes.
-/

import Mathlib.Analysis.SpecialFunctions.Sigmoid
import VeriTile.Math.GeluTaylor20PolyDef
import VeriTile.Math.GeluTaylor20PolyBound
import VeriTile.Math.RealErf

namespace VeriTile.Math

/-- Exact mathematical GeLU scalar function. -/
noncomputable def exactGeLUScalarForCert (x : ℝ) : ℝ :=
  (1 / 2) * x * (1 + realErf (x / Real.sqrt 2))

/-- Tanh-style approximate GeLU scalar function used by the Triton kernel.

Mirror of `approxGeLUScalar` in `Examples.ApproxGeLU`. `tanh` is represented
as `2 * sigmoid (2u) - 1`, matching the embedded kernel expression. Keep this
in sync if the kernel-side formula or its constants change.
-/
noncomputable def approxGeLUScalarForCert (x : ℝ) : ℝ :=
  let x3 := x * x * x
  let c : ℝ := 7978845608028654 / 10000000000000000
  let k : ℝ := 44715 / 1000000
  let u := c * (x + k * x3)
  (1 / 2) * x * (1 + (2 * Real.sigmoid (2 * u) - 1))

/-- Approximate-GeLU minus exact-GeLU error function. -/
noncomputable def geluErrorForCert (x : ℝ) : ℝ :=
  approxGeLUScalarForCert x - exactGeLUScalarForCert x

/-- Taylor-20 approximation remainder bound, as a proposition.

On `[83/100, 19/5]`, the degree-20 Taylor expansion of `geluErrorForCert`
at `463/200` matches `geluErrorForCert` within `1e-5`. This is a statement
about real functions. It is not proved in Lean: proving it would require
either (a) a Lagrange remainder with an explicit 21st-derivative bound for the
sigmoid / erf composition, or (b) interval arithmetic over a micro-partition
of the domain. Theorems that use it take `(hrem : GeluTaylor20Remainder)` as
an explicit hypothesis supplied by the caller. Numerical samples, including
samples at the polynomial's extrema, are only checkpoint evidence: those
points need not maximize the residual, and no checked interval certificate is
supplied here. -/
def GeluTaylor20Remainder : Prop :=
  ∀ x ∈ Set.Icc (83 / 100 : ℝ) (19 / 5),
    |geluErrorForCert x - geluError_mid_taylor20_forCert x| ≤ 1 / 100000

/-- Math-side counterpart of `Examples.ApproxGeLU.geluError_mid_taylor20_cert`.

Conjoins the remainder hypothesis `hrem` (Taylor remainder, assumed by the
caller) with `geluError_mid_taylor20_bound` (proved — polynomial bound).
Together: on `[83/100, 19/5]`, the Taylor-20 polynomial approximates the GeLU
error within `1e-5`, and the polynomial itself is bounded by `5e-4`. -/
theorem geluError_mid_taylor20_cert_standalone (hrem : GeluTaylor20Remainder) :
    ∀ x ∈ Set.Icc (83 / 100 : ℝ) (19 / 5),
      |geluErrorForCert x - geluError_mid_taylor20_forCert x| ≤ 1 / 100000 ∧
      |geluError_mid_taylor20_forCert x| ≤ 50 / 100000 := by
  intro x hx
  exact ⟨hrem x hx, geluError_mid_taylor20_bound x hx⟩

end VeriTile.Math
