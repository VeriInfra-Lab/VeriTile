#!/usr/bin/env python3
"""Regenerate VeriTile/Meta/TrustReport.lean from scripts/kernel-manifest.tsv.

The trust report is a generated driver module: it imports every library module
that defines a `proven` theorem and runs `#axiomsClean <fully-qualified thm>`
on it. If any proven library theorem's transitive proof smuggles in `sorryAx`
or a non-standard axiom, elaborating this module fails — so

    lake env lean VeriTile/Meta/TrustReport.lean   # exit 0  <=>  all clean

is a single machine-checkable trust gate over the whole library corpus.

Only LIBRARY theorems (file column under `VeriTile/`) go here; standalone
bench ports and the relocated `bench/examples/*` files are not importable and
are audited externally by `scripts/bench/audit_trust.sh`.

Usage:  python3 scripts/gen_trust_report.py   (run from repo root)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAN = ROOT / "scripts/kernel-manifest.tsv"
OUT = ROOT / "VeriTile/Meta/TrustReport.lean"


# Library theorems audited in addition to the manifest rows. The ApproxGeLU
# real-function error bounds take the Taylor-20 remainder bound as an explicit
# hypothesis (`VeriTile.Math.GeluTaylor20Remainder`); the kernel-formula and
# polynomial-bound theorems need no such hypothesis. Both groups must stay on
# the standard axiom base.
SUPPLEMENTARY = {
    "VeriTile.Examples.ApproxGeLU": [
        # Unconditional.
        "VeriTile.Math.geluError_mid_taylor20_bound",
        "VeriTile.Examples.approx_gelu_kernel_correct",
        "VeriTile.Examples.approx_gelu_kernel_correct_exec_view",
        "VeriTile.Examples.approx_gelu_error_bound_083",
        "VeriTile.Examples.approx_gelu_error_bound_tail_19_5",
        "VeriTile.Examples.approx_gelu_kernel_approximates_linearly",
        # Conditional on the explicit `GeluTaylor20Remainder` hypothesis.
        "VeriTile.Math.geluError_mid_taylor20_cert_standalone",
        "VeriTile.Examples.geluError_mid_taylor20_cert",
        "VeriTile.Examples.approx_gelu_error_bound_midrange_taylor20",
        "VeriTile.Examples.approx_gelu_error_bound_medium_taylor20",
        "VeriTile.Examples.approx_gelu_error_bound_medium",
        "VeriTile.Examples.approx_gelu_error_bound_large",
        "VeriTile.Examples.approx_gelu_error_bound",
        "VeriTile.Examples.approx_gelu_kernel_approximates_exact",
    ],
}


UNCONDITIONAL_GELU = SUPPLEMENTARY["VeriTile.Examples.ApproxGeLU"][:6] + [
    "VeriTile.Examples.approx_gelu_kernel_correct_view",
]
CONDITIONAL_GELU = SUPPLEMENTARY["VeriTile.Examples.ApproxGeLU"][6:]

# The remainder bound is a hypothesis, not an axiom: the conditional theorems
# must state it and the unconditional ones must not.
GELU_PREMISE_CHECK = [
    "-- The GeLU Taylor-20 remainder bound is an explicit hypothesis: the error",
    "-- bounds state it, the kernel-formula and polynomial theorems do not.",
    "open Lean in",
    "run_cmd do",
    "  let env ← getEnv",
    "  let premise := ``VeriTile.Math.GeluTaylor20Remainder",
    "  unless (env.find? premise).any (·.isDefinition) do",
    "    throwError \"{premise} must be a definition\"",
    "  let mentions (n : Name) : Elab.Command.CommandElabM Bool := do",
    "    let some ci := env.find? n | throwError \"unknown constant {n}\"",
    "    return ci.type.getUsedConstants.contains premise",
    "  for n in ([" + ", ".join(f"``{t}" for t in CONDITIONAL_GELU) + "] : List Name) do",
    "    unless ← mentions n do throwError \"{n} must assume {premise}\"",
    "  for n in ([" + ", ".join(f"``{t}" for t in UNCONDITIONAL_GELU) + "] : List Name) do",
    "    if ← mentions n then throwError \"{n} must not assume {premise}\"",
    "",
]


def module_of(path: str) -> str:
    assert path.endswith(".lean")
    return path[:-len(".lean")].replace("/", ".")


def main() -> None:
    rows = []
    for raw in MAN.read_text().splitlines():
        if raw.startswith("#") or not raw.strip():
            continue
        cols = raw.split("\t")
        if cols[0] == "id":
            continue
        id_, file_, thm, kind, status = cols[0], cols[1], cols[2], cols[3], cols[4]
        if status != "proven":
            continue
        if not file_.startswith("VeriTile/"):
            continue  # bench/examples handled by scripts/bench/audit_trust.sh
        rows.append((module_of(file_), thm, id_, kind))
    for mod, thms in SUPPLEMENTARY.items():
        for thm in thms:
            rows.append((mod, thm, "-", "supplementary"))

    # group by module, preserve first-seen module order, sort theorems within
    modules = []
    by_mod = {}
    for mod, thm, id_, kind in rows:
        if mod not in by_mod:
            by_mod[mod] = []
            modules.append(mod)
        by_mod[mod].append((thm, id_, kind))
    modules.sort()

    lines = []
    lines.append("/-")
    lines.append("VeriTile.Meta.TrustReport — GENERATED, do not edit by hand.")
    lines.append("")
    lines.append("Regenerate with:  python3 scripts/gen_trust_report.py")
    lines.append("")
    lines.append("Runs `#axiomsClean` on every `proven` LIBRARY theorem in")
    lines.append("scripts/kernel-manifest.tsv, plus the supplementary theorems listed in")
    lines.append("scripts/gen_trust_report.py. Elaborating this module is the whole-library")
    lines.append("trust gate:")
    lines.append("")
    lines.append("    lake env lean VeriTile/Meta/TrustReport.lean   -- exit 0 <=> all clean")
    lines.append("")
    lines.append("A failure means a `proven` theorem's transitive proof depends on `sorryAx`")
    lines.append("or a non-standard axiom (footprint outside {propext, Classical.choice,")
    lines.append("Quot.sound}) — a real soundness finding, NOT something to paper over.")
    lines.append("")
    lines.append(f"Coverage: {len(rows)} library theorems across {len(modules)} modules.")
    lines.append("Standalone bench ports + bench/examples are audited by scripts/bench/audit_trust.sh.")
    lines.append("-/")
    lines.append("import VeriTile.Meta.StatementAudit")
    for mod in modules:
        lines.append(f"import {mod}")
    lines.append("")
    lines.append("-- `#axiomsClean` is a global command registered by importing")
    lines.append("-- VeriTile.Meta.StatementAudit; fully-qualified names resolve without `open`.")
    lines.append("")
    for mod in modules:
        lines.append(f"-- {mod}")
        for thm, id_, kind in sorted(by_mod[mod]):
            lines.append(f"#axiomsClean {thm}")
        lines.append("")

    lines.extend(GELU_PREMISE_CHECK)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} theorems, {len(modules)} modules")


if __name__ == "__main__":
    main()
