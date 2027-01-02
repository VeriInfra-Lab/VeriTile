"""Check shared example sources, mathematical specifications and independent FP proofs."""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PAIRS = (
    ("VectorAdd", "add_kernel_equiv", "VeriTile.Bench.Examples.VectorAdd.addIO", "addCommute"),
    ("FlatVectorAdd", "add_kernel_masked_equiv", "VeriTile.Bench.Examples.FlatVectorAdd.addMaskedIO", "addCommute"),
    ("FloatDTypeAdd", "float_add_equiv", "VeriTile.Bench.Examples.FloatDTypeAddCorrect.floatAddIO", "addCommute"),
    ("HyperConnectionsDepth", "mhc_depth_equiv", "VeriTile.Bench.Examples.HyperConnectionsDepth.mhcDepthIO", "addCommute"),
    ("HyperConnectionsWidth", "mhc_width_equiv", "VeriTile.Bench.Examples.HyperConnectionsWidth.mhcWidthIO", "mulCommute"),
    ("AdamUpdateGridLaunch", "adam_update_equiv", "VeriTile.Bench.Examples.AdamUpdateGridLaunch.adamIO", "addCommute"),
)

REAL_THEOREMS = {
    "VectorAdd": "VeriTile.Bench.Examples.VectorAdd.add_kernel_correctness",
    "FlatVectorAdd": "VeriTile.Bench.Examples.FlatVectorAdd.add_kernel_masked_correctness",
    "FloatDTypeAdd": "VeriTile.Bench.Examples.FloatDTypeAddCorrect.float_add_correctness",
    "HyperConnectionsDepth": "VeriTile.Bench.Examples.HyperConnectionsDepth.mhc_depth_correctness",
    "HyperConnectionsWidth": "VeriTile.Bench.Examples.HyperConnectionsWidth.mhc_width_correctness",
    "AdamUpdateGridLaunch": "VeriTile.Bench.Examples.AdamUpdateGridLaunch.adam_update_correctness",
}

# Each real IO wrapper must interpret the corresponding shared source and
# expose the mathematical formula independently of its FP equivalence proof.
REDUCTIONS = (
    ("SoftmaxStable", "SoftmaxStableCorrect", "Softmax",
     (("naive_softmaxKernel", "naiveIO", "naive_softmax_triton"),
      ("stable_softmaxKernel", "stableIO", "stable_softmax_triton"))),
    ("StableLogSumExp", "StableLogSumExpCorrect", "LogSumExp",
     (("direct_log_sum_expKernel", "directIO", "direct_logsumexp_triton"),
      ("guarded_log_sum_expKernel", "optimizedIO", "optimized_logsumexp_triton"))),
    ("SoftmaxReciprocal", "SoftmaxReciprocalCorrect", "SoftmaxReciprocal",
     (("stable_softmaxKernel", "divIO", "softmax_div_triton"),
      ("reciprocal_softmaxKernel", "recipIO", "softmax_reciprocal_triton"))),
    ("FloatDTypeSoftmax", "FloatDTypeSoftmaxCorrect", "FloatDTypeEquiv",
     (("stable_softmax_fp64Kernel", "divIO", "float_softmax_div_triton"),
      ("reciprocal_softmax_fp64Kernel", "recipIO", "float_softmax_recip_triton"))),
)


class ExampleLayoutTests(unittest.TestCase):
    def test_reader_entries_and_transitive_proof_independence(self):
        examples = ROOT / "bench/examples"

        def dependencies(path, seen):
            if path in seen:
                return
            seen.add(path)
            for module in re.findall(r"^import ([\w.]+)", path.read_text(), re.M):
                source = ROOT / (module.replace(".", "/") + ".lean")
                if source.is_file():
                    dependencies(source, seen)
                elif module.startswith("bench.examples."):
                    self.fail(f"Missing example dependency: {module}")

        for folder in sorted(p for p in examples.iterdir() if p.is_dir()):
            with self.subTest(example=folder.name):
                self.assertEqual({p.name for p in folder.glob("*.lean")},
                                 {"Kernels.lean", "TritonCorrect.lean", "FPEquiv.lean", "IO.lean", "Contract.lean"})
                for entry, forbidden in (
                    ("FPEquiv", {"RealCorrect.lean", "TritonCorrect.lean", "Real.lean", "LegacyCorrect.lean"}),
                    ("TritonCorrect", {"FPEquiv.lean", "FP.lean"}),
                    ("Kernels", {"RealCorrect.lean", "TritonCorrect.lean", "FPEquiv.lean", "Real.lean", "FP.lean", "LegacyCorrect.lean"}),
                ):
                    reached = set()
                    dependencies(folder / f"{entry}.lean", reached)
                    bad = [str(p.relative_to(ROOT)) for p in reached
                           if p.is_relative_to(examples) and p.name in forbidden]
                    self.assertEqual(bad, [], f"{folder.name}/{entry} imports the opposite proof layer")
                # The abstract-rounding equivalence route was removed; only the
                # TritonCorrect and FPEquiv routes remain.
                self.assertFalse((folder / "Proofs" / "LegacyRealEquiv.lean").exists())
                for helper in (folder / "Proofs").glob("*.lean"):
                    reached = set()
                    dependencies(helper, reached)
                    bad = [str(p.relative_to(ROOT)) for p in reached
                           if p.is_relative_to(examples) and p.name in {"TritonCorrect.lean", "FPEquiv.lean"}]
                    self.assertEqual(bad, [], f"{helper.relative_to(examples)} imports a reader entry")


class ExamplePairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        targets = [f"bench.examples.{name}.{suffix}"
                   for name, _, _, _ in PAIRS for suffix in ("TritonCorrect", "FPEquiv")]
        targets += [f"bench.examples.{family}.TritonCorrect"
                    for family, _, _, _ in REDUCTIONS]
        targets += [f"bench.examples.{family}.FPEquiv"
                    for family in ("SoftmaxReciprocal", "FloatDTypeSoftmax")]
        targets += [f"bench.examples.{name}.{suffix}"
                    for name in ("FusedSiLU", "FusedSwiglu", "Welford", "FusedLayerNorm")
                    for suffix in ("TritonCorrect", "FPEquiv")]
        targets += [f"bench.examples.{family}.TritonCorrect"
                    for family in ("RowWiseSum", "RowWiseMax")]
        build = subprocess.run(["lake", "build", *targets], cwd=ROOT,
                               text=True, capture_output=True, timeout=300)
        if build.returncode:
            raise AssertionError(build.stdout + build.stderr)

    def lean(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "PairCheck.lean"
            path.write_text(source)
            result = subprocess.run(["lake", "--log-level=error", "lean", str(path)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_optimized_real_specs_bind_sources_formulas_and_full_scope(self):
        self.assertEqual(self.lean(
            (ROOT / "tests/lean/OptimizedCoreRealExamples.lean").read_text()), "")

    def test_public_scheduled_contracts_match_proved_execution_contracts(self):
        # The earlier statements of Welford and FusedLayerNorm are withdrawn:
        # they relied on a count-conversion certificate from the IEEE model.
        families = ("SoftmaxStable", "StableLogSumExp", "OnlineSoftmax")
        build = subprocess.run(
            ["lake", "build", *(f"bench.examples.{name}.Proofs.LegacyFPEquiv" for name in families)],
            cwd=ROOT, text=True, capture_output=True, timeout=300)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
        source = "\n".join(f"import bench.examples.{name}.Proofs.LegacyFPEquiv" for name in families)
        source += "\nopen VeriTile Triton Bench.Examples\n"
        for public, internal, names in (
            ("SoftmaxStableFPEquiv", "SoftmaxStableFPContract", ("stable", "naive")),
            ("StableLogSumExpFPEquiv", "StableLogSumExpFPContract", ("optimized", "original")),
            ("OnlineSoftmaxFPEquiv", "OnlineSoftmaxFPContract", ("batch", "online")),
        ):
            for name in names:
                expected = f"{internal}.{name} x y N"
                if public != "StableLogSumExpFPEquiv":
                    expected = f"({{ toIO₁ := {expected}, comparisons := [] }} : FP.Kernel₁)"
                source += f'''
example (x y : RegionName) (N : Nat) :
    {public}.{name} x y N = {expected} := rfl
'''
        self.assertEqual(self.lean(source), "")

    def test_public_kernel_adapter_preserves_obligations(self):
        self.assertEqual(self.lean('''
import VeriTile.Triton.Float.Kernel
open VeriTile Triton FP

-- An empty comparison list neither weakens nor strengthens execution equivalence.
example (R : Spec.Assumptions GuardedFragment) (lhs rhs : Kernel₁)
    (hempty : lhs.comparisons = []) :
    Scheduled.ConditionalEquivalent₁ R lhs rhs ↔
      Scheduled.Equivalent₁ R lhs.toIO₁ rhs.toIO₁ := by
  constructor
  · rintro ⟨hl, hr, h⟩
    refine ⟨hl, hr, ?_⟩
    intro α _ M _ D hM plans s hd
    exact h α M D hM (by simp [hempty]) plans s hd
  · exact Kernel₁.ofExecution
'''), "")
        # Default-argument failures are deferred by Lean's elaborator. Check
        # rejection of the whole file, rather than catching a local tactic.
        for io_type in ("KernelIO₁", "KernelIO₃", "KernelIO₁ₓ₂", "MaskedKernelIO₂"):
            with self.subTest(io_type=io_type), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "UnsupportedReplacement.lean"
                path.write_text(f'''
import VeriTile.Triton.Float.Kernel
open VeriTile Triton
example (io : {io_type}) : {io_type} :=
  io.withKernel (.mk [] [] [.effectMarker "tl.async_copy"])
''')
                result = subprocess.run(["lake", "--log-level=error", "lean", str(path)], cwd=ROOT,
                                        text=True, capture_output=True, timeout=180)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("could not synthesize default value for parameter 'projection'",
                              result.stdout + result.stderr)

    def test_extracted_fp_proofs_match_complete_public_contracts(self):
        cases = (
            ("RowWiseSum", "RowWiseSumFPEquiv", "(n B : Nat)", "n B", ("original", "reversed")),
            ("RowWiseMax", "RowWiseMaxFPEquiv", "(n B : Nat)", "n B", ("originalIO", "inlinedIO")),
            ("FusedSiLU", "FusedSiLUFPEquiv", "(B : Nat)", "B", ("fusedIO", "unfusedIO")),
            ("FusedSwiglu", "FusedSwigluFPEquiv", "(n B : Nat)", "n B", ("fusedIO", "unfusedIO")),
            ("SoftmaxReciprocal", "SoftmaxReciprocalFPEquiv", "(B : Nat)", "B",
             ("originalIO", "reciprocalIO")),
            ("FloatDTypeSoftmax", "FloatDTypeSoftmaxFPEquiv", "(B : Nat)", "B",
             ("originalIO", "reciprocalIO")),
            ("LogExp", "LogExp.FPEquiv", "(x y : RegionName) (B : Nat)", "x y B",
             ("originalIO", "optimizedIO")),
        )
        build = subprocess.run(
            ["lake", "build", *(f"bench.examples.{case[0]}.FPEquiv" for case in cases)],
            cwd=ROOT, text=True, capture_output=True, timeout=300)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
        source = "\n".join(f"import bench.examples.{case[0]}.FPEquiv" for case in cases)
        source += "\nopen VeriTile Triton Bench.Examples\n"
        for _, namespace, params, args, contracts in cases:
            for contract in contracts:
                source += f'''
example {params} : {namespace}.{contract} {args} =
    {namespace}.Execution.{contract} {args} := rfl
'''
        # The named prefix must still include the branch selector. Dropping
        # it would silently weaken the comparison-availability requirement.
        source += '''
example (x : RegionName) (B : Nat) :
    LogExp.FPEquiv.domain x B =
      ({ code := (LogExp.log_exp_guardedKernel x "y" B).surfaceBody.take 4,
         guards := [⟨"a", [B], .finite⟩] } : FP.Guarded.Precondition) := rfl
'''
        self.assertEqual(self.lean(source), "")

    def test_public_kernel_adapter_keeps_unproved_premises_visible(self):
        output = self.lean('''
import VeriTile.Triton.Float.Kernel
import VeriTile.Meta.StatementAudit
open VeriTile Triton
open scoped VeriTile.Spec
theorem opaque_adapted (R : Spec.Assumptions FP.GuardedFragment) (lhs rhs : FP.Kernel₁)
    (hs : Spec.ProgramSyntax.signature lhs = Spec.ProgramSyntax.signature rhs)
    (h : FP.Scheduled.Equivalent₁ R lhs.toIO₁ rhs.toIO₁) : lhs ≡[R] rhs :=
  Spec.FloatingPoint.ofNumerical (structural := fun _ _ => False) rfl hs
    (FP.Kernel₁.ofExecution h)
#print_fp_assumptions opaque_adapted
''')
        self.assertEqual(output, 'FP assumptions used by opaque_adapted:\n'
                         '  unresolved FP proof: h (atomic assumptions unavailable)\n')

    def test_same_original_implementation_in_both_files(self):
        """A correct file for one implementation cannot certify a different FP input."""
        imports = "\n".join(f"import bench.examples.{n}.{s}"
                            for n, _, _, _ in PAIRS for s in ("TritonCorrect", "FPEquiv"))
        self.lean(imports + '''
open VeriTile.Bench.Examples

example (B : Nat) :
    (VectorAdd.addIO B).kernel = VectorAdd.Kernels.originalKernel B := rfl

example (n B : Nat) :
    (FlatVectorAdd.addMaskedIO B n).kernel = FlatVectorAdd.Kernels.originalKernel n B := rfl

example (B : Nat) :
    (FloatDTypeAddCorrect.floatAddIO B).kernel =
      (FloatDTypeAdd.Kernels.originalKernel B).eraseDType := rfl

example (tau : Real) :
    (HyperConnectionsDepth.mhcDepthIO tau).kernel =
      HyperConnectionsDepth.Kernels.originalKernel tau := rfl

example (tau : Real) :
    (HyperConnectionsWidth.mhcWidthIO tau).kernel =
      HyperConnectionsWidth.Kernels.originalKernel tau := rfl

example (lr wd beta1 beta2 : Real) (n B : Nat) :
    (AdamUpdateGridLaunch.adamIO lr wd beta1 beta2 n B).kernel =
      AdamUpdateGridLaunch.Kernels.originalKernel lr wd beta1 beta2 n B := rfl
''')

    def test_reciprocal_specs_share_exact_sources_before_real_erasure(self):
        """Keep the fp32 load/fp64 cast boundary in the source of both specifications."""
        imports = "\n".join(f"import bench.examples.{family}.{suffix}"
                            for family in ("SoftmaxReciprocal", "FloatDTypeSoftmax")
                            for suffix in ("TritonCorrect", "FPEquiv"))
        source = imports + "\nopen VeriTile.Bench.Examples\n"
        for family in ("SoftmaxReciprocal", "FloatDTypeSoftmax"):
            div_source, recip_source = (
                ("stable_softmaxKernel", "reciprocal_softmaxKernel") if family == "SoftmaxReciprocal"
                else ("stable_softmax_fp64Kernel", "reciprocal_softmax_fp64Kernel"))
            source += f'''
example (x y : VeriTile.Triton.RegionName) (B : Nat) :
    {family}.Kernels.originalKernel x y B = {family}.Kernels.{div_source} x y B := rfl
example (x y : VeriTile.Triton.RegionName) (B : Nat) :
    {family}.Kernels.reciprocalKernel x y B = {family}.Kernels.{recip_source} x y B := rfl
'''
            for real_io, fp_io in (("divIO", "originalIO"), ("recipIO", "reciprocalIO")):
                source += f'''
example (B : Nat) :
    ({family}Correct.{real_io} B).kernel =
      ({family}FPEquiv.{fp_io} B).io.kernel.eraseDType := rfl
'''
        self.lean(source)

    def test_fp_files_are_independent_and_print_only_used_atoms(self):
        def strict_output(theorem, atom):
            row = {"addCommute": "add_commute", "mulCommute": "mul_commute"}[atom]
            return f"FP assumptions used by {theorem}:\n  {row}\n"

        for name, headline, _, atom in PAIRS:
            with self.subTest(case=name):
                source = (ROOT / f"bench/examples/{name}/Proofs/LegacyFPEquiv.lean").read_text()
                source += f'''
open Lean Elab Command in
run_cmd do
  if (← getEnv).contains `{REAL_THEOREMS[name]} then
    throwError "FP example imported a Real correctness theorem"
'''
                expected = strict_output(headline, atom)
                if name == "HyperConnectionsDepth":
                    expected += strict_output("mhc_depth_matrix_equiv", "addCommute")
                elif name == "HyperConnectionsWidth":
                    expected += "FP assumptions used by mhc_width_matrix_equiv:\n  div_mul_rcp\n"
                self.assertEqual(self.lean(source), expected)

    def test_reduction_correctness_preserves_sources_and_states_the_formula(self):
        imports = "\n".join(f"import bench.examples.{family}.TritonCorrect"
                            for family, _, _, _ in REDUCTIONS)
        source = imports + '''
open VeriTile.Bench.Examples
open scoped VeriTile.Triton.KernelIO₁
'''
        for family, new, _, kernels in REDUCTIONS:
            for kernel, io, theorem in kernels:
                formula = ("Real.log (∑ j, Real.exp (xs j))" if new == "StableLogSumExpCorrect"
                           else "Real.exp (xs i) / ∑ j, Real.exp (xs j)")
                source += f'''
example (B : Nat) :
    ({new}.{io} B).kernel = ({family}.Kernels.{kernel} "x" "y" B).eraseDType := rfl

example (B : Nat) (M : VeriTile.Triton.TritonConfig) :
    {new}.{io} B ⊨[M] fun xs i => {formula} :=
  {new}.{theorem} B M
'''
        self.lean(source)

    def test_statistics_correctness_preserves_sources_and_formulas(self):
        self.lean('''
import bench.examples.Welford.TritonCorrect
import bench.examples.Welford.FPEquiv
import bench.examples.FusedLayerNorm.TritonCorrect
import bench.examples.FusedLayerNorm.FPEquiv
open VeriTile Triton
open VeriTile.Bench.Examples

example (N stride : Nat) :
    (WelfordCorrect.twopassIO N stride).kernel =
      (Welford.Kernels.twopassWelfordKernel "x" "mean" "var" N stride).eraseDType := rfl
example (N stride : Nat) :
    (WelfordCorrect.onlineIO N stride).kernel =
      (Welford.Kernels.onlineWelfordKernel "x" "mean" "var" N stride).eraseDType := rfl
example (N stride : Nat) (ε : ℝ) :
    (FusedLayerNormCorrect.twoPassIO N stride ε).kernel =
      (FusedLayerNorm.Kernels.twoPassLayerNormKernel "x" "gamma" "beta" "y" N stride ε).eraseDType := rfl
example (N stride : Nat) (ε : ℝ) :
    (FusedLayerNormCorrect.fusedIO N stride ε).kernel =
      (FusedLayerNorm.Kernels.fusedLayerNormKernel "x" "gamma" "beta" "y" N stride ε).eraseDType := rfl

section
open scoped VeriTile.Triton.KernelIO₁ₓ₂
example (N stride : Nat) (M : VeriTile.Triton.TritonConfig) :
    WelfordCorrect.twopassIO N stride ⊨[M] fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) :=
  WelfordCorrect.twopass_welford_triton N stride M
example (N stride : Nat) (hN : 0 < N) (M : VeriTile.Triton.TritonConfig) :
    WelfordCorrect.onlineIO N stride ⊨[M] fun xs =>
      ((fun _ => (∑ i, xs i) / N),
       (fun _ => (∑ i, (xs i - (∑ j, xs j) / N) ^ 2) / N)) :=
  WelfordCorrect.online_welford_triton N stride hN M
end

section
open scoped VeriTile.Triton.KernelIO₃
example (N stride : Nat) (ε : ℝ) (hε : 0 < ε) (M : VeriTile.Triton.TritonConfig) :
    FusedLayerNormCorrect.twoPassIO N stride ε ⊨[M] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  FusedLayerNormCorrect.two_pass_layernorm_triton N stride ε hε M
example (N stride : Nat) (ε : ℝ) (hε : 0 < ε) (M : VeriTile.Triton.TritonConfig) :
    FusedLayerNormCorrect.fusedIO N stride ε ⊨[M] fun xs gs bs i =>
      let μ := (∑ j, xs j) / N
      let variance := (∑ j, (xs j - μ) ^ 2) / N
      (xs i - μ) / Real.sqrt (variance + ε) * gs i + bs i :=
  FusedLayerNormCorrect.fused_layernorm_triton N stride ε hε M
end
''')

    def test_two_output_correctness_reaches_flat_memory_and_frames_each_window(self):
        self.lean('''
import bench.examples.Welford.TritonCorrect
open VeriTile Triton
open VeriTile.Bench.Examples.Welford.Kernels
open VeriTile.Bench.Examples.WelfordCorrect
open scoped VeriTile.Triton.KernelIO₁ₓ₂

private def slots : List (RegionName × Nat) := [("x", 2), ("mean", 2), ("var", 2)]
private def alloc := FlatAlloc.ofList "flat" slots
private def samples : Fin 2 → ℝ := ![1, 3]
private noncomputable def initial := DenoteSlot.state 0 [DenoteSlot.ofFin "x" 0 samples]

-- This is a flat-memory consumer, not a region-run helper: check both results
-- and an unwritten cell in each output region. Their capacities exceed their
-- one-cell output windows, so framing whole output regions would be caught.
example : ∃ t,
    exec (alloc.flattenKernel (twopassIO 2 2).kernel.toAlgKernel)
      (alloc.flattenState initial) = some t ∧
    t.readMem "flat" (alloc.addr "mean" 0) = (2 : ℝ) ∧
    t.readMem "flat" (alloc.addr "var" 0) = (1 : ℝ) ∧
    t.mem "flat" (alloc.addr "mean" 1) = (alloc.flattenState initial).mem "flat" (alloc.addr "mean" 1) ∧
    t.mem "flat" (alloc.addr "var" 1) = (alloc.flattenState initial).mem "flat" (alloc.addr "var" 1) := by
  have hBlock : BlockSize 2 := ⟨by decide, by norm_num⟩
  have hd : alloc.Disjoint := FlatAlloc.ofList_disjoint _ _ (by decide)
  have hx : ∀ j : Fin 2, initial.readMem "x" j.val = samples j := by
    intro j
    simpa [initial] using DenoteSlot.state_read_ofFin
      (pid := 0) (region := "x") (off := 0) (arr := samples) (slots := [DenoteSlot.ofFin "x" 0 samples]) (by simp) (by simp) j
  obtain ⟨t, he, hm, hv, hf⟩ := twopass_welford_correct 2 2 hBlock alloc hd rfl
    (FlatAlloc.ofList_closed _ _) 0 (by decide) (by decide) (by decide)
    (by simp [twopassIO]) samples initial rfl (alloc.undefShared_of_zero rfl) (by simpa only [twopassIO, Nat.zero_mul, Nat.zero_add] using hx)
  refine ⟨t, he, ?_, ?_, ?_, ?_⟩
  · have h := hm ⟨0, Nat.zero_lt_one⟩
    change t.readMem alloc.flat (alloc.addr "mean" 0) = ((∑ i : Fin 2, samples i) / 2 : ℝ) at h
    norm_num [samples, Fin.sum_univ_two] at h
    exact h
  · have h := hv ⟨0, Nat.zero_lt_one⟩
    change t.readMem alloc.flat (alloc.addr "var" 0) =
      ((∑ i : Fin 2, (samples i - (∑ j : Fin 2, samples j) / 2) ^ 2) / 2 : ℝ) at h
    norm_num [samples, Fin.sum_univ_two] at h
    exact h
  · apply hf
    right
    norm_num [twopassIO, alloc, slots, FlatAlloc.addr, FlatAlloc.listBase]
  · apply hf
    right
    norm_num [twopassIO, alloc, slots, FlatAlloc.addr, FlatAlloc.listBase]
''')

    def test_real_float_add_covers_every_block_size(self):
        self.lean('''
import bench.examples.FloatDTypeAdd.TritonCorrect
open VeriTile.Bench.Examples.FloatDTypeAdd.Kernels
open VeriTile.Bench.Examples.FloatDTypeAddCorrect
open scoped VeriTile.Triton.KernelIO₂

example (B : Nat) (M : VeriTile.Triton.TritonConfig) :
    floatAddIO B ⊨[M] fun xs ys i => xs i + ys i :=
  float_add_triton B M
''')

    def test_fusion_correctness_preserves_both_sources_and_full_shape_scope(self):
        self.lean('''
import bench.examples.FusedSiLU.TritonCorrect
import bench.examples.FusedSiLU.FPEquiv
import bench.examples.FusedSwiglu.TritonCorrect
import bench.examples.FusedSwiglu.FPEquiv
open VeriTile Triton
open VeriTile.Bench.Examples

example (B : Nat) :
    (FusedSiLUCorrect.fusedIO B).kernel =
      (FusedSiLU.Kernels.fused_siluKernel "x" "gate" "residual" "out" B).eraseDType := rfl
example (B : Nat) :
    (FusedSiLUCorrect.unfusedIO B).kernel =
      (FusedSiLU.Kernels.unfusedSiLUKernel "x" "gate" "residual" "z" "silu" "out" B).eraseDType := rfl
example (n B : Nat) :
    (FusedSwigluCorrect.fusedIO n B).kernel =
      (FusedSwiglu.Kernels.swiglu_fusedKernel "x" "y" "out" n B).eraseDType := rfl
example (n B : Nat) :
    (FusedSwigluCorrect.unfusedIO n B).kernel =
      (FusedSwiglu.Kernels.swiglu_unfused "x" "y" "s" "out" n B).eraseDType := rfl

section
open scoped VeriTile.Triton.KernelIO₃
example (B : Nat) (M : VeriTile.Triton.TritonConfig) :
    FusedSiLUCorrect.fusedIO B ⊨[M] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  FusedSiLUCorrect.fused_silu_triton B M
example (B : Nat) (M : VeriTile.Triton.TritonConfig) :
    FusedSiLUCorrect.unfusedIO B ⊨[M] fun xs gs rs i =>
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) :=
  FusedSiLUCorrect.unfused_silu_triton B M
end

section
open scoped VeriTile.Triton.MaskedKernelIO₂
example (n B : Nat) (M : VeriTile.Triton.TritonConfig) :
    FusedSwigluCorrect.fusedIO n B ⊨[M] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  FusedSwigluCorrect.fused_swiglu_triton n B M
example (n B : Nat) (M : VeriTile.Triton.TritonConfig) :
    FusedSwigluCorrect.unfusedIO n B ⊨[M] fun xs ys i =>
      (xs i * Real.sigmoid (xs i)) * ys i :=
  FusedSwigluCorrect.unfused_swiglu_triton n B M
end
''')


if __name__ == "__main__":
    unittest.main()
