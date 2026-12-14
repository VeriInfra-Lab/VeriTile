"""The recorded Triton evidence was produced with the pinned release."""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "experiments" / "floating_point"


class TritonReferenceVersion(unittest.TestCase):
    def test_reports_match_the_pinned_release(self):
        pinned = [line.split("==", 1)[1].strip()
                  for line in (EVIDENCE / "triton-reference.txt").read_text().splitlines()
                  if line.startswith("triton==")]
        self.assertEqual(len(pinned), 1)
        reports = sorted(EVIDENCE.glob("*/report.txt"))
        self.assertGreaterEqual(len(reports), 2)
        for report in reports:
            lines = report.read_text().splitlines()
            self.assertIn(f"triton {pinned[0]}", lines, report)

    def test_reference_document_names_the_pinned_release(self):
        pinned = [line.split("==", 1)[1].strip()
                  for line in (EVIDENCE / "triton-reference.txt").read_text().splitlines()
                  if line.startswith("triton==")][0]
        text = (ROOT / "documents" / "TritonSubset.md").read_text()
        self.assertIn(f"**Triton {pinned}**", text)

    def test_reference_configuration_is_recorded_and_measured(self):
        config = sorted(line.split(":", 1)[1].strip()
                        for line in (EVIDENCE / "triton-reference.txt").read_text().splitlines()
                        if line.startswith("config:"))
        self.assertEqual(config, ["DISABLE_PTXAS_OPT=1", "TRITON_DEBUG=1",
                                  "TRITON_DEFAULT_FP_FUSION=0", "TRITON_F32_DEFAULT=ieee"])
        report = (EVIDENCE / "reference_configuration" / "report.txt").read_text().splitlines()
        document = (ROOT / "documents" / "TritonSubset.md").read_text()
        for entry in config:
            self.assertIn("  " + entry, report)
            self.assertIn(entry, document)
        # What the document claims about the configuration is in the report.
        for line in ("  enable_fp_fusion option: False",
                     "  default fp32 dot input precision: ieee",
                     "  ptxas optimization disabled: True",
                     "  debug option: True",
                     "  int32 i * 3 + j - 7, debug=True: int32 overflow detected for operation mul; "
                     "int32 overflow detected for operation add; int32 overflow detected for operation sub",
                     "  int32 i * 3 + j - 7, debug=False: no assertion",
                     "  int64 i * 3 + j - 7, debug=True: no assertion",
                     "  a * b + c: same", "  a / b: same", "  tl.sum(a * b, axis=0): same",
                     "  a * b + c: mul.rn.f32 add.rn.f32; fast-math flags: none",
                     "  c - a * b: mul.rn.f32 sub.rn.f32; fast-math flags: none",
                     "  (a + b) - b: add.rn.f32 sub.rn.f32; fast-math flags: none",
                     "  tl.fma(a, b, c): fma.rn.f32; fast-math flags: none",
                     "  a / b: div.full.f32; fast-math flags: none",
                     "  tl.div_rn(a, b): div.rn.f32; fast-math flags: none",
                     "  TF32 input precision: no"):
            self.assertIn(line, report)
        self.assertFalse(any("fast-math flags: " in line and not line.endswith("fast-math flags: none")
                             for line in report))


if __name__ == "__main__":
    unittest.main()
