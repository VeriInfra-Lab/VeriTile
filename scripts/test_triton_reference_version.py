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


if __name__ == "__main__":
    unittest.main()
