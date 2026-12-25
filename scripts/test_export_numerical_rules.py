"""Report-to-Lean admission selection and frozen-profile regression checks."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts import export_numerical_rules as exporter


class ExportTests(unittest.TestCase):
    def test_only_accepted_instances_are_generated(self):
        _, _, rows, _, _ = exporter.load_report(exporter.REPORT)
        self.assertEqual(len(rows), 34)
        content = exporter.render()
        self.assertEqual(content, exporter.OUTPUT.read_text())
        self.assertIn('def bf16_add_assoc : ReportedRule', content)
        self.assertIn('def fp32_add_assoc', content)
        self.assertIn('def bf16_fp32_add_assoc', content)
        for name in ('bf16_mul_distrib', 'fp32_mul_distrib', 'bf16_mul_assoc', 'fp32_mul_assoc'):
            self.assertIn(f'def {name}', content)
        for name in ('bf16_div_rcp', 'fp32_div_rcp'):
            self.assertNotIn(f'def {name}', content)
        self.assertIn('def bf16_fma_contract', content)
        self.assertNotIn('def fp32_cast_remove', content)
        self.assertNotIn('def fp32_cast_move', content)
        for name in ('fp32_cancel', 'fp32_fma_contract'):
            self.assertIn(f'def {name}', content)
        self.assertIn('def bf16_cast_remove', content)
        self.assertNotIn('def fp32_sqrt_rsqrt', content)
        self.assertNotIn('def fp32_bf16_widen_return', content)
        self.assertNotIn('axiom ', content)

    def test_warn_fail_domain_and_unsupported_cannot_be_promoted(self):
        for rule, fmt in [('CAST-REMOVE', 'fp32'), ('DIV-RCP', 'fp32'),
                          ('SQRT-RSQRT', 'fp32'), ('BF16-WIDEN-RETURN', 'fp32')]:
            with self.subTest(rule=rule), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp)
                shutil.copytree(exporter.REPORT, target, dirs_exist_ok=True)
                path = target / 'summary.json'
                summary = json.loads(path.read_text())
                row = next(r for r in summary['rows'] if (r['rule'], r['format']) == (rule, fmt))
                row['accept'] = True
                path.write_text(json.dumps(summary))
                with self.assertRaisesRegex(ValueError, 'accept disagrees'):
                    exporter.render(target)

    def test_pass_labels_cannot_hide_an_exceeded_budget(self):
        for field, value in [('B', .051), ('tau', 1.0), ('U', 11.0)]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp)
                shutil.copytree(exporter.REPORT, target, dirs_exist_ok=True)
                path = target / 'summary.json'
                report = json.loads(path.read_text())
                next(r for r in report['rows'] if r['accept'])[field] = value
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, 'budget'):
                    exporter.render(target)

    def test_renamed_unknown_rules_and_duplicate_rows_are_rejected(self):
        for action in ('unknown', 'duplicate', 'missing'):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp)
                shutil.copytree(exporter.REPORT, target, dirs_exist_ok=True)
                path = target / 'summary.json'
                summary = json.loads(path.read_text())
                if action == 'unknown':
                    summary['rows'][0]['rule'] = 'SOFTMAX-ONLINE'
                elif action == 'duplicate':
                    summary['rows'].append(deepcopy(summary['rows'][0]))
                else:
                    summary['rows'].pop()
                path.write_text(json.dumps(summary))
                with self.assertRaises(ValueError):
                    exporter.render(target)

    def test_source_drift_is_rejected_and_profile_changes_change_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            shutil.copytree(exporter.REPORT, target, dirs_exist_ok=True)
            path = target / 'experiment.json'
            settings = json.loads(path.read_text())
            settings['profile']['shape'] = [32, 33]
            path.write_text(json.dumps(settings))
            self.assertNotEqual(exporter.render(), exporter.render(target))
            settings['sources']['scripts/numerical_gates.py'] = '0' * 64
            path.write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, 'source hashes'):
                exporter.render(target)

    def test_trust_report_is_explicit(self):
        result = subprocess.run(['python3', 'scripts/export_numerical_rules.py', '--check'],
                                cwd=exporter.ROOT, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--trust-report', result.stderr)


class LeanExampleTests(unittest.TestCase):
    def test_atom_selection_preserves_operation_precision(self):
        source = """import VeriTile.Triton.Float.ScalarArithmetic
namespace VeriTile.Bench.Examples.TritonBenchVectorAdditionFPEquiv
open VeriTile Triton
abbrev admitted := (FP.ScalarArithmetic.report .addCommute (by decide)).report
"""
        checks = '''
example :
    admitted.ruleID = "ADD-COMMUTE" ∧ admitted.input = "fp32" ∧
    admitted.compute = "fp32" ∧ admitted.accumulator = "fp32" ∧
    admitted.output = "fp32" := by decide
end VeriTile.Bench.Examples.TritonBenchVectorAdditionFPEquiv
'''
        old = '(FP.ScalarArithmetic.report .addCommute (by decide)).report'
        for new in (old, 'FP.ReportedAdmission.bf16_add_commute',
                    '(FP.ScalarArithmetic.report .mulCommute (by decide)).report'):
            with self.subTest(change=new), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'WrongProfile.lean'
                path.write_text(source.replace(old, new) + checks)
                result = subprocess.run(['lake', 'env', 'lean', str(path)], cwd=exporter.ROOT,
                                        text=True, capture_output=True, timeout=180)
                if new == old:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('decide', result.stdout)


if __name__ == '__main__':
    unittest.main()
