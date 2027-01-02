"""The differential interpreter and GPU launch plan."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from experiments.triton_differential import mirror

DRIVER = Path(__file__).resolve().parents[1] / "experiments/triton_differential/driver.py"


def loop(kind, start, stop):
    bound = "Op.constInt" if kind == "forRangeInt" else "Op.constNat"
    return (f'(ComputeStmt.{kind} "i" ({bound} {start}) ({bound} {stop}) '
            '(Op.constNat 0) (List.nil))')


class DifferentialFlipTests(unittest.TestCase):
    def test_named_vector_length(self):
        expr = mirror.parse(
            "(Op.reshape (List.cons $B (List.nil)) "
            "(Op.remap (List.cons (HDiv.hDiv $B 2) (List.cons 2 (List.nil))) "
            "(TileShape.flipPairIndex $B) (Op.arange $B)))")
        for n in (2, 8):
            result = mirror.Machine({}, 0, 1, {"M": 0, "B": n}).ev(expr)
            self.assertEqual(result.shape, (n,))
            self.assertEqual(result.data, list(reversed(range(n))))
        with self.assertRaisesRegex(mirror.NoValue, "tl.flip"):
            mirror.Machine({}, 0, 1, {"M": 0, "B": 1}).ev(expr)


class DifferentialRangeTests(unittest.TestCase):
    def test_zero_step(self):
        for kind in ("forRangeInt", "forRangeDyn"):
            with self.subTest(kind=kind):
                m = mirror.Machine({}, 0, 1, {"M": 0})
                m.step(mirror.parse(loop(kind, 5, 2)))
                m.step(mirror.parse(loop(kind, 2, 2)))
                with self.assertRaisesRegex(mirror.NoValue, "zero step"):
                    m.step(mirror.parse(loop(kind, 2, 5)))

    def test_negated_constexpr(self):
        # The sign test and the two step magnitudes in the dump of range(a, b, -n).
        for n in (0, 3):
            m = mirror.Machine({}, 0, 1, {"M": 0, "n": n})
            step = "(Neg.neg (Nat.cast $n))"
            self.assertEqual(m.n(mirror.parse(step)), -n)
            self.assertEqual(m.n(mirror.parse(f"(Int.toNat {step})")), 0)
            self.assertEqual(m.n(mirror.parse(f"(Int.toNat (Neg.neg {step}))")), n)

    def test_integer_division_in_negated_step(self):
        # Both -(n // 2) and -(n >> 1) have a natural quotient under the cast.
        for divisor in ("2", "(HPow.hPow 2 1)"):
            for n in (1, 3):
                with self.subTest(divisor=divisor, n=n):
                    m = mirror.Machine({}, 0, 1, {"M": 0, "n": n})
                    quotient = f"(HDiv.hDiv $n {divisor})"
                    step = f"(Neg.neg (Nat.cast {quotient}))"
                    self.assertEqual(m.ev(mirror.parse(f"(Op.constInt {step})")).data, [-(n // 2)])
                    self.assertEqual(m.ev(mirror.parse(f"(Op.constNat {quotient})")).data, [n // 2])
                    self.assertEqual(m.ev(mirror.parse(f"(Op.const {quotient})")).data, [Fraction(n, 2)])
                    self.assertEqual(m.ev(mirror.parse(f"(Op.const (Nat.cast {quotient}))")).data, [n // 2])

    def test_gpu_plan_skips_only_the_nonterminating_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            (batch / "out").mkdir()
            (batch / "meta.txt").write_text("empty 1 1\nactive 1 1\n")
            (batch / "out/loops.log").write_text("".join(
                f"DUMP Enum.{name} (ComputeKernel.mk (List.nil) (List.nil) "
                f"(List.cons {loop('forRangeDyn', a, b)} (List.nil)))\n"
                for name, a, b in [("empty", 5, 2), ("active", 2, 5)]))
            subprocess.run([sys.executable, "-B", DRIVER, "plan", batch], check=True,
                           stdout=subprocess.PIPE)
            plan = json.loads((batch / "plan.json").read_text())
            expected = json.loads((batch / "expected.json").read_text())
            self.assertEqual({name for name, _, _ in plan}, {"empty"})
            for _, inputs, _ in plan:
                self.assertEqual(expected[f"active {inputs}"], ["novalue", "zero step"])
