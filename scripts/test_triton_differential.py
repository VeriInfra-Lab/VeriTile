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


class DifferentialConditionTests(unittest.TestCase):
    def test_quotient_and_remainder(self):
        # Dump of K: tl.constexpr = 7 // n followed by tl.store(O, K).
        # The range checks use Int.fdiv even though the stored value is natural.
        for operation, division, expected in (("floorDiv", "fdiv", 3), ("mod", "fmod", 1)):
            with self.subTest(operation=operation):
                value = f"(Int.{division} 7 (Nat.cast $n))"
                dump = (
                    "(ComputeKernel.mk (List.nil) (List.cons $O (List.nil)) "
                    "(List.cons (ComputeStmt.ifThen (Op.lt ComparableDType.nat Broadcast.nil "
                    "(Op.natRequire (Op.constBool (Decidable.decide (And (Not (Eq $n 0)) "
                    f"(And (LE.le 0 {value}) (LE.le {value} 18446744073709551615))))) "
                    "(Op.constNat 1)) (Op.constNat 0)) (List.nil)) "
                    "(List.cons (ComputeStmt.store TileDType.int (List.nil) "
                    "(MemAccess.region (Region.cast $O) (Op.constNat 0)) "
                    f"(ComputeExpr.alg (Op.castNatToInt (Op.{operation} IntegralDType.nat "
                    "Broadcast.nil (Op.constNat 7) (Op.constNat $n)))) (MaskOpt.none)) (List.nil))))")
                def run(n):
                    return mirror.execute(dump, {"O": [0]}, 0, 1, {"M": 0, "n": n})
                self.assertEqual(run(2)["O"], [expected])
                with self.assertRaisesRegex(mirror.NoValue, "required condition"):
                    run(0)

    def test_constexpr_branch_and_range_bound(self):
        test = mirror.parse("(Op.constBool (Decidable.decide (Or (Eq $b Bool.false) (Not (Eq $n 0)))))")
        for b, n, expected in ((False, 0, True), (True, 0, False), (True, 2, True)):
            m = mirror.Machine({}, 0, 1, {"M": 0, "b": b, "n": n})
            self.assertEqual(m.ev(test).data, [expected])
            self.assertEqual(m.ev(mirror.parse("(Op.constBool $b)")).data, [b])

        # The fallback guard of range(tl.cdiv(K, BK)) checks both the
        # divisor and a bound on Lean's total quotient.
        check = mirror.parse(
            "(Op.natRequire (Op.boolAnd Broadcast.nil "
            "(Op.ne ComparableDType.nat Broadcast.nil (Op.constNat $BK) (Op.constNat 0)) "
            "(Op.constBool (Decidable.decide (LE.le (Nat.cast (HDiv.hDiv "
            "(HSub.hSub (HAdd.hAdd $K $BK) 1) $BK)) 18446744073709551615)))) (Op.constNat 1))")
        m = mirror.Machine({}, 0, 1, {"M": 0, "K": 7, "BK": 0})
        with self.assertRaises(mirror.NoValue):
            m.ev(check)
        m.args["BK"] = 2
        self.assertEqual(m.ev(check).data, [1])

    def test_folded_tensor_remainder(self):
        # For a negative dividend the nonzero remainder has the dividend's sign.
        # The divisor is the signed remainder plus one.
        rem = "(Int.fmod $x 3)"
        adjust = f"(HMul.hMul (ite (LT.lt $x 0) 1 0) (ite (Not (Eq {rem} 0)) 1 0))"
        divisor = f"(HAdd.hAdd (HSub.hSub {rem} (HMul.hMul 3 {adjust})) 1)"
        guard = mirror.parse(f"(Op.constBool (Decidable.decide (Not (Eq {divisor} 0))))")
        for x, expected in ((-4, False), (-5, True), (-3, True), (4, True)):
            with self.subTest(x=x):
                m = mirror.Machine({}, 0, 1, {"M": 0, "x": x})
                self.assertEqual(m.ev(guard).data, [expected])

    def test_unknown_condition_is_unsupported(self):
        m = mirror.Machine({}, 0, 1, {"M": 0})
        with self.assertRaises(mirror.Unsupported):
            m.ev(mirror.parse("(Op.constBool (Decidable.decide (unknown 1)))"))


class DifferentialFlipTests(unittest.TestCase):
    def test_named_vector_length(self):
        # Include the symbolic shape of the store as well as the reversal.
        dump = (
            "(ComputeKernel.mk (List.nil) (List.cons $O (List.nil)) "
            "(List.cons (ComputeStmt.store TileDType.int (List.cons $B (List.nil)) "
            "(MemAccess.region (Region.cast $O) (Op.arange $B)) "
            "(ComputeExpr.alg (Op.castNatToInt (Op.reshape (List.cons $B (List.nil)) "
            "(Op.remap (List.cons (HDiv.hDiv $B 2) (List.cons 2 (List.nil))) "
            "(TileShape.flipPairIndex $B) (Op.arange $B))))) (MaskOpt.none)) (List.nil)))")
        def run(n):
            return mirror.execute(dump, {"O": [0] * n}, 0, 1, {"M": 0, "B": n})
        for n in (2, 8):
            self.assertEqual(run(n)["O"], list(reversed(range(n))))
        with self.assertRaisesRegex(mirror.NoValue, "tl.flip"):
            run(1)


class DifferentialRangeTests(unittest.TestCase):
    def test_zero_step(self):
        for kind in ("forRangeInt", "forRangeDyn"):
            with self.subTest(kind=kind):
                m = mirror.Machine({}, 0, 1, {"M": 0})
                m.step(mirror.parse(loop(kind, 5, 2)))
                m.step(mirror.parse(loop(kind, 2, 2)))
                with self.assertRaisesRegex(mirror.NoValue, "zero step"):
                    m.step(mirror.parse(loop(kind, 2, 5)))

    def test_specialized_range(self):
        m = mirror.Machine({}, 0, 1, {"M": 0, "K": 7, "BK": 2})
        m.step(mirror.parse(
            '(ComputeStmt.forRange "k" 0 (HDiv.hDiv (HSub.hSub (HAdd.hAdd $K $BK) 1) $BK) '
            '1 (List.nil))'))
        self.assertEqual(m.regs["k"].data, [3])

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
