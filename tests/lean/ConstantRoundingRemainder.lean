import VeriTile.Triton.DSL

/-! The remaining places where a constant is rounded.

* An integer operand of a Python float operation is converted to a double,
  which rounds it from 2^53 on: Triton 3.7.1 has the constant `2^53` for
  `9007199254740993 * 1.0`.
* A value that is not written out (a Lean value, standing for a constexpr
  float) cannot be rounded at expansion time. Beside a bf16 tensor Triton
  makes it a bf16 constant through fp32, exactly as a literal; its term
  carries the fp32 rounding and then the conversion. In a division, a
  comparison and `tl.maximum` the number is an fp32 constant and the tensor
  is widened.
* fp8. `tl.full` builds an fp32 constant and a scalar `truncf` to fp8, which
  Triton compiles only when the fp32 value is an fp8 value (`1.5`, `448.0`
  do; `1.3`, `0.1`, `464.0` do not). `other=`, a stored value and `tl.cast`
  build an fp32 constant and convert it with round-to-nearest-even.

Evidence: "constants beside a narrow tensor" and "fp8 constants" in
`experiments/floating_point/triton_source_facts/report.txt`. -/
namespace VeriTile.Tests.ConstantRoundingRemainder
open VeriTile.Triton

noncomputable def constants (X : RegionName) (c : ℝ) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r0 = x * (9007199254740993 * 1.0)
  r1 = x * (7978845608028654 / 10000000000000000)
  r2 = tl.full([2], c, dtype=tl.bfloat16)
  r3 = tl.full([2], 0.0, dtype=tl.float8e5)
}

/-- Folded, where the expression was left as an fp32 product before. The
written value rounds to `2^53` as a double and to the same fp32 constant. -/
example (X : RegionName) (c : ℝ) :
    (constants X c).surfaceBody[1]? = some (.assign .real [] "r0" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "x") (.const 9007199254740993.0))))) := rfl

example (X : RegionName) (c : ℝ) :
    (constants X c).surfaceBody[2]? = some (.assign .real [] "r1" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "x") (.const 0.7978845608028654))))) := rfl

/-- fp32 first, then bf16. -/
example (X : RegionName) (c : ℝ) :
    (constants X c).surfaceBody[3]? = some (.assign .bf16 [2] "r2" (.alg
      (.full [2] (.castFloat .fp32 .bf16 (.constFloat .fp32 c))))) := rfl

example (X : RegionName) (c : ℝ) :
    (constants X c).surfaceBody[4]? = some (.assign .f8e5 [2] "r3" (.alg
      (.full [2] (.castFloat .real .f8e5 (.const 0.0))))) := rfl

/-- error: tl.full with the Python float 1.3 as fp8e5 is not supported: fp8e5 does not have this number exactly. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def fill1 : ComputeKernel := triton {
  r = tl.full([2], 1.3, dtype=tl.float8e5)
}

/-- error: tl.full with the Python float 1.125 as fp8e5 is not supported: fp8e5 does not have this number exactly. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def fill2 : ComputeKernel := triton {
  r = tl.full([2], 1.125, dtype=tl.float8e5)
}

/-- error: tl.full with the Python float 464.0 as fp8e5 is not supported: fp8e5 does not have this number exactly. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def fill3 : ComputeKernel := triton {
  r = tl.full([2], 464.0, dtype=tl.float8e5)
}

/-- error: tl.full with the Python float 57344.0 as fp8e4nv is not supported: fp8e4nv does not have this number exactly. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def fill4 : ComputeKernel := triton {
  r = tl.full([2], 57344.0, dtype=tl.float8e4nv)
}

/-- error: tl.full with the Python float 1e-09 as fp8e4nv is not supported: fp8e4nv does not have this number exactly. Triton compiles this only where its optimizer removes the operation -/
#guard_msgs in
def fill5 : ComputeKernel := triton {
  r = tl.full([2], 1e-9, dtype=tl.float8e4nv)
}

/-- Fill values fp8 represents, as Triton 3.7.1 compiles them. `1.12500001`
is `1.125` in fp32, and rounds to the same fp8 value directly. -/
def exactFP8Fills : ComputeKernel := triton {
  a = tl.full([2], 1.5, dtype=tl.float8e5)
  b = tl.full([2], -1.75, dtype=tl.float8e5)
  c = tl.full([2], 57344.0, dtype=tl.float8e5)
  d = tl.full([2], 0.001953125, dtype=tl.float8e5)
  e = tl.full([2], 1.12500001, dtype=tl.float8e4nv)
  f = tl.full([2], 448.0, dtype=tl.float8e4nv)
  g = tl.full([2], 0.001953125, dtype=tl.float8e4nv)
}

example : exactFP8Fills.surfaceBody[4]? = some (.assign .f8e4 [2] "e" (.alg
    (.full [2] (.castFloat .real .f8e4 (.const 1.12500001))))) := rfl

/-- An fp8 literal in a position Triton compiles: `1.12500001` is the fp8
midpoint `1.125` in fp32, which rounds to even. -/
def fp8Cast : ComputeKernel := triton {
  r = tl.cast(1.12500001, tl.float8e5)
  s = tl.cast(1.1250002, tl.float8e5)
}

example : fp8Cast.surfaceBody[0]? = some (.assign .f8e5 [] "r" (.alg
    (.castFloat .real .f8e5 (.const 1.125)))) := rfl
example : fp8Cast.surfaceBody[1]? = some (.assign .f8e5 [] "s" (.alg
    (.castFloat .real .f8e5 (.const 1.1250002)))) := rfl

/-! A Lean value beside a bf16 tensor, in each position. -/

noncomputable def besideNarrow (Y : RegionName) (c : ℝ) : ComputeKernel := triton (Y : *bf16) {
  y = tl.load(Y)
  r0 = y * c
  r1 = c + y
  r2 = tl.where(y > 0.5, y, c)
  r3 = y / c
  r4 = y > c
  r5 = tl.maximum(y, c)
  r6 = tl.cast(c, tl.bfloat16)
}

/-- A bf16 constant through fp32; the product is bf16. -/
example (Y : RegionName) (c : ℝ) :
    (besideNarrow Y c).surfaceBody[1]? = some (.assign .bf16 [] "r0" (.alg
      (.mul .bf16 .nil (.ref .bf16 [] "y")
        (.castFloat .fp32 .bf16 (.constFloat .fp32 c))))) := rfl

example (Y : RegionName) (c : ℝ) :
    (besideNarrow Y c).surfaceBody[2]? = some (.assign .bf16 [] "r1" (.alg
      (.add .bf16 .nil (.castFloat .fp32 .bf16 (.constFloat .fp32 c))
        (.ref .bf16 [] "y")))) := rfl

example (Y : RegionName) (c : ℝ) :
    (besideNarrow Y c).surfaceBody[3]? = some (.assign .bf16 [] "r2" (.alg
      (.where (.gt .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "y")) (.const 0.5))
        (.ref .bf16 [] "y") (.castFloat .fp32 .bf16 (.constFloat .fp32 c))))) := rfl

/-- The comparison is in fp32. -/
example (Y : RegionName) (c : ℝ) :
    (besideNarrow Y c).surfaceBody[5]? = some (.assign .bool [] "r4" (.alg
      (.gt .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "y"))
        (.castFloat .fp32 .real (.constFloat .fp32 c))))) := rfl

end VeriTile.Tests.ConstantRoundingRemainder
