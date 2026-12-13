import VeriTile.Triton.DSL

/-! Arithmetic on literals. Python evaluates `0.1 * 0.3` in doubles before
Triton sees it, so Triton 3.7.1 receives one float: beside an fp32 tensor the
constant is the fp32 value of the double product (`0.029999999329447746`), not
the fp32 product of two fp32 constants (`0.030000001192092896`), and beside a
bf16 tensor the result stays bf16 ("Python arithmetic on literals" in
`experiments/floating_point/triton_source_facts/report.txt`). The DSL folds
such an expression to one literal: its exact value where Python's double is
the double nearest that value and it is a finite decimal, otherwise the
double. -/
namespace VeriTile.Tests.PythonLiteralFolding
open VeriTile.Triton VeriTile.Triton.DSL

def folded (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.region Y = tl.bfloat16
  x = tl.load(X)
  y = tl.load(Y)
  r0 = x * (0.1 + 0.7)
  r1 = x * (1 / 3)
  r2 = y * (0.1 + 0.2)
  r3 = tl.full([4], 1.00390626, dtype=tl.bfloat16)
  r4 = x * (0.5 - 2)
  r6 = x + 0.1 * 0.3
  r5 = x * (2 * 3)
}

/-- `0.1 + 0.7` in doubles is `0.7999999999999999`, not the double of `0.8`:
the double is written. -/
example (X Y : RegionName) :
    (folded X Y).surfaceBody[2]? = some (.assign .real [] "r0" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "x")
        (.const 0.79999999999999993338661852249060757458209991455078125))))) := rfl

/-- `1 / 3` is Python true division and has no finite decimal expansion: the
double is written. -/
example (X Y : RegionName) :
    (folded X Y).surfaceBody[3]? = some (.assign .real [] "r1" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "x")
        (.const 0.333333333333333314829616256247390992939472198486328125))))) := rfl

/-- One Python float beside a bf16 tensor: the result is bf16. -/
example (X Y : RegionName) :
    (folded X Y).surfaceBody[4]? = some (.assign .bf16 [] "r2" (.alg
      (.mul .bf16 .nil (.ref .bf16 [] "y")
        (.constFloat .bf16 0.3000000000000000444089209850062616169452667236328125)))) := rfl

/-- The fill value of a narrow `tl.full` goes through fp32. -/
example (X Y : RegionName) :
    (folded X Y).surfaceBody[5]? = some (.assign .bf16 [4] "r3" (.alg
      (.full [4] (.castFloat .real .bf16 (.const 1.00390625))))) := rfl

example (X Y : RegionName) :
    (folded X Y).surfaceBody[6]? = some (.assign .real [] "r4" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "x") (.const (-1.5)))))) := rfl

/-- Integer literals are left to integer arithmetic. -/
example (X Y : RegionName) :
    (folded X Y).surfaceBody[8]? = some (.assign .real [] "r5" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "x") (.mul .real .nil (.const 2) (.const 3)))))) := rfl

/-- One constant, not an fp32 product of two. -/
example (X Y : RegionName) :
    (folded X Y).surfaceBody[7]? = some (.assign .real [] "r6" (.compute (.alg .fp32
      (.add .real .nil (.ref .real [] "x") (.const 0.03))))) := rfl

end VeriTile.Tests.PythonLiteralFolding
