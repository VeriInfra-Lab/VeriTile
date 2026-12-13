import VeriTile.Triton.DSL

/-! A Python float beside a narrow tensor. Triton 3.7.1 rounds the literal to
fp32 and then to the tensor's type. `1.00390626` lies just above the midpoint
`1 + 2^-8` of two bf16 values: rounded directly it is `1 + 2^-7`, but its fp32
value is the midpoint itself, which rounds to even, `1` ("Python float beside a
narrow tensor" in `experiments/floating_point/triton_source_facts/report.txt`).
For such a literal the fp32 value stands in for the decimal. -/
namespace VeriTile.Tests.LiteralThroughFP32
open VeriTile.Triton VeriTile.Triton.DSL

example : pythonFloatAsFP32? 1 10 = some (13421773, 2 ^ 27) := by decide
example : roundPositiveRational 8 1 10 = (205, 2048) := by decide
example : roundPositiveRational 2 5 2 = (2, 1) := by decide
example : roundPositiveRational 2 7 2 = (4, 1) := by decide

def literals (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  tl.region Y = tl.float16
  x = tl.load(X)
  y = tl.load(Y)
  r = x * 1.00390626
  s = x * 0.1
  u = y * 1.00048829
  v = x * -1.00390626
}

/-- The fp32 value `257 / 256 = 1.00390625` replaces the decimal. -/
example (X Y : RegionName) :
    (literals X Y).surfaceBody[2]? = some (.assign .bf16 [] "r" (.alg
      (.mul .bf16 .nil (.ref .bf16 [] "x") (.constFloat .bf16 1.00390625)))) := rfl

/-- A literal on which both roundings agree is kept as written. -/
example (X Y : RegionName) :
    (literals X Y).surfaceBody[3]? = some (.assign .bf16 [] "s" (.alg
      (.mul .bf16 .nil (.ref .bf16 [] "x") (.constFloat .bf16 0.1)))) := rfl

example (X Y : RegionName) :
    (literals X Y).surfaceBody[4]? = some (.assign .fp16 [] "u" (.alg
      (.mul .fp16 .nil (.ref .fp16 [] "y") (.constFloat .fp16 1.00048828125)))) := rfl

example (X Y : RegionName) :
    (literals X Y).surfaceBody[5]? = some (.assign .bf16 [] "v" (.alg
      (.mul .bf16 .nil (.ref .bf16 [] "x") (.constFloat .bf16 (-1.00390625))))) := rfl

/-! The same route in the other places where a Python float becomes a narrow
value ("Python float converted to bf16 in other positions" in the report). -/

def positions (Y : RegionName) : ComputeKernel := triton {
  tl.region Y = tl.bfloat16
  off = tl.arange(0, 4)
  m = off < 2
  a = tl.load(Y + off, mask=m, other=1.00390626)
  b = tl.cast(1.00390626, tl.bfloat16)
  c = tl.load(Y + off, mask=m, other=0.3)
  tl.store(Y, 1.00390626)
}

/-- The fill value of the masked load is the fp32 value. -/
example (Y : RegionName) :
    (positions Y).surfaceBody[2]? = some (.assign .bf16 [4] "a" (.alg
      (.load .bf16 (.region (Region.cast Y) (.ref .nat [4] "off"))
        (.maskOther (.ref .bool [4] "m")
          (.broadcast (.castFloat .real .bf16 (.const 1.00390625)) [4]))))) := rfl

example (Y : RegionName) :
    (positions Y).surfaceBody[3]? = some (.assign .bf16 [] "b" (.alg
      (.castFloat .real .bf16 (.const 1.00390625)))) := rfl

end VeriTile.Tests.LiteralThroughFP32
