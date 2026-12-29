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

def literals (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *fp16) {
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

def positions (Y : RegionName) : ComputeKernel := triton (Y : *bf16) {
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

/-! ## Python integers

`16842753 = 2^24 + 2^16 + 1` lies just above the midpoint of two bf16 values, and
its fp32 value is the midpoint. Where Triton makes the integer a tensor and then
converts it, there is one rounding (`arith.constant 1.690830e+07 : bf16`, the
value above). A constant of the narrow type, beside a tensor or in `tl.full`,
goes through fp32 (`1.677720e+07`, the value below). -/

def integers (H X D : RegionName) : ComputeKernel := triton (H : *bf16, X : *fp32, D : *fp64) {
  h = tl.load(H)
  tl.store(H, 16842753)
  tl.atomic_add(H, -16842753)
  a = tl.cast(16842753, tl.bfloat16)
  b = tl.load(H, mask=h > 0, other=16842753)
  c = h * 16842753
  d = tl.full([], 16842753, tl.bfloat16)
  n = 16842753
  e = n.to(tl.bfloat16)
}

/-- The integer itself is rounded. -/
example (H X D : RegionName) : ((integers H X D).surfaceBody.drop 1).take 4 =
    [.store .bf16 [] (.region (Region.cast H) (.constNat 0))
        (.alg (.castFloat .real .bf16 (.const 16842753))) .none,
      .atomicAdd .bf16 [] (.region (Region.cast H) (.constNat 0))
        (.alg (.castFloat .real .bf16 (.const (-16842753)))) .none,
      .assign .bf16 [] "a" (.alg (.castFloat .real .bf16 (.const 16842753))),
      .assign .bf16 [] "b" (.alg (.load .bf16 (.region (Region.cast H) (.constNat 0))
        (.maskOther (.gt .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h"))
            (.const 0))
          (.castFloat .real .bf16 (.const 16842753)))))] := rfl

/-- The fp32 value is rounded. -/
example (H X D : RegionName) : ((integers H X D).surfaceBody.drop 5).take 2 =
    [.assign .bf16 [] "c" (.alg (.mul .bf16 .nil (.ref .bf16 [] "h") (.constFloat .bf16 16842752.0))),
      .assign .bf16 [] "d" (.alg (.full [] (.castFloat .real .bf16 (.const 16842752.0))))] := rfl

/-- A variable that holds an integer is an int32 tensor. -/
example (H X D : RegionName) : (integers H X D).surfaceBody.drop 7 =
    [.assign .int [] "n" (.alg (.constInt 16842753)),
      .assign .bf16 [] "e" (.alg (.castFloat .real .bf16
        (.withPrecision .real .fp64 (.intToReal (.ref .int [] "n")))))] := rfl

/-- fp64 storage holds the integer `2^24 + 1`; fp32 storage does not. A float is
an fp32 tensor before it is converted to fp64. -/
def wide (X D : RegionName) : ComputeKernel := triton (X : *fp32, D : *fp64) {
  tl.atomic_add(D, 16777217)
  a = tl.atomic_max(D, 16777217)
  tl.atomic_add(X, 16777217)
  tl.atomic_add(D, 16777217.0)
  tl.store(D, 16777217)
  tl.store(D, 0.1)
  b = tl.load(D, mask=False, other=16777217)
}

example (X D : RegionName) : (wide X D).surfaceBody =
    [.atomicAdd .real [] (.region D (.constNat 0))
        (.compute (.alg .fp64 (.intToReal (.full [] (.constInt 16777217))))) .none,
      .assign .real [] "__atomic_operand_0"
        (.compute (.alg .fp64 (.intToReal (.full [] (.constInt 16777217))))),
      .atomicRMW .max .real [] (.region D (.constNat 0))
        (.alg (.ref .real [] "__atomic_operand_0")) none .none (some "a"),
      .atomicAdd .real [] (.region X (.constNat 0))
        (.alg (.castFloat .fp32 .real (.constFloat .fp32 16777217))) .none,
      .atomicAdd .real [] (.region D (.constNat 0))
        (.alg (.castFloat .fp32 .real (.constFloat .fp32 16777217.0))) .none,
      .store .real [] (.region D (.constNat 0))
        (.compute (.full [] (.alg .fp64 (.const 16777217)))) .none,
      .store .real [] (.region D (.constNat 0))
        (.alg (.castFloat .fp32 .real (.constFloat .fp32 0.1))) .none,
      .assign .real [] "b" (.compute (.alg .fp64 (.load .real (.region D (.constNat 0))
        (.maskOther (.constBool Bool.false) (.const 16777217)))))] := rfl

/-- A named integer is an int32 tensor. -/
def named (H : RegionName) (K : Int) : ComputeKernel := triton (H : *bf16) {
  tl.store(H, K)
  tl.atomic_add(H, K)
}

example (H : RegionName) (K : Int) : (named H K).surfaceBody =
    [.store .bf16 [] (.region (Region.cast H) (.constNat 0)) (.alg (.castFloat .real .bf16
        (.withPrecision .real .fp64 (.intToReal (.constInt K))))) .none,
      .atomicAdd .bf16 [] (.region (Region.cast H) (.constNat 0)) (.alg (.castFloat .real .bf16
        (.withPrecision .real .fp64 (.intToReal (.constInt K))))) .none] := rfl

/-- A named float is an fp32 tensor. -/
def namedFloat (D : RegionName) (c : ℝ) : ComputeKernel := triton (D : *fp64) {
  tl.store(D, c)
  tl.atomic_add(D, c)
}

example (D : RegionName) (c : ℝ) : (namedFloat D c).surfaceBody =
    [.store .real [] (.region D (.constNat 0))
        (.alg (.castFloat .fp32 .real (.constFloat .fp32 c))) .none,
      .atomicAdd .real [] (.region D (.constNat 0))
        (.alg (.castFloat .fp32 .real (.constFloat .fp32 c))) .none] := rfl

end VeriTile.Tests.LiteralThroughFP32
