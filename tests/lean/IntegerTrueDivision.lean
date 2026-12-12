import VeriTile.Triton.DSL

/-! Triton's `/` on two integers is true division: both operands are converted
to fp32 and the quotient is an fp32 value. `//` stays an integer division. The
Triton behaviour is recorded in
`experiments/floating_point/triton_source_facts/report.txt`. -/
namespace VeriTile.Tests.IntegerTrueDivision
open VeriTile.Triton

def indexOverLiteral (Y : RegionName) : ComputeKernel := triton {
  tl.region Y = tl.float32
  i = tl.arange(0, 4)
  r = i / 2
  tl.store(Y + i, r)
}

/-- An index divided by an integer literal is an fp32 quotient. -/
example (Y : RegionName) :
    (indexOverLiteral Y).surfaceBody[1]? = some (.assign .real [4] "r"
      (.compute (.alg .fp32 (.div .real .scalarR
        (.natToReal (.ref .nat [4] "i"))
        (.castFloat .real .real (.const 2)))))) := rfl

def signedOverIndex (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32, Y = tl.float32
  i = tl.arange(0, 4)
  x = tl.load(X + i)
  r = x / i
  tl.store(Y + i, r)
}

/-- Two integer tiles are both converted before the division. -/
example (X Y : RegionName) :
    (signedOverIndex X Y).surfaceBody[2]? = some (.assign .real [4] "r"
      (.compute (.alg .fp32 (.div .real (.consSame .nil)
        (.intToReal (.ref .int [4] "x"))
        (.natToReal (.ref .nat [4] "i")))))) := rfl

def floorDivision (Y : RegionName) : ComputeKernel := triton {
  tl.region Y = tl.int32
  i = tl.arange(0, 4)
  r = i // 2
  tl.store(Y + i, r)
}

/-- `//` is unchanged: an integer division with an integer result. -/
example (Y : RegionName) :
    (floorDivision Y).surfaceBody[1]? = some (.assign .nat [4] "r"
      (.alg (.floorDiv .nat .scalarR (.ref .nat [4] "i") (.constNat 2)))) := rfl

end VeriTile.Tests.IntegerTrueDivision
