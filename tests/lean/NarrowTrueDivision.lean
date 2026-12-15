import VeriTile.Triton.DSL

/-! A bf16 or fp16 tensor divided by a Python number, or a Python number
divided by one. Triton 3.7.1 extends the tensor to fp32, makes the number an
fp32 constant and divides in fp32 (`arith.extf`, then `arith.divf` on f32, with
the constant `dense<1.000000e-01> : tensor<..xf32>` for `0.1`; checked by offline
compilation for `sm_90`). The quotient is therefore the same as with an explicit
`.to(tl.float32)`, and the division carries fp32 precision. -/
namespace VeriTile.Tests.NarrowTrueDivision
open VeriTile.Triton

def overFloat (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  i = tl.arange(0, 4)
  r = tl.load(X + i) / 3.0
}

def overFloatExplicit (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  i = tl.arange(0, 4)
  r = tl.load(X + i).to(tl.float32) / 3.0
}

/-- The division of an fp16 tensor by a Python float is an fp32 division. -/
example (X : RegionName) :
    (overFloat X).surfaceBody[1]? = some (.assign .real [4] "r"
      (.compute (.alg .fp32 (.div .real .scalarR
        (.castFloat .fp16 .real
          (.load .fp16 ((MemAccess.region { name := X }).cast (.ref .nat [4] "i")) .none))
        (.const 3.0))))) := rfl

example (X : RegionName) :
    (overFloat X).surfaceBody = (overFloatExplicit X).surfaceBody := rfl

def bf16OverFloat (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  i = tl.arange(0, 4)
  r = tl.load(X + i) / 0.1
}

def bf16OverFloatExplicit (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  i = tl.arange(0, 4)
  r = tl.load(X + i).to(tl.float32) / 0.1
}

example (X : RegionName) :
    (bf16OverFloat X).surfaceBody = (bf16OverFloatExplicit X).surfaceBody := rfl

def floatOver (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  i = tl.arange(0, 4)
  r = 0.1 / tl.load(X + i)
}

def floatOverExplicit (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  i = tl.arange(0, 4)
  r = 0.1 / tl.load(X + i).to(tl.float32)
}

/-- A Python float divided by an fp16 tensor is an fp32 division too. -/
example (X : RegionName) :
    (floatOver X).surfaceBody = (floatOverExplicit X).surfaceBody := rfl

def overInteger (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  i = tl.arange(0, 4)
  r = tl.load(X + i) / -2049
}

def overIntegerExplicit (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  i = tl.arange(0, 4)
  r = tl.load(X + i).to(tl.float32) / -2049
}

/-- A Python integer stays an fp32 constant: `2049` is not rounded to bf16. -/
example (X : RegionName) :
    (overInteger X).surfaceBody = (overIntegerExplicit X).surfaceBody := rfl

end VeriTile.Tests.NarrowTrueDivision
