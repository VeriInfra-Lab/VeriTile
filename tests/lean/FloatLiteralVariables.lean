import VeriTile.Triton

/-!
A variable assigned a Python float is an fp32 tensor in Triton 3.7.1: it
holds the literal's fp32 value, and arithmetic on it is fp32 arithmetic.
-/

namespace VeriTile.Tests.FloatLiteralVariables

open VeriTile.Triton

def scalars (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I)
  r = 0.1
  a = r * 2.5
  b = i * r
  half = 0.5
  c = half * 3
}

/-- The variable holds the fp32 value of `0.1`. -/
example (I : RegionName) : (scalars I).surfaceBody[1]? = some (.assign .real [] "r"
    (.alg (.const 0.100000001490116119384765625))) := rfl

example (I : RegionName) : (scalars I).surfaceBody[2]? = some (.assign .real [] "a"
    (.compute (.alg .fp32 (.mul .real .nil (.ref .real [] "r") (.const 2.5))))) := rfl

example (I : RegionName) : (scalars I).surfaceBody[3]? = some (.assign .real [] "b"
    (.compute (.alg .fp32 (.mul .real .nil (.intToReal (.ref .int [] "i")) (.ref .real [] "r"))))) := rfl

/-- A literal fp32 represents exactly is written as it stands. -/
example (I : RegionName) : (scalars I).surfaceBody[4]? = some (.assign .real [] "half"
    (.alg (.const 0.5))) := rfl

example (I : RegionName) : (scalars I).surfaceBody[5]? = some (.assign .real [] "c"
    (.compute (.alg .fp32 (.mul .real .nil (.ref .real [] "half") (.const 3))))) := rfl

def afterLoop : ComputeKernel := triton {
  r = 0.0
  for j in range(4) {
    r = r + 1.5
  }
  q = r + 1.0
}

/-- The update inside the loop and the sum after it are fp32 sums. -/
example : afterLoop.surfaceBody[2]? = some (.assign .real [] "q"
    (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "r") (.const 1.0))))) := rfl

def chosen (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I)
  r = (17.0 if i > 0 else 0.1)
  q = r * 2.5
}

example (I : RegionName) : (chosen I).surfaceBody[1]? = some (.assign .real [] "r"
    (.alg (.ite (.gt .int .nil (.ref .int [] "i") (.constInt 0))
      (.const 17.0) (.const 0.100000001490116119384765625)))) := rfl

example (I : RegionName) : (chosen I).surfaceBody[2]? = some (.assign .real [] "q"
    (.compute (.alg .fp32 (.mul .real .nil (.ref .real [] "r") (.const 2.5))))) := rfl

/-- Beside a bf16 tensor the variable is an fp32 tensor: `r = 0.1; h * r` is
an fp32 product of the widened `h`, while `h * 0.1` is a bf16 one (Triton
3.7.1: `extf bf16 to f32; mulf f32` and `mulf bf16`). Through a loop or an
`if` the variable keeps that fp32 type. -/
def besideBF16 (H : RegionName) : ComputeKernel := triton {
  tl.region H = tl.bfloat16
  h = tl.load(H)
  r = 0.1
  named = h * r
  inline = h * 0.1
  for j in range(2) {
    r = r * 2.0
  }
  if tl.program_id(0) > 0 {
    r = r + 1.0
  }
  after = h * r
}

example (H : RegionName) : (besideBF16 H).surfaceBody[2]? = some (.assign .real [] "named"
    (.compute (.alg .fp32 (.mul .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h")) (.ref .real [] "r"))))) := rfl

example (H : RegionName) : ∃ x, (besideBF16 H).surfaceBody[3]? = some (.assign .bf16 [] "inline"
    (.alg (.mul .bf16 .nil (.ref .bf16 [] "h") x))) := ⟨_, rfl⟩

example (H : RegionName) : (besideBF16 H).surfaceBody[6]? = some (.assign .real [] "after"
    (.compute (.alg .fp32 (.mul .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h")) (.ref .real [] "r"))))) := rfl

end VeriTile.Tests.FloatLiteralVariables
