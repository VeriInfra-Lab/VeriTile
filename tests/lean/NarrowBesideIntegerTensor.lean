import VeriTile.Triton

/-!
A bf16 tensor beside an integer tensor is computed in fp32, as Triton 3.7.1
does; beside an integer literal it stays bf16. An fp16 tensor beside an
integer tensor is divided in fp32.
-/

namespace VeriTile.Tests.NarrowBesideIntegerTensor

open VeriTile.Triton

def mixed (H F I : RegionName) : ComputeKernel := triton {
  tl.region H = tl.bfloat16, F = tl.float16, I = tl.int32
  o = tl.arange(0, 4)
  h = tl.load(H + o)
  f = tl.load(F + o)
  v = tl.load(I + o)
  a = 3
  tensor = h * v
  named = h * a
  inline = h * 3
  quotient = f / v
}

/-- Both operands are converted to fp32 and the product is an fp32 one. -/
example (H F I : RegionName) : ∃ e, (mixed H F I).surfaceBody[5]? =
    some (.assign .real [4] "tensor" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

/-- A variable assigned an integer literal is an integer tensor too. -/
example (H F I : RegionName) : ∃ e, (mixed H F I).surfaceBody[6]? =
    some (.assign .real [4] "named" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

/-- Beside the literal itself the product stays bf16. -/
example (H F I : RegionName) : (mixed H F I).surfaceBody[7]? = some (.assign .bf16 [4] "inline"
    (.alg (.mul .bf16 .scalarR (.ref .bf16 [4] "h") (.constFloat .bf16 3)))) := rfl

example (H F I : RegionName) : ∃ e, (mixed H F I).surfaceBody[8]? =
    some (.assign .real [4] "quotient" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

/-- error: arithmetic: dtype mismatch -/
#guard_msgs (error) in
def fp16Product (F I : RegionName) : ComputeKernel := triton {
  tl.region F = tl.float16, I = tl.int32
  o = tl.arange(0, 4)
  f = tl.load(F + o)
  v = tl.load(I + o)
  q = f * v
}

end VeriTile.Tests.NarrowBesideIntegerTensor
