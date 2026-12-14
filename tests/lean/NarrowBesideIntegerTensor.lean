import VeriTile.Triton

/-!
A bf16 tensor beside an integer tensor is computed in fp32, as Triton 3.7.1
does; beside an integer literal it stays bf16. An fp16 tensor beside an
integer tensor stays fp16, except in a division, which is an fp32 one.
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

def others (H F I : RegionName) : ComputeKernel := triton {
  tl.region H = tl.bfloat16, F = tl.float16, I = tl.int32
  o = tl.arange(0, 4)
  h = tl.load(H + o)
  f = tl.load(F + o)
  v = tl.load(I + o)
  product = f * v
  below = f < v
  wide = h < v
  larger = tl.maximum(h, v)
  chosen = tl.where(o > 1, f, v)
}

/-- An fp16 tensor times an integer tensor is an fp16 product. -/
example (H F I : RegionName) : ∃ e, (others H F I).surfaceBody[4]? =
    some (.assign .fp16 [4] "product" e) := ⟨_, rfl⟩

/-- fp16 is compared in fp16, bf16 in fp32. -/
example (H F I : RegionName) : ∃ (x y : Op .fp16 [4]), (others H F I).surfaceBody[5]? =
    some (.assign .bool [4] "below" (.alg (.lt .fp16 Broadcast.nil.consSame x y))) := ⟨_, _, rfl⟩

example (H F I : RegionName) : ∃ (x y : Op .real [4]), (others H F I).surfaceBody[6]? =
    some (.assign .bool [4] "wide" (.alg (.lt .real Broadcast.nil.consSame x y))) := ⟨_, _, rfl⟩

example (H F I : RegionName) : ∃ e, (others H F I).surfaceBody[7]? =
    some (.assign .real [4] "larger" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

example (H F I : RegionName) : ∃ e, (others H F I).surfaceBody[8]? =
    some (.assign .fp16 [4] "chosen" e) := ⟨_, rfl⟩

end VeriTile.Tests.NarrowBesideIntegerTensor
