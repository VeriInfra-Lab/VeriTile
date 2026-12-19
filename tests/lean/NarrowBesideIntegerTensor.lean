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

/-! ### Zero-dimensional integer tensors

A variable assigned an integer literal, a load, `tl.program_id`, a conversion
and arithmetic on them are int32 tensors in Triton 3.7.1 even without a shape;
a literal, literal arithmetic, a constexpr and a `tl.static_range` index are
Python integers. Parentheses change nothing, and either operand may be the
integer one (`control_flow_precision.txt`, section "mixed operands"). -/

def scalars (H F I : RegionName) (C : Nat) : ComputeKernel := triton {
  tl.region H = tl.bfloat16, F = tl.float16, I = tl.int32
  h = tl.load(H)
  f = tl.load(F)
  a = 3
  named = h * a
  paren = h * (a)
  swapped = (a) * h
  loaded = h * tl.load(I)
  pid = h * tl.program_id(0)
  fp16 = f * a
  fp16Loaded = f * tl.load(I)
  literal = h * 3
  folded = h * (1 + 2)
  tenth = h * 0.1
  constant = h * $(C)
}

example (H F I : RegionName) (C : Nat) : (scalars H F I C).surfaceBody[3]? = some (.assign .real [] "named"
    (.compute (.alg .fp32 (.mul .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h"))
      (.intToReal (.ref .int [] "a")))))) := rfl

example (H F I : RegionName) (C : Nat) : (scalars H F I C).surfaceBody[4]? = some (.assign .real [] "paren"
    (.compute (.alg .fp32 (.mul .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h"))
      (.intToReal (.ref .int [] "a")))))) := rfl

example (H F I : RegionName) (C : Nat) : (scalars H F I C).surfaceBody[5]? = some (.assign .real [] "swapped"
    (.compute (.alg .fp32 (.mul .real .nil (.intToReal (.ref .int [] "a"))
      (.castFloat .bf16 .real (.ref .bf16 [] "h")))))) := rfl

example (H F I : RegionName) (C : Nat) : (scalars H F I C).surfaceBody[6]? = some (.assign .real [] "loaded"
    (.compute (.alg .fp32 (.mul .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h"))
      (.intToReal (.load .int (.region I (.constNat 0)) .none)))))) := rfl

example (H F I : RegionName) (C : Nat) : (scalars H F I C).surfaceBody[7]? = some (.assign .real [] "pid"
    (.compute (.alg .fp32 (.mul .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h"))
      (.natToReal (.programId 0)))))) := rfl

/-- Beside fp16 the integer becomes fp16: `sitofp i32 to f16`, then an fp16
product. The int32 variable is converted with its width. -/
example (H F I : RegionName) (C : Nat) : ∃ x, (scalars H F I C).surfaceBody[8]? = some (.assign .fp16 [] "fp16"
    (.alg (.mul .fp16 .nil (.withPrecision .fp16 .fp32 (.ref .fp16 [] "f")) x))) := ⟨_, rfl⟩

example (H F I : RegionName) (C : Nat) : (scalars H F I C).surfaceBody[9]? = some (.assign .fp16 [] "fp16Loaded"
    (.alg (.mul .fp16 .nil (.withPrecision .fp16 .fp32 (.ref .fp16 [] "f"))
      (.withPrecision .fp16 .fp32 (.castFloat .real .fp16 (.withPrecision .real .fp64
        (.intToReal (.load .int (.region I (.constNat 0)) .none)))))))) := rfl

/-- Python integers and floats keep the product bf16. -/
example (H F I : RegionName) (C : Nat) : ∃ x, (scalars H F I C).surfaceBody[10]? = some (.assign .bf16 [] "literal"
    (.alg (.mul .bf16 .nil (.ref .bf16 [] "h") x))) := ⟨_, rfl⟩

example (H F I : RegionName) (C : Nat) : ∃ x, (scalars H F I C).surfaceBody[11]? = some (.assign .bf16 [] "folded"
    (.alg (.mul .bf16 .nil (.ref .bf16 [] "h") x))) := ⟨_, rfl⟩

example (H F I : RegionName) (C : Nat) : ∃ x, (scalars H F I C).surfaceBody[12]? = some (.assign .bf16 [] "tenth"
    (.alg (.mul .bf16 .nil (.ref .bf16 [] "h") x))) := ⟨_, rfl⟩

example (H F I : RegionName) (C : Nat) : ∃ x, (scalars H F I C).surfaceBody[13]? = some (.assign .bf16 [] "constant"
    (.alg (.mul .bf16 .nil (.ref .bf16 [] "h") x))) := ⟨_, rfl⟩

/-- Comparisons, extrema and `tl.where` classify the operands the same way:
beside bf16 the int32 variable widens both to fp32, beside fp16 it becomes
fp16 (`cmpf f16`, `maxnumf f16`, `select f16`). -/
def scalarOthers (H F : RegionName) : ComputeKernel := triton {
  tl.region H = tl.bfloat16, F = tl.float16
  h = tl.load(H)
  f = tl.load(F)
  a = 3
  below = h < a
  larger = tl.maximum(h, a)
  chosen = tl.where(h < h, h, a)
  chosenLiteral = tl.where(h < h, h, 3)
  below16 = f < a
  larger16 = tl.maximum(f, a)
  chosen16 = tl.where(f < f, f, a)
}

example (H F : RegionName) : (scalarOthers H F).surfaceBody[3]? = some (.assign .bool [] "below"
    (.alg (.lt .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h"))
      (.withPrecision .real .fp32 (.intToReal (.ref .int [] "a")))))) := rfl

example (H F : RegionName) : (scalarOthers H F).surfaceBody[4]? = some (.assign .real [] "larger"
    (.compute (.alg .fp32 (.maximumFloat .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "h"))
      (.intToReal (.ref .int [] "a")))))) := rfl

example (H F : RegionName) : ∃ c, (scalarOthers H F).surfaceBody[5]? = some (.assign .real [] "chosen"
    (.compute (.alg .fp32 (.where c (.castFloat .bf16 .real (.ref .bf16 [] "h"))
      (.intToReal (.ref .int [] "a")))))) := ⟨_, rfl⟩

example (H F : RegionName) : ∃ e, (scalarOthers H F).surfaceBody[6]? = some (.assign .bf16 [] "chosenLiteral" e) :=
  ⟨_, rfl⟩

example (H F : RegionName) : ∃ x, (scalarOthers H F).surfaceBody[7]? = some (.assign .bool [] "below16"
    (.alg (.lt .fp16 .nil (.ref .fp16 [] "f") x))) := ⟨_, rfl⟩

example (H F : RegionName) : ∃ e, (scalarOthers H F).surfaceBody[8]? = some (.assign .fp16 [] "larger16" e) :=
  ⟨_, rfl⟩

example (H F : RegionName) : ∃ e, (scalarOthers H F).surfaceBody[9]? = some (.assign .fp16 [] "chosen16" e) :=
  ⟨_, rfl⟩

/-- A `tl.static_range` index is a Python integer: beside bf16 the product
stays bf16 (`mulf bf16`). -/
def staticIndex (H O : RegionName) : ComputeKernel := triton {
  tl.region H = tl.bfloat16, O = tl.bfloat16
  h = tl.load(H)
  r = h
  for j in tl.static_range(2) { r = h * j }
  tl.store(O, r)
}

example (H O : RegionName) : ∃ x, (staticIndex H O).surfaceBody[3]? = some (.assign .bf16 [] "r"
    (.alg (.mul .bf16 .nil (.ref .bf16 [] "h") x))) := ⟨_, rfl⟩

/- Integer arithmetic has no recorded width in the DSL. Triton makes
`a + 1` int32 here. Any integer of at most 64 bits converts to fp16 with
one rounding, which the conversion through fp64 gives, so the width is not
needed (see `NarrowBesideInt64`). bf16 is not reached that way and stays
rejected. -/
#guard_msgs (error) in
example (F : RegionName) : ComputeKernel := triton {
  tl.region F = tl.float16
  f = tl.load(F)
  a = 3
  r = f * (a + 1)
}

/-- error: integer-to-float cast requires an explicit FP32 or FP64 destination -/
#guard_msgs (error) in
example (F : RegionName) : ComputeKernel := triton {
  tl.region F = tl.bfloat16
  f = tl.load(F)
  a = 3
  r = f * (a + 1)
}

end VeriTile.Tests.NarrowBesideIntegerTensor
