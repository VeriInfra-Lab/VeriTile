import VeriTile.Triton

/-!
An fp16 value beside an int64 one. Triton 3.7.1 converts the integer to fp16
with one rounding (`sitofp i64 to f16`) and computes in fp16: `h + l`,
`h * l`, `h - l`, `h < l`, `tl.maximum(h, l)` and the branches of `tl.where`
(compile-only, `GPUTarget("cuda", 90, 32)`). A division and a remainder
convert both operands to fp32.

The DSL converts the integer through fp64. That is the same value: an integer
up to 2^53 in magnitude is exact in fp64, and a larger one stays at least 2^53
after rounding to fp64, far past the largest fp16 value, so both conversions
give the same infinity. The argument holds for an integer of any width up to
64 bits, so the result of integer arithmetic is converted too. It fails for
bf16, whose range reaches past 2^64, and bf16 is still rejected.
-/

namespace VeriTile.Tests.NarrowBesideInt64

open VeriTile.Triton

def wide (F L O : RegionName) : ComputeKernel := triton (F : *fp16, L : *i64, O : *fp16) {
  f = tl.load(F)
  l = tl.load(L)
  sum = f + l
  below = f < l
  cast = l.to(tl.float16)
  tl.store(O, l)
  tl.store(O, l + 1)
}

/-- The integer is converted to fp16 and the sum is an fp16 one. -/
example (F L O : RegionName) : (wide F L O).surfaceBody[2]? = some (.assign .fp16 [] "sum"
    (.alg (.add .fp16 .nil
      (.withPrecision .fp16 .fp32 (.ref .fp16 [] "f"))
      (.withPrecision .fp16 .fp32 (.castFloat .real .fp16
        (.withPrecision .real .fp64 (.intToReal (.ref .int [] "l")))))))) := rfl

/-- The comparison is an fp16 one. -/
example (F L O : RegionName) : (wide F L O).surfaceBody[3]? = some (.assign .bool [] "below"
    (.alg (.lt .fp16 .nil (.ref .fp16 [] "f")
      (.castFloat .real .fp16 (.intToReal (.ref .int [] "l")))))) := rfl

example (F L O : RegionName) : (wide F L O).surfaceBody[4]? = some (.assign .fp16 [] "cast"
    (.alg (.castFloat .real .fp16
      (.withPrecision .real .fp64 (.intToReal (.ref .int [] "l")))))) := rfl

/-- A store through an fp16 pointer converts the same way. -/
example (F L O : RegionName) : (wide F L O).surfaceBody[5]? = some (.store .fp16 []
    (.region (Region.cast O) (.constNat 0))
    (.alg (.castFloat .real .fp16
      (.withPrecision .real .fp64 (.intToReal (.ref .int [] "l"))))) .none) := rfl

/-- The result of integer arithmetic is converted as well. -/
example (F L O : RegionName) : (wide F L O).surfaceBody[6]? = some (.store .fp16 []
    (.region (Region.cast O) (.constNat 0))
    (.alg (.castFloat .real .fp16 (.withPrecision .real .fp64 (.intToReal
      (.intFit ⟨IntType.i64, .checked⟩ (.add .int .nil (.ref .int [] "l") (.constInt 1))))))) .none) := rfl

def others (F L : RegionName) : ComputeKernel := triton (F : *fp16, L : *i64) {
  o = tl.arange(0, 4)
  f = tl.load(F + o)
  l = tl.load(L + o)
  product = f * l
  larger = tl.maximum(f, l)
  chosen = tl.where(f > 0, f, l)
  quotient = f / l
}

example (F L : RegionName) : ∃ e, (others F L).surfaceBody[3]? =
    some (.assign .fp16 [4] "product" e) := ⟨_, rfl⟩

example (F L : RegionName) : ∃ e, (others F L).surfaceBody[4]? =
    some (.assign .fp16 [4] "larger" e) := ⟨_, rfl⟩

example (F L : RegionName) : ∃ e, (others F L).surfaceBody[5]? =
    some (.assign .fp16 [4] "chosen" e) := ⟨_, rfl⟩

/-- A true division converts both operands to fp32. -/
example (F L : RegionName) : ∃ e, (others F L).surfaceBody[6]? =
    some (.assign .real [4] "quotient" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

/-! ### bf16 -/

/-- error: the DSL does not model the conversion of a 64-bit integer, or of an integer whose width it does not know, to tl.bfloat16 or a type parameter; convert to tl.float32 first -/
#guard_msgs in
def int64ToBF16 (L : RegionName) : ComputeKernel := triton (L : *i64) {
  l = tl.load(L)
  r = l.to(tl.bfloat16)
}

/-- error: the DSL does not model the conversion of a 64-bit integer, or of an integer whose width it does not know, to tl.bfloat16 or a type parameter; convert to tl.float32 first -/
#guard_msgs in
def int64StoreBF16 (L O : RegionName) : ComputeKernel := triton (L : *i64, O : *bf16) {
  l = tl.load(L)
  tl.store(O, l)
}

end VeriTile.Tests.NarrowBesideInt64
