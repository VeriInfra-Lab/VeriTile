import VeriTile.Triton

/-!
The operand of an atomic is converted to the pointer's element type, and
Triton 3.7.1 has atomics for some element types only.
-/

namespace VeriTile.Tests.AtomicOperandTypes

open VeriTile.Triton

def converted (X H I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, H = tl.bfloat16, I = tl.int32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  i = tl.load(I + o)
  tl.atomic_add(X + o, i)
  tl.atomic_add(I + o, x)
  tl.atomic_add(H + o, x)
  tl.atomic_add(X + o, x)
}

/-- An int32 operand of an fp32 atomic is converted to fp32. -/
example (X H I : RegionName) : (converted X H I).surfaceBody[3]? = some (.atomicAdd .real [4]
    (.region X (.ref .nat [4] "o")) (.compute (.alg .fp32 (.intToReal (.ref .int [4] "i")))) .none) := rfl

/-- A float operand of an int32 atomic is truncated to an integer. -/
example (X H I : RegionName) : ∃ e, (converted X H I).surfaceBody[4]? = some (.atomicAdd .int [4]
    (.region (Region.cast I) (.ref .nat [4] "o")) (.alg (.floatToInt (some .fp32) .real 32 e)) .none
    (some ⟨IntType.i32, FitKind.wraps⟩)) :=
  ⟨_, rfl⟩

/-- An fp32 operand of a bf16 atomic is rounded to bf16. -/
example (X H I : RegionName) : ∃ e, (converted X H I).surfaceBody[5]? = some (.atomicAdd .bf16 [4]
    (.region (Region.cast H) (.ref .nat [4] "o")) (.alg (.castFloat .real .bf16 e)) .none) := ⟨_, rfl⟩

/-- An operand of the element type is used as it stands. -/
example (X H I : RegionName) : (converted X H I).surfaceBody[6]? = some (.atomicAdd .real [4]
    (.region X (.ref .nat [4] "o")) (.compute (.alg .fp32 (.ref .real [4] "x"))) .none) := rfl

/-- error: tl.atomic_add: an 8-bit or 16-bit integer element type: Triton rejects this -/
#guard_msgs (error) in
def bytes (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint8
  o = tl.arange(0, 4)
  u = tl.load(U + o)
  tl.atomic_add(U + o, u)
}

/-- error: tl.atomic_xchg: a bf16, fp16 or 8-bit floating element type: Triton rejects this (only tl.atomic_add accepts bf16 and fp16) -/
#guard_msgs (error) in
def narrowExchange (H : RegionName) : ComputeKernel := triton {
  tl.region H = tl.bfloat16
  o = tl.arange(0, 4)
  h = tl.load(H + o)
  tl.atomic_xchg(H + o, h)
}

/-- error: tl.atomic_add: an 8-bit or 16-bit integer element type: Triton rejects this -/
#guard_msgs (error) in
def shorts (S : RegionName) : ComputeKernel := triton {
  tl.region S = tl.int16
  o = tl.arange(0, 4)
  s = tl.load(S + o)
  tl.atomic_add(S + o, s)
}

/-- error: tl.atomic_or: a bf16, fp16 or 8-bit floating element type: Triton rejects this (only tl.atomic_add accepts bf16 and fp16) -/
#guard_msgs (error) in
def halfOr (H : RegionName) : ComputeKernel := triton {
  tl.region H = tl.float16
  o = tl.arange(0, 4)
  h = tl.load(H + o)
  tl.atomic_or(H + o, h)
}

/-- A Python float operand is an fp32 constant, as Triton 3.7.1 types it:
0.1 exchanged into fp32 or fp64 storage is the fp32 value of 0.1, and so is
0.1 added; 0.5 is exact in fp32 and stays a literal. -/
def tenth (X D : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, D = tl.float64
  o = tl.arange(0, 4)
  r = tl.atomic_xchg(X + o, 0.1)
  q = tl.atomic_xchg(D + o, 0.1)
  tl.atomic_add(X + o, 0.1)
  h = tl.atomic_xchg(X + o, 0.5)
}

example (X D : RegionName) :
    (tenth X D).surfaceBody.drop 1 =
      [.atomicRMW .xchg .real [4] (.region X (.ref .nat [4] "o"))
          (.alg ((Op.castFloat FloatDType.fp32 FloatDType.real
            (Op.constFloat FloatDType.fp32 0.1)).broadcast [4])) none .none (some "r"),
        .atomicRMW .xchg .real [4] (.region D (.ref .nat [4] "o"))
          (.alg ((Op.castFloat FloatDType.fp32 FloatDType.real
            (Op.constFloat FloatDType.fp32 0.1)).broadcast [4])) none .none (some "q"),
        .atomicAdd .real [4] (.region X (.ref .nat [4] "o"))
          (.alg ((Op.castFloat FloatDType.fp32 FloatDType.real
            (Op.constFloat FloatDType.fp32 0.1)).broadcast [4])) .none,
        .atomicRMW .xchg .real [4] (.region X (.ref .nat [4] "o"))
          (.alg ((Op.const 0.5).broadcast [4])) none .none (some "h")] := rfl

end VeriTile.Tests.AtomicOperandTypes
