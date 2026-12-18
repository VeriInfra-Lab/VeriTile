import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

/-! A Python scalar branch of `tl.where` takes the dtype of the tensor branch
(Triton keeps the tensor dtype when the scalar has the same kind). The select
therefore stays in the tensor's dtype: a narrow register rebound through
`tl.where` keeps its dtype and can be read again on the next loop iteration. -/
namespace VeriTile.Tests.WhereLiteralDType
open VeriTile.Triton

def infinityLeft (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  x = tl.load(X)
  y = tl.where(true, -inf, x)
}

def infinityLeftReference (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  x = tl.load(X)
  y = tl.where(true, (-inf).to(tl.bfloat16), x)
}

/-- The implicit conversion is the explicit cast of the scalar. -/
theorem infinityLeft_program (X : RegionName) :
    infinityLeft X = infinityLeftReference X := rfl

def infinityRight (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  x = tl.load(X)
  y = tl.where(true, x, -inf)
}

def finite (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  x = tl.load(X)
  y = tl.where(true, 0.5, x)
}

/-- The select is assigned at the tensor's dtype, not as an untyped tile. -/
theorem result_dtypes (X : RegionName) :
    (∃ e, (infinityLeft X).surfaceBody.drop 1 = [.assign .bf16 [] "y" e]) ∧
    (∃ e, (infinityRight X).surfaceBody.drop 1 = [.assign .fp16 [] "y" e]) ∧
    (∃ e, (finite X).surfaceBody.drop 1 = [.assign .bf16 [] "y" e]) :=
  ⟨⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩⟩

/-- The routing idiom: mask the selected entry and read the register again. -/
def rebound (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.bfloat16
  i = tl.arange(0, 4)
  remaining = tl.load(X + i)
  for slot in range(2) {
    top = tl.max(remaining, axis=0)
    tl.store(Y, top)
    remaining = tl.where(true, -inf, remaining)
  }
}

/-- The loop body rebinds `remaining` at bfloat16, the dtype it is read at. -/
theorem rebound_keeps_dtype (X Y : RegionName) :
    ∃ lo hi step body e, (rebound X Y).surfaceBody.drop 2 = [.forRangeDyn "slot" lo hi step body] ∧
      body.drop 2 = [.assign .bf16 [4] "remaining" e] :=
  ⟨_, _, _, _, _, rfl, rfl⟩

#axiomsClean infinityLeft_program
#axiomsClean result_dtypes
#axiomsClean rebound_keeps_dtype
end VeriTile.Tests.WhereLiteralDType
