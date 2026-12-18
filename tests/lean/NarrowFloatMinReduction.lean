import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.NarrowFloatMinReduction
open VeriTile.Triton

/-! Triton 3.7.1 `standard.min` converts a sub-32-bit floating input to fp32
before a value-only reduction, as `standard.max` does
(https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/language/standard.py#L236).
The DSL inserts the same conversion instead of rejecting the program. -/

def halfMin (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float16
  inp = tl.load(x + tl.arange(0, $(B)))
  lo = tl.min(inp, axis=0)
}

def bfloatMin (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.bfloat16
  inp = tl.load(x + tl.arange(0, $(B)))
  lo = tl.min(inp)
}

def halfMax (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float16
  inp = tl.load(x + tl.arange(0, $(B)))
  hi = tl.max(inp, axis=0)
}

/-- The fp16 tile is widened and reduced in fp32; the result is an fp32 value. -/
example (x : RegionName) (B : Nat) :
    (halfMin x B).surfaceBody.getLast? = some
      (.assign .real [] "lo" (.compute (.alg .fp32
        (.reduceMin ⟨0, by simp⟩ Bool.false
          (.castFloat .fp16 .real (.ref .fp16 [B] "inp")))))) := rfl

/-- A bf16 tile without an axis is reduced the same way. -/
example (x : RegionName) (B : Nat) :
    (bfloatMin x B).surfaceBody.getLast? = some
      (.assign .real [] "lo" (.compute (.alg .fp32
        (.reduceMin ⟨0, by simp⟩ Bool.false
          (.castFloat .bf16 .real (.ref .bf16 [B] "inp")))))) := rfl

/-- `tl.max` on the same input has the same conversion and precision. -/
example (x : RegionName) (B : Nat) :
    (halfMax x B).surfaceBody.getLast? = some
      (.assign .real [] "hi" (.compute (.alg .fp32
        (.reduceMax ⟨0, by simp⟩ Bool.false
          (.castFloat .fp16 .real (.ref .fp16 [B] "inp")))))) := rfl

#guard_msgs (drop info) in
#auditModuleAxioms

end VeriTile.Tests.NarrowFloatMinReduction
