import VeriTile.Triton

/-!
Operations that only move or accumulate elements keep the floating
precision of their operand, as in Triton 3.7.1: arithmetic on the result is
arithmetic in the operand's type.
-/

namespace VeriTile.Tests.StructuralOpsPrecision

open VeriTile.Triton

def afterFlip (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  r = tl.flip(x * 2.5, dim=0)
  q = r + 1.0
}

/-- The product inside the flip is an fp32 product. -/
example (X : RegionName) : ∃ e, (afterFlip X).surfaceBody[2]? =
    some (.assign .real [4] "r" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

/-- The sum after the flip is an fp32 sum. -/
example (X : RegionName) : (afterFlip X).surfaceBody[3]? = some (.assign .real [4] "q"
    (.compute (.alg .fp32 (.add .real .scalarR (.ref .real [4] "r") (.const 1.0))))) := rfl

def afterOthers (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  m = x[:, None] * x[None, :]
  a = tl.trans(m)
  qa = a + 1.0
  b = tl.cumsum(x, axis=0)
  qb = b + 1.0
  c = tl.sort(x)
  qc = c + 1.0
  d = tl.zeros_like(x)
  qd = d + 1.0
}

example (X : RegionName) : (afterOthers X).surfaceBody[4]? = some (.assign .real [4, 4] "qa"
    (.compute (.alg .fp32 (.add .real .scalarR (.ref .real [4, 4] "a") (.const 1.0))))) := rfl

example (X : RegionName) : (afterOthers X).surfaceBody[6]? = some (.assign .real [4] "qb"
    (.compute (.alg .fp32 (.add .real .scalarR (.ref .real [4] "b") (.const 1.0))))) := rfl

example (X : RegionName) : (afterOthers X).surfaceBody[8]? = some (.assign .real [4] "qc"
    (.compute (.alg .fp32 (.add .real .scalarR (.ref .real [4] "c") (.const 1.0))))) := rfl

example (X : RegionName) : (afterOthers X).surfaceBody[10]? = some (.assign .real [4] "qd"
    (.compute (.alg .fp32 (.add .real .scalarR (.ref .real [4] "d") (.const 1.0))))) := rfl

def narrow (H : RegionName) : ComputeKernel := triton {
  tl.region H = tl.bfloat16
  o = tl.arange(0, 4)
  h = tl.load(H + o)
  s = tl.sort(h)
  c = tl.cumsum(h, axis=0)
  qc = c + 1.0
}

/-- A sorted bf16 tensor is a bf16 tensor. -/
example (H : RegionName) : ∃ e, (narrow H).surfaceBody[2]? =
    some (.assign .bf16 [4] "s" e) := ⟨_, rfl⟩

/-- The prefix sum of a bf16 tensor is accumulated in fp32. -/
example (H : RegionName) : ∃ e, (narrow H).surfaceBody[3]? =
    some (.assign .real [4] "c" (.compute (.alg .fp32 e))) := ⟨_, rfl⟩

example (H : RegionName) : (narrow H).surfaceBody[4]? = some (.assign .real [4] "qc"
    (.compute (.alg .fp32 (.add .real .scalarR (.ref .real [4] "c") (.const 1.0))))) := rfl

end VeriTile.Tests.StructuralOpsPrecision
