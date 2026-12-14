import VeriTile.Triton.DSL

/-! `tl.fma` on three operands of one narrow type. Triton 3.7.1 emits one
fused operation at that type (`fma.rn.bf16`, `fma.rn.f16`) with a result of
that type. -/
namespace VeriTile.Tests.NarrowFMA
open VeriTile.Triton

def bf16FMA (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16, Y = tl.bfloat16, Z = tl.bfloat16
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  r = tl.fma(x, y, z)
}

example (X Y Z : RegionName) :
    (bf16FMA X Y Z).surfaceBody[3]? = some (.assign .bf16 [] "r"
      (.fmaTyped .bf16 .nil .nil (.alg (.ref .bf16 [] "x")) (.alg (.ref .bf16 [] "y"))
        (.alg (.ref .bf16 [] "z")))) := rfl

def fp16FMA (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16, Y = tl.float16, Z = tl.float16
  x = tl.load(X)
  y = tl.load(Y)
  z = tl.load(Z)
  r = tl.fma(x, y, z)
}

example (X Y Z : RegionName) :
    (fp16FMA X Y Z).surfaceBody[3]? = some (.assign .fp16 [] "r"
      (.fmaTyped .fp16 .nil .nil (.alg (.ref .fp16 [] "x")) (.alg (.ref .fp16 [] "y"))
        (.alg (.ref .fp16 [] "z")))) := rfl

end VeriTile.Tests.NarrowFMA
