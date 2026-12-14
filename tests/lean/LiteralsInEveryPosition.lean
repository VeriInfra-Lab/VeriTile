import VeriTile.Triton.DSL

/-! Literal arithmetic outside `+ - * /`, and a narrow tensor compared with a
Python float. Python folds `0.1 * 0.3` wherever it stands. Triton 3.7.1
compares a bf16 or fp16 tensor with a Python number, or with an fp32 tensor, in
fp32 ("comparison of a narrow tensor" in
`experiments/floating_point/triton_source_facts/report.txt`). -/
namespace VeriTile.Tests.LiteralsInEveryPosition
open VeriTile.Triton

def positions (X Y O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.region Y = tl.bfloat16
  tl.region O = tl.float32
  x = tl.load(X)
  y = tl.load(Y)
  r0 = tl.where(x < 0.1 * 0.3, 0.1 * 0.3, x)
  r1 = tl.where(y > 0.3, y, 0.1 + 0.2)
  r2 = y > x
  r3 = 0.3 <= y
  r4 = y > 0
  tl.store(O, 0.1 * 0.3)
}

example (X Y O : RegionName) :
    (positions X Y O).surfaceBody[2]? = some (.assign .real [] "r0" (.compute (.alg .fp32
      (.where (.lt .real .nil (.ref .real [] "x") (.castFloat .fp32 .real (.constFloat .fp32 0.03))) (.const 0.03)
        (.ref .real [] "x"))))) := rfl

/-- The comparison is in fp32; the selected literal is bf16. -/
example (X Y O : RegionName) :
    (positions X Y O).surfaceBody[3]? = some (.assign .bf16 [] "r1" (.alg
      (.where (.gt .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "y"))
          (.castFloat .fp32 .real (.constFloat .fp32 0.3)))
        (.ref .bf16 [] "y")
        (.constFloat .bf16 0.3000000000000000444089209850062616169452667236328125)))) := rfl

example (X Y O : RegionName) :
    (positions X Y O).surfaceBody[4]? = some (.assign .bool [] "r2" (.alg
      (.gt .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "y")) (.ref .real [] "x")))) := rfl

example (X Y O : RegionName) :
    (positions X Y O).surfaceBody[5]? = some (.assign .bool [] "r3" (.alg
      (.le .real .nil (.castFloat .fp32 .real (.constFloat .fp32 0.3)) (.castFloat .bf16 .real (.ref .bf16 [] "y"))))) := rfl

example (X Y O : RegionName) :
    (positions X Y O).surfaceBody[6]? = some (.assign .bool [] "r4" (.alg
      (.gt .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "y")) (.const 0)))) := rfl

end VeriTile.Tests.LiteralsInEveryPosition
