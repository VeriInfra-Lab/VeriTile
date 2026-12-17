import VeriTile.Triton

/-!
`tl.sum` of an integer tile. Triton 3.7.1 gives int32 for int8 and int32
values and keeps int64. Triton adds the lanes pairwise in a reduction tree
whose order is not specified, and `debug=True` checks every addition. Every
partial sum lies between the sum of the negative lanes and the sum of the
positive lanes, so the DSL records both, and the total, as checked results of
the result type: with `debug=True` a signed sum below 64 bits has a value only
when all three lie in the type, and without it the total wraps, which every
order of addition gives. A sum of `tl.uint32` values or of nonnegative indices
records the total, and the result of a uint32 reduction is uint32.
-/

namespace VeriTile.Tests.IntegerSumReduction

open VeriTile.Triton TileShape

/-- The reduction adds the lanes, negative ones included. -/
theorem signed_sum :
    discreteSum (shape := [2]) (β := Int) ⟨0, by simp⟩ Bool.false
      (fun i => if i.1.val = 0 then -7 else 5) = some (fun _ => -2) := by
  simp only [discreteSum, Option.some.injEq]
  funext i
  change (∑ k : Fin 2, if k.val = 0 then (-7 : Int) else 5) = -2
  norm_num [Fin.sum_univ_two]

def signed (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  offs = tl.arange(0, 4)
  i = tl.load(I + offs)
  total = tl.sum(i, axis=0)
  count = tl.sum(offs, axis=0)
}

abbrev i : Op .int [4] := .ref .int [4] "i"

/-- The sum of the lanes on one side of zero. -/
abbrev part (side : Op .bool [4]) : Op .int [] :=
  .intFit IntType.i32 (.reduceSumInt ⟨0, by simp⟩ Bool.false (.where side i (.full [4] (.constInt 0))))

/-- Both partial sums are evaluated as checked results; their values are
discarded (`p ≥ p`). -/
example (I : RegionName) : (signed I).surfaceBody[2]? = some (.assign .int [] "total" (.alg
    (.intRequire
      (.boolAnd .nil
        (.ge .int .nil (part (.gt .int .scalarR i (.constInt 0))) (part (.gt .int .scalarR i (.constInt 0))))
        (.ge .int .nil (part (.lt .int .scalarR i (.constInt 0))) (part (.lt .int .scalarR i (.constInt 0)))))
      (.intFit IntType.i32 (.reduceSumInt ⟨0, by simp⟩ Bool.false i))))) := rfl

/-- A nonnegative index tile keeps its natural carrier. -/
example (I : RegionName) : (signed I).surfaceBody[3]? = some (.assign .nat [] "count" (.alg
    (.natFit IntType.i32 (.castIntToNat (.reduceSumInt ⟨0, by simp⟩ Bool.false
      (.castNatToInt (.ref .nat [4] "offs"))))))) := rfl

def unsigned (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U + tl.arange(0, 4))
  total = tl.sum(u, axis=0)
  high = tl.max(u, axis=0)
  next = high + 1
}

/-- A uint32 sum has a value when the total is below 2^32: every partial sum
of nonnegative lanes is at most the total. -/
example (U : RegionName) : (unsigned U).surfaceBody[1]? = some (.assign .nat [] "total" (.alg
    (.natFit IntType.u32 (.castIntToNat (.reduceSumInt ⟨0, by simp⟩ Bool.false
      (.castNatToInt (.ref .nat [4] "u"))))))) := rfl

/-- The result of a uint32 reduction is uint32: later arithmetic on it is
checked against uint32. -/
example (U : RegionName) : (unsigned U).surfaceBody[3]? = some (.assign .nat [] "next" (.alg
    (.natFit IntType.u32 (.add .nat .nil (.ref .nat [] "high") (.constNat 1))))) := rfl

end VeriTile.Tests.IntegerSumReduction
