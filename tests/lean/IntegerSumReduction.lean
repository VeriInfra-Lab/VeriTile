import VeriTile.Triton

/-!
`tl.sum` of an integer tile. Triton 3.7.1 gives int32 for int8 and int32
values and keeps int64. The sum stays on the integer channel; model integers
are unbounded. The sum of `tl.uint32` values wraps modulo 2^32, and the result
of a uint32 reduction is uint32.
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

example (I : RegionName) : (signed I).surfaceBody[2]? = some (.assign .int [] "total" (.alg
    (.reduceSumInt ⟨0, by simp⟩ Bool.false (.ref .int [4] "i")))) := rfl

/-- A nonnegative index tile keeps its natural carrier. -/
example (I : RegionName) : (signed I).surfaceBody[3]? = some (.assign .nat [] "count" (.alg
    (.castIntToNat (.reduceSumInt ⟨0, by simp⟩ Bool.false
      (.castNatToInt (.ref .nat [4] "offs")))))) := rfl

def unsigned (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U + tl.arange(0, 4))
  total = tl.sum(u, axis=0)
  high = tl.max(u, axis=0)
  next = high + 1
}

/-- A uint32 sum wraps modulo 2^32. Modular addition does not depend on the
order of the lanes, so the exact sum reduced once is Triton's result. -/
example (U : RegionName) : (unsigned U).surfaceBody[1]? = some (.assign .nat [] "total" (.alg
    (.mod .nat .nil (.castIntToNat (.reduceSumInt ⟨0, by simp⟩ Bool.false
      (.castNatToInt (.ref .nat [4] "u")))) (.constNat 4294967296)))) := rfl

/-- The result of a uint32 reduction is uint32: later arithmetic on it wraps. -/
example (U : RegionName) : (unsigned U).surfaceBody[3]? = some (.assign .nat [] "next" (.alg
    (.mod .nat .nil (.add .nat .nil (.ref .nat [] "high") (.constNat 1))
      (.constNat 4294967296)))) := rfl

end VeriTile.Tests.IntegerSumReduction
