import VeriTile.Triton

/-!
`tl.min` and `tl.max` of integer tiles. Triton 3.7.1 accepts both; the result
of int8 or int32 values is int32, and int64 and unsigned values keep their
type. The integer channels have a maximum reduction and no minimum, so the
minimum is expanded as the negated maximum of the negated values; model
integers are unbounded, so that is the minimum.
-/

namespace VeriTile.Tests.IntegerMinReduction

open VeriTile.Triton

/-- The expansion computes the minimum: negating, taking the maximum and
negating again is the infimum. -/
theorem negated_maximum_is_minimum {ι : Type} (s : Finset ι) (h : s.Nonempty) (x : ι → Int) :
    0 - s.sup' h (fun k => 0 - x k) = s.inf' h x := by
  apply le_antisymm
  · rw [Finset.le_inf'_iff]
    intro k hk
    have := Finset.le_sup' (fun k => 0 - x k) hk
    omega
  · obtain ⟨k, hk, hkeq⟩ := Finset.exists_mem_eq_sup' h (fun k => 0 - x k)
    have := Finset.inf'_le x hk
    omega

def signed (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  offs = tl.arange(0, 4)
  i = tl.load(I + offs)
  low = tl.min(i, axis=0)
  high = tl.max(i, axis=0)
}

example (I : RegionName) : (signed I).surfaceBody[2]? = some (.assign .int [] "low" (.alg
    (.sub .int .nil (.constInt 0) (.reduceMaxInt ⟨0, by simp⟩ Bool.false
      (.sub .int .scalarL (.constInt 0) (.ref .int [4] "i")))))) := rfl

example (I : RegionName) : (signed I).surfaceBody[3]? = some (.assign .int [] "high" (.alg
    (.reduceMaxInt ⟨0, by simp⟩ Bool.false (.ref .int [4] "i")))) := rfl

def unsigned (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  offs = tl.arange(0, 4)
  u = tl.load(U + offs)
  low = tl.min(u, axis=0)
}

/-- An unsigned minimum stays unsigned. -/
example (U : RegionName) : (unsigned U).surfaceBody[2]? = some (.assign .nat [] "low" (.alg
    (.castIntToNat (.sub .int .nil (.constInt 0) (.reduceMaxInt ⟨0, by simp⟩ Bool.false
      (.sub .int .scalarL (.constInt 0) (.castNatToInt (.ref .nat [4] "u")))))))) := rfl

end VeriTile.Tests.IntegerMinReduction
