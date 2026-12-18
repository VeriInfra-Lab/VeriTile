import VeriTile.Triton
import VeriTile.Triton.Float.FixedInteger

/-! In Triton 3.7.1, `(i - 100) >> 2` on an int32 `i` is `arith.shrsi`, an
arithmetic shift (offline sm_90 compile). The DSL gives `i - 100` the
mathematical `.int` type, and shifts it right by the floor division by
`2^count`, as `<<` multiplies by it. -/

namespace VeriTile.Tests.ComputedSignedShiftRight
open VeriTile.Triton

def source (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.int32
  i = tl.load(X)
  r = (i - 100) >> 2
}

theorem source_shift (X : RegionName) :
    ∃ lhs, (source X).surfaceBody[1]? = some
      (.assign .int [] "r" (.alg (Op.intShiftRight .nil lhs (.constNat 2)))) :=
  ⟨_, rfl⟩

/-- The arithmetic shift rounds toward negative infinity: `-101 >> 2` is
`-26`, where the truncating `-101 // 4` of Triton is `-25`. -/
example : (-101 : Int) >>> (2 : Nat) = -26 := by decide

end VeriTile.Tests.ComputedSignedShiftRight
