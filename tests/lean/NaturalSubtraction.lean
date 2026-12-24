import VeriTile.Triton

/-! A difference of int32 values held as natural numbers is signed.
`tl.program_id`, `tl.arange` and a constexpr count are int32 in Triton and
natural-number registers here. Triton 3.7.1 computes `1 - pid` as a signed
int32 `subi` (-126 for `pid = 127` on an RTX 4090,
`experiments/triton_differential`), so the difference is taken on the signed
carrier and checked against int32. -/
namespace VeriTile.Tests.NaturalSubtraction
open VeriTile.Triton

abbrev pid : Op .nat [] := .ref .nat [] "pid"

/-- `x - y` of two natural-held int32 values. -/
abbrev difference {a b out : TileShape} (bc : Broadcast a b out) (x : Op .nat a) (y : Op .nat b) :
    Op .int out :=
  .intFit { ty := IntType.i32 } (.sub .int bc (.castNatToInt x) (.castNatToInt y))

def differences (N : Nat) : ComputeKernel := triton {
  pid = tl.program_id(0)
  a = pid - 1
  b = 1 - pid
  c = tl.arange(0, 4) - pid
  d = $(N) - pid
  pid -= 1
}

example (N : Nat) :
    ((differences N).surfaceBody.drop 1).map (fun
      | .assign .int [] _ (.alg e) => some (Sum.inl e)
      | .assign .int [4] _ (.alg e) => some (Sum.inr e)
      | _ => none) =
      [some (.inl (difference .nil pid (.constNat 1))),
       some (.inl (difference .nil (.constNat 1) pid)),
       some (.inr (difference .scalarR (.arange 4) pid)),
       some (.inl (difference .nil (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat N)) pid)),
       some (.inl (difference .nil pid (.constNat 1)))] := rfl

/-- `1 - 5` is -4 and `5 - 1` is 4. -/
example (s : BlockState) :
    evalOp (.sub .int .nil (.castNatToInt (.constNat 1)) (.castNatToInt (.constNat 5))) s =
      some (Tile.scalar (-4)) := by
  simp [evalOp, Tile.bop, NumericDType.sub]
example (s : BlockState) :
    evalOp (.sub .int .nil (.castNatToInt (.constNat 5)) (.castNatToInt (.constNat 1))) s =
      some (Tile.scalar 4) := by
  simp [evalOp, Tile.bop, NumericDType.sub]

end VeriTile.Tests.NaturalSubtraction
