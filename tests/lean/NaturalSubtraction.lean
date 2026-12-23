import VeriTile.Triton

/-! A difference on the natural carrier exists only when it is nonnegative.
The carrier holds Triton's signed integers that are known nonnegative
(`tl.program_id`, `tl.arange`, a constexpr count). Triton 3.7.1 computes
`1 - pid` as a signed int32 `subi`, and Python computes `N - 1` as -1 for
`N = 0` ("a difference of nonnegative integers" in
`experiments/floating_point/triton_source_facts/report.txt`); the carrier
cannot hold a negative value, and its own subtraction would give 0. The
difference is therefore `Op.natRequire`: it has no value when the subtrahend
is larger. -/
namespace VeriTile.Tests.NaturalSubtraction
open VeriTile.Triton

abbrev pid : Op .nat [] := .ref .nat [] "pid"

/-- `x - y` on the natural carrier, with its condition. -/
abbrev difference {a b out : TileShape} (bc : Broadcast a b out) (x : Op .nat a) (y : Op .nat b) :
    Op .nat out :=
  .natRequire (.ge .nat bc x y) (.sub .nat bc x y)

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
      | .assign .nat [] _ (.alg e) => some (Sum.inl e)
      | .assign .nat [4] _ (.alg e) => some (Sum.inr e)
      | _ => none) =
      [some (.inl (difference .nil pid (.constNat 1))),
       some (.inl (difference .nil (.constNat 1) pid)),
       some (.inr (difference .scalarR (.arange 4) pid)),
       some (.inl (difference .nil (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat N)) pid)),
       some (.inl (difference .nil pid (.constNat 1)))] := rfl

/-- `1 - 5` has no value; `5 - 1` is 4. -/
example (s : BlockState) : evalOp (difference .nil (.constNat 1) (.constNat 5)) s = none := by
  simp [difference, evalOp, TileShape.allIndices, Tile.cop, ComparableDType.ge]
example (s : BlockState) :
    evalOp (difference .nil (.constNat 5) (.constNat 1)) s = some (Tile.scalar 4) := by
  simp [difference, evalOp, TileShape.allIndices, Tile.cop, Tile.bop, ComparableDType.ge,
    NumericDType.sub]

end VeriTile.Tests.NaturalSubtraction
