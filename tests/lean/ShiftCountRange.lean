import VeriTile.Triton

/-! A shift count outside the operand's bit width has no value. Triton 3.7.1
lowers a shift by a tensor count to LLVM `shl`, `ashr` or `lshr`, whose result
is poison for a count of the width or more, and stores `poison` for a literal
count of 40 ("shift count: the LLVM instruction" in
`experiments/floating_point/triton_source_facts/report.txt`). The count of an
int32 or uint32 shift is therefore `Op.natRequire`: it exists only inside
`[0, 32)`. A literal count below 32 carries no condition. -/
namespace VeriTile.Tests.ShiftCountRange
open VeriTile.Triton

abbrev x : Op .int [] := .ref .int [] "x"
abbrev n : Op .int [] := .ref .int [] "n"
abbrev u : Op .nat [] := .ref .nat [] "u"

/-- A signed count inside `[0, 32)`, on the natural carrier. -/
abbrev signedCount : Op .nat [] :=
  .natRequire
    (.boolAnd .nil (.ge .int .nil n (.constInt 0)) (.lt .nat .nil (.castIntToNat n) (.constNat 32)))
    (.castIntToNat n)

/-- An unsigned count below 32. -/
abbrev unsignedCount (c : Op .nat []) : Op .nat [] :=
  .natRequire (.lt .nat .nil c (.constNat 32)) c

def shifts (U I N : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, I = tl.int32, N = tl.int32
  u = tl.load(U)
  x = tl.load(I)
  n = tl.load(N)
  a = x >> 3
  b = x >> n
  c = u >> 3
  d = u >> u
  e = x >> 40
  f = u << u
}

example (U I N : RegionName) :
    ((shifts U I N).surfaceBody.drop 3).map (fun
      | .assign .int [] _ (.alg e) => some (Sum.inl e)
      | .assign .nat [] _ (.alg e) => some (Sum.inr e)
      | _ => none) =
      [some (.inl (.intShiftRight .nil x (.constNat 3))),
       some (.inl (.intShiftRight .nil x signedCount)),
       some (.inr (.shiftRight .nil u (.constNat 3))),
       some (.inr (.shiftRight .nil u (unsignedCount u))),
       some (.inl (.intShiftRight .nil x (unsignedCount (.constNat 40)))),
       some (.inr (.mod .nat .nil (.shiftLeft .nil u (unsignedCount u)) (.constNat 4294967296)))] := rfl

/-- A count of 40 has no value; a count of 31 is itself. -/
example (s : BlockState) : evalOp (unsignedCount (.constNat 40)) s = none := by
  simp [unsignedCount, evalOp, TileShape.allIndices]
example (s : BlockState) :
    evalOp (unsignedCount (.constNat 31)) s = some (Tile.scalar 31) := by
  simp [unsignedCount, evalOp, TileShape.allIndices]

end VeriTile.Tests.ShiftCountRange
