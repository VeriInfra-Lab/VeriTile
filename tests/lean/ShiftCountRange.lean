import VeriTile.Triton

/-! A shift by a count outside the operand's bit width is poison. Triton 3.7.1
lowers a shift by a tensor count to LLVM `shl`, `ashr` or `lshr`, whose result
is poison for a count of the width or more, and stores `poison` for a literal
count of 40 ("shift count: the LLVM instruction" in
`experiments/floating_point/triton_source_facts/report.txt`). Such a shift is
`Op.shiftIn`, which leaves the lanes with a count outside `[0, width)`
unspecified. A literal count below the width is the plain shift. -/
namespace VeriTile.Tests.ShiftCountRange
open VeriTile.Triton

abbrev x : Op .int [] := .ref .int [] "x"
abbrev n : Op .int [] := .ref .int [] "n"
abbrev u : Op .nat [] := .ref .nat [] "u"

def shifts (U I N : RegionName) : ComputeKernel := triton (U : *u32, I : *i32, N : *i32) {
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
       some (.inl (.shiftIn .i32 Bool.false .nil x n)),
       some (.inr (.shiftRight .nil u (.constNat 3))),
       some (.inr (.castIntToNat (.shiftIn .u32 Bool.false .nil (.castNatToInt u) (.castNatToInt u)))),
       some (.inl (.shiftIn .i32 Bool.false .nil x (.castNatToInt (.constNat 40)))),
       some (.inr (.mod .nat .nil (.castIntToNat
         (.shiftIn .u32 Bool.true .nil (.castNatToInt u) (.castNatToInt u))) (.constNat 4294967296)))] := rfl

/-- Every signed width: the count, and with it the value, has the wider type. A
signed value shifted right by an unsigned count is widened to the width of the
result, shifted as a signed value and then read as an unsigned one. -/
def widths (A B L W : RegionName) (N : Int) : ComputeKernel :=
  triton (A : *i8, B : *i8, L : *i64, W : *u16, N : i32 := N) {
  a = tl.load(A)
  b = tl.load(B)
  l = tl.load(L)
  w = tl.load(W)
  c = a >> 3
  d = a >> 8
  e = a << b
  f = l >> N
  g = l >> 64
  h = a >> w
  i = 1 >> a
}

example (A B L W : RegionName) (N : Int) :
    ((widths A B L W N).surfaceBody.drop 5).map (fun
      | .assign .int [] _ (.alg e) => some (Sum.inl e)
      | .assign .nat [] _ (.alg e) => some (Sum.inr e)
      | _ => none) =
      [some (.inl (.intShiftRight .nil (.ref .int [] "a") (.constNat 3))),
       some (.inl (.shiftIn .i8 Bool.false .nil (.ref .int [] "a") (.castNatToInt (.constNat 8)))),
       some (.inl (.shiftIn .i8 Bool.true .nil (.ref .int [] "a") (.ref .int [] "b"))),
       some (.inl (.shiftIn .i64 Bool.false .nil (.ref .int [] "l") (.ref .int [] "N"))),
       some (.inl (.shiftIn .i64 Bool.false .nil (.ref .int [] "l") (.castNatToInt (.constNat 64)))),
       some (.inr (.intToUnsigned 16 (.shiftIn .i16 Bool.false .nil (.ref .int [] "a")
         (.castNatToInt (.ref .nat [] "w"))))),
       some (.inl (.shiftIn .i8 Bool.false .nil (.full [] (.constInt 1)) (.ref .int [] "a")))] := rfl

/-- error: `>>`: the DSL does not model the shift of a Bool by a Bool; convert the value to tl.int32 first -/
#guard_msgs in
def boolShift (A : RegionName) : ComputeKernel := triton (A : *i1) {
  a = tl.load(A)
  b = a >> a
}

/-- A count of 31 is the arithmetic shift; one of 40 leaves the lane unspecified. -/
example (s : BlockState) :
    evalOp (.shiftIn .i32 Bool.false .nil (.constInt (-5)) (.constInt 31)) s =
      some (Tile.scalar (-1 : Int)) := by
  simp [evalOp, BlockState.shiftLane, IntType.shift]
  rfl
example (s : BlockState) :
    (evalOp (.shiftIn .i32 Bool.false .nil (.constInt (-5)) (.constInt 40)) s).map
        (fun v => v.data PUnit.unit) =
      some (IntType.i32.choose (s.poison .i32 [] PUnit.unit (.inr (-5, 40)))) := by
  simp [evalOp, BlockState.shiftLane, IntType.shift]

end VeriTile.Tests.ShiftCountRange
