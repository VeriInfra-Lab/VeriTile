import VeriTile.Triton

/-!
Integer overflow in Triton 3.7.1. Each integer `+`, `-` and `*` is recorded
with its Triton type, and the machine model decides its value:
`triton R` (the default configuration) wraps it, `MachineModel.tritonDebug R`
(`debug=True`) stops the program when a result below 64 bits leaves its type
and wraps int64, and `exec` (the exact reading) keeps signed results exact
and unsigned results modulo 2^width. `tl.abs` (`math.absi`) and `<<` wrap in
every Triton configuration; signed `//` and `%` of the least value by -1 are
undefined results, which have no value outside their type. A shift count of the
width or more leaves its lane unspecified.
-/

namespace VeriTile.Tests.IntegerOverflow

open VeriTile.Triton

def kernel (I B L U : RegionName) : ComputeKernel :=
    triton (I : *i32, B : *i8, L : *i64, U : *u8) {
  pid = tl.program_id(0)
  i = tl.load(I)
  b = tl.load(B)
  l = tl.load(L)
  u = tl.load(U)
  index = pid * 64 + 3
  signed = i * i
  small = b + b
  wide = l + l
  byte = u + u
  shifted = u << 7
  magnitude = tl.abs(i)
}

abbrev ref (d : TileDType) (n : String) : Op d [] := .ref d [] n

/-- The program index is int32: the index arithmetic is checked there. -/
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[5]? = some (.assign .int [] "index"
    (.alg (.intFit IntType.i32 (.add .int .nil (.intFit IntType.i32 (.mul .int .nil (.castNatToInt (ref .nat "pid")) (.castNatToInt (.constNat 64)))) (.constInt 3))))) := rfl

/-- int32 times int32 is checked at int32. -/
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[6]? = some (.assign .int [] "signed"
    (.alg (.intFit IntType.i32 (.mul .int .nil (ref .int "i") (ref .int "i"))))) := rfl

/-- int8 plus int8 is int8 and is checked at int8. -/
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[7]? = some (.assign .int [] "small"
    (.alg (.intFit IntType.i8 (.add .int .nil (ref .int "b") (ref .int "b"))))) := rfl

/-- int64 plus int64 keeps the low 64 bits. -/
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[8]? = some (.assign .int [] "wide"
    (.alg (.intFit IntType.i64 (.add .int .nil (ref .int "l") (ref .int "l"))))) := rfl

/-- uint8 plus uint8 is checked at uint8. -/
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[9]? = some (.assign .nat [] "byte"
    (.alg (.natFit IntType.u8 (.add .nat .nil (ref .nat "u") (ref .nat "u"))))) := rfl

/-- A shift is not checked: it keeps the low 8 bits. -/
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[10]? = some (.assign .nat [] "shifted"
    (.alg (.mod .nat .nil (.shiftLeft .nil (ref .nat "u") (.constNat 7)) (.constNat 256)))) := rfl

/-- `tl.abs` is `math.absi`, which is not checked: an int32 result that
wraps in every Triton configuration. -/
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[11]? = some (.assign .int [] "magnitude"
    (.alg (.intFit ⟨IntType.i32, FitKind.wraps⟩ (.where (.lt .int .nil (ref .int "i") (.constInt 0))
      (.sub .int .nil (.constInt 0) (ref .int "i")) (ref .int "i"))))) := rfl

/-! Values under each machine model. -/

abbrev R := RoundingModel.triv

/-- 2^31 - 1 + 1 leaves int32: `debug=True` stops the program. -/
example (s : BlockState) : evalOpR (MachineModel.tritonDebug R)
    (Op.intFit IntType.i32 (.add .int .nil (.constInt 2147483647) (.constInt 1))) s = none := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.add, Tile.bop]

/-- Without `debug=True` it wraps to -2^31. -/
example (s : BlockState) : evalOpR (triton R)
    (Op.intFit IntType.i32 (.add .int .nil (.constInt 2147483647) (.constInt 1))) s =
      some ⟨fun _ => -2147483648⟩ := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.add, Tile.bop, IntType.wrap_def]

/-- The exact reading keeps the integer 2^31. -/
example (s : BlockState) :
    evalOp (Op.intFit IntType.i32 (.add .int .nil (.constInt 2147483647) (.constInt 1))) s =
      some ⟨fun _ => 2147483648⟩ := by
  simp [evalOp, NumericDType.add, Tile.bop]

/-- 2^31 - 2 + 1 fits in every mode. -/
example (s : BlockState) (m : IntMode) : evalOpR ⟨R, m⟩
    (Op.natFit IntType.i32 (.add .nat .nil (.constNat 2147483646) (.constNat 1))) s =
      some ⟨fun _ => 2147483647⟩ :=
  evalOpR_of_strict R m _ _ _ (by
    simp [evalOpR, IntCheck.fitNatAll, IntCheck.fitNat, IntCheck.fit, NumericDType.add, Tile.bop])

/-- -128 - 1 leaves int8: `debug=True` stops the program. -/
example (s : BlockState) : evalOpR (MachineModel.tritonDebug R)
    (Op.intFit IntType.i8 (.sub .int .nil (.constInt (-128)) (.constInt 1))) s = none := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.sub, Tile.bop]

/-- 255 + 1 leaves uint8: `debug=True` stops the program; the exact reading
and the default configuration keep the low 8 bits. -/
example (s : BlockState) : evalOpR (MachineModel.tritonDebug R)
    (Op.natFit IntType.u8 (.add .nat .nil (.constNat 255) (.constNat 1))) s = none := by
  simp [evalOpR, IntCheck.fitNatAll, IntCheck.fitNat, IntCheck.fit, NumericDType.add, Tile.bop]

example (s : BlockState) :
    evalOp (Op.natFit IntType.u8 (.add .nat .nil (.constNat 255) (.constNat 1))) s =
      some ⟨fun _ => 0⟩ := by
  simp [evalOp, NumericDType.add, Tile.bop]

/-- int64 wraps under `debug=True` too: 2^63 - 1 + 1 is -2^63. -/
example (s : BlockState) : evalOpR (MachineModel.tritonDebug R)
    (Op.intFit IntType.i64 (.add .int .nil (.constInt 9223372036854775807) (.constInt 1))) s =
      some ⟨fun _ => -9223372036854775808⟩ := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.add, Tile.bop, IntType.wrap_def]

/-- `tl.abs` of -2^31 is -2^31 under `debug=True`: `math.absi` is not checked. -/
example (s : BlockState) : evalOpR (MachineModel.tritonDebug R)
    (Op.intFit ⟨IntType.i32, FitKind.wraps⟩ (.sub .int .nil (.constInt 0) (.constInt (-2147483648)))) s =
      some ⟨fun _ => -2147483648⟩ := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.sub, Tile.bop, IntType.wrap_def]

/-! An integer sum whose total fits but some order of addition overflows:
2^31 - 1, 1 and -5 total 2^31 - 5, but adding the first two first leaves
int32. With `debug=True` it has no value; without it every order wraps to the
total. -/

def summed (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I + tl.arange(0, 4))
  total = tl.sum(i, axis=0)
}

/-- The sums of the positive and of the negative lanes are checked results,
and so is the total. -/
example (I : RegionName) : ∃ t, (summed I).surfaceBody[1]? = some (.assign .int [] "total" (.alg t)) ∧
    ∃ bound, t = .intRequire bound
      (.intFit IntType.i32 (.reduceSumInt ⟨0, by simp⟩ Bool.false (.ref .int [4] "i"))) :=
  ⟨_, rfl, _, rfl⟩

/-- The shape of that condition on a sum of two lanes of 2^31 - 1, which
leaves int32. -/
abbrev twoLanes : Op .int [] :=
  .intFit IntType.i32 (.add .int .nil (.constInt 2147483647) (.constInt 2147483647))

/-- With `debug=True` the sum has no value. -/
example (s : BlockState) : evalOpR (MachineModel.tritonDebug R)
    (.intRequire (.ge .int .nil twoLanes twoLanes) twoLanes) s = none := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.add, Tile.bop]

/-- Without it the sum wraps to -2. -/
example (s : BlockState) : evalOpR (triton R)
    (.intRequire (.ge .int .nil twoLanes twoLanes) twoLanes) s = some ⟨fun _ => -2⟩ := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.add, Tile.bop, IntType.wrap_def,
    Tile.cop, ComparableDType.ge]

/-! Signed `//` and `%` lower to LLVM `sdiv` and `srem`, which Triton 3.7.1
does not sanitize and which are undefined for the least value divided by -1:
the quotient is an undefined result of its type, at every width. The
remainder requires the same quotient. -/

def divided (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  i = tl.load(I)
  j = tl.load(I + 1)
  l = tl.load(L)
  quotient = i // j
  remainder = l % l
}

example (I L : RegionName) : ∃ y, (divided I L).surfaceBody[3]? = some (.assign .int [] "quotient"
    (.alg (.intFit ⟨IntType.i32, FitKind.undefined⟩
      (Op.tritonDiv IntegralDType.int .nil (ref .int "i") y)))) := ⟨_, rfl⟩

example (I L : RegionName) : ∃ q y, (divided I L).surfaceBody[4]? = some (.assign .int [] "remainder"
    (.alg (.intRequire (.ge .int .nil (.intFit ⟨IntType.i64, FitKind.undefined⟩ q) q)
      (Op.tritonMod IntegralDType.int .nil (ref .int "l") y)))) := ⟨_, _, rfl⟩

/-- -2^31 // -1 has no value under Triton's machine models. -/
example (s : BlockState) : evalOpR (triton R) (.intFit ⟨IntType.i32, FitKind.undefined⟩
      (Op.tritonDiv IntegralDType.int .nil (.constInt (-2147483648)) (.constInt (-1)))) s = none := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, Tile.bop, NumericDType.add, NumericDType.sub]

/-! `<<` is LLVM `shl` at the operation's type: the low bits are kept, and
a lane with a count of the width or more is poison. An int32 value
held as a natural number has no value when the shifted bits are negative. -/

def shifts (L : RegionName) (n : Nat) : ComputeKernel := triton (L : *i64) {
  pid = tl.program_id(0)
  a = pid << n
  l = tl.load(L)
  m = l << n
  c = pid >> n
}

/-- A named count, an integer of the type of the shifted value. -/
abbrev count (type : IntType) (n : Nat) : Op .int [] :=
  .castNatToInt (.natFit ⟨type, FitKind.undefined⟩ (.constNat n))

example (L : RegionName) (n : Nat) : (shifts L n).surfaceBody[1]? = some (.assign .int [] "a"
    (.alg (.shiftIn .i32 Bool.true .nil (.castNatToInt (ref .nat "pid")) (count .i32 n)))) := rfl

example (L : RegionName) (n : Nat) : (shifts L n).surfaceBody[3]? = some (.assign .int [] "m"
    (.alg (.shiftIn .i64 Bool.true .nil (ref .int "l") (count .i64 n)))) := rfl

/-- The lane may be poison, so an int32 value held as a natural number is shifted
as a signed one. -/
example (L : RegionName) (n : Nat) : (shifts L n).surfaceBody[4]? = some (.assign .int [] "c"
    (.alg (.shiftIn .i32 Bool.false .nil (.castNatToInt (ref .nat "pid")) (count .i32 n)))) := rfl

/-- A literal count inside the width leaves no poison lane, so the value stays a
natural number. A literal count outside is a signed shift with a poison lane. -/
def literalShifts : ComputeKernel := triton {
  pid = tl.program_id(0)
  a = pid >> 2
  b = pid >> 32
}
example : literalShifts.surfaceBody[1]? = some (.assign .nat [] "a"
    (.alg (.shiftRight .nil (ref .nat "pid") (.constNat 2)))) := rfl
example : literalShifts.surfaceBody[2]? = some (.assign .int [] "b"
    (.alg (.shiftIn .i32 Bool.false .nil (.castNatToInt (ref .nat "pid"))
      (.castNatToInt (.constNat 32))))) := rfl

/-- 3 << 30 is negative in int32: no value on the natural carrier under
`triton R`. -/
example (s : BlockState) : evalOpR (triton R) (Op.natFit ⟨IntType.i32, FitKind.wraps⟩
    (.shiftLeft .nil (.constNat 3) (.constNat 30))) s = none := by
  simp [evalOpR, IntCheck.fitNatAll, IntCheck.fitNat, IntCheck.fit, Tile.bop, IntType.wrap_def]

/-- A count of 32 leaves the lane unspecified under `triton R`. -/
example (s : BlockState) :
    (evalOpR (triton R) (.shiftIn .i32 Bool.true .nil (.constInt 1) (.constInt 32)) s).map
        (fun v => v.data PUnit.unit) =
      some (IntType.i32.choose (s.poison .i32 [] PUnit.unit (.inr (1, 32)))) := by
  simp [evalOpR, BlockState.shiftLane, IntType.shift]

/-- The negation of the int32 program index is `0 - pid`, checked at int32. -/
def negated : ComputeKernel := triton {
  pid = tl.program_id(0)
  n = -pid
}

example : negated.surfaceBody[1]? = some (.assign .int [] "n"
    (.alg (.intFit IntType.i32 (.sub .int .nil (.constInt 0) (.castNatToInt (ref .nat "pid")))))) := rfl

/-! A signed operand beside an unsigned one of at least its width converts
to the unsigned type (`integer_promote_impl`); a wider signed type wins. -/

def mixedNarrow (B V H : RegionName) : ComputeKernel := triton (B : *i8, V : *u8, H : *i16) {
  b = tl.load(B)
  v = tl.load(V)
  h = tl.load(H)
  less = b < v
  total = b + v
  wider = h < v
}

example (B V H : RegionName) : (mixedNarrow B V H).surfaceBody[3]? = some (.assign .bool [] "less"
    (.alg (.lt .nat .nil (.intToUnsigned 8 (ref .int "b")) (ref .nat "v")))) := rfl

example (B V H : RegionName) : (mixedNarrow B V H).surfaceBody[4]? = some (.assign .nat [] "total"
    (.alg (.natFit IntType.u8 (.add .nat .nil (.intToUnsigned 8 (ref .int "b")) (ref .nat "v"))))) := rfl

example (B V H : RegionName) : (mixedNarrow B V H).surfaceBody[5]? = some (.assign .bool [] "wider"
    (.alg (.lt .int .nil (ref .int "h") (.castNatToInt (ref .nat "v"))))) := rfl

/-- A bitwise operation converts the same way: `int8 ^ uint8` is uint8. -/
def mixedBits (B V : RegionName) : ComputeKernel := triton (B : *i8, V : *u8) {
  b = tl.load(B)
  v = tl.load(V)
  x = b ^ v
}

example (B V : RegionName) : (mixedBits B V).surfaceBody[2]? = some (.assign .nat [] "x"
    (.alg (.bitXor .nil (.intToUnsigned 8 (ref .int "b")) (ref .nat "v")))) := rfl

/-! An int8 `tl.dot` has an int32 result, accumulated with no overflow
check even under `debug=True` (Triton 3.7.1 `semantic.dot`): its sums keep
their low 32 bits. The accumulator of `tl.dot(a, b, acc)` is added inside the
dot, so that sum is unchecked too. -/

/-- 65536 · 32768 = 2^31 leaves int32: `debug=True` and the default
configuration both wrap it to -2^31. -/
example (m : IntMode) (hm : m = .wrap ∨ m = .trap) (a b : Op .int [1, 1]) (s : BlockState)
    (ha : evalOpR ⟨R, m⟩ a s = some ⟨fun _ => 65536⟩)
    (hb : evalOpR ⟨R, m⟩ b s = some ⟨fun _ => 32768⟩) :
    evalOpR ⟨R, m⟩ (Op.dotInt (batch := []) a b {}) s = some ⟨fun _ => -2147483648⟩ := by
  rcases hm with rfl | rfl <;>
  · simp only [evalOpR]
    simp [ha, hb, IntCheck.fitAll, IntCheck.fit, IntType.wrap_def, TileShape.allIndices,
      Tile.dotInt]

/-- The strict mode has no value for it, and the exact reading keeps 2^31. -/
example (a b : Op .int [1, 1]) (s : BlockState)
    (ha : evalOpR (MachineModel.strict R) a s = some ⟨fun _ => 65536⟩)
    (hb : evalOpR (MachineModel.strict R) b s = some ⟨fun _ => 32768⟩) :
    evalOpR (MachineModel.strict R) (Op.dotInt (batch := []) a b {}) s = none := by
  simp only [evalOpR, MachineModel.strict_int]
  simp [ha, hb, IntCheck.fitAll, IntCheck.fit, TileShape.allIndices, Tile.dotInt]

example (a b : Op .int [1, 1]) (s : BlockState)
    (ha : evalOp a s = some ⟨fun _ => 65536⟩) (hb : evalOp b s = some ⟨fun _ => 32768⟩) :
    evalOp (Op.dotInt (batch := []) a b {}) s = some ⟨fun _ => 2147483648⟩ := by
  simp only [evalOp]
  erw [ha, hb]
  simp [Tile.dotInt]

def accumulated (A B : RegionName) : ComputeKernel := triton (A : *i8, B : *i8) {
  i = tl.arange(0, 32)
  a = tl.load(A + i[None, :])
  b = tl.load(B + i[:, None])
  acc = tl.zeros([1, 1], dtype=tl.int32)
  acc = tl.dot(a, b, acc, out_dtype=tl.int32)
}

/-- The fused accumulator sum is an int32 result that wraps. -/
example (A B : RegionName) : ∃ (bc : Broadcast [1, 1] [1, 1] [1, 1]) (d : Op .int [1, 1]),
    (accumulated A B).surfaceBody[4]? = some (.assign .int [1, 1] "acc"
      (.alg (.intFit ⟨IntType.i32, FitKind.wraps⟩ (.add .int bc d (.ref .int [1, 1] "acc"))))) :=
  ⟨_, _, rfl⟩

def added (A B : RegionName) : ComputeKernel := triton (A : *i8, B : *i8) {
  i = tl.arange(0, 32)
  a = tl.load(A + i[None, :])
  b = tl.load(B + i[:, None])
  acc = tl.zeros([1, 1], dtype=tl.int32)
  acc = acc + tl.dot(a, b)
}

/-- A written `acc + tl.dot(a, b)` is an ordinary int32 `+`, checked under
`debug=True`; only the dot's own sum wraps. -/
example (A B : RegionName) : ∃ (bc : Broadcast [1, 1] [1, 1] [1, 1]) (d : Op .int [1, 1]),
    (added A B).surfaceBody[4]? = some (.assign .int [1, 1] "acc"
      (.alg (.intFit IntType.i32 (.add .int bc (.ref .int [1, 1] "acc") d)))) :=
  ⟨_, _, rfl⟩

/-! `tl.cdiv(x, d)` is `(x + (d - 1)) // d` in Triton 3.7.1, and the checked
sum is `x + (d - 1)`. With `x + d = 2^31` that sum is 2^31 - 1 and fits, so the
record is on `x + d - 1`, not on `x + d`. -/

def ceiled : ComputeKernel := triton {
  n = tl.program_id(0)
  blocks = tl.cdiv(n, 64)
}

example : ∃ (d : Op .int []), ceiled.surfaceBody[1]? = some (.assign .int [] "blocks"
    (.alg (Op.tritonDiv .int .nil (.intFit IntType.i32
      (.add .int .nil (.castNatToInt (ref .nat "n"))
        (.sub .int .nil (.castNatToInt (.constNat 64)) (.constInt 1)))) d))) :=
  ⟨_, rfl⟩

/-- At the boundary the numerator has a value in every mode. -/
example (s : BlockState) (m : IntMode) : evalOpR ⟨R, m⟩
    (Op.intFit IntType.i32 (.add .int .nil (.castNatToInt (.constNat 2147483584))
      (.sub .int .nil (.castNatToInt (.constNat 64)) (.constInt 1)))) s = some ⟨fun _ => 2147483647⟩ :=
  evalOpR_of_strict R m _ _ _ (by
    simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.add,
      NumericDType.sub, Tile.bop])

/-! A stepped loop adds its step to an int32 index with a wrapping `add`,
unchecked even with `debug=True` (Triton 3.7.1, offline compilation). In
`range(0, 2^31 - 1, 2^30)` the index after 2^30 is 2^31, which wraps below the
bound, so Triton's loop does not end. The machine modes give it no value;
`exec` ends it at the bound. -/

example (s : BlockState) (m : IntMode) (hm : m ≠ .exact) :
    stepStmtR ⟨R, m⟩ (.forRange "i" 0 2147483647 1073741824 []) s = none := by
  simp [stepStmtR, MachineModel.LoopEnds, IntMode.LoopEnds, hm]

/-- A step of 1 always ends: the last index plus 1 is the bound. -/
example : (MachineModel.triton R).LoopEnds 0 2147483647 1 := by
  simp [MachineModel.LoopEnds, IntMode.LoopEnds]

end VeriTile.Tests.IntegerOverflow
