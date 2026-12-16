import VeriTile.Triton

/-!
Integer overflow as Triton 3.7.1 with `debug=True` checks it
(`binary_op_sanitize_overflow_impl`): `+`, `-` and `*` below 64 bits have
no value when the result leaves the operand type, signed or unsigned; int64
results keep the low 64 bits; `tl.abs` is not checked and shifts keep the
low bits, a count of the width or more having no value. Signed
`//` and `%` of the least value by -1 have no value at every width.
-/

namespace VeriTile.Tests.IntegerOverflow

open VeriTile.Triton

def kernel (I B L U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, B = tl.int8, L = tl.int64, U = tl.uint8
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
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[5]? = some (.assign .nat [] "index"
    (.alg (.natFit IntType.i32 (.add .nat .nil
      (.natFit IntType.i32 (.mul .nat .nil (ref .nat "pid") (.constNat 64))) (.constNat 3))))) := rfl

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

/-- `tl.abs` is `math.absi`, which is not checked. -/
example (I B L U : RegionName) : (kernel I B L U).surfaceBody[11]? = some (.assign .int [] "magnitude"
    (.alg (.intToSigned 32 (.where (.lt .int .nil (ref .int "i") (.constInt 0))
      (.sub .int .nil (.constInt 0) (ref .int "i")) (ref .int "i"))))) := rfl

/-! Values. -/

/-- 2^31 - 1 + 1 leaves int32: no value. -/
example (s : BlockState) :
    evalOp (Op.natFit IntType.i32 (.add .nat .nil (.constNat 2147483647) (.constNat 1))) s = none := by
  simp [evalOp, NumericDType.add, NumericDType.sub, Tile.bop]

/-- 2^31 - 2 + 1 fits. -/
example (s : BlockState) :
    evalOp (Op.natFit IntType.i32 (.add .nat .nil (.constNat 2147483646) (.constNat 1))) s =
      some ⟨fun _ => 2147483647⟩ := by
  simp [evalOp, NumericDType.add, NumericDType.sub, Tile.bop]

/-- -128 - 1 leaves int8. -/
example (s : BlockState) :
    evalOp (Op.intFit IntType.i8 (.sub .int .nil (.constInt (-128)) (.constInt 1))) s = none := by
  simp [evalOp, NumericDType.add, NumericDType.sub, Tile.bop]

/-- 255 + 1 leaves uint8. -/
example (s : BlockState) :
    evalOp (Op.natFit IntType.u8 (.add .nat .nil (.constNat 255) (.constNat 1))) s = none := by
  simp [evalOp, NumericDType.add, NumericDType.sub, Tile.bop]

/-- int64 wraps: 2^63 - 1 + 1 is -2^63. -/
example (s : BlockState) :
    evalOp (Op.intFit IntType.i64 (.add .int .nil (.constInt 9223372036854775807) (.constInt 1))) s =
      some ⟨fun _ => -9223372036854775808⟩ := by
  simp [evalOp, NumericDType.add, Tile.bop, IntType.wrapInt64_def]

/-- The negation inside `tl.abs` of -2^31 keeps the low 32 bits: it is -2^31. -/
example (s : BlockState) :
    evalOp (Op.intToSigned 32 (.sub .int .nil (.constInt 0) (.constInt (-2147483648)))) s =
      some ⟨fun _ => -2147483648⟩ := by
  simp [evalOp, NumericDType.add, NumericDType.sub, NumericDType.mul, Tile.bop, Tile.cop,
    Tile.select, IntegralDType.mod, ComparableDType.lt]

/-! An integer sum whose total fits but some order of addition overflows has
no value: 2^31 - 1, 1 and -5 total 2^31 - 5, but adding the first two
first leaves int32. -/

def summed (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I + tl.arange(0, 4))
  total = tl.sum(i, axis=0)
}

/-- The sum of the positive lanes is bounded, as is the sum of the negative
lanes; the total is not checked again. -/
example (I : RegionName) : ∃ t, (summed I).surfaceBody[1]? = some (.assign .int [] "total" (.alg t)) ∧
    ∃ bound, t = .intRequire bound
      (.reduceSumInt ⟨0, by simp⟩ Bool.false (.ref .int [4] "i")) :=
  ⟨_, rfl, _, rfl⟩

/-! Signed `//` and `%` lower to LLVM `sdiv` and `srem`, which Triton 3.7.1
does not sanitize and which are undefined for the least value divided by -1.
That case has no value at every width; int64 does not wrap here. -/

def divided (I L : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, L = tl.int64
  i = tl.load(I)
  j = tl.load(I + 1)
  l = tl.load(L)
  quotient = i // j
  remainder = l % l
}

/-- The int32 quotient exists unless `i = -2^31` and `j = -1`. -/
example (I L : RegionName) : ∃ y, (divided I L).surfaceBody[3]? = some (.assign .int [] "quotient"
    (.alg (.intRequire (.boolOr .nil (.ne .int .nil (ref .int "i") (.constInt (-2147483648)))
      (.ne .int .nil (ref .int "j") (.constInt (-1))))
      (Op.tritonDiv IntegralDType.int .nil (ref .int "i") y)))) := ⟨_, rfl⟩

/-- The int64 bound is -2^63. -/
example (I L : RegionName) : ∃ y, (divided I L).surfaceBody[4]? = some (.assign .int [] "remainder"
    (.alg (.intRequire (.boolOr .nil (.ne .int .nil (ref .int "l") (.constInt (-9223372036854775808)))
      (.ne .int .nil (ref .int "l") (.constInt (-1))))
      (Op.tritonMod IntegralDType.int .nil (ref .int "l") y)))) := ⟨_, rfl⟩

/-- -2^31 // -1 has no value. -/
example (s : BlockState) :
    evalOp (Op.intRequire (.boolOr .nil (.ne .int .nil (.constInt (-2147483648)) (.constInt (-2147483648)))
      (.ne .int .nil (.constInt (-1)) (.constInt (-1))))
      (Op.tritonDiv IntegralDType.int .nil (.constInt (-2147483648)) (.constInt (-1)))) s = none := by
  simp [evalOp, Tile.bop, ComparableDType.ne]

/-! `<<` is LLVM `shl` at the operation's type: the low bits are kept, and
a count of the width or more is poison, so it has no value. An int32 value
held as a natural number has no value when the shifted bits are negative. -/

def shifts (L : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region L = tl.int64
  pid = tl.program_id(0)
  a = pid << $(n)
  l = tl.load(L)
  m = l << $(n)
  c = pid >> $(n)
}

abbrev countBelow (w : Nat) (n : Nat) : Op .nat [] :=
  .natRequire (.lt .nat .nil (.constNat n) (.constNat w)) (.constNat n)

example (L : RegionName) (n : Nat) : (shifts L n).surfaceBody[1]? = some (.assign .nat [] "a"
    (.alg (.natFit IntType.i32 (.mod .nat .nil (.shiftLeft .nil (ref .nat "pid") (countBelow 32 n))
      (.constNat 4294967296))))) := rfl

example (L : RegionName) (n : Nat) : (shifts L n).surfaceBody[3]? = some (.assign .int [] "m"
    (.alg (.intToSigned 64 (Op.intShiftLeft .nil (ref .int "l") (countBelow 64 n))))) := rfl

example (L : RegionName) (n : Nat) : (shifts L n).surfaceBody[4]? = some (.assign .nat [] "c"
    (.alg (.shiftRight .nil (ref .nat "pid") (countBelow 32 n)))) := rfl

/-- 3 << 30 is negative in int32: no value on the natural carrier. -/
example (s : BlockState) : evalOp (Op.natFit IntType.i32 (.mod .nat .nil
    (.shiftLeft .nil (.constNat 3) (.constNat 30)) (.constNat 4294967296))) s = none := by
  simp [evalOp, Tile.bop, IntegralDType.mod]

/-- The negation of the int32 program index is `0 - pid`, checked at int32. -/
def negated : ComputeKernel := triton {
  pid = tl.program_id(0)
  n = -pid
}

example : negated.surfaceBody[1]? = some (.assign .int [] "n"
    (.alg (.intFit IntType.i32 (.sub .int .nil (.constInt 0) (.castNatToInt (ref .nat "pid")))))) := rfl

/-! A signed operand beside an unsigned one of at least its width converts
to the unsigned type (`integer_promote_impl`); a wider signed type wins. -/

def mixedNarrow (B V H : RegionName) : ComputeKernel := triton {
  tl.region B = tl.int8, V = tl.uint8, H = tl.int16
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
def mixedBits (B V : RegionName) : ComputeKernel := triton {
  tl.region B = tl.int8, V = tl.uint8
  b = tl.load(B)
  v = tl.load(V)
  x = b ^ v
}

example (B V : RegionName) : (mixedBits B V).surfaceBody[2]? = some (.assign .nat [] "x"
    (.alg (.bitXor .nil (.intToUnsigned 8 (ref .int "b")) (ref .nat "v")))) := rfl

end VeriTile.Tests.IntegerOverflow
