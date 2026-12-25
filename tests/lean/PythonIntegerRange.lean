import VeriTile.Triton

/-!
Triton 3.7.1 rejects a Python integer that the integer tensor beside it
cannot hold. The DSL rejects the same programs.
-/

namespace VeriTile.Tests.PythonIntegerRange

open VeriTile.Triton

/-- The largest value of each type is accepted; a comparison and `tl.maximum`
accept any integer. -/
def accepted (U I B C : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, I = tl.int32, B = tl.uint8, C = tl.int8
  offs = tl.arange(0, 4)
  u = tl.load(U + offs)
  i = tl.load(I + offs)
  b = tl.load(B + offs)
  c = tl.load(C + offs)
  a1 = b + 255
  a2 = u + 4294967295
  a3 = i + 2147483647
  a4 = c + 127
  a5 = b == 300
  a6 = tl.maximum(b, 300)
  a7 = i + -5
}

/-- error: Python integer 256 is out of range for uint8: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def byteOverflow (B : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8
  b = tl.load(B + tl.arange(0, 4))
  a = b + 256
}

/-- error: a negative Python integer beside a uint32 tensor: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def negativeBesideUnsigned (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U + tl.arange(0, 4))
  a = u + -1
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def signedOverflow (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I + tl.arange(0, 4))
  a = i + 2147483648
}

/-- error: Python integer 256 is out of range for uint8: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def branchOverflow (U B : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, B = tl.uint8
  offs = tl.arange(0, 4)
  u = tl.load(U + offs)
  b = tl.load(B + offs)
  a = tl.where(u > 1, b, 256)
}

/-- The type of the tensor is read from any expression that determines it:
int16 and int64 storage, a sum, `tl.arange`. A comparison converts its Python
integer to a tensor first, so it accepts any integer. -/
def acceptedTyped (H L I : RegionName) : ComputeKernel := triton {
  tl.region H = tl.int16, L = tl.int64, I = tl.int32
  offs = tl.arange(0, 4)
  h = tl.load(H + offs)
  l = tl.load(L + offs)
  i = tl.load(I + offs)
  a1 = h + 32767
  a2 = h + -32768
  a3 = l + 9223372036854775807
  a4 = (i + i) + 2147483647
  a5 = (i + i) < 2147483648
  a6 = h == 40000
}

/-- error: Python integer 32768 is out of range for int16: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def shortOverflow (H : RegionName) : ComputeKernel := triton {
  tl.region H = tl.int16
  h = tl.load(H + tl.arange(0, 4))
  a = h + 32768
}

/-- error: Python integer 9223372036854775808 is out of range for int64: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def longOverflow (L : RegionName) : ComputeKernel := triton {
  tl.region L = tl.int64
  l = tl.load(L + tl.arange(0, 4))
  a = l + 9223372036854775808
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def sumOverflow (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I + tl.arange(0, 4))
  a = (i + i) * 2147483648
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def inlineLoadOverflow (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  a = tl.load(I + tl.arange(0, 4)) + 2147483648
}

/-- error: Python integer -129 is out of range for int8: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def castOverflow (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I + tl.arange(0, 4))
  a = tl.cast(i, tl.int8) + -129
}

/-- error: Python integer 400 is out of range for uint8: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def foldedOverflow (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint8
  u = tl.load(U)
  a = u + (2 * 200)
}

/-- error: Python integer 300 is out of range for uint8: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def antiquotedOverflow (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint8
  u = tl.load(U)
  a = u + $(300)
}

/-! A named Python integer has no value when the kernel is written. It is
given the type of the tensor beside it by a fit that is the integer itself in
`exec` and has no value in a machine configuration when the type cannot hold
it: Triton rejects such a program, so it must not wrap. -/

def named (C : RegionName) (N S D : Nat) : ComputeKernel := triton {
  tl.region C = tl.int8
  c = tl.load(C + tl.arange(0, 4))
  pid = tl.program_id(0)
  a = c + $(N)
  b = pid * (S * D)
  d = pid < $(N)
}

example (C : RegionName) (N S D : Nat) : (named C N S D).surfaceBody.drop 2 = [
    .assign .int [4] "a" (.alg (.intFit IntType.i8 (.add .int .scalarR (.ref .int [4] "c")
      (.castNatToInt (.natFit ⟨IntType.i8, FitKind.undefined⟩ (.constNat N)))))),
    .assign .int [] "b" (.alg (.intFit IntType.i32 (.mul .int .nil (.castNatToInt (.ref .nat [] "pid"))
      (.castNatToInt (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.mul .nat .nil (.constNat S) (.constNat D))))))),
    -- A comparison takes any Python integer: Triton makes it a tensor first.
    .assign .bool [] "d" (.alg (.lt .nat .nil (.ref .nat [] "pid") (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat N))))] := rfl

example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .exact 300 = some 300 := by decide
example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .strict 300 = none := by decide
example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .wrap 300 = none := by decide
example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .trap 300 = none := by decide
example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .wrap 127 = some 127 := by decide

/-! ### Every form that makes an integer tensor

The forms below were compared with Triton 3.7.1 one by one: 271 kernels, each
with 23 integers at the edges of the integer types. -/

/-- A signed scalar argument is an int32 tensor. -/
def scalarArgument (n : Int) : ComputeKernel := triton {
  r = $((VeriTile.Triton.DSL.CallValue.integer32 n : Int)) + 2147483647
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def scalarArgumentOverflow (n : Int) : ComputeKernel := triton {
  r = $((VeriTile.Triton.DSL.CallValue.integer32 n : Int)) + 2147483648
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def loopBoundOverflow : ComputeKernel := triton {
  pid = tl.program_id(0)
  for q in range(pid + 2147483648) { r = q }
}

/-- `/` checks the integer before both operands become floats. -/
def trueDivision : ComputeKernel := triton {
  pid = tl.program_id(0)
  r = pid / 2147483647
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def trueDivisionOverflow : ComputeKernel := triton {
  pid = tl.program_id(0)
  r = pid / 2147483648
}

/-- error: Python integer 256 is out of range for uint8: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def trueDivisionByteOverflow (B : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8
  b = tl.load(B + tl.arange(0, 4))
  r = 256 / b
}

/-- `tl.max` and `tl.min` of uint8 are int32; `tl.full` names its type in the
third place; two Python integers in `tl.where` are promoted as tensors, so
`tl.where(c, 3000000000, 0)` is uint32, and so is `tl.maximum` of an int32
tensor and 3000000000. A Bool tensor takes any integer. -/
def acceptedForms (B I X : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8, I = tl.int32, X = tl.float32
  o = tl.arange(0, 4)
  b = tl.load(B + o)
  i = tl.load(I + o)
  x = tl.load(X + o)
  pid = tl.program_id(0)
  a1 = tl.max(b, axis=0) + 2147483647
  a2 = tl.min(b, axis=0) + -2147483648
  a3 = tl.full([4], 3, tl.int32) + 2147483647
  a4 = tl.full([4], 3, tl.int64) + 9223372036854775807
  a5 = tl.where(x > 0, 3000000000, 0) + 4294967295
  a6 = tl.maximum(i, 3000000000) + 4294967295
  a7 = (pid < 3) + 2147483648
  a8 = tl.cdiv(pid, -2147483647)
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def byteMaximumOverflow (B : RegionName) : ComputeKernel := triton {
  tl.region B = tl.uint8
  b = tl.load(B + tl.arange(0, 4))
  a = tl.max(b, axis=0) + 2147483648
}

/-- error: Python integer 2147483648 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def positionalFullOverflow : ComputeKernel := triton {
  a = tl.full([4], 3, tl.int32) + 2147483648
}

/-- error: Python integer 4294967296 is out of range for uint32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def whereLiteralsOverflow (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  x = tl.load(X + tl.arange(0, 4))
  a = tl.where(x > 0, 3000000000, 0) + 4294967296
}

/-- error: a negative Python integer beside a uint32 tensor: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def maximumLiteralNegative (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  i = tl.load(I + tl.arange(0, 4))
  a = tl.maximum(i, 3000000000) + -1
}

/-- error: Python integer -2147483649 is out of range for int32: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
def cdivDivisorMinusOne : ComputeKernel := triton {
  pid = tl.program_id(0)
  a = tl.cdiv(pid, -2147483648)
}

/-- Named constants where Triton types a constant by its value: each is an
int32 that must hold it. The divisor of `tl.cdiv` is checked at `div - 1`,
which Triton computes beside the dividend. -/
def namedOwnType (K : Nat) (D : Int) : ComputeKernel := triton {
  pid = tl.program_id(0)
  a = tl.maximum(pid, $(K))
  b = $(K)
  c = tl.cdiv(pid, $((D : Int)))
}

example (K : Nat) (D : Int) : (namedOwnType K D).surfaceBody.drop 1 =
    let k : Op .nat [] := .natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat K)
    let d : Op .int [] := .intFit ⟨IntType.i32, FitKind.undefined⟩ (.constInt D)
    [.assign .nat [] "a" (.alg (.where (.gt .nat .nil (.ref .nat [] "pid") k) (.ref .nat [] "pid") k)),
     .assign .nat [] "b" (.alg k),
     .assign .int [] "c" (.alg (.intFit ⟨IntType.i32, FitKind.undefined⟩
       (.tritonDiv .int .nil (.intFit IntType.i32 (.add .int .nil (.castNatToInt (.ref .nat [] "pid"))
          (.intFit ⟨IntType.i32, FitKind.undefined⟩ (.sub .int .nil d (.constInt 1)))))
         (.intRequire (.ne .int .nil d (.constInt 0)) d))))] := rfl

-- The least int32 fits, and one below it, `div - 1`, does not.
example : (⟨IntType.i32, FitKind.undefined⟩ : IntCheck).fit .wrap (-2147483648) = some (-2147483648) := by decide
example : (⟨IntType.i32, FitKind.undefined⟩ : IntCheck).fit .wrap (-2147483648 - 1) = none := by decide
example : (⟨IntType.i32, FitKind.undefined⟩ : IntCheck).fit .wrap 2147483648 = none := by decide

end VeriTile.Tests.PythonIntegerRange
