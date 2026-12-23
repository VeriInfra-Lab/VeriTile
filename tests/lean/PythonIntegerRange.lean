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
    .assign .nat [] "b" (.alg (.natFit IntType.i32 (.mul .nat .nil (.ref .nat [] "pid")
      (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.mul .nat .nil (.constNat S) (.constNat D)))))),
    -- A comparison takes any Python integer: Triton makes it a tensor first.
    .assign .bool [] "d" (.alg (.lt .nat .nil (.ref .nat [] "pid") (.constNat N)))] := rfl

example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .exact 300 = some 300 := by decide
example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .strict 300 = none := by decide
example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .wrap 300 = none := by decide
example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .trap 300 = none := by decide
example : (⟨IntType.i8, FitKind.undefined⟩ : IntCheck).fit .wrap 127 = some 127 := by decide

end VeriTile.Tests.PythonIntegerRange
