import VeriTile.Triton

/-!
`other=` of a masked load whose type differs from the element type, as Triton
3.7.1 converts it (compile-only, `GPUTarget("cuda", 90, 32)`).

An int1 element is stored as a byte. An integer literal is truncated to that
byte (`trunci i32 to i8`) and the loaded byte is compared with zero: 2 and -1
are true, 256 is false. A Python float is an fp32 constant, converted to an
integer element type by `fptosi` or `fptoui`, which truncate toward zero: 2.5
is 2, -7.9 is -7 and -0.5 is 0. A float tensor is converted the same way. A
float the element type does not hold has no defined conversion and is rejected.
-/

namespace VeriTile.Tests.LoadOtherConversions

open VeriTile.Triton

def written (X B I U : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, B = tl.int1, I = tl.int32, U = tl.uint8
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  two = tl.load(B + o, mask=x > 0, other=2)
  minusOne = tl.load(B + o, mask=x > 0, other=-1)
  wraps = tl.load(B + o, mask=x > 0, other=256)
  three = tl.load(B + o, mask=x > 0, other=3.0)
  half = tl.load(B + o, mask=x > 0, other=0.5)
  fromFloat = tl.load(B + o, mask=x > 0, other=x)
  truncated = tl.load(I + o, mask=x > 0, other=2.5)
  towardZero = tl.load(I + o, mask=x > 0, other=-7.9)
  tensor = tl.load(I + o, mask=x > 0, other=x)
  unsigned = tl.load(U + o, mask=x > 0, other=200.7)
  belowZero = tl.load(U + o, mask=x > 0, other=-0.5)
}

/-- The same loads with the converted value written out. -/
def converted (X B I U : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, B = tl.int1, I = tl.int32, U = tl.uint8
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  two = tl.load(B + o, mask=x > 0, other=True)
  minusOne = tl.load(B + o, mask=x > 0, other=True)
  wraps = tl.load(B + o, mask=x > 0, other=False)
  three = tl.load(B + o, mask=x > 0, other=True)
  half = tl.load(B + o, mask=x > 0, other=False)
  fromFloat = tl.load(B + o, mask=x > 0, other=tl.cast(x, tl.int8) != 0)
  truncated = tl.load(I + o, mask=x > 0, other=2)
  towardZero = tl.load(I + o, mask=x > 0, other=-7)
  tensor = tl.load(I + o, mask=x > 0, other=tl.cast(x, tl.int32))
  unsigned = tl.load(U + o, mask=x > 0, other=200)
  belowZero = tl.load(U + o, mask=x > 0, other=0)
}

example (X B I U : RegionName) :
    (written X B I U).surfaceBody = (converted X B I U).surfaceBody := rfl

/-- The byte comparison of a float tensor on an int1 load. -/
example (X B I U : RegionName) : (written X B I U).surfaceBody[7]? = some (.assign .bool [4] "fromFloat"
    (.alg (.load .bool (.region (Region.cast B) (.ref .nat [4] "o"))
      (.maskOther (.gt .real .scalarR (.ref .real [4] "x") (.const 0))
        (.ne .int .scalarR
          (.floatToInt (some .fp32) .real 8 (.withPrecision .real .fp32 (.ref .real [4] "x")))
          (.constInt 0)))))) := rfl

/-! ### Values the element type does not hold -/

/-- error: tl.load: the float `other` does not fit the integer element type; Triton's conversion of it has no defined value -/
#guard_msgs in
def int32TooLarge (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  r = tl.load(I + o, mask=x > 0, other=1e20)
}

/-- error: tl.load: the float `other` does not fit the integer element type; Triton's conversion of it has no defined value -/
#guard_msgs in
def unsignedNegative (X U : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, U = tl.uint8
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  r = tl.load(U + o, mask=x > 0, other=-1.5)
}

/-- error: tl.load: the float `other` does not fit the integer element type; Triton's conversion of it has no defined value -/
#guard_msgs in
def byteTooLarge (X B : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, B = tl.int1
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  r = tl.load(B + o, mask=x > 0, other=200.0)
}

end VeriTile.Tests.LoadOtherConversions
