import VeriTile.Triton.DSL

/-! Triton 3.7.1 converts a stored value to the element type of the pointer:
an int32 value stored into int8 and an int64 value stored into int32 are
truncated, and a uint32 value stored into int32 is reinterpreted, as by an
explicit `tl.cast`. A store that widens, or keeps the type, stores the value
as it is. -/
namespace VeriTile.Tests.StoreNarrowsIntegers
open VeriTile.Triton

def int32IntoInt8 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int8
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x + 1)
}

def int32IntoInt8Explicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int8
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x + 1, tl.int8))
}

example (A O : RegionName) :
    (int32IntoInt8 A O).surfaceBody = (int32IntoInt8Explicit A O).surfaceBody := rfl

def int64IntoInt32 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def int64IntoInt32Explicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.int32))
}

example (A O : RegionName) :
    (int64IntoInt32 A O).surfaceBody = (int64IntoInt32Explicit A O).surfaceBody := rfl

def uint32IntoInt32 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.uint32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def uint32IntoInt32Explicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.uint32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.int32))
}

example (A O : RegionName) :
    (uint32IntoInt32 A O).surfaceBody = (uint32IntoInt32Explicit A O).surfaceBody := rfl

def arangeIntoInt8 (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, o)
}

def arangeIntoInt8Explicit (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, tl.cast(o, tl.int8))
}

example (O : RegionName) :
    (arangeIntoInt8 O).surfaceBody = (arangeIntoInt8Explicit O).surfaceBody := rfl

def int8IntoInt32 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

example (A O : RegionName) : (int8IntoInt32 A O).surfaceBody.getLast? =
    some (.store .int [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.ref .int [8] "x")) .none) := rfl

def int32IntoInt32 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x + 1)
}

example (A O : RegionName) : (int32IntoInt32 A O).surfaceBody.getLast? =
    some (.store .int [8] (.region (Region.cast O) (.ref .nat [8] "o"))
      (.alg (.intFit IntType.i32 (Op.add .int .scalarR (.ref .int [8] "x") (.constInt 1)))) .none) := rfl

end VeriTile.Tests.StoreNarrowsIntegers
