import VeriTile.Triton.DSL

/-! A `tl.int1` region is a region of bytes in Triton 3.7.1. A store converts
the value to int8 and a load reads "the byte is not zero", so the int32 value
256 and the fp32 value 0.5 both read back False.

A floating value stored into an unsigned region is converted to that region's
type, whatever its width. -/
namespace VeriTile.Tests.BoolRegionStore
open VeriTile.Triton

def int32IntoBool (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def int32IntoBoolExplicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.int8) != 0)
}

example (A O : RegionName) :
    (int32IntoBool A O).surfaceBody = (int32IntoBoolExplicit A O).surfaceBody := rfl

def float32IntoBool (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def float32IntoBoolExplicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.int8) != 0)
}

example (A O : RegionName) :
    (float32IntoBool A O).surfaceBody = (float32IntoBoolExplicit A O).surfaceBody := rfl

def uint32IntoBool (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.uint32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def uint32IntoBoolExplicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.uint32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.uint8) != 0)
}

example (A O : RegionName) :
    (uint32IntoBool A O).surfaceBody = (uint32IntoBoolExplicit A O).surfaceBody := rfl

def literalIntoBool (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 2)
}

def literalIntoBoolExplicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 2 != 0)
}

example (A O : RegionName) :
    (literalIntoBool A O).surfaceBody = (literalIntoBoolExplicit A O).surfaceBody := rfl

def wrappedLiteralIntoBool (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 256)
}

def wrappedLiteralIntoBoolExplicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, 0 != 0)
}

example (A O : RegionName) :
    (wrappedLiteralIntoBool A O).surfaceBody = (wrappedLiteralIntoBoolExplicit A O).surfaceBody := rfl

def float32IntoUint8 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.uint8
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def float32IntoUint8Explicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.uint8
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.uint8))
}

example (A O : RegionName) :
    (float32IntoUint8 A O).surfaceBody = (float32IntoUint8Explicit A O).surfaceBody := rfl

def float32IntoUint64 (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.uint64
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x)
}

def float32IntoUint64Explicit (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.float32, O = tl.uint64
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, tl.cast(x, tl.uint64))
}

example (A O : RegionName) :
    (float32IntoUint64 A O).surfaceBody = (float32IntoUint64Explicit A O).surfaceBody := rfl

/-- A Bool value is stored as it is. -/
def boolIntoBool (A O : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32, O = tl.int1
  o = tl.arange(0, 8)
  x = tl.load(A + o)
  tl.store(O + o, x > 0)
}

example (A O : RegionName) : (boolIntoBool A O).surfaceBody[2]? =
    some (.store .bool [8] (.region (.cast O) (.ref .nat [8] "o"))
      (.alg (.gt .int .scalarR (.ref .int [8] "x") (.constInt 0))) .none) := rfl

end VeriTile.Tests.BoolRegionStore
