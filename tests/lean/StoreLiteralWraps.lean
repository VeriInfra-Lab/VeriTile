import VeriTile.Triton.DSL

/-! A Python integer stored into a narrower signed region keeps its low bits.
Triton 3.7.1 stores `-1294967296` for `3000000000` into int32 and `44` for
`300` into int8. An integer inside the range is stored as written. -/
namespace VeriTile.Tests.StoreLiteralWraps
open VeriTile.Triton

def wide (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32
  o = tl.arange(0, 8)
  tl.store(A + o, 3000000000)
}

def wrapped (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int32
  o = tl.arange(0, 8)
  tl.store(A + o, -1294967296)
}

theorem int32_literal_wraps (A : RegionName) :
    (wide A).surfaceBody = (wrapped A).surfaceBody := rfl

def wideByte (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8
  o = tl.arange(0, 8)
  tl.store(A + o, 300)
}

def wrappedByte (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8
  o = tl.arange(0, 8)
  tl.store(A + o, 44)
}

theorem int8_literal_wraps (A : RegionName) :
    (wideByte A).surfaceBody = (wrappedByte A).surfaceBody := rfl

def negativeByte (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8
  o = tl.arange(0, 8)
  tl.store(A + o, -129)
}

def wrappedNegativeByte (A : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8
  o = tl.arange(0, 8)
  tl.store(A + o, 127)
}

theorem negative_literal_wraps (A : RegionName) :
    (negativeByte A).surfaceBody = (wrappedNegativeByte A).surfaceBody := rfl

end VeriTile.Tests.StoreLiteralWraps
