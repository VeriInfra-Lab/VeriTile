import VeriTile.Triton.DSL

/-! Triton 3.7.1 converts a literal `other=` of a masked load to the element
type and keeps its low bits: 300 on int8 is 44, -129 is 127, and 3000000000
on int32 is -1294967296. -/
namespace VeriTile.Tests.LoadOtherLiteralWraps
open VeriTile.Triton

def byteOther (B O : RegionName) : ComputeKernel := triton {
  tl.region B = tl.int8, O = tl.int8
  o = tl.arange(0, 8)
  x = tl.load(B + o, mask=o < 4, other=300)
  tl.store(O + o, x)
}

def byteOtherExplicit (B O : RegionName) : ComputeKernel := triton {
  tl.region B = tl.int8, O = tl.int8
  o = tl.arange(0, 8)
  x = tl.load(B + o, mask=o < 4, other=44)
  tl.store(O + o, x)
}

example (B O : RegionName) : (byteOther B O).surfaceBody = (byteOtherExplicit B O).surfaceBody := rfl

def byteNegative (B O : RegionName) : ComputeKernel := triton {
  tl.region B = tl.int8, O = tl.int8
  o = tl.arange(0, 8)
  x = tl.load(B + o, mask=o < 4, other=-129)
  tl.store(O + o, x)
}

def byteNegativeExplicit (B O : RegionName) : ComputeKernel := triton {
  tl.region B = tl.int8, O = tl.int8
  o = tl.arange(0, 8)
  x = tl.load(B + o, mask=o < 4, other=127)
  tl.store(O + o, x)
}

example (B O : RegionName) :
    (byteNegative B O).surfaceBody = (byteNegativeExplicit B O).surfaceBody := rfl

def wordOther (I O : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(I + o, mask=o < 4, other=3000000000)
  tl.store(O + o, x)
}

def wordOtherExplicit (I O : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  x = tl.load(I + o, mask=o < 4, other=-1294967296)
  tl.store(O + o, x)
}

example (I O : RegionName) : (wordOther I O).surfaceBody = (wordOtherExplicit I O).surfaceBody := rfl

end VeriTile.Tests.LoadOtherLiteralWraps
