import VeriTile.Triton.DSL

/-! Triton 3.7.1 casts an integer literal to an integer type by keeping its
low bits: `tl.cast(3000000000, tl.int32)` is -1294967296, `tl.cast(300,
tl.int8)` is 44, `tl.cast(-1, tl.uint32)` is 4294967295. -/
namespace VeriTile.Tests.CastLiteralWraps
open VeriTile.Triton

def wordWide (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int32
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.int32) + tl.cast(3000000000, tl.int32))
}

def wordWideExplicit (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int32
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.int32) + tl.cast(-1294967296, tl.int32))
}

example (O : RegionName) : (wordWide O).surfaceBody = (wordWideExplicit O).surfaceBody := rfl

def byteWide (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.int8) + tl.cast(300, tl.int8))
}

def byteWideExplicit (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.int8) + tl.cast(44, tl.int8))
}

example (O : RegionName) : (byteWide O).surfaceBody = (byteWideExplicit O).surfaceBody := rfl

def byteNegative (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.int8) + tl.cast(-129, tl.int8))
}

def byteNegativeExplicit (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.int8) + tl.cast(127, tl.int8))
}

example (O : RegionName) : (byteNegative O).surfaceBody = (byteNegativeExplicit O).surfaceBody := rfl

def longWide (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int64
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.int64) + tl.cast(9223372036854775808, tl.int64))
}

def longWideExplicit (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int64
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.int64) + tl.cast(-9223372036854775808, tl.int64))
}

example (O : RegionName) : (longWide O).surfaceBody = (longWideExplicit O).surfaceBody := rfl

def unsignedNegative (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.uint32
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.uint32) + tl.cast(-1, tl.uint32))
}

def unsignedNegativeExplicit (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.uint32
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 0, dtype=tl.uint32) + tl.cast(4294967295, tl.uint32))
}

example (O : RegionName) : (unsignedNegative O).surfaceBody = (unsignedNegativeExplicit O).surfaceBody := rfl

end VeriTile.Tests.CastLiteralWraps
