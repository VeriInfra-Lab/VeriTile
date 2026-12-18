import VeriTile.Triton.DSL

/-! Triton 3.7.1 fills a signed integer tensor with a negative Python integer:
`tl.full([8], -5, tl.int32)` is a constant -5, and an out-of-range literal
keeps its low bits (`tl.full([8], 3000000000, tl.int32)` is -1294967296,
`tl.full([8], -200, tl.int8)` is 56). -/
namespace VeriTile.Tests.NegativeIntegerFill
open VeriTile.Triton

def wordFill (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int32
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], -5, dtype=tl.int32))
}

def byteFill (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], -5, dtype=tl.int8))
}

def longFill (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int64
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], -5, dtype=tl.int64))
}

def wordWide (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int32
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 3000000000, dtype=tl.int32))
}

def wordWideExplicit (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int32
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], -1294967296, dtype=tl.int32))
}

example (O : RegionName) : (wordWide O).surfaceBody = (wordWideExplicit O).surfaceBody := rfl

def byteWide (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], -200, dtype=tl.int8))
}

def byteWideExplicit (O : RegionName) : ComputeKernel := triton {
  tl.region O = tl.int8
  o = tl.arange(0, 8)
  tl.store(O + o, tl.full([8], 56, dtype=tl.int8))
}

example (O : RegionName) : (byteWide O).surfaceBody = (byteWideExplicit O).surfaceBody := rfl

end VeriTile.Tests.NegativeIntegerFill
