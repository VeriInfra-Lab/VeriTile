import VeriTile.Triton.DSL

/-! Triton 3.7.1 types `tl.program_id` and `tl.num_programs` as int32 and
`tl.load(p).to(dtype)` as `dtype`, so arithmetic of these with an int64 value
is int64 and a store into an int32 region keeps its low 32 bits. -/
namespace VeriTile.Tests.ProgramIdWidth
open VeriTile.Triton

def pidTimesWide (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.program_id(0) * j
  tl.store(O + o, e)
}

def pidTimesWideExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.program_id(0) * j
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (pidTimesWide J O).surfaceBody = (pidTimesWideExplicit J O).surfaceBody := rfl

def gridPlusWide (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.num_programs(0) + j
  tl.store(O + o, e)
}

def gridPlusWideExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.num_programs(0) + j
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (gridPlusWide J O).surfaceBody = (gridPlusWideExplicit J O).surfaceBody := rfl

def castLoadTimes (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.load(J + o).to(tl.int64) * 3
  tl.store(O + o, e)
}

def castLoadTimesExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.load(J + o).to(tl.int64) * 3
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (castLoadTimes J O).surfaceBody = (castLoadTimesExplicit J O).surfaceBody := rfl

end VeriTile.Tests.ProgramIdWidth
