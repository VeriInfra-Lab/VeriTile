import VeriTile.Triton.DSL

/-! Keyword and positional arguments that Triton 3.7.1 accepts (each form here
compiles offline for sm_90). Cache and ordering hints do not change
single-program memory semantics, `tl.cumsum(dtype=...)` converts its input
first, and `tl.full(shape, value, dtype)` takes the dtype positionally. -/

open VeriTile.Triton

def hinted (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  o = tl.arange(0, 4)
  a = tl.load(X + o, cache_modifier=".cg", volatile=True)
  tl.store(Y + o, a, cache_modifier=".cs")
}

def plain (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  o = tl.arange(0, 4)
  a = tl.load(X + o)
  tl.store(Y + o, a)
}

example (X Y : RegionName) : hinted X Y = plain X Y := rfl

/-- error: tl.load: cache modifier `.wb` is not supported; Triton rejects this -/
#guard_msgs in
def storeOnlyModifier (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4), cache_modifier=".wb")
}

def scanWithDType (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  s = tl.cumsum(a, axis=0, dtype=tl.float64)
}

def scanOfConverted (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  s = tl.cumsum((a).to(tl.float64), axis=0)
}

example (X : RegionName) : scanWithDType X = scanOfConverted X := rfl

/-- error: tl.cumsum: Triton 3.7.1 accumulates in the narrow `dtype`, which is not modeled; use dtype=tl.float32 -/
#guard_msgs in
def narrowScan (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 4))
  s = tl.cumsum(a, axis=0, dtype=tl.float16)
}

def positionalFull : ComputeKernel := triton {
  a = tl.full([4], 1.5, tl.float32)
  b = tl.full([4], 3, tl.int32)
}

def keywordFull : ComputeKernel := triton {
  a = tl.full([4], 1.5, dtype=tl.float32)
  b = tl.full([4], 3, dtype=tl.int32)
}

example : positionalFull = keywordFull := rfl
