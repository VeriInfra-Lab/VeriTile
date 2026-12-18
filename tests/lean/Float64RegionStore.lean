import VeriTile.Triton.DSL

/-! Triton 3.7.1 converts a value stored into a region declared `tl.float64`
to fp64: `sitofp` for a signed integer, `uitofp` for an unsigned one or a
Bool, `extf` for a narrower float. An atomic addition converts its operand
the same way. A region with no declared type is unchanged. -/
namespace VeriTile.Tests.Float64RegionStore
open VeriTile.Triton

def int64Value (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, j)
}

def int64ValueExplicit (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, j.to(tl.float64))
}

example (I J H B U D : RegionName) : (int64Value I J H B U D).surfaceBody = (int64ValueExplicit I J H B U D).surfaceBody := rfl

def int32Value (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, i)
}

def int32ValueExplicit (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, i.to(tl.float64))
}

example (I J H B U D : RegionName) : (int32Value I J H B U D).surfaceBody = (int32ValueExplicit I J H B U D).surfaceBody := rfl

def boolValue (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, i > 0)
}

def boolValueExplicit (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, tl.where(i > 0, 1.0, 0.0).to(tl.float64))
}

example (I J H B U D : RegionName) : (boolValue I J H B U D).surfaceBody = (boolValueExplicit I J H B U D).surfaceBody := rfl

def fp16Value (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, h)
}

def fp16ValueExplicit (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, h.to(tl.float64))
}

example (I J H B U D : RegionName) : (fp16Value I J H B U D).surfaceBody = (fp16ValueExplicit I J H B U D).surfaceBody := rfl

def bf16Value (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, b)
}

def bf16ValueExplicit (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, b.to(tl.float64))
}

example (I J H B U D : RegionName) : (bf16Value I J H B U D).surfaceBody = (bf16ValueExplicit I J H B U D).surfaceBody := rfl

def uint32Value (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, u)
}

def uint32ValueExplicit (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.store(D + o, u.to(tl.float64))
}

example (I J H B U D : RegionName) : (uint32Value I J H B U D).surfaceBody = (uint32ValueExplicit I J H B U D).surfaceBody := rfl

def atomicInt (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.atomic_add(D + o, j)
}

def atomicIntExplicit (I J H B U D : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, J = tl.int64, H = tl.float16, B = tl.bfloat16, U = tl.uint32, D = tl.float64
  o = tl.arange(0, 8)
  i = tl.load(I + o)
  j = tl.load(J + o)
  h = tl.load(H + o)
  b = tl.load(B + o)
  u = tl.load(U + o)
  tl.atomic_add(D + o, j.to(tl.float64))
}

example (I J H B U D : RegionName) : (atomicInt I J H B U D).surfaceBody = (atomicIntExplicit I J H B U D).surfaceBody := rfl

/-- An undeclared region still receives the integer unchanged. -/
def undeclared (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  tl.store(O + o, j)
}

example (J O : RegionName) : (undeclared J O).surfaceBody.getLast? = some
    (.store .int [8] (.region O.cast (.ref .nat [8] "o")) (.alg (.ref .int [8] "j")) .none) := rfl

end VeriTile.Tests.Float64RegionStore
