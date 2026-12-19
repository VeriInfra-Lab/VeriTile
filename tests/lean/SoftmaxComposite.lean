import VeriTile.Triton.DSL

/-! Triton 3.7.1 defines `tl.softmax(x, dim=None, keep_dims=False,
ieee_rounding=False)` as `exp(x - max(x, dim)) / sum(exp(...), dim)` with
`dim` defaulting to 0. An offline sm_90 compile gives the same PTX for
`tl.softmax` and that composite at fp32, fp16 and bf16, and `div.full.f32`
for either `ieee_rounding` value. -/

open VeriTile.Triton

def softmax32 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 16))
  r = tl.softmax(a, ieee_rounding=True)
}

def composite32 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 16))
  r = tl.exp(a - tl.max(a, axis = 0)) / tl.sum(tl.exp(a - tl.max(a, axis = 0)), axis = 0)
}

example (X : RegionName) : softmax32 X = composite32 X := rfl

def softmax16 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  a = tl.load(X + tl.arange(0, 16))
  r = tl.softmax(a, 0)
}

def composite16 (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float16
  a = tl.load(X + tl.arange(0, 16))
  r = tl.exp(a - tl.max(a, axis = 0)) / tl.sum(tl.exp(a - tl.max(a, axis = 0)), axis = 0)
}

example (X : RegionName) : softmax16 X = composite16 X := rfl

def softmaxRows (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  r = tl.arange(0, 8)
  c = tl.arange(0, 16)
  a = tl.load(X + r[:, None] * 16 + c[None, :])
  s = tl.softmax(a, dim=1, keep_dims=true)
}

def compositeRows (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.bfloat16
  r = tl.arange(0, 8)
  c = tl.arange(0, 16)
  a = tl.load(X + r[:, None] * 16 + c[None, :])
  s = tl.exp(a - tl.max(a, axis = 1, keep_dims = true)) /
    tl.sum(tl.exp(a - tl.max(a, axis = 1, keep_dims = true)), axis = 1, keep_dims = true)
}

example (X : RegionName) : softmaxRows X = compositeRows X := rfl

/-- error: tl.softmax: unknown kwarg `axis`. Triton 3.7.1 softmax takes `dim`, `keep_dims` and `ieee_rounding`. -/
#guard_msgs in
def axisKwarg (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X + tl.arange(0, 16))
  r = tl.softmax(a, axis=0)
}
