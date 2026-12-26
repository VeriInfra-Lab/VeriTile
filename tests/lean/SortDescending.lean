import VeriTile.Triton.DSL

/-! Triton 3.7.1's `tl.sort(x, descending=True)` orders the last dimension
from largest to smallest. Equal values are interchangeable, so the DSL lowers
it to the ascending sort reversed along that dimension. -/

open VeriTile.Triton

def descending (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)[:, None] * 8 + tl.arange(0, 8)[None, :]
  x = tl.load(X + o)
  tl.store(Y + o, tl.sort(x, dim=1, descending=True))
}

def reversedAscending (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 4)[:, None] * 8 + tl.arange(0, 8)[None, :]
  x = tl.load(X + o)
  tl.store(Y + o, tl.flip(tl.sort(x, dim=1), 1))
}

example (X Y : RegionName) : descending X Y = reversedAscending X Y := rfl

def narrowDescending (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *bf16) {
  x = tl.load(X + tl.arange(0, 8))
  tl.store(Y + tl.arange(0, 8), tl.sort(x, descending=True))
}

def narrowReversed (X Y : RegionName) : ComputeKernel := triton (X : *bf16, Y : *bf16) {
  x = tl.load(X + tl.arange(0, 8))
  tl.store(Y + tl.arange(0, 8), tl.flip(tl.sort(x), 0))
}

example (X Y : RegionName) : narrowDescending X Y = narrowReversed X Y := rfl
