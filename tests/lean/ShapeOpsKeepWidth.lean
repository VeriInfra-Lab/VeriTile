import VeriTile.Triton.DSL

/-! Triton 3.7.1 keeps the element type through shape operations, so an int64
value reshaped, broadcast, viewed, flattened, flipped, transposed, permuted or
given a unit axis and then stored into an int32 region keeps its low 32 bits.
A `tl.where` branch that is a Python integer of 2^31 or more is uint32 or
int64, so it is truncated the same way. -/
namespace VeriTile.Tests.ShapeOpsKeepWidth
open VeriTile.Triton

def reshaped (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.reshape(j, [8])
  tl.store(O + o, e)
}

def reshapedExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.reshape(j, [8])
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (reshaped J O).surfaceBody = (reshapedExplicit J O).surfaceBody := rfl

def broadcast (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.broadcast_to(j, [8])
  tl.store(O + o, e)
}

def broadcastExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.broadcast_to(j, [8])
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (broadcast J O).surfaceBody = (broadcastExplicit J O).surfaceBody := rfl

def viewed (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.view(j, [8])
  tl.store(O + o, e)
}

def viewedExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.view(j, [8])
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (viewed J O).surfaceBody = (viewedExplicit J O).surfaceBody := rfl

def raveled (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.ravel(j)
  tl.store(O + o, e)
}

def raveledExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.ravel(j)
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (raveled J O).surfaceBody = (raveledExplicit J O).surfaceBody := rfl

def flipped (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.flip(j, 0)
  tl.store(O + o, e)
}

def flippedExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.flip(j, 0)
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (flipped J O).surfaceBody = (flippedExplicit J O).surfaceBody := rfl

def transposed (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.reshape(tl.trans(tl.reshape(j, [2, 4])), [8])
  tl.store(O + o, e)
}

def transposedExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.reshape(tl.trans(tl.reshape(j, [2, 4])), [8])
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (transposed J O).surfaceBody = (transposedExplicit J O).surfaceBody := rfl

def permuted (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.reshape(tl.permute(tl.reshape(j, [2, 4]), [1, 0]), [8])
  tl.store(O + o, e)
}

def permutedExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.reshape(tl.permute(tl.reshape(j, [2, 4]), [1, 0]), [8])
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (permuted J O).surfaceBody = (permutedExplicit J O).surfaceBody := rfl

def expanded (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.reshape(tl.expand_dims(j, 0), [8])
  tl.store(O + o, e)
}

def expandedExplicit (J O : RegionName) : ComputeKernel := triton {
  tl.region J = tl.int64, O = tl.int32
  o = tl.arange(0, 8)
  j = tl.load(J + o)
  e = tl.reshape(tl.expand_dims(j, 0), [8])
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (J O : RegionName) : (expanded J O).surfaceBody = (expandedExplicit J O).surfaceBody := rfl

def literalBranch (I O : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  c = tl.load(I + o) > 0
  e = tl.where(c, 3000000000, 0)
  tl.store(O + o, e)
}

def literalBranchExplicit (I O : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, O = tl.int32
  o = tl.arange(0, 8)
  c = tl.load(I + o) > 0
  e = tl.where(c, 3000000000, 0)
  tl.store(O + o, tl.cast(e, tl.int32))
}

example (I O : RegionName) :
    (literalBranch I O).surfaceBody = (literalBranchExplicit I O).surfaceBody := rfl

end VeriTile.Tests.ShapeOpsKeepWidth
