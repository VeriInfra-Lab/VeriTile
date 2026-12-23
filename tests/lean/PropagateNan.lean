import VeriTile.Triton.DSL
import VeriTile.Triton.Core.FloatValue

/-! `propagate_nan` of `tl.minimum`, `tl.maximum` and `tl.clamp` (#221).
Triton 3.7.1 emits `maxnumf` / `minnumf` for `tl.PropagateNan.NONE`, the
default, and `maximumf` / `minimumf` for `tl.PropagateNan.ALL`
(`semantic.py`; compile-only, nothing was run on a GPU). -/
namespace VeriTile.Tests.PropagateNan
open VeriTile.Triton

def plain (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32, Z = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  y = tl.load(Y + o)
  a = tl.maximum(x, y)
  b = tl.minimum(x, y)
  c = tl.clamp(x, 0.0, 1.0)
  tl.store(Z + o, a + b + c)
}

def none (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32, Z = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  y = tl.load(Y + o)
  a = tl.maximum(x, y, propagate_nan=tl.PropagateNan.NONE)
  b = tl.minimum(x, y, tl.PropagateNan.NONE)
  c = tl.clamp(x, 0.0, 1.0, propagate_nan=tl.PropagateNan.NONE)
  tl.store(Z + o, a + b + c)
}

/-- `tl.PropagateNan.NONE` is the default, by keyword or by position. -/
example (X Y Z : RegionName) : none X Y Z = plain X Y Z := rfl

def all (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32, Z = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  y = tl.load(Y + o)
  a = tl.maximum(x, y, propagate_nan=tl.PropagateNan.ALL)
  b = tl.minimum(x, y, tl.PropagateNan.ALL)
  c = tl.clamp(x, 0.0, 1.0, propagate_nan=tl.PropagateNan.ALL)
  tl.store(Z + o, a + b + c)
}

def allWritten (X Y Z : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32, Z = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  y = tl.load(Y + o)
  a = tl.where(x == x, tl.where(y == y, tl.maximum(x, y), y), x)
  b = tl.where(x == x, tl.where(y == y, tl.minimum(x, y), y), x)
  c = tl.where(x == x, tl.clamp(x, 0.0, 1.0), x)
  tl.store(Z + o, a + b + c)
}

/-- `tl.PropagateNan.ALL` selects a NaN operand before the comparison. -/
example (X Y Z : RegionName) : all X Y Z = allWritten X Y Z := rfl

/-- The selection is `maximumf`: NaN when an operand is NaN, and the default
maximum otherwise. `e == e` is the ordered comparison `Ext.eq`. -/
theorem maximum_all (a b : Ext) :
    (if a.eq a then (if b.eq b then a.maxNum b else b) else a) =
      if a.isNaN || b.isNaN then Ext.nan else a.maxNum b := by
  cases a <;> cases b <;> simp [Ext.eq, Ext.isNaN, Ext.maxNum]

theorem minimum_all (a b : Ext) :
    (if a.eq a then (if b.eq b then a.minNum b else b) else a) =
      if a.isNaN || b.isNaN then Ext.nan else a.minNum b := by
  cases a <;> cases b <;> simp [Ext.eq, Ext.isNaN, Ext.minNum]

end VeriTile.Tests.PropagateNan
