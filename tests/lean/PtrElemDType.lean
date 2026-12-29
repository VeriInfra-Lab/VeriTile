/-
tests/lean/PtrElemDType

Regression: a pointer register rebound across two regions of *different* element
dtypes must give each load the dtype in effect at that load's own program point.

A pointer name may be bound again to a region of another element type. Each load
has the element type of the binding that is in force where the load stands, and a
later binding changes nothing before it.
-/

import VeriTile.Triton

namespace VeriTile.Bench.Tests.PtrElemDType

open VeriTile.Triton

/-- `ptr` points into the `.real` region `S`, is loaded, then is rebound to point
into the `.nat` region `Z` and loaded again. This is the shape the three
`matmul_dequant*` kernels use to reload per-group scales and zeros. -/
def ptrRebindKernel (Z : Region .nat) (S : RegionName) (BN : Nat) :
    ComputeKernel := triton (S : *fp32) {
  sp = S + tl.arange(0, BN)
  zp = Z + tl.arange(0, BN)
  ptr = sp + 1
  x = tl.load(ptr)
  ptr = zp + 1
  y = tl.load(ptr)
  tl.store(sp, x)
}

/-- The dtype a statement assigns at, if it is an assignment. -/
private def assignDType? : Stmt → Option TileDType
  | .assign d _ _ _ => some d
  | _ => none

/-- The first load is `.real`, since its pointer still points into `S`; the second
is `.nat`. -/
theorem ptrRebind_load_dtypes (Z : Region .nat) (S : RegionName) (BN : Nat) :
    ((ptrRebindKernel Z S BN).toAlgKernel.body[3]?.bind assignDType?
        = some .real)
      ∧ ((ptrRebindKernel Z S BN).toAlgKernel.body[5]?.bind assignDType?
        = some .nat) := by
  constructor <;> rfl

/-- The same rebinding performed inside a `for` body, which is where the
`matmul_dequant*` kernels do it: the per-group reload sits in the K loop. -/
def ptrRebindInLoopKernel (Z : Region .nat) (S : RegionName) (BN n : Nat) :
    ComputeKernel := triton (S : *fp32) {
      sp = S + tl.arange(0, BN)
      zp = Z + tl.arange(0, BN)
      for k in range(0, n, 1):
        ptr = sp + k
        x = tl.load(ptr)
        ptr = zp + k
        y = tl.load(ptr)
        tl.store(sp, x)
    }

/-- The body of a `range` loop, if that is what the statement is. -/
private def loopBody? : Stmt → Option (List Stmt)
  | .forRangeDyn _ _ _ _ b => some b
  | _ => none

/-- Inside the loop body the two loads keep their own dtypes too. -/
theorem ptrRebindInLoop_load_dtypes (Z : Region .nat) (S : RegionName)
    (BN n : Nat) :
    (((ptrRebindInLoopKernel Z S BN n).toAlgKernel.body[2]?.bind loopBody?).bind
        (fun b => b[1]?.bind assignDType?) = some .real)
      ∧ (((ptrRebindInLoopKernel Z S BN n).toAlgKernel.body[2]?.bind loopBody?).bind
        (fun b => b[3]?.bind assignDType?) = some .nat) := by
  constructor <;> rfl

end VeriTile.Bench.Tests.PtrElemDType
