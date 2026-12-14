import VeriTile.Triton

/-!
A store writes the carrier of its destination. Signed storage holds signed
cells and a load of it reads a signed cell, so a nonnegative value (a program
id, a `tl.arange` index) stored to `tl.int32` storage must be written as a
signed cell: a natural cell would be read back as 0.
-/

namespace VeriTile.Tests.StoreIntegerCarrier

open VeriTile.Triton

def source (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  pid = tl.program_id(0)
  tl.store(I, pid)
  tl.store(U, pid)
  back = tl.load(I)
}

example (I U : RegionName) :
    (source I U).surfaceBody[1]? = some (.store .int []
      (.region (Region.cast I) (.constNat 0)) (.alg (.castNatToInt (.ref .nat [] "pid"))) .none) := rfl

example (I U : RegionName) :
    (source I U).surfaceBody[2]? = some (.store .nat []
      (.region (Region.cast U) (.constNat 0)) (.alg (.ref .nat [] "pid")) .none) := rfl

/-- The value read back is the program id, not the default of a cell of
another type. -/
example (I U : RegionName) (hIU : I ≠ U) (s : BlockState) :
    ∃ t, exec (source I U).toAlgKernel s = some t ∧
      t.regs .int [] "back" = some (Tile.scalar (s.pids 0 : Int)) := by
  simp [source, ComputeKernel.toAlgKernel, exec, stepStmts, stepStmt, evalOp, BlockState.setReg,
    BlockState.writeMemTyped, BlockState.readMemValue, BlockState.readMemTyped, MemCell.of,
    Tile.scalar, hIU, -Tile.scalar_eta]
  simp [MemCell.readAs]

/-- error: tl.store: a signed integer stored to unsigned storage is converted and wraps when negative; convert it explicitly, for example with `.to(tl.uint32)` -/
#guard_msgs (error) in
example (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  i = tl.load(I)
  tl.store(U, i)
}

end VeriTile.Tests.StoreIntegerCarrier
