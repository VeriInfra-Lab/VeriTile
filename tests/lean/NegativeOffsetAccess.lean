import VeriTile.Triton

/-!
An access at a signed offset below zero has no value: Triton reads or writes
memory before the tensor there. Under a mask only the lanes the mask keeps
are accesses, so a lane the mask drops may carry any offset.
-/

namespace VeriTile.Tests.NegativeOffsetAccess

open VeriTile.Triton

abbrev ref (d : TileDType) (n : String) : Op d [] := .ref d [] n

/-- Program 0 reads the element before `X`. -/
def before (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.region Y = tl.float32
  pid = tl.program_id(0)
  a = pid - 1
  v = tl.load(X + a)
  tl.store(Y + pid, v)
}

/-- The same read under a mask that drops the lanes before the tensor. -/
def masked (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.region Y = tl.float32
  pid = tl.program_id(0)
  a = pid - 1
  v = tl.load(X + a, mask=a >= 0, other=0.0)
  tl.store(Y + pid, v)
}

abbrev a : Op .int [] := .ref .int [] "a"
abbrev kept : Op .bool [] := .ge .int .nil a (.constInt 0)

/-- The read takes its offset through the check. -/
theorem before_body (X Y : RegionName) : (before X Y).toAlgKernel.body =
    [ .assign .nat [] "pid" (.programId 0),
      .assign .int [] "a" (.intFit IntType.i32
        (.sub .int .nil (.castNatToInt (.ref .nat [] "pid")) (.castNatToInt (.constNat 1)))),
      .assign .real [] "v" (.load .real (.region X (Op.accessOffset a)) MaskOpt.none),
      .store .real [] (.region Y (.ref .nat [] "pid")) (.ref .real [] "v") MaskOpt.none ] := rfl

/-- Under a mask the check is limited to the lanes the mask keeps. -/
theorem masked_body (X Y : RegionName) : (masked X Y).toAlgKernel.body =
    [ .assign .nat [] "pid" (.programId 0),
      .assign .int [] "a" (.intFit IntType.i32
        (.sub .int .nil (.castNatToInt (.ref .nat [] "pid")) (.castNatToInt (.constNat 1)))),
      .assign .real [] "v" (.load .real (.region X (Op.maskedAccessOffset kept a))
        (MaskOpt.maskOther kept (.const 0.0))),
      .store .real [] (.region Y (.ref .nat [] "pid")) (.ref .real [] "v") MaskOpt.none ] := rfl

/-- An offset below zero on some lane: the checked offset has no value. -/
example (s : BlockState) (h : s.regs .int [] "a" = some (Tile.scalar (-1))) :
    evalOp (Op.accessOffset (ref .int "a")) s = none :=
  evalOp_accessOffset_neg (v := Tile.scalar (-1)) (i := PUnit.unit)
    (by simp [evalOp, h]) (by decide)

/-- So the load there has no value either. -/
example (X : RegionName) (s : BlockState) (h : s.regs .int [] "a" = some (Tile.scalar (-1))) :
    evalOp (Op.load .real (.region X (Op.accessOffset (ref .int "a"))) MaskOpt.none) s
      = none := by
  simp [evalOp, h]

/-- An offset that is not below zero is the address itself. -/
example (s : BlockState) (h : s.regs .int [] "a" = some (Tile.scalar 3)) :
    evalOp (Op.accessOffset (ref .int "a")) s = some (Tile.scalar 3) := by
  simp [evalOp, h]

/-- A lane the mask drops is not an access: its offset is not checked. -/
example (s : BlockState) (h : s.regs .int [] "a" = some (Tile.scalar (-1)))
    (hm : s.regs .bool [] "m" = some (Tile.scalar Bool.false)) :
    (evalOp (Op.maskedAccessOffset (ref .bool "m") (ref .int "a")) s).isSome = Bool.true := by
  simp [evalOp, h, hm]

/-- A lane the mask keeps is checked as before. -/
example (s : BlockState) (h : s.regs .int [] "a" = some (Tile.scalar (-1)))
    (hm : s.regs .bool [] "m" = some (Tile.scalar Bool.true)) :
    evalOp (Op.maskedAccessOffset (ref .bool "m") (ref .int "a")) s = none := by
  simp [evalOp, h, hm]

/-- The whole kernel: program 0 has no final state, as on the GPU, where it
reads before `X`. -/
example (X Y : RegionName) (s : BlockState) (hp : s.pids 0 = 0) :
    stepStmts (before X Y).toAlgKernel.body s = none := by
  simp [before_body, stepStmts, stepStmt, evalOp, hp, BlockState.setReg, Tile.bop,
    NumericDType.sub, IntCheck.fitAll, IntCheck.fit]

/-- With the mask, program 0 reads nothing and stores the `other` value. -/
example (X Y : RegionName) (s : BlockState) (hp : s.pids 0 = 0) :
    (stepStmts (masked X Y).toAlgKernel.body s).isSome = Bool.true := by
  simp [masked_body, stepStmts, stepStmt, evalOp, hp, BlockState.setReg, Tile.bop, Tile.cop, ComparableDType.ge,
    NumericDType.sub, IntCheck.fitAll, IntCheck.fit]

end VeriTile.Tests.NegativeOffsetAccess
