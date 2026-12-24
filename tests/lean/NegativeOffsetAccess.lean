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

/-! A pointer variable carries a signed offset: stepping below the tensor is a
value, and only an access through the pointer checks the address. -/

/-- The pointer steps one element below `X`; the read is one element above it. -/
def backAndForth (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.region Y = tl.float32
  p = X - 1
  v = tl.load(p + 1)
  tl.store(Y, v)
}

/-- The same pointer read where it points. -/
def belowTensor (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.region Y = tl.float32
  p = X - 1
  v = tl.load(p)
  tl.store(Y, v)
}

/-- A pointer two below `X`, read under a mask that keeps the lanes inside. -/
def maskedPointer (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.region Y = tl.float32
  i = tl.arange(0, 4)
  p = X - 2
  v = tl.load(p + i, mask=i >= 2, other=0.0)
  tl.store(Y + i, v)
}

/-- A pointer formed from a signed program offset. -/
def programPointer (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  tl.region Y = tl.float32
  pid = tl.program_id(0)
  p = X + (pid - 1)
  v = tl.load(p + 1)
  tl.store(Y + pid, v)
}

abbrev below (X : RegionName) (n : Nat) : Op .ptr [] :=
  .ptrAddInt .nil (.ptrBase X) (.sub .int .nil (.castNatToInt (.constNat 0)) (.constInt n))

/-- The pointer is formed with its signed offset; the read adds to it. -/
theorem backAndForth_body (X Y : RegionName) : (backAndForth X Y).toAlgKernel.body =
    [ .assign .ptr [] "p" (below X 1),
      .assign .real [] "v"
        (.load .real (.ptr (.ptrAdd .nil (.ref .ptr [] "p") (.constNat 1))) MaskOpt.none),
      .store .real [] (.region Y (.constNat 0)) (.ref .real [] "v") MaskOpt.none ] := rfl

theorem belowTensor_body (X Y : RegionName) : (belowTensor X Y).toAlgKernel.body =
    [ .assign .ptr [] "p" (below X 1),
      .assign .real [] "v" (.load .real (.ptr (.ref .ptr [] "p")) MaskOpt.none),
      .store .real [] (.region Y (.constNat 0)) (.ref .real [] "v") MaskOpt.none ] := rfl

/-- A pointer below its tensor is a value: the offset is the signed one. -/
example (X : RegionName) (s : BlockState) :
    evalOp (below X 1) s = some (Tile.scalar (X, (-1 : Int))) := by
  simp [evalOp, Tile.ptrAddInt, Tile.bop, NumericDType.sub]

/-- Adding back reaches the tensor: the read is the read of element 0. -/
example (X : RegionName) (s : BlockState)
    (h : s.regs .ptr [] "p" = some (Tile.scalar (X, (-1 : Int)))) :
    evalOp (Op.load .real (.ptr (.ptrAdd .nil (.ref .ptr [] "p") (.constNat 1))) MaskOpt.none) s
      = evalOp (Op.load .real (.region X (.constNat 0)) MaskOpt.none) s := by
  simp [evalOp, h, Tile.ptrAdd, Tile.ptrLanesValid_iff]

/-- Reading where the pointer points, below the tensor, has no value. -/
example (X : RegionName) (s : BlockState)
    (h : s.regs .ptr [] "p" = some (Tile.scalar (X, (-1 : Int)))) :
    evalOp (Op.load .real (.ptr (.ref .ptr [] "p")) MaskOpt.none) s = none := by
  simp [evalOp, h, Tile.ptrLanesValid_iff]

/-- The whole kernel runs: as on the GPU, it reads `X[0]`. -/
example (X Y : RegionName) (s : BlockState) :
    (stepStmts (backAndForth X Y).toAlgKernel.body s).isSome = Bool.true := by
  simp [backAndForth_body, stepStmts, stepStmt, evalOp, BlockState.setReg, Tile.bop,
    Tile.ptrAdd, Tile.ptrAddInt, Tile.ptrLanesValid_iff, NumericDType.sub]

/-- The kernel that reads below the tensor has no final state. -/
example (X Y : RegionName) (s : BlockState) :
    stepStmts (belowTensor X Y).toAlgKernel.body s = none := by
  simp [belowTensor_body, stepStmts, stepStmt, evalOp, BlockState.setReg, Tile.bop,
    Tile.ptrAddInt, Tile.ptrLanesValid_iff, NumericDType.sub]

abbrev lanes : Op .nat [4] := .ref .nat [4] "i"

theorem maskedPointer_body (X Y : RegionName) : (maskedPointer X Y).toAlgKernel.body =
    [ .assign .nat [4] "i" (.arange 4),
      .assign .ptr [] "p" (below X 2),
      .assign .real [4] "v"
        (.load .real (.ptr (.ptrAdd .scalarL (.ref .ptr [] "p") lanes))
          (MaskOpt.maskOther (.ge .nat .scalarR lanes (.constNat 2))
            ((Op.const 0.0).broadcast [4]))),
      .store .real [4] (.region Y lanes) (.ref .real [4] "v") MaskOpt.none ] := rfl

/-- Lanes 0 and 1 point below the tensor and are dropped by the mask; lanes 2
and 3 read `X[0]` and `X[1]`. The kernel runs, as on the GPU. -/
example (X Y : RegionName) (s : BlockState) :
    (stepStmts (maskedPointer X Y).toAlgKernel.body s).isSome = Bool.true := by
  have hl : ∀ a : Fin 4, 2 ≤ a.val → (0 : Int) ≤ -2 + ((a.val : Nat) : Int) := fun a h => by omega
  simp [maskedPointer_body, stepStmts, stepStmt, evalOp, BlockState.setReg, Tile.bop, Tile.cop,
    ComparableDType.ge, Tile.ptrAdd, Tile.ptrAddInt, Tile.ptrLanesValid_iff, NumericDType.sub, hl]

theorem programPointer_body (X Y : RegionName) : (programPointer X Y).toAlgKernel.body =
    [ .assign .nat [] "pid" (.programId 0),
      .assign .ptr [] "p" (.ptrAddInt .nil (.ptrBase X) (.intFit IntType.i32
        (.sub .int .nil (.castNatToInt (.ref .nat [] "pid")) (.castNatToInt (.constNat 1))))),
      .assign .real [] "v"
        (.load .real (.ptr (.ptrAdd .nil (.ref .ptr [] "p") (.constNat 1))) MaskOpt.none),
      .store .real [] (.region Y (.ref .nat [] "pid")) (.ref .real [] "v") MaskOpt.none ] := rfl

/-- Program 0 forms the pointer below `X` and reads `X[0]`: it runs. -/
example (X Y : RegionName) (s : BlockState) (hp : s.pids 0 = 0) :
    (stepStmts (programPointer X Y).toAlgKernel.body s).isSome = Bool.true := by
  simp [programPointer_body, stepStmts, stepStmt, evalOp, hp, BlockState.setReg, Tile.bop,
    Tile.ptrAdd, Tile.ptrAddInt, Tile.ptrLanesValid_iff, NumericDType.sub,
    IntCheck.fitAll, IntCheck.fit]

end VeriTile.Tests.NegativeOffsetAccess
