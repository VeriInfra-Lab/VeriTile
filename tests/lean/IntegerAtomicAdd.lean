import VeriTile.Triton.DSL
import VeriTile.Triton.Float.IntSimulation

/-! Triton 3.7.1 lowers `tl.atomic_add` to `tt.atomic_rmw`, a hardware add on
the element type of the pointer. It inserts no overflow check for it, even with
`debug=True`, so an integer sum always keeps its low bits. The lowering records
that element type on the statement; `exec` and the exact mode ignore it, and
the machine modes `triton R` and `tritonDebug R` wrap the sum while the strict
mode has no value for a sum outside the type. -/
namespace VeriTile.Tests.IntegerAtomicAdd
open VeriTile.Triton

/-- The widths the atomic additions of a statement list record. -/
def atomicWidths : List ComputeStmt → List (Option IntCheck)
  | .atomicAdd _ _ _ _ _ w :: rest => w :: atomicWidths rest
  | _ :: rest => atomicWidths rest
  | [] => []

def int32Counter (C : RegionName) : ComputeKernel := triton {
  tl.region C = tl.int32
  tl.atomic_add(C + 0, 1)
}

def int64Counter (C : RegionName) : ComputeKernel := triton {
  tl.region C = tl.int64
  tl.atomic_add(C + 0, 1)
}

def uint32Counter (C : RegionName) : ComputeKernel := triton {
  tl.region C = tl.uint32
  tl.atomic_add(C + 0, 1)
}

def floatCounter (C : RegionName) : ComputeKernel := triton {
  tl.atomic_add(C + 0, 1.0)
}

example : atomicWidths (int32Counter "C").surfaceBody = [some ⟨IntType.i32, FitKind.wraps⟩] := rfl
example : atomicWidths (int64Counter "C").surfaceBody = [some ⟨IntType.i64, FitKind.wraps⟩] := rfl
example : atomicWidths (uint32Counter "C").surfaceBody =
    [some ⟨⟨Bool.false, 32⟩, FitKind.wraps⟩] := rfl
/-- A floating sum records no width. -/
example : atomicWidths (floatCounter "C").surfaceBody = [none] := rfl

/-- One lane adding 1 to an int32 cell. -/
def bump (C : RegionName) : Stmt :=
  .atomicAdd NumericDType.int [] (.region C (.constNat 0)) (.constInt 1) .none
    (some ⟨IntType.i32, FitKind.wraps⟩)

/-- A state whose cell 0 of `C` holds the largest int32. -/
def full (C : RegionName) (s : BlockState) : BlockState :=
  s.writeMemTyped .int C 0 2147483647

variable (R : RoundingModel) (C : RegionName) (s : BlockState)

/-- Without `debug=True` the sum wraps to -2^31. -/
example : stepStmtR (triton R) (bump C) (full C s) =
    some ((full C s).writeMemTyped .int C 0 (-2147483648)) := by
  simp [bump, full, stepStmtR, IntCheck.fit, IntType.wrap_def,
    MachineModel.triton, evalOpR, BlockState.writeMemTypedR, TileShape.allIndices,
    NumericDType.add, Region.cast]

/-- With `debug=True` it wraps too: the atomic is not checked. -/
example : stepStmtR (MachineModel.tritonDebug R) (bump C) (full C s) =
    some ((full C s).writeMemTyped .int C 0 (-2147483648)) := by
  simp [bump, full, stepStmtR, IntCheck.fit, IntType.wrap_def,
    MachineModel.tritonDebug, evalOpR, BlockState.writeMemTypedR, TileShape.allIndices,
    NumericDType.add, Region.cast]

/-- The strict mode has no value for it. -/
example : stepStmtR (MachineModel.strict R) (bump C) (full C s) = none := by
  simp [bump, full, stepStmtR, IntCheck.fit,
    MachineModel.strict, evalOpR, BlockState.writeMemTypedR, TileShape.allIndices,
    NumericDType.add, Region.cast]

/-- The exact reading, which `exec` is, keeps the mathematical sum. -/
example : stepStmtR (R : MachineModel) (bump C) (full C s) =
    some ((full C s).writeMemTyped .int C 0 2147483648) := by
  simp [bump, full, stepStmtR, evalOpR, BlockState.writeMemTypedR, TileShape.allIndices,
    NumericDType.add, Region.cast]

/-- A sum that fits has the same value in every mode. -/
example (md : IntMode) : stepStmtR ⟨R, md⟩ (bump C) (s.writeMemTyped .int C 0 1) =
    some ((s.writeMemTyped .int C 0 1).writeMemTyped .int C 0 2) :=
  stepStmtR_of_strict R md _ _ _ (by
    simp [bump, stepStmtR, IntCheck.fit,
      MachineModel.strict, evalOpR, BlockState.writeMemTypedR, TileShape.allIndices,
      NumericDType.add, Region.cast])

end VeriTile.Tests.IntegerAtomicAdd
