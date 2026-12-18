import VeriTile.Triton
import VeriTile.Meta.StatementAudit
namespace VeriTile.Tests.IntegerWhereCondition
open VeriTile.Triton
noncomputable section

def choose (value : Int) : ComputeKernel := triton {
  result = tl.where($((value : Int)), 7.0, -3.0)
}

def initial : BlockState where
  mem := fun _ _ => .real 0
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun _ _ => 0

/-- Integer conditions use nonzero truthiness: negative and even positive
values are true, rather than testing a truncated low bit. Two Python float
branches build an fp32 tensor, as in Triton. -/
theorem evaluates (value : Int) :
    ∃ v, exec (choose value).toAlgKernel initial=some v ∧
      v.regs .fp32 [] "result"=some (Tile.scalar (FloatDType.fp32.ofReal (if value≠0 then (7 : ℝ) else -3))) := by
  refine ⟨?_,?_,?_⟩
  · exact initial.setReg "result" .fp32 [] (Tile.scalar (FloatDType.fp32.ofReal (if value≠0 then (7 : ℝ) else -3)))
  · by_cases h : value=0
    all_goals simp only [choose,ComputeKernel.toAlgKernel,ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?,ComputeStmt.toAlgorithm?,ComputeExpr.toAlgorithm?,
      Except.bind,bind,exec,shapes,stepStmts,stepStmt,evalOp.eq_def,Tile.select,Tile.cop,Tile.scalar,
      ComparableDType.ne,Tile.bop,NumericDType.sub,Option.bind,Broadcast.leftIndex,Broadcast.rightIndex]
    all_goals norm_num [h]
  · simp [BlockState.setReg_same]

def chooseNat (value : Nat) : ComputeKernel := triton {
  result = tl.where($((value : Nat)), 7.0, -3.0)
}

def initialNatNat : BlockState where
  mem := fun _ _ => .real 0
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun _ _ => 0

/-- Natural-number conditions likewise test nonzero. -/
theorem evaluatesNat (value : Nat) :
    ∃ v, exec (chooseNat value).toAlgKernel initialNat=some v ∧
      v.regs .fp32 [] "result"=some (Tile.scalar (FloatDType.fp32.ofReal (if value≠0 then (7 : ℝ) else -3))) := by
  refine ⟨?_,?_,?_⟩
  · exact initialNat.setReg "result" .fp32 [] (Tile.scalar (FloatDType.fp32.ofReal (if value≠0 then (7 : ℝ) else -3)))
  · by_cases h : value=0
    all_goals simp only [chooseNat,ComputeKernel.toAlgKernel,ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?,ComputeStmt.toAlgorithm?,ComputeExpr.toAlgorithm?,
      Except.bind,bind,exec,shapes,stepStmts,stepStmt,evalOp.eq_def,Tile.select,Tile.cop,Tile.scalar,
      ComparableDType.ne,Tile.bop,NumericDType.sub,Option.bind,Broadcast.leftIndex,Broadcast.rightIndex]
    all_goals norm_num [h]
  · simp [BlockState.setReg_same]

/-- error: tl.where: a floating condition is not supported (Triton treats NaN as true); compare it explicitly, e.g. x != 0 -/
#guard_msgs in
def floatingCondition (C X : RegionName) : ComputeKernel := triton {
  tl.region C = tl.float32, X = tl.float32
  c = tl.load(C)
  x = tl.load(X)
  y = tl.where(c, x, 0.0)
}

#guard_msgs (drop info) in
#auditModuleAxioms
end
end VeriTile.Tests.IntegerWhereCondition
