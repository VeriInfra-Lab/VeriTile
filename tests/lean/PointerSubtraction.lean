import VeriTile.Triton.DSL
import VeriTile.Triton.Semantics.Step
import VeriTile.Meta.StatementAudit

/-! Expression subtraction keeps pointer storage types and accumulates a
static region's signed offset before natural-address conversion. -/
namespace PointerSubtractionTests
open VeriTile.Triton
noncomputable section
set_option linter.unusedSimpArgs false

def naturalArithmetic (a b : Nat) : ComputeKernel := triton {
  x = a - b
}

def realArithmetic (a b : ℝ) : ComputeKernel := triton {
  x = a - b
}

/-- Ordinary subtraction must not be misclassified as a pointer operation. The
difference of two Python integers is a Python integer, which may be negative;
assigned, it is an int32 tensor. -/
theorem natural_subtraction (a b : Nat) :
    (naturalArithmetic a b).toAlgKernel.body =
      [.assign .int [] "x"
        (.intFit ⟨IntType.i32, FitKind.undefined⟩
          (.sub .int .nil (.castNatToInt (.constNat a)) (.castNatToInt (.constNat b))))] := rfl

/-- The difference of two Python floats is computed before the kernel exists. -/
theorem real_subtraction (a b : ℝ) :
    (realArithmetic a b).toAlgKernel.body = [.assign .real [] "x" (.const (a - b))] := rfl

def kernel (index data : Region .int) : ComputeKernel := triton (index : *i32, data : *i32) {
  i = (tl.load(index)).to(tl.int32)
  positive = tl.load(data + 13 - 2)
  negative = tl.load(data + 13 - i)
  recovered = tl.load(data + 2 - 5 + 7)
  offsets = tl.arange(0, 4)
  tile = tl.load(data + 13 + offsets - i)
  p = data + 13 + offsets
  # A pointer register keeps its region's element type through `-`.
  dynamic = tl.load(p - 2)
}

def initial : BlockState :=
  { mem := fun r o => MemCell.of .int (if r = "index" then -2 else (o : Int)),
    regs := fun _ _ _ => none, pids := fun _ => 0 }

def result : BlockState :=
  let s := initial.setReg "i" .int [] (Tile.scalar (-2))
  let s := s.setReg "positive" .int [] (Tile.scalar 11)
  let s := s.setReg "negative" .int [] (Tile.scalar 15)
  let s := s.setReg "recovered" .int [] (Tile.scalar 4)
  let s := s.setReg "offsets" .nat [4] (Tile.vec Fin.val)
  let s := s.setReg "tile" .int [4] (Tile.vec (fun i => (15 : Int) + (i.val : Int)))
  let s := s.setReg "p" .ptr [4] (Tile.vec (fun i => ("data",((13 + i.val : Nat) : Int))))
  s.setReg "dynamic" .int [4] (Tile.vec (fun i => (11 : Int) + (i.val : Int)))

set_option maxHeartbeats 3000000 in
theorem complete_execution :
    stepStmts (kernel ⟨"index"⟩ ⟨"data"⟩).toAlgKernel.body initial = some result := by
  have hnonneg : ∀ a : Fin 4, (0 : Int) ≤ 13 + ((a.val : Nat) : Int) + 2 := fun a => by omega
  have hsub : ∀ a : Fin 4, (2 : Int) ≤ 13 + ((a.val : Nat) : Int) := fun a => by omega
  have hmax : ∀ a : Fin 4, max ((13 : Int) + ((a.val : Nat) : Int) - 2) 0 = 11 + a.val :=
    fun a => by omega
  simp [hnonneg, hsub, hmax, kernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeKernel.surfaceBody,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    stepStmts, stepStmt, evalOp.eq_def, bind, Option.bind, Except.bind, initial, result,
    BlockState.readMemValue, BlockState.readMemTyped, MemCell.readAs, MemCell.of,
    NumericDType.add, NumericDType.sub, NumericDType.mul, Tile.bop, Tile.scalar, Tile.vec,
    Tile.ptrLanesValid_iff, Region.cast, -Tile.scalar_eta]
  congr 2
  · congr 1
    apply Tile.ext
    intro i
    change max ((13 : Int) + i.1.val + 2) 0 = 15 + i.1.val
    omega
  · simp [Tile.ptrAdd, Broadcast.leftIndex, Broadcast.rightIndex]
  · funext i
    omega

/-- `p += e` is `p = p + (e)`, also for a negative number. -/
def added (index : RegionName) (n : Nat) : ComputeKernel := triton (index : *i32) {
  p = index + 8
  p += -1
  p += 3 - 5
  p += n
  p += tl.arange(0, 4)
  tl.store(p, 1)
}

example (index : RegionName) (n : Nat) : (added index n).surfaceBody = (triton (index : *i32) {
  p = index + 8
  p = p + (-1)
  p = p + (3 - 5)
  p = p + (n)
  p = p + (tl.arange(0, 4))
  tl.store(p, 1)
}).surfaceBody := rfl

#guard_msgs (drop info) in
#auditModuleAxioms
end
end PointerSubtractionTests
