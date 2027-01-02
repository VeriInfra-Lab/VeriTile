import bench.examples.FloatDTypeAdd.Kernels
import bench.examples.VectorAdd.Proofs.Real
import VeriTile.Meta.StatementAudit

/-! Real execution, arithmetic and memory lemmas for FloatDTypeAdd.
The public IO contracts and mathematical formulas are in ../TritonCorrect.lean. -/

namespace VeriTile.Bench.Examples.FloatDTypeAddCorrect
open VeriTile.Bench.Examples.FloatDTypeAdd.Kernels
open VeriTile Triton
open scoped VeriTile.Triton.KernelIO₂

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

theorem real_projection (xReg yReg outReg : RegionName) (B : Nat) :
    (float_addKernel xReg yReg outReg B).eraseDType.toAlgorithm? =
      Except.ok (VectorAdd.Kernels.add_kernel xReg yReg outReg B).toAlgKernel := by
  simp [float_addKernel, VectorAdd.Kernels.add_kernel, ComputeKernel.eraseDType,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def]
  rfl

theorem optimized_projection (B : Nat) :
    (optimizedKernel B).eraseDType.toAlgorithm? =
      Except.ok (VectorAdd.Kernels.optimizedKernel B).toAlgKernel := by
  simp [optimizedKernel,float_add_commutedKernel, VectorAdd.Kernels.optimizedKernel,VectorAdd.Kernels.add_commuted_kernel, ComputeKernel.eraseDType,
    ComputeStmt.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, ComputeDType.eraseDType,
    Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType,
    Op.eraseDType, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def]
  rfl

end VeriTile.Bench.Examples.FloatDTypeAddCorrect
