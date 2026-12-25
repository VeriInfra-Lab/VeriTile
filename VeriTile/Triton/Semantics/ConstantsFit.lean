/-
VeriTile.Triton.Semantics.ConstantsFit

Triton 3.7.1 makes an integer constant of a kernel a tensor of an integer
type and rejects a constant that type does not hold. The expansion marks such
a constant with a `FitKind.undefined` check. `Kernel.ConstantsFit` collects
those checks over the syntax: every marked constant expression lies in its
type. It says nothing about an integer the kernel computes from `pid`, an
index or memory; such an expression is not `Op.Closed`.
-/

import VeriTile.Triton.Semantics.ShapeValid

namespace VeriTile.Triton

set_option maxHeartbeats 800000 in
/-- Every integer constant in the expression lies in the type Triton gives it. -/
def Op.ConstantsFit : Op dtype shape → Prop
  | .const _ => True
  | .constFloat _ _ => True
  | .constNat _ => True
  | .constInt _ => True
  | .constBool _ => True
  | .negInf => True
  | .programId _ => True
  | .numPrograms _ => True
  | .ref _ _ _ => True
  | .arange _ => True
  | .philox4x32 _ _ _ seed c0 c1 c2 c3 =>
      seed.ConstantsFit ∧ c0.ConstantsFit ∧ c1.ConstantsFit ∧ c2.ConstantsFit ∧ c3.ConstantsFit
  | .uniform32 word => word.ConstantsFit
  | .rand _ seed offsets => seed.ConstantsFit ∧ offsets.ConstantsFit
  | .randTensor _ seed offsets => seed.ConstantsFit ∧ offsets.ConstantsFit
  | .broadcast e _ => e.ConstantsFit
  | .full _ e => e.ConstantsFit
  | .withPrecision _ _ e => e.ConstantsFit
  | .castFloat _ _ e => e.ConstantsFit
  | .castFloatTowardZero _ _ e => e.ConstantsFit
  | .castNatToInt e => e.ConstantsFit
  | .negFloat _ e => e.ConstantsFit
  | .absFloat _ e => e.ConstantsFit
  | .floatToInt _ _ _ e => e.ConstantsFit
  | .floatToNat _ _ _ e => e.ConstantsFit
  | .castIntToNat e => e.ConstantsFit
  | .castRealToInt8 e => e.ConstantsFit
  | .decodeFloat8E5 _ e => e.ConstantsFit
  | .add _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .sub _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .mul _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .div _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .divRN _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .floorDiv _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .mod _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .bitAnd _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .bitOr _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .bitXor _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .shiftLeft _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .shiftRight _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .exp a => a.ConstantsFit
  | .libdeviceExp a => a.ConstantsFit
  | .libdeviceLog a => a.ConstantsFit
  | .libdeviceExpm1 a => a.ConstantsFit
  | .libdeviceTanh a => a.ConstantsFit
  | .libdeviceLog1p a => a.ConstantsFit
  | .exp2 a => a.ConstantsFit
  | .log a => a.ConstantsFit
  | .log2 a => a.ConstantsFit
  | .sigmoid a => a.ConstantsFit
  | .sqrt a => a.ConstantsFit
  | .sqrtRN a => a.ConstantsFit
  | .rsqrt a => a.ConstantsFit
  | .libdeviceRsqrt a => a.ConstantsFit
  | .tanh a => a.ConstantsFit
  | .sin a => a.ConstantsFit
  | .cos a => a.ConstantsFit
  | .tan a => a.ConstantsFit
  | .atan a => a.ConstantsFit
  | .cosh a => a.ConstantsFit
  | .sinh a => a.ConstantsFit
  | .erf a => a.ConstantsFit
  | .minPosInf a => a.ConstantsFit
  | .lt _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .le _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .eq _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .gt _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .ge _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .ne _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .boolAnd _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .boolOr _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .boolNot a => a.ConstantsFit
  | .max2 _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .maximumFloat _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .minimumFloat _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .pow _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .libdevicePowi _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .where c a b => c.ConstantsFit ∧ a.ConstantsFit ∧ b.ConstantsFit
  | .ite c a b => c.ConstantsFit ∧ a.ConstantsFit ∧ b.ConstantsFit
  | .natRequire c a => c.ConstantsFit ∧ a.ConstantsFit
  | .intRequire c a => c.ConstantsFit ∧ a.ConstantsFit
  | .natFit c a => a.ConstantsFit ∧
      (c.kind = .undefined → a.Closed → ∀ v, evalOp a default = some v → ∀ i, (v.data i : Int) ≤ c.ty.hi)
  | .intFit c a => a.ConstantsFit ∧
      (c.kind = .undefined → a.Closed → ∀ v, evalOp a default = some v → ∀ i, c.ty.lo ≤ v.data i ∧ v.data i ≤ c.ty.hi)
  | .reduceMin _ _ a => a.ConstantsFit
  | .reduceMax _ _ a => a.ConstantsFit
  | .reduceMaxNat _ _ a => a.ConstantsFit
  | .reduceMaxInt _ _ a => a.ConstantsFit
  | .reduceSumInt _ _ a => a.ConstantsFit
  | .reduceSum _ _ a => a.ConstantsFit
  | .reduceSumBool _ _ a => a.ConstantsFit
  | .reduceBitNat _ _ _ a => a.ConstantsFit
  | .reduceSumTyped _ _ _ a => a.ConstantsFit
  | .reduceMaxTyped _ _ _ a => a.ConstantsFit
  | .scan _ _ _ a => a.ConstantsFit
  | .scanInt _ _ _ a => a.ConstantsFit
  | .argMax _ a => a.ConstantsFit
  | .argMaxInt _ a => a.ConstantsFit
  | .argMaxTyped _ _ a _ => a.ConstantsFit
  | .indexedMaxValue _ _ a => a.ConstantsFit
  | .argMin _ a => a.ConstantsFit
  | .sort _ a => a.ConstantsFit
  | .bitonicMerge _ _ a => a.ConstantsFit
  | .sortInt _ a => a.ConstantsFit
  | .bitonicMergeInt _ _ a => a.ConstantsFit
  | .dot a b _ => a.ConstantsFit ∧ b.ConstantsFit
  | .dotAcc _ _ _ a b acc _ => a.ConstantsFit ∧ b.ConstantsFit ∧ acc.ConstantsFit
  | .dotTyped _ _ _ a b _ => a.ConstantsFit ∧ b.ConstantsFit
  | .dotInt a b _ => a.ConstantsFit ∧ b.ConstantsFit
  | .transpose a => a.ConstantsFit
  | .reshape _ a => a.ConstantsFit
  | .remap _ _ a => a.ConstantsFit
  | .join a b => a.ConstantsFit ∧ b.ConstantsFit
  | .gather _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .split _ a => a.ConstantsFit
  | .expandDim _ a => a.ConstantsFit
  | .ptrBase _ => True
  | .ptrAdd _ ptr off => ptr.ConstantsFit ∧ off.ConstantsFit
  | .ptrAddInt _ ptr off => ptr.ConstantsFit ∧ off.ConstantsFit
  | .ptrSub _ ptr off => ptr.ConstantsFit ∧ off.ConstantsFit
  | .makeBlockPtr _ _ _ _ _ _ => True
  | .makeBlockPtrDyn _ base _ _ _ _ => base.ConstantsFit
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets =>
      base.ConstantsFit ∧ ∀ off ∈ offsets, off.ConstantsFit
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets =>
      base.ConstantsFit ∧ (∀ stride ∈ strides,stride.ConstantsFit) ∧
        ∀ off ∈ offsets,off.ConstantsFit
  | .advanceBlockPtr ptr _ => ptr.ConstantsFit
  | .advanceBlockPtrDyn ptr deltas =>
      ptr.ConstantsFit ∧ ∀ delta ∈ deltas, delta.ConstantsFit
  | .load _ mem mask _ =>
      (match mem with
        | .region _ off => off.ConstantsFit
        | .ptr ptr => ptr.ConstantsFit
        | .blockPtr ptr _ => ptr.ConstantsFit) ∧
      (match mask with
        | .none => True
        | .mask m => m.ConstantsFit
        | .maskOther m other => m.ConstantsFit ∧ other.ConstantsFit)
  | .natToReal a => a.ConstantsFit
  | .intToReal a => a.ConstantsFit

/-- The same for the operands of a memory access. -/
def MemAccess.ConstantsFit {dtype : TileDType} : MemAccess dtype shape → Prop
  | .region _ off => off.ConstantsFit
  | .ptr p => p.ConstantsFit
  | .blockPtr p _ => p.ConstantsFit

/-- The same for a mask. -/
def MaskOpt.ConstantsFit : MaskOpt dtype shape → Prop
  | .none => True
  | .mask m => m.ConstantsFit
  | .maskOther m other => m.ConstantsFit ∧ other.ConstantsFit

namespace Stmt

mutual

/-- The same for a statement. -/
def ConstantsFit : Stmt → Prop
  | .assign _ _ _ e => e.ConstantsFit
  | .store _ _ mem value mask =>
      mem.ConstantsFit ∧ value.ConstantsFit ∧ mask.ConstantsFit
  | .atomicAdd _ _ mem value mask _ =>
      mem.ConstantsFit ∧ value.ConstantsFit ∧ mask.ConstantsFit
  | .atomicRMW _ _ _ mem input extraInput mask _ =>
      mem.ConstantsFit ∧ input.ConstantsFit ∧
      (match extraInput with
        | none => True
        | some extra => extra.ConstantsFit) ∧
      mask.ConstantsFit
  | .forLoop _ _ body => ConstantsFitList body
  | .forRange _ _ _ _ body => ConstantsFitList body
  | .forRangeDyn _ start stop step body =>
      start.ConstantsFit ∧ stop.ConstantsFit ∧ step.ConstantsFit ∧ ConstantsFitList body
  | .forRangeInt _ start stop step body =>
      start.ConstantsFit ∧ stop.ConstantsFit ∧ step.ConstantsFit ∧ ConstantsFitList body
  | .ifThen cond body => cond.ConstantsFit ∧ (cond.Selects true → ConstantsFitList body)
  | .ifThenElse cond thenBody elseBody =>
      cond.ConstantsFit ∧ (cond.Selects true → ConstantsFitList thenBody) ∧
        (cond.Selects false → ConstantsFitList elseBody)

/-- The same for a list of statements. -/
def ConstantsFitList : List Stmt → Prop
  | [] => True
  | st :: rest => st.ConstantsFit ∧ ConstantsFitList rest

end

end Stmt

/-- Every integer constant of the kernel lies in the type Triton gives it. -/
def Kernel.ConstantsFit (k : Kernel) : Prop := Stmt.ConstantsFitList k.body

/-! ### Kernels that keep their compute precision -/

/-- The same for an expression with a compute precision. -/
def ComputeOp.ConstantsFit {dtype : ComputeDType} {shape : TileShape} :
    ComputeOp dtype shape → Prop
  | .alg _ e => e.ConstantsFit
  | .const _ => True
  | .full _ e => e.ConstantsFit
  | .load _ mem mask _ => mem.ConstantsFit ∧ mask.ConstantsFit
  | .bitcast _ _ _ e => e.ConstantsFit

/-- The same for a right-hand side. -/
def ComputeExpr.ConstantsFit {dtype : AlgDType} {shape : TileShape} :
    ComputeExpr dtype shape → Prop
  | .alg e => e.ConstantsFit
  | .compute e => e.ConstantsFit
  | .opaque _ => True
  | .llrint e => e.ConstantsFit
  | .isFinite _ e => e.ConstantsFit
  | .fma _ _ _ a b c => a.ConstantsFit ∧ b.ConstantsFit ∧ c.ConstantsFit
  | .fmaTyped _ _ _ a b c => a.ConstantsFit ∧ b.ConstantsFit ∧ c.ConstantsFit

namespace ComputeStmt

mutual

/-- The same for a statement. -/
def ConstantsFit : ComputeStmt → Prop
  | .alg st => st.ConstantsFit
  | .assign _ _ _ e => e.ConstantsFit
  | .store _ _ mem value mask =>
      mem.ConstantsFit ∧ value.ConstantsFit ∧ mask.ConstantsFit
  | .atomicAdd _ _ mem value mask _ =>
      mem.ConstantsFit ∧ value.ConstantsFit ∧ mask.ConstantsFit
  | .atomicRMW _ _ _ mem input extraInput mask _ =>
      mem.ConstantsFit ∧ input.ConstantsFit ∧
      (match extraInput with
        | none => True
        | some extra => extra.ConstantsFit) ∧
      mask.ConstantsFit
  | .effectMarker _ => True
  | .forLoop _ _ body => ConstantsFitList body
  | .forRange _ _ _ _ body => ConstantsFitList body
  | .forRangeDyn _ start stop step body =>
      start.ConstantsFit ∧ stop.ConstantsFit ∧ step.ConstantsFit ∧ ConstantsFitList body
  | .forRangeInt _ start stop step body =>
      start.ConstantsFit ∧ stop.ConstantsFit ∧ step.ConstantsFit ∧ ConstantsFitList body
  | .ifThen cond body => cond.ConstantsFit ∧ (cond.Selects true → ConstantsFitList body)
  | .ifThenElse cond thenBody elseBody =>
      cond.ConstantsFit ∧ (cond.Selects true → ConstantsFitList thenBody) ∧
        (cond.Selects false → ConstantsFitList elseBody)

/-- The same for a list of statements. -/
def ConstantsFitList : List ComputeStmt → Prop
  | [] => True
  | st :: rest => st.ConstantsFit ∧ ConstantsFitList rest

end

end ComputeStmt

/-- Every integer constant of the kernel lies in the type Triton gives it. -/
def ComputeKernel.ConstantsFit (k : ComputeKernel) : Prop :=
  ComputeStmt.ConstantsFitList k.surfaceBody

/-- Triton 3.7.1 compiles the kernel: its shapes are valid and its integer
constants lie in their types. -/
structure ComputeKernel.StandardSizes (k : ComputeKernel) : Prop where
  shapes : k.ShapesValid
  constants : k.ConstantsFit

/-! `simp` unfolds the scan on a concrete kernel, as it does for the shapes. -/

simproc [simp] opConstantsFitStep (Op.ConstantsFit _) := shapeStep ``Op.ConstantsFit
simproc [simp] memAccessConstantsFitStep (MemAccess.ConstantsFit _) := shapeStep ``MemAccess.ConstantsFit
simproc [simp] maskOptConstantsFitStep (MaskOpt.ConstantsFit _) := shapeStep ``MaskOpt.ConstantsFit
simproc [simp] stmtConstantsFitStep (Stmt.ConstantsFit _) := shapeStep ``Stmt.ConstantsFit
simproc [simp] stmtConstantsFitListStep (Stmt.ConstantsFitList _) := shapeStep ``Stmt.ConstantsFitList
simproc [simp] kernelConstantsFitStep (Kernel.ConstantsFit _) := shapeStep ``Kernel.ConstantsFit
simproc [simp] computeOpConstantsFitStep (ComputeOp.ConstantsFit _) := shapeStep ``ComputeOp.ConstantsFit
simproc [simp] computeExprConstantsFitStep (ComputeExpr.ConstantsFit _) := shapeStep ``ComputeExpr.ConstantsFit
simproc [simp] computeStmtConstantsFitStep (ComputeStmt.ConstantsFit _) := shapeStep ``ComputeStmt.ConstantsFit
simproc [simp] computeStmtConstantsFitListStep (ComputeStmt.ConstantsFitList _) :=
  shapeStep ``ComputeStmt.ConstantsFitList
simproc [simp] computeKernelConstantsFitStep (ComputeKernel.ConstantsFit _) :=
  shapeStep ``ComputeKernel.ConstantsFit

end VeriTile.Triton
