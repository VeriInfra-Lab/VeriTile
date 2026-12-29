/-
VeriTile.Triton.Semantics.ConstantsFit

Triton 3.7.1 makes an integer constant of a kernel a tensor of an integer
type and rejects a constant that type does not hold. The expansion marks such
a constant with a `FitKind.undefined` check. `Kernel.ConstantsFit` collects
those checks over the syntax: every marked constant expression lies in its
type. An unmarked constant lies in the range Triton 3.7.1 accepts at its place,
as compiled there with constants at the edges:

* a stored value, `other=`, a pointer offset, `tl.to_tensor`, a `range` bound:
  from -2^63 to 2^64 - 1 (`Nonrepresentable integer` otherwise);
* the fill of `tl.full` with a signed dtype, and the shape and strides of a
  block pointer: int64;
* the offsets of a block pointer and of `tl.advance`: int32.

The expansion writes one larger constant itself: the modulus 2^64 of a uint64
result (`Op.WrapModulus`).

It says nothing about an integer the kernel computes from `pid`, an
index or memory; such an expression is not `Op.Closed`.
-/

import VeriTile.Triton.Semantics.ShapeValid

namespace VeriTile.Triton

/-- An integer computed from constants alone holds a value in `[lo, hi]`. -/
def Op.ClosedIn (lo hi : Int) : (dtype : TileDType) → Op dtype shape → Prop
  | .nat, e => e.Closed → ∀ v, evalOp e default = some v → ∀ i, (v.data i : Int) ≤ hi
  | .int, e => e.Closed → ∀ v, evalOp e default = some v → ∀ i, lo ≤ v.data i ∧ v.data i ≤ hi
  | _, _ => True

/-- An expression that is one integer constant, or is computed from constants
alone, holds a value in `[lo, hi]`. -/
def Op.ConstantIn (lo hi : Int) : Op dtype shape → Prop
  | .constNat n => (n : Int) ≤ hi
  | .constInt z => lo ≤ z ∧ z ≤ hi
  | .castNatToInt e => e.ConstantIn lo hi
  | e => Op.ClosedIn lo hi _ e

/-- The modulus of a uint64 result, a constant the expansion adds. -/
def Op.WrapModulus : Op dtype shape → Prop
  | .constNat n => n = 18446744073709551616
  | .full _ e => e.WrapModulus
  | .broadcast e _ => e.WrapModulus
  | _ => False

set_option maxHeartbeats 800000 in
/-- Every integer constant in the expression lies in the type Triton gives it. -/
def Op.ConstantsFit : Op dtype shape → Prop
  | .const _ => True
  | .constFloat _ _ => True
  | .constNat n => n ≤ 18446744073709551615
  | .constInt z => -9223372036854775808 ≤ z ∧ z ≤ 18446744073709551615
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
  | .full _ (.constInt z) => -9223372036854775808 ≤ z ∧ z ≤ 9223372036854775807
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
  | .sub _ _ (.add _ _ a m) b => (a.ConstantsFit ∧ (m.WrapModulus ∨ m.ConstantsFit)) ∧ b.ConstantsFit
  | .sub _ _ a b => (a.WrapModulus ∨ a.ConstantsFit) ∧ b.ConstantsFit
  | .mul _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .div _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .divRN _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .floorDiv _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .mod _ _ a b => a.ConstantsFit ∧ (b.WrapModulus ∨ b.ConstantsFit)
  | .bitAnd _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .bitOr _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .bitXor _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .shiftLeft _ a b => a.ConstantsFit ∧ b.ConstantsFit
  | .shiftIn _ _ _ a b => a.ConstantsFit ∧ b.ConstantsFit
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
  | .makeBlockPtr _ base parent _ strides offsets =>
      base ≤ 18446744073709551615 ∧ (∀ n ∈ parent, n ≤ 9223372036854775807) ∧
        (∀ n ∈ strides, n ≤ 9223372036854775807) ∧ ∀ n ∈ offsets, n ≤ 2147483647
  | .makeBlockPtrDyn _ base parent _ strides offsets =>
      base.ConstantsFit ∧ (∀ n ∈ parent, n ≤ 9223372036854775807) ∧
        (∀ n ∈ strides, n ≤ 9223372036854775807) ∧ ∀ n ∈ offsets, n ≤ 2147483647
  | .makeBlockPtrDynOffsets _ base parent _ strides offsets =>
      base.ConstantsFit ∧ (∀ n ∈ parent, n ≤ 9223372036854775807) ∧
        (∀ n ∈ strides, n ≤ 9223372036854775807) ∧
        ∀ off ∈ offsets, off.ConstantsFit ∧ off.ConstantIn (-2147483648) 2147483647
  | .makeBlockPtrDynMetadata _ base parent _ strides offsets =>
      base.ConstantsFit ∧ (∀ n ∈ parent, n ≤ 9223372036854775807) ∧
        (∀ stride ∈ strides, stride.ConstantsFit ∧
          stride.ConstantIn (-9223372036854775808) 9223372036854775807) ∧
        ∀ off ∈ offsets, off.ConstantsFit ∧ off.ConstantIn (-2147483648) 2147483647
  | .makeBlockPtrDynShape _ base parent _ strides offsets =>
      base.ConstantsFit ∧ (∀ extent ∈ parent, extent.ConstantsFit ∧
          extent.ConstantIn (-9223372036854775808) 9223372036854775807) ∧
        (∀ stride ∈ strides, stride.ConstantsFit ∧
          stride.ConstantIn (-9223372036854775808) 9223372036854775807) ∧
        ∀ off ∈ offsets, off.ConstantsFit ∧ off.ConstantIn (-2147483648) 2147483647
  | .advanceBlockPtr ptr deltas =>
      ptr.ConstantsFit ∧ ∀ d ∈ deltas, -2147483648 ≤ d ∧ d ≤ 2147483647
  | .advanceBlockPtrDyn ptr deltas =>
      ptr.ConstantsFit ∧ ∀ delta ∈ deltas,
        delta.ConstantsFit ∧ delta.ConstantIn (-2147483648) 2147483647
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
  | .atomicRMW _ _ _ mem input extraInput mask _ _ =>
      mem.ConstantsFit ∧ input.ConstantsFit ∧
      (match extraInput with
        | none => True
        | some extra => extra.ConstantsFit) ∧
      mask.ConstantsFit
  | .forLoop _ n body => n ≤ 18446744073709551615 ∧ ConstantsFitList body
  | .forRange _ start stop step body =>
      start ≤ 18446744073709551615 ∧ stop ≤ 18446744073709551615 ∧
        step ≤ 18446744073709551615 ∧ ConstantsFitList body
  | .forRangeDyn _ start stop step body =>
      start.ConstantsFit ∧ stop.ConstantsFit ∧ step.ConstantsFit ∧ ConstantsFitList body
  | .forRangeInt _ start stop step body =>
      start.ConstantsFit ∧ stop.ConstantsFit ∧ step.ConstantsFit ∧ ConstantsFitList body
  | .whileLoop cond body => cond.ConstantsFit ∧ ConstantsFitList body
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
  | .atomicRMW _ _ _ mem input extraInput mask _ _ =>
      mem.ConstantsFit ∧ input.ConstantsFit ∧
      (match extraInput with
        | none => True
        | some extra => extra.ConstantsFit) ∧
      mask.ConstantsFit
  | .effectMarker _ => True
  | .forLoop _ n body => n ≤ 18446744073709551615 ∧ ConstantsFitList body
  | .forRange _ start stop step body =>
      start ≤ 18446744073709551615 ∧ stop ≤ 18446744073709551615 ∧
        step ≤ 18446744073709551615 ∧ ConstantsFitList body
  | .forRangeDyn _ start stop step body =>
      start.ConstantsFit ∧ stop.ConstantsFit ∧ step.ConstantsFit ∧ ConstantsFitList body
  | .forRangeInt _ start stop step body =>
      start.ConstantsFit ∧ stop.ConstantsFit ∧ step.ConstantsFit ∧ ConstantsFitList body
  | .whileLoop cond body => cond.ConstantsFit ∧ ConstantsFitList body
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

simproc [simp] opConstantInStep (Op.ConstantIn _ _ _) := shapeStep ``Op.ConstantIn
simproc [simp] opWrapModulusStep (Op.WrapModulus _) := shapeStep ``Op.WrapModulus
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
