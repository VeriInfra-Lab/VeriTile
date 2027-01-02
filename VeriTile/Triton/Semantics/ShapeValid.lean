/-
VeriTile.Triton.Semantics.ShapeValid

Triton 3.7.1 compiles a kernel only when every tensor in it has a valid
shape: each dimension a power of 2 (`arange's range must be a power of 2`,
`Shape element i must be a power of 2`) and at most 2^20 elements (`numel
exceeds triton maximum tensor numel (1048576)`). The check is at compile time,
over the whole function: an `if` on a runtime value has both arms compiled,
while an arm whose condition is a constexpr that is false is not compiled.

`Kernel.ShapesValid` and `ComputeKernel.ShapesValid` state this over the
syntax; every execution of a kernel requires it, so a kernel with an invalid
shape has no execution, as in Triton it has no compiled program.
-/

import VeriTile.Triton.Semantics.EvalOp
import VeriTile.Triton.Semantics.Scalar
import VeriTile.Triton.Semantics.ShapeSimps

universe u

namespace VeriTile.Triton

/-- A shape Triton 3.7.1 accepts for a tensor: every dimension a power of 2
and at most 2^20 elements. The scalar shape `[]` is valid. -/
def TileShape.TritonValid (s : TileShape) : Prop :=
  (∀ n ∈ s, n.isPowerOfTwo) ∧ s.foldr (· * ·) 1 ≤ 1048576

instance (s : TileShape) : Decidable (TileShape.TritonValid s) :=
  inferInstanceAs (Decidable ((∀ n ∈ s, n.isPowerOfTwo) ∧ s.foldr (· * ·) 1 ≤ 1048576))

@[simp] theorem TileShape.tritonValid_nil : TileShape.TritonValid [] := by
  decide

/-- An expression built from constants only: the form of a constexpr
condition. It reads no register, memory or program index, so it has the
same value in every state. -/
def Op.Closed : Op dtype shape → Prop
  | .const _ => True
  | .constFloat _ _ => True
  | .constNat _ => True
  | .constInt _ => True
  | .constBool _ => True
  | .negInf => False
  | .programId _ => False
  | .numPrograms _ => False
  | .ref _ _ _ => False
  | .arange _ => False
  | .philox4x32 _ _ _ _ _ _ _ _ => False
  | .uniform32 _ => False
  | .rand _ _ _ => False
  | .randTensor _ _ _ => False
  | .broadcast _ _ => False
  | .full _ _ => False
  | .withPrecision _ _ _ => False
  | .castFloat _ _ _ => False
  | .castFloatTowardZero _ _ _ => False
  | .negFloat _ _ => False
  | .absFloat _ _ => False
  | .floatToInt _ _ _ _ => False
  | .floatToNat _ _ _ _ => False
  | .castNatToInt a => a.Closed
  | .castIntToNat a => a.Closed
  | .castRealToInt8 _ => False
  | .decodeFloat8E5 _ _ => False
  | .add _ _ a b => a.Closed ∧ b.Closed
  | .sub _ _ a b => a.Closed ∧ b.Closed
  | .mul _ _ a b => a.Closed ∧ b.Closed
  | .div _ _ _ _ => False
  | .divRN _ _ _ => False
  | .floorDiv _ _ a b => a.Closed ∧ b.Closed
  | .mod _ _ a b => a.Closed ∧ b.Closed
  | .bitAnd _ _ _ => False
  | .bitOr _ _ _ => False
  | .bitXor _ _ _ => False
  | .shiftLeft _ _ _ => False
  | .shiftIn _ _ _ _ _ => False
  | .shiftRight _ _ _ => False
  | .exp _ => False
  | .libdeviceExp _ => False
  | .libdeviceLog _ => False
  | .libdeviceExpm1 _ => False
  | .libdeviceTanh _ => False
  | .libdeviceLog1p _ => False
  | .exp2 _ => False
  | .log _ => False
  | .log2 _ => False
  | .sigmoid _ => False
  | .sqrt _ => False
  | .sqrtRN _ => False
  | .rsqrt _ => False
  | .libdeviceRsqrt _ => False
  | .tanh _ => False
  | .sin _ => False
  | .cos _ => False
  | .tan _ => False
  | .atan _ => False
  | .cosh _ => False
  | .sinh _ => False
  | .erf _ => False
  | .minPosInf _ => False
  | .lt _ _ a b => a.Closed ∧ b.Closed
  | .le _ _ a b => a.Closed ∧ b.Closed
  | .eq _ _ a b => a.Closed ∧ b.Closed
  | .gt _ _ a b => a.Closed ∧ b.Closed
  | .ge _ _ a b => a.Closed ∧ b.Closed
  | .ne _ _ a b => a.Closed ∧ b.Closed
  | .boolAnd _ a b => a.Closed ∧ b.Closed
  | .boolOr _ a b => a.Closed ∧ b.Closed
  | .boolNot a => a.Closed
  | .max2 _ _ _ => False
  | .maximumFloat _ _ _ _ => False
  | .minimumFloat _ _ _ _ => False
  | .pow _ _ _ => False
  | .libdevicePowi _ _ _ => False
  | .where _ _ _ => False
  | .ite _ _ _ => False
  | .natRequire _ _ => False
  | .intRequire _ _ => False
  | .natFit _ a => a.Closed
  | .intFit _ a => a.Closed
  | .reduceMin _ _ _ => False
  | .reduceMax _ _ _ => False
  | .reduceMaxNat _ _ _ => False
  | .reduceMaxInt _ _ _ => False
  | .reduceSumInt _ _ _ => False
  | .reduceSum _ _ _ => False
  | .reduceSumBool _ _ _ => False
  | .reduceBitNat _ _ _ _ => False
  | .reduceSumTyped _ _ _ _ => False
  | .reduceMaxTyped _ _ _ _ => False
  | .scan _ _ _ _ => False
  | .scanInt _ _ _ _ => False
  | .argMax _ _ => False
  | .argMaxInt _ _ => False
  | .argMaxTyped _ _ _ _ => False
  | .indexedMaxValue _ _ _ => False
  | .argMin _ _ => False
  | .sort _ _ => False
  | .bitonicMerge _ _ _ => False
  | .sortInt _ _ => False
  | .bitonicMergeInt _ _ _ => False
  | .dot (options := _) _ _ => False
  | .dotTyped _ _ _ _ _ _ => False
  | .dotAcc _ _ _ _ _ _ _ => False
  | .dotInt (options := _) _ _ => False
  | .transpose _ => False
  | .reshape _ _ => False
  | .remap _ _ _ => False
  | .join _ _ => False
  | .gather _ _ _ _ => False
  | .split _ _ => False
  | .expandDim _ _ => False
  | .ptrBase _ => False
  | .ptrAdd _ _ _ => False
  | .ptrAddInt _ _ _ => False
  | .ptrSub _ _ _ => False
  | .makeBlockPtr _ _ _ _ _ _ => False
  | .makeBlockPtrDyn _ _ _ _ _ _ => False
  | .makeBlockPtrDynOffsets _ _ _ _ _ _ => False
  | .makeBlockPtrDynMetadata _ _ _ _ _ _ => False
  | .makeBlockPtrDynShape _ _ _ _ _ _ => False
  | .advanceBlockPtr _ _ => False
  | .advanceBlockPtrDyn _ _ => False
  | .load _ _ _ _ => False
  | .natToReal _ => False
  | .intToReal _ => False

/-- The arm of an `if` that `b` selects is compiled. Triton compiles both arms
of an `if` on a runtime value; for a constexpr condition it compiles only the
arm the condition selects. -/
def Op.Selects (c : Op .bool []) (b : Bool) : Prop :=
  ¬ c.Closed ∨ ∃ v, evalOp c default = some v ∧ v.data PUnit.unit = b

/-- The shape an expression has, read from its type. -/
@[reducible] def Op.shapeOf {dtype : TileDType} {shape : TileShape} (_ : Op dtype shape) : TileShape :=
  shape

@[reducible] def ComputeOp.shapeOf {dtype : ComputeDType} {shape : TileShape}
    (_ : ComputeOp dtype shape) : TileShape :=
  shape

@[reducible] def ComputeExpr.shapeOf {dtype : AlgDType} {shape : TileShape}
    (_ : ComputeExpr dtype shape) : TileShape :=
  shape

set_option maxHeartbeats 800000 in
/-- Every subexpression of `e` has a valid shape. The shape of `e` itself is
checked where `e` is used. -/
def Op.ShapesValid : Op dtype shape → Prop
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
      (TileShape.TritonValid (Op.shapeOf seed) ∧ seed.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf c0) ∧ c0.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf c1) ∧ c1.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf c2) ∧ c2.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf c3) ∧ c3.ShapesValid)
  | .uniform32 word => (TileShape.TritonValid (Op.shapeOf word) ∧ word.ShapesValid)
  | .rand _ seed offsets => (TileShape.TritonValid (Op.shapeOf seed) ∧ seed.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf offsets) ∧ offsets.ShapesValid)
  | .randTensor _ seed offsets => (TileShape.TritonValid (Op.shapeOf seed) ∧ seed.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf offsets) ∧ offsets.ShapesValid)
  | .broadcast e _ => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .full _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .withPrecision _ _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .castFloat _ _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .castFloatTowardZero _ _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .castNatToInt e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .negFloat _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .absFloat _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .floatToInt _ _ _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .floatToNat _ _ _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .castIntToNat e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .castRealToInt8 e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .decodeFloat8E5 _ e => (TileShape.TritonValid (Op.shapeOf e) ∧ e.ShapesValid)
  | .add _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .sub _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .mul _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .div _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .divRN _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .floorDiv _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .mod _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .bitAnd _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .bitOr _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .bitXor _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .shiftLeft _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .shiftIn _ _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .shiftRight _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .exp a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .libdeviceExp a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .libdeviceLog a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .libdeviceExpm1 a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .libdeviceTanh a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .libdeviceLog1p a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .exp2 a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .log a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .log2 a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .sigmoid a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .sqrt a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .sqrtRN a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .rsqrt a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .libdeviceRsqrt a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .tanh a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .sin a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .cos a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .tan a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .atan a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .cosh a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .sinh a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .erf a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .minPosInf a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .lt _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .le _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .eq _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .gt _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .ge _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .ne _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .boolAnd _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .boolOr _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .boolNot a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .max2 _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .maximumFloat _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .minimumFloat _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .pow _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .libdevicePowi _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .where c a b => (TileShape.TritonValid (Op.shapeOf c) ∧ c.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .ite c a b => (TileShape.TritonValid (Op.shapeOf c) ∧ c.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .natRequire c a => (TileShape.TritonValid (Op.shapeOf c) ∧ c.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .intRequire c a => (TileShape.TritonValid (Op.shapeOf c) ∧ c.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .natFit _ a | .intFit _ a => TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid
  | .reduceMin _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceMax _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceMaxNat _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceMaxInt _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceSumInt _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceSum _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceSumBool _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceBitNat _ _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceSumTyped _ _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reduceMaxTyped _ _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .scan _ _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .scanInt _ _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .argMax _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .argMaxInt _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .argMaxTyped _ _ a _ => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .indexedMaxValue _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .argMin _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .sort _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .bitonicMerge _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .sortInt _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .bitonicMergeInt _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .dot a b _ => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .dotAcc _ _ _ a b acc _ => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf acc) ∧ acc.ShapesValid)
  | .dotTyped _ _ _ a b _ => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .dotInt a b _ => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .transpose a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .reshape _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .remap _ _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .join a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .gather _ _ a b => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf b) ∧ b.ShapesValid)
  | .split _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .expandDim _ a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .ptrBase _ => True
  | .ptrAdd _ ptr off => (TileShape.TritonValid (Op.shapeOf ptr) ∧ ptr.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf off) ∧ off.ShapesValid)
  | .ptrAddInt _ ptr off => (TileShape.TritonValid (Op.shapeOf ptr) ∧ ptr.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf off) ∧ off.ShapesValid)
  | .ptrSub _ ptr off => (TileShape.TritonValid (Op.shapeOf ptr) ∧ ptr.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf off) ∧ off.ShapesValid)
  | .makeBlockPtr _ _ _ _ _ _ => True
  | .makeBlockPtrDyn _ base _ _ _ _ => (TileShape.TritonValid (Op.shapeOf base) ∧ base.ShapesValid)
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets =>
      (TileShape.TritonValid (Op.shapeOf base) ∧ base.ShapesValid) ∧ ∀ off ∈ offsets, (TileShape.TritonValid (Op.shapeOf off) ∧ off.ShapesValid)
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets =>
      (TileShape.TritonValid (Op.shapeOf base) ∧ base.ShapesValid) ∧ (∀ stride ∈ strides,(TileShape.TritonValid (Op.shapeOf stride) ∧ stride.ShapesValid)) ∧
        ∀ off ∈ offsets,(TileShape.TritonValid (Op.shapeOf off) ∧ off.ShapesValid)
  | .makeBlockPtrDynShape _ base shape _ strides offsets =>
      (TileShape.TritonValid (Op.shapeOf base) ∧ base.ShapesValid) ∧ (∀ extent ∈ shape, (TileShape.TritonValid (Op.shapeOf extent) ∧ extent.ShapesValid)) ∧
        (∀ stride ∈ strides,(TileShape.TritonValid (Op.shapeOf stride) ∧ stride.ShapesValid)) ∧
        ∀ off ∈ offsets,(TileShape.TritonValid (Op.shapeOf off) ∧ off.ShapesValid)
  | .advanceBlockPtr ptr _ => (TileShape.TritonValid (Op.shapeOf ptr) ∧ ptr.ShapesValid)
  | .advanceBlockPtrDyn ptr deltas =>
      (TileShape.TritonValid (Op.shapeOf ptr) ∧ ptr.ShapesValid) ∧ ∀ delta ∈ deltas, (TileShape.TritonValid (Op.shapeOf delta) ∧ delta.ShapesValid)
  | .load _ mem mask _ =>
      (match mem with
        | .region _ off => (TileShape.TritonValid (Op.shapeOf off) ∧ off.ShapesValid)
        | .ptr ptr => (TileShape.TritonValid (Op.shapeOf ptr) ∧ ptr.ShapesValid)
        | .blockPtr ptr _ => (TileShape.TritonValid (Op.shapeOf ptr) ∧ ptr.ShapesValid)) ∧
      (match mask with
        | .none => True
        | .mask m => (TileShape.TritonValid (Op.shapeOf m) ∧ m.ShapesValid)
        | .maskOther m other => (TileShape.TritonValid (Op.shapeOf m) ∧ m.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf other) ∧ other.ShapesValid))
  | .natToReal a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)
  | .intToReal a => (TileShape.TritonValid (Op.shapeOf a) ∧ a.ShapesValid)


/-- The subexpressions of a memory address form have valid shapes. -/
def MemAccess.ShapesValid {dtype : TileDType} : MemAccess dtype shape → Prop
  | .region _ off => (TileShape.TritonValid (Op.shapeOf off) ∧ off.ShapesValid)
  | .ptr p => (TileShape.TritonValid (Op.shapeOf p) ∧ p.ShapesValid)
  | .blockPtr p _ => (TileShape.TritonValid (Op.shapeOf p) ∧ p.ShapesValid)

/-- The subexpressions of a mask clause have valid shapes. -/
def MaskOpt.ShapesValid : MaskOpt dtype shape → Prop
  | .none => True
  | .mask m => (TileShape.TritonValid (Op.shapeOf m) ∧ m.ShapesValid)
  | .maskOther m other => (TileShape.TritonValid (Op.shapeOf m) ∧ m.ShapesValid) ∧ (TileShape.TritonValid (Op.shapeOf other) ∧ other.ShapesValid)

namespace Stmt

mutual

/-- Every tensor of the statement has a valid shape. -/
def ShapesValid : Stmt → Prop
  | .assign _ shape _ e => TileShape.TritonValid shape ∧ e.ShapesValid
  | .store _ shape mem value mask =>
      TileShape.TritonValid shape ∧ mem.ShapesValid ∧ value.ShapesValid ∧ mask.ShapesValid
  | .atomicAdd _ shape mem value mask _ =>
      TileShape.TritonValid shape ∧ mem.ShapesValid ∧ value.ShapesValid ∧ mask.ShapesValid
  | .atomicRMW _ _ shape mem input extraInput mask _ _ =>
      TileShape.TritonValid shape ∧ mem.ShapesValid ∧ input.ShapesValid ∧
      (match extraInput with
        | none => True
        | some extra => extra.ShapesValid) ∧
      mask.ShapesValid
  | .forLoop _ _ body => ShapesValidList body
  | .forRange _ _ _ _ body => ShapesValidList body
  | .forRangeDyn _ start stop step body =>
      start.ShapesValid ∧ stop.ShapesValid ∧ step.ShapesValid ∧ ShapesValidList body
  | .forRangeInt _ start stop step body =>
      start.ShapesValid ∧ stop.ShapesValid ∧ step.ShapesValid ∧ ShapesValidList body
  | .whileLoop cond body => cond.ShapesValid ∧ ShapesValidList body
  | .ifThen cond body => cond.ShapesValid ∧ (cond.Selects true → ShapesValidList body)
  | .ifThenElse cond thenBody elseBody =>
      cond.ShapesValid ∧ (cond.Selects true → ShapesValidList thenBody) ∧
        (cond.Selects false → ShapesValidList elseBody)

/-- Every statement of the list has valid shapes. -/
def ShapesValidList : List Stmt → Prop
  | [] => True
  | st :: rest => st.ShapesValid ∧ ShapesValidList rest

end

end Stmt

theorem Stmt.shapesValidList_append (a b : List Stmt) :
    Stmt.ShapesValidList (a ++ b) ↔ Stmt.ShapesValidList a ∧ Stmt.ShapesValidList b := by
  induction a with
  | nil => simp [Stmt.ShapesValidList]
  | cons st rest ih => simp [Stmt.ShapesValidList, ih, and_assoc]

/-- Every tensor of the kernel has a valid shape. -/
def Kernel.ShapesValid (k : Kernel) : Prop :=
  Stmt.ShapesValidList k.body

/-- Every subexpression of a compute expression has a valid shape. -/
def ComputeOp.ShapesValid : ComputeOp dtype shape → Prop
  | .alg _ e => e.ShapesValid
  | .const _ => True
  | .full _ v => v.ShapesValid
  | .load _ mem mask _ => mem.ShapesValid ∧ mask.ShapesValid
  | .bitcast _ _ _ e => e.ShapesValid

/-- Every subexpression of a compute expression has a valid shape. -/
def ComputeExpr.ShapesValid : ComputeExpr dtype shape → Prop
  | .alg e => e.ShapesValid
  | .compute e => e.ShapesValid
  | .opaque _ => True
  | .llrint e => e.ShapesValid
  | .isFinite _ e => e.ShapesValid
  | .fma _ _ _ a b c =>
      (TileShape.TritonValid (ComputeExpr.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (ComputeExpr.shapeOf b) ∧ b.ShapesValid) ∧ (TileShape.TritonValid (ComputeExpr.shapeOf c) ∧ c.ShapesValid)
  | .fmaTyped _ _ _ a b c =>
      (TileShape.TritonValid (ComputeExpr.shapeOf a) ∧ a.ShapesValid) ∧ (TileShape.TritonValid (ComputeExpr.shapeOf b) ∧ b.ShapesValid) ∧ (TileShape.TritonValid (ComputeExpr.shapeOf c) ∧ c.ShapesValid)

namespace ComputeStmt

mutual

/-- Every tensor of the statement has a valid shape. -/
def ShapesValid : ComputeStmt → Prop
  | .alg st => st.ShapesValid
  | .assign _ shape _ e => TileShape.TritonValid shape ∧ e.ShapesValid
  | .store _ shape mem value mask =>
      TileShape.TritonValid shape ∧ mem.ShapesValid ∧ value.ShapesValid ∧ mask.ShapesValid
  | .atomicAdd _ shape mem value mask _ =>
      TileShape.TritonValid shape ∧ mem.ShapesValid ∧ value.ShapesValid ∧ mask.ShapesValid
  | .atomicRMW _ _ shape mem input extraInput mask _ _ =>
      TileShape.TritonValid shape ∧ mem.ShapesValid ∧ input.ShapesValid ∧
      (match extraInput with
        | none => True
        | some extra => extra.ShapesValid) ∧
      mask.ShapesValid
  | .effectMarker _ => True
  | .forLoop _ _ body => ShapesValidList body
  | .forRange _ _ _ _ body => ShapesValidList body
  | .forRangeDyn _ start stop step body =>
      start.ShapesValid ∧ stop.ShapesValid ∧ step.ShapesValid ∧ ShapesValidList body
  | .forRangeInt _ start stop step body =>
      start.ShapesValid ∧ stop.ShapesValid ∧ step.ShapesValid ∧ ShapesValidList body
  | .whileLoop cond body => cond.ShapesValid ∧ ShapesValidList body
  | .ifThen cond body => cond.ShapesValid ∧ (cond.Selects true → ShapesValidList body)
  | .ifThenElse cond thenBody elseBody =>
      cond.ShapesValid ∧ (cond.Selects true → ShapesValidList thenBody) ∧
        (cond.Selects false → ShapesValidList elseBody)

/-- Every statement of the list has valid shapes. -/
def ShapesValidList : List ComputeStmt → Prop
  | [] => True
  | st :: rest => st.ShapesValid ∧ ShapesValidList rest

end

end ComputeStmt

theorem ComputeStmt.shapesValidList_append (a b : List ComputeStmt) :
    ComputeStmt.ShapesValidList (a ++ b) ↔
      ComputeStmt.ShapesValidList a ∧ ComputeStmt.ShapesValidList b := by
  induction a with
  | nil => simp [ComputeStmt.ShapesValidList]
  | cons st rest ih => simp [ComputeStmt.ShapesValidList, ih, and_assoc]

/-- Every tensor of the kernel has a valid shape. -/
def ComputeKernel.ShapesValid (k : ComputeKernel) : Prop :=
  ComputeStmt.ShapesValidList k.surfaceBody

theorem ComputeKernel.shapesValid_seq_cons (ins outs : List RegionName) (k : ComputeKernel)
    (ks : List ComputeKernel) :
    (ComputeKernel.seq ins outs (k :: ks)).ShapesValid ↔
      k.ShapesValid ∧ (ComputeKernel.seq ins outs ks).ShapesValid := by
  simp [ComputeKernel.ShapesValid, ComputeKernel.seq, ComputeKernel.surfaceBody,
    ComputeStmt.shapesValidList_append]

theorem ComputeKernel.shapesValid_seq_nil (ins outs : List RegionName) :
    (ComputeKernel.seq ins outs []).ShapesValid := by
  simp [ComputeKernel.ShapesValid, ComputeKernel.seq, ComputeKernel.surfaceBody,
    ComputeStmt.ShapesValidList]

/-! ## Deciding shape validity

The predicates are syntactic, so `simp` decides them for a kernel whose
dimensions are numerals; with symbolic dimensions it leaves the power-of-2
and size conditions as goals. -/

open Lean Meta in
/-- One unfolding step of a syntactic predicate applied to a constructor: the
definition's unfolding equation, instantiated at the argument, with its `match`
reduced. Unlike an equation lemma, this needs no matching against indices
such as `dtype.toTileDType`, so it applies to every constructor. A
predicate on a variable is left alone. -/
def shapeStep (declName : Name) : Simp.Simproc := fun e => do
  unless e.isAppOf declName do return .continue
  let some eqName ← getUnfoldEqnFor? declName (nonRec := true) | return .continue
  let eqDef ← mkConstWithFreshMVarLevels eqName
  let pf := mkAppN eqDef e.getAppArgs
  let ty ← inferType pf
  let some (_, _, rhs) := ty.eq? | return .continue
  let rhs' ← whnfCore rhs
  if let .const n _ := rhs'.getAppFn then
    if (← isMatcher n) then return .continue
  return .visit { expr := rhs', proof? := some (← mkExpectedTypeHint pf (← mkEq e rhs')) }

simproc [simp, shapes] opShapesValidStep (Op.ShapesValid _) := shapeStep ``Op.ShapesValid
simproc [simp, shapes] opClosedStep (Op.Closed _) := shapeStep ``Op.Closed
simproc [simp, shapes] opSelectsStep (Op.Selects _ _) := shapeStep ``Op.Selects
simproc [simp, shapes] memAccessShapesValidStep (MemAccess.ShapesValid _) := shapeStep ``MemAccess.ShapesValid
simproc [simp, shapes] maskOptShapesValidStep (MaskOpt.ShapesValid _) := shapeStep ``MaskOpt.ShapesValid
simproc [simp, shapes] stmtShapesValidStep (Stmt.ShapesValid _) := shapeStep ``Stmt.ShapesValid
simproc [simp, shapes] stmtShapesValidListStep (Stmt.ShapesValidList _) := shapeStep ``Stmt.ShapesValidList
simproc [simp, shapes] kernelShapesValidStep (Kernel.ShapesValid _) := shapeStep ``Kernel.ShapesValid
simproc [simp, shapes] computeOpShapesValidStep (ComputeOp.ShapesValid _) := shapeStep ``ComputeOp.ShapesValid
simproc [simp, shapes] computeExprShapesValidStep (ComputeExpr.ShapesValid _) := shapeStep ``ComputeExpr.ShapesValid
simproc [simp, shapes] computeStmtShapesValidStep (ComputeStmt.ShapesValid _) := shapeStep ``ComputeStmt.ShapesValid
simproc [simp, shapes] computeStmtShapesValidListStep (ComputeStmt.ShapesValidList _) :=
  shapeStep ``ComputeStmt.ShapesValidList
simproc [simp, shapes] computeKernelShapesValidStep (ComputeKernel.ShapesValid _) :=
  shapeStep ``ComputeKernel.ShapesValid
simproc [simp, shapes] computeKernelSurfaceBodyStep (ComputeKernel.surfaceBody _) :=
  shapeStep ``ComputeKernel.surfaceBody

open Lean Meta in
/-- A shape of numerals is decided by evaluation; otherwise its definition is
unfolded, leaving the power-of-2 and size conditions. -/
simproc [simp, shapes] tritonValidStep (TileShape.TritonValid _) := fun e => do
  let d ← mkDecide e
  let r ← whnfD d
  if r.isConstOf ``true then
    return .done { expr := mkConst ``True, proof? := some (← mkEqTrue (← mkDecideProof e)) }
  if r.isConstOf ``false then
    let ne ← mkAppM ``Not #[e]
    return .done { expr := mkConst ``False, proof? := some (← mkEqFalse (← mkDecideProof ne)) }
  shapeStep ``TileShape.TritonValid e

simproc [simp, shapes] opShapeOfStep (Op.shapeOf _) := shapeStep ``Op.shapeOf
simproc [simp, shapes] computeExprShapeOfStep (ComputeExpr.shapeOf _) := shapeStep ``ComputeExpr.shapeOf

/-- `x` when a program's tensor shapes are valid, otherwise no execution.
This is a function rather than a bare `if`: `simp` rewrites its proposition
like any argument, without needing a `Decidable` instance for the rewritten
proposition, and the lemmas below then remove the guard. -/
noncomputable def shapeGuard {β : Type u} (p : Prop) (x : Option β) : Option β :=
  open Classical in if p then x else none

@[simp, shapes] theorem shapeGuard_true {β : Type u} (x : Option β) : shapeGuard True x = x := by
  simp [shapeGuard]

@[simp, shapes] theorem shapeGuard_false {β : Type u} (x : Option β) :
    shapeGuard False x = none := by
  simp [shapeGuard]

@[simp, shapes] theorem shapeGuard_none {β : Type u} (p : Prop) :
    shapeGuard p (none : Option β) = none := by
  by_cases h : p <;> simp [shapeGuard, h]

theorem shapeGuard_pos {β : Type u} {p : Prop} (h : p) (x : Option β) : shapeGuard p x = x := by
  simp [shapeGuard, h]

theorem shapeGuard_neg {β : Type u} {p : Prop} (h : ¬ p) (x : Option β) :
    shapeGuard p x = none := by
  simp [shapeGuard, h]

theorem shapeGuard_eq_some {β : Type u} {p : Prop} {x : Option β} {y : β} :
    shapeGuard p x = some y ↔ p ∧ x = some y := by
  by_cases h : p <;> simp [shapeGuard, h]

/-- `Nat.isPowerOfTwo` on a numeral, by evaluation. -/
simproc [simp, shapes] reduceIsPowerOfTwo (Nat.isPowerOfTwo _) := fun e => do
  let some n ← Lean.Nat.fromExpr? e.appArg! | return .continue
  let d ← Lean.Meta.mkDecide e
  let r ← Lean.Meta.whnfD d
  if r.isConstOf ``true then
    return .done { expr := Lean.mkConst ``True,
                   proof? := some (← Lean.Meta.mkEqTrue (← Lean.Meta.mkDecideProof e)) }
  else if r.isConstOf ``false then
    let ne ← Lean.Meta.mkAppM ``Not #[e]
    return .done { expr := Lean.mkConst ``False,
                   proof? := some (← Lean.Meta.mkEqFalse (← Lean.Meta.mkDecideProof ne)) }
  else
    let _ := n
    return .continue

@[simp, shapes] theorem evalOp_constBool_default (b : Bool) :
    evalOp (Op.constBool b) (default : BlockState) = some (Tile.scalar b) := by
  rw [evalOp]

attribute [shapes] and_true true_and and_self implies_true not_true_eq_false not_false_eq_true
  false_or or_false true_or or_true imp_self forall_const Option.some.injEq exists_eq_left'
  Tile.scalar_data Bool.false_eq_true Bool.true_eq_false false_implies true_implies
  List.foldr_cons List.foldr_nil Nat.mul_one List.forall_mem_cons List.not_mem_nil
  ne_eq not_false_eq_true

@[simp, shapes] theorem Op.selects_constBool (b b' : Bool) : (Op.constBool b).Selects b' ↔ b = b' := by
  have he := evalOp_constBool_default b
  have hc : (Op.constBool b).Closed := True.intro
  simp only [Op.Selects, hc, he, not_true_eq_false, false_or, Option.some.injEq,
    exists_eq_left', Tile.scalar_data]

theorem Op.selects_of_not_closed {c : Op .bool []} (h : ¬ c.Closed) (b : Bool) : c.Selects b :=
  Or.inl h

end VeriTile.Triton
