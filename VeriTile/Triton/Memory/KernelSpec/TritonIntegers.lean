/-
VeriTile.Triton.Memory.KernelSpec.TritonIntegers

`io ⊨[M] f` for `M : TritonConfig`: the kernel of `io` computes `f` over the
reals with the integers of Triton 3.7.1 in configuration `M`. Every output is
read as a real number and no rounding is named; a statement for every `M`
holds with `debug` off and on.
-/

import VeriTile.Triton.Float.TritonSpec
import VeriTile.Triton.Memory.KernelSpec.Basic
import VeriTile.Triton.Memory.KernelSpec.Masked

namespace VeriTile.Triton

/-- `io ⊨[M] f`, `M : TritonConfig`: `f` over the reals, with Triton 3.7.1's
integers in configuration `M`. -/
scoped[VeriTile.Triton.KernelIO₁] notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (VeriTile.Triton.KernelIO₁.ImplementsR io (VeriTile.Triton.TritonConfig.model M) FloatDType.real f)

@[inherit_doc] scoped[VeriTile.Triton.KernelIO₂] notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (VeriTile.Triton.KernelIO₂.ImplementsR io (VeriTile.Triton.TritonConfig.model M) f)

@[inherit_doc] scoped[VeriTile.Triton.KernelIO₃] notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (VeriTile.Triton.KernelIO₃.ImplementsR io (VeriTile.Triton.TritonConfig.model M) FloatDType.real f)

@[inherit_doc] scoped[VeriTile.Triton.KernelIO₁ₓ₂] notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (VeriTile.Triton.KernelIO₁ₓ₂.ImplementsR io (VeriTile.Triton.TritonConfig.model M) FloatDType.real FloatDType.real f)

@[inherit_doc] scoped[VeriTile.Triton.KernelIO₃ₓ₂] notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (VeriTile.Triton.KernelIO₃ₓ₂.ImplementsR io (VeriTile.Triton.TritonConfig.model M) FloatDType.real FloatDType.real f)

@[inherit_doc] scoped[VeriTile.Triton.MaskedKernelIO₁] notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (VeriTile.Triton.MaskedKernelIO₁.ImplementsR io (VeriTile.Triton.TritonConfig.model M) FloatDType.real f)

@[inherit_doc] scoped[VeriTile.Triton.MaskedKernelIO₂] notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (VeriTile.Triton.MaskedKernelIO₂.ImplementsR io (VeriTile.Triton.TritonConfig.model M) FloatDType.real f)

@[inherit_doc] scoped[VeriTile.Triton.MaskedKernelIO₃ₓ₂] notation:25 io " ⊨[" M "] " f =>
  VeriTile.Spec.Triton (VeriTile.Triton.MaskedKernelIO₃ₓ₂.ImplementsR io (VeriTile.Triton.TritonConfig.model M) FloatDType.real FloatDType.real f)

end VeriTile.Triton
