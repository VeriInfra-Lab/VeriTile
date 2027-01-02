import Mathlib.Basic.Real.Basic

namespace VeriTile.Triton.DSL.CallValue
/-- Elaboration provenance for an immutable runtime FP32 argument. The call
frontend checks every resulting use has FP32 evaluation before erasing it. -/
noncomputable def fp32 (value : ℝ) : ℝ := value

/-- Invocation integers retain integer-to-float conversion when used in
floating arithmetic. They are not weak Python floating literals. -/
@[simp] def natural (value : Nat) : Nat := value
@[simp] def integer (value : Int) : Int := value

/-- An integer argument declared `tl.int32` or `tl.int64` in the call
signature. It is a tensor of that type in Triton, not a Python integer: the
type decides the overflow check of arithmetic on it. -/
@[simp] def natural32 (value : Nat) : Nat := value
@[simp] def integer32 (value : Int) : Int := value
@[simp] def natural64 (value : Nat) : Nat := value
@[simp] def integer64 (value : Int) : Int := value
end VeriTile.Triton.DSL.CallValue
