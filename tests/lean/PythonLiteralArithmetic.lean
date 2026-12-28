import VeriTile.Triton.DSL.CallSignature

namespace VeriTile.Tests.PythonLiteralArithmetic
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("x",.fp32),("y",.fp32)]
  scalars := []
  constexpr := []

def folded (x y : RegionName) : ComputeKernel :=
  with_triton_signature signature in triton {
    value = tl.load(x)
    result = 3 * 0.044715 * value
    tl.store(y, result)
  }

def literal (x y : RegionName) : ComputeKernel :=
  with_triton_signature signature in triton {
    value = tl.load(x)
    result = 0.134145 * value
    tl.store(y, result)
  }

/-- Python folds the scalar-only product before promoting it into tensor
arithmetic. No runtime FP multiplication is used for `3 * 0.044715`. -/
example (x y : RegionName) : folded x y = literal x y := by rfl

/-- A difference that is zero is a constant of the kernel too. -/
example (x y : RegionName) :
    (with_triton_signature signature in triton {
      value = tl.load(x)
      result = (1.0 - 1.0) * value
      tl.store(y, result)
    }) = with_triton_signature signature in triton {
      value = tl.load(x)
      result = 0.0 * value
      tl.store(y, result)
    } := by rfl

end VeriTile.Tests.PythonLiteralArithmetic
