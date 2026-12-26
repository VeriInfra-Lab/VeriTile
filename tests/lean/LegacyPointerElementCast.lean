import VeriTile.Triton.DSL
import tests.lean.LoweredSource

namespace VeriTile.Tests.LegacyPointerElementCast
open VeriTile.Triton

/-! A cast to the element type of the pointer a value was loaded from changes
nothing. -/
def legacy (A : RegionName) : ComputeKernel := triton (A : *fp32) {
  value = tl.load(A)
  copied = (value).to(A.type.element_ty)
}

def mathematical (A : RegionName) : ComputeKernel := triton (A : *fp32) {
  value = tl.load(A)
  copied = (value).to(tl.float32)
}

example (A : RegionName) : legacy A = mathematical A := rfl

def legacyBlock (A : RegionName) : ComputeKernel := triton (A : *fp32) {
  p = tl.make_block_ptr(base=A, shape=(4, 4), strides=(4, 1),
    offsets=(0, 0), block_shape=(1, 2), order=(1, 0))
  value = tl.load(p)
  copied = (value).to(p.type.element_ty)
}

def mathematicalBlock (A : RegionName) : ComputeKernel := triton (A : *fp32) {
  p = tl.make_block_ptr(base=A, shape=(4, 4), strides=(4, 1),
    offsets=(0, 0), block_shape=(1, 2), order=(1, 0))
  value = tl.load(p)
  copied = (value).to(tl.float32)
}

example (A : RegionName) : legacyBlock A = mathematicalBlock A := rfl

/-- error: pointer .type.element_ty cast requires known supported storage provenance -/
#guard_msgs in
def typedUnknown (A : RegionName) : ComputeKernel := triton (A : *fp32) {
  value = tl.load(A)
  copied = (value).to(missing.type.element_ty)
}

def declaredStorage (R : RegionName) : ComputeKernel := triton (R : *fp16) {
  p = R + 0
  value = tl.load(p)
}

example (R : RegionName) :
    ∃ shape expr, (declaredStorage R).surfaceBody.getLast? =
      some (.assign .fp16 shape "value" expr) := ⟨_, _, rfl⟩

/-- error: pointer .type.element_ty cast requires known supported storage provenance -/
#guard_msgs in
def declaredRebound (R : RegionName) : ComputeKernel := triton (R : *fp16) {
  p = R + 0
  value = tl.load(p)
  p = 0
  copied = (value).to(missing.type.element_ty)
}

/-- error: pointer .type.element_ty cast requires known supported storage provenance -/
#guard_msgs in
example : ComputeKernel := lowered triton {
  tl.source_alias _finitef = triton.language.extra.cuda.libdevice.finitef
  tl.source_alias _isfinited = triton.language.extra.cuda.libdevice.isfinited
  tl.source_helper isfinite_func(x) {
    return (_isfinited(x) if x.dtype.is_fp64() else _finitef(x.to(tl.float32)))
  }
  value = tl.cast(1.0, tl.float32)
  finite = isfinite_func(value)
  copied = (finite).to(missing.type.element_ty)
}

end VeriTile.Tests.LegacyPointerElementCast
