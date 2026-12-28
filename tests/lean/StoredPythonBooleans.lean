import VeriTile.Triton.DSL.CallSignature

/-!
# `True` and `False` as stored and converted values

Triton 3.7.1 makes `True` a Bool tensor and converts it to the element type of
the pointer: 1 in every number type. A `with_triton_signature` body and a
`triton` block agree.
-/

open VeriTile.Triton

namespace VeriTile.Tests.StoredPythonBooleans

def signature : CallSignature where
  pointers := [("X", .fp32), ("H", .fp16), ("B", .bf16), ("I", .i32), ("L", .i64), ("U", .u8), ("Q", .boolean)]
  writePorts := ["X", "H", "B", "I", "L", "U", "Q"]

def block (X H B I L U Q : RegionName) : ComputeKernel :=
  triton (X : *fp32, H : *fp16, B : *bf16, I : *i32, L : *i64, U : *u8, Q : *i1) {
    p = X + 1
    tl.store(p, True)
    tl.store(H, False)
    tl.store(B + tl.arange(0, 4), True)
    tl.store(I, True)
    tl.store(L, True, mask=True)
    tl.store(U, value=True)
    tl.store(Q, True)
    tl.store(Q + 1, 256)
    tl.store(Q + 2, 0.5)
    tl.store(Q + 3, -1)
  }

def pasted (X H B I L U Q : RegionName) : ComputeKernel := with_triton_signature signature in triton {
  p = X + 1
  tl.store(p, True)
  tl.store(H, False)
  tl.store(B + tl.arange(0, 4), True)
  tl.store(I, True)
  tl.store(L, True, mask=True)
  tl.store(U, value=True)
  tl.store(Q, True)
  tl.store(Q + 1, 256)
  tl.store(Q + 2, 0.5)
  tl.store(Q + 3, -1)
}

def converted (X H Q : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16, Q : *i1) {
  tl.store(X, tl.cast(True, tl.float32))
  tl.store(H, tl.cast(False, tl.float16))
  tl.store(Q, tl.cast(True, tl.int1))
}

end VeriTile.Tests.StoredPythonBooleans
