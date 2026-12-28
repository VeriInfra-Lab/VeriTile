import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

/-! A conversion to a type that a name gives: `x.dtype` of a tensor and
`P.dtype.element_ty` of a pointer. It is the conversion to that type wherever it
is written, also on a load and in `tl.cast`. The last two sections are about
Bool: a fill with `tl.int1`, and a Bool operand beside an integer. -/

namespace VeriTile.Tests.NamedCastTargets
open VeriTile.Triton

def loadToElement (X J : RegionName) : ComputeKernel := triton (X : *fp32, J : *i32) {
  x = tl.load(X).to(J.dtype.element_ty)
  y = tl.load(X, mask=x > 0, other=0.0).to(J.dtype.element_ty)
  tl.store(J, y)
}

def loadToElementExplicit (X J : RegionName) : ComputeKernel := triton (X : *fp32, J : *i32) {
  x = (tl.load(X)).to(tl.int32)
  y = (tl.load(X, mask=x > 0, other=0.0)).to(tl.int32)
  tl.store(J, y)
}

example (X J : RegionName) :
    (loadToElement X J).surfaceBody = (loadToElementExplicit X J).surfaceBody := rfl

def loadToTensor (X J : RegionName) : ComputeKernel := triton (X : *fp32, J : *i32) {
  w = tl.load(J)
  x = tl.load(X).to(w.dtype)
  y = tl.cast(tl.load(X), w.dtype)
  tl.store(J, x + y)
}

def loadToTensorExplicit (X J : RegionName) : ComputeKernel := triton (X : *fp32, J : *i32) {
  w = tl.load(J)
  x = (tl.load(X)).to(tl.int32)
  y = (tl.load(X)).to(tl.int32)
  tl.store(J, x + y)
}

example (X J : RegionName) :
    (loadToTensor X J).surfaceBody = (loadToTensorExplicit X J).surfaceBody := rfl

/-- A store of the converted load, into an unsigned type. -/
def storeConverted (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u8) {
  tl.store(U, tl.load(I).to(U.dtype.element_ty))
}

def storeConvertedExplicit (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u8) {
  tl.store(U, (tl.load(I)).to(tl.uint8))
}

example (I U : RegionName) :
    (storeConverted I U).surfaceBody = (storeConvertedExplicit I U).surfaceBody := rfl

def castToElement (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u8) {
  y = tl.load(I)
  tl.store(U, tl.cast(y + 1, U.dtype.element_ty))
}

def castToElementExplicit (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u8) {
  y = tl.load(I)
  tl.store(U, (y + 1).to(tl.uint8))
}

example (I U : RegionName) :
    (castToElement I U).surfaceBody = (castToElementExplicit I U).surfaceBody := rfl

/-- The method `cast` and the keyword `dtype=`. -/
def otherSpellings (X J : RegionName) : ComputeKernel := triton (X : *fp32, J : *i32) {
  w = tl.load(J)
  a = tl.load(X).to(dtype=J.dtype.element_ty)
  b = (tl.load(X)).cast(w.dtype)
  c = w.to(dtype=tl.int8)
  d = w.cast(J.dtype.element_ty)
  e = (w + 1).to(dtype=tl.int8)
  tl.store(J, a + b + c + d + e)
}

def otherSpellingsExplicit (X J : RegionName) : ComputeKernel := triton (X : *fp32, J : *i32) {
  w = tl.load(J)
  a = (tl.load(X)).to(tl.int32)
  b = (tl.load(X)).to(tl.int32)
  c = w.to(tl.int8)
  d = w.to(tl.int32)
  e = (w + 1).to(tl.int8)
  tl.store(J, a + b + c + d + e)
}

example (X J : RegionName) :
    (otherSpellings X J).surfaceBody = (otherSpellingsExplicit X J).surfaceBody := rfl

/-- A load of the type already is the load. -/
def sameType (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X).to(Y.dtype.element_ty)
  tl.store(Y, x)
}

def sameTypeExplicit (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  x = tl.load(X)
  tl.store(Y, x)
}

example (X Y : RegionName) :
    (sameType X Y).surfaceBody = (sameTypeExplicit X Y).surfaceBody := rfl

/-- error: .to(Q.dtype.element_ty): `Q` is not a pointer with a declared element type here -/
#guard_msgs (error) in
def unknownPointer (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  tl.store(X, x.to(Q.dtype.element_ty))
}

/-! ## Conversion to `tl.int1` -/

/-- A load of another element type is compared with zero. -/
def loadToBool (I B : RegionName) : ComputeKernel := triton (I : *i32, B : *i1) {
  tl.store(B, tl.load(I).to(tl.int1))
}

def loadToBoolExplicit (I B : RegionName) : ComputeKernel := triton (I : *i32, B : *i1) {
  tl.store(B, tl.load(I) != 0)
}

example (I B : RegionName) :
    (loadToBool I B).surfaceBody = (loadToBoolExplicit I B).surfaceBody := rfl

/-- A Python number other than zero is true; a tensor is compared with zero. -/
def fills (B : RegionName) (K : Nat) (N : Int) : ComputeKernel := triton (B : *i1, n : i32 := N) {
  o = tl.arange(0, 4)
  a = tl.full([4], 2, tl.int1)
  b = tl.full([4], 0.5, B.dtype.element_ty)
  c = tl.zeros([4], B.dtype.element_ty)
  d = tl.full([4], K, tl.int1)
  e = tl.full([4], n, tl.int1)
  tl.store(B + o, a & b & c & d & e)
}

example (B : RegionName) (K : Nat) (N : Int) : ((fills B K N).surfaceBody.drop 2).take 4 =
    [.assign .bool [4] "a" (.alg (.full [4] (.constBool Bool.true))),
     .assign .bool [4] "b" (.alg (.full [4] (.constBool Bool.true))),
     .assign .bool [4] "c" (.alg (.full [4] (.constBool Bool.false))),
     .assign .bool [4] "d" (.alg (.full [4] (.constBool (decide (K ≠ 0)))))] := rfl

/-! ## A Bool beside an integer argument -/

def besideArgument (J Y : RegionName) (N : Int) : ComputeKernel := triton (J : *i1, Y : *i32, n : i32 := N) {
  v = tl.load(J)
  w = n + v
  z = v * n
  tl.store(Y, w - z)
}

def besideArgumentExplicit (J Y : RegionName) (N : Int) : ComputeKernel := triton (J : *i1, Y : *i32, n : i32 := N) {
  v = tl.load(J)
  w = n + v.to(tl.int32)
  z = v.to(tl.int32) * n
  tl.store(Y, w - z)
}

example (J Y : RegionName) (N : Int) :
    (besideArgument J Y N).surfaceBody = (besideArgumentExplicit J Y N).surfaceBody := rfl

/-- A Bool offset of a pointer is 0 or 1, and a name may change from an integer
to a Bool. -/
def offsetAndRebinding (J Y : RegionName) (N : Int) : ComputeKernel := triton (J : *i1, Y : *i32, n : i32 := N) {
  v = tl.load(J)
  tl.store(Y + v, 3)
  z = n
  z = z < 3
  tl.store(Y, z)
}

def offsetAndRebindingExplicit (J Y : RegionName) (N : Int) : ComputeKernel := triton (J : *i1, Y : *i32, n : i32 := N) {
  v = tl.load(J)
  tl.store(Y + v.to(tl.int32), 3)
  z = n
  z = (z < 3)
  tl.store(Y, z)
}

example (J Y : RegionName) (N : Int) :
    (offsetAndRebinding J Y N).surfaceBody = (offsetAndRebindingExplicit J Y N).surfaceBody := rfl

#auditModuleAxioms

end VeriTile.Tests.NamedCastTargets
