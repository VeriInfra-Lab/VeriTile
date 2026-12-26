import VeriTile.Triton

/-! Forms of Python and implicit conversions that Triton 3.7.1 accepts. Each
kernel is the same program as the one that spells the form out. -/
namespace VeriTile.Tests.AcceptedForms
open VeriTile.Triton

def passStatement (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  pass
  tl.store(X, x)
}
def passStatementExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  tl.store(X, x)
}
example : passStatement = passStatementExplicit := rfl

def docstring (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  """Copies X."""
  x = tl.load(X)
  tl.store(X, x)
}
def docstringExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  tl.store(X, x)
}
example : docstring = docstringExplicit := rfl

def semicolon (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X); tl.store(X, x)
}
def semicolonExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  tl.store(X, x)
}
example : semicolon = semicolonExplicit := rfl

def assertion (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  assert i > 0, "positive"
  tl.store(I, i)
}
def assertionExplicit (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  tl.device_assert(i > 0, "positive")
  tl.store(I, i)
}
example : assertion = assertionExplicit := rfl

def targetTuple (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  (a, b) = tl.load(X), tl.load(X + 1)
  tl.store(X, a + b)
}
def targetTupleExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  a, b = tl.load(X), tl.load(X + 1)
  tl.store(X, a + b)
}
example : targetTuple = targetTupleExplicit := rfl

def constexprName (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  n: tl.constexpr = 4
  x = tl.load(X + n)
  tl.store(X, x)
}
def constexprNameExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + 4)
  tl.store(X, x)
}
example : constexprName = constexprNameExplicit := rfl

def conditional (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  x = tl.load(X)
  r = x if i > 0 else -x
  tl.store(X, r)
}
def conditionalExplicit (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  x = tl.load(X)
  r = (x if i > 0 else -x)
  tl.store(X, r)
}
example : conditional = conditionalExplicit := rfl

def returnInBranch (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  if i > 0 {
    return
  }
  tl.store(X, 1.0)
}
def returnInBranchExplicit (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  if not (i > 0) {
    tl.store(X, 1.0)
  }
}
example : returnInBranch = returnInBranchExplicit := rfl

def boolAnd (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  c = i > 0
  r = c & i
  tl.store(I, r)
}
def boolAndExplicit (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  c = i > 0
  r = (c).to(tl.int32) & i
  tl.store(I, r)
}
example : boolAnd = boolAndExplicit := rfl

def boolMinus (U : RegionName) : ComputeKernel := triton (U : *u32) {
  u = tl.load(U)
  c = u > 0
  r = c - u
  tl.store(U, r)
}
def boolMinusExplicit (U : RegionName) : ComputeKernel := triton (U : *u32) {
  u = tl.load(U)
  c = u > 0
  r = (c).to(tl.uint32) - u
  tl.store(U, r)
}
example : boolMinus = boolMinusExplicit := rfl

def boolMaximum (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  c = i > 0
  r = tl.maximum(c, i)
  tl.store(I, r)
}
def boolMaximumExplicit (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  c = i > 0
  r = tl.maximum((c).to(tl.int32), i)
  tl.store(I, r)
}
example : boolMaximum = boolMaximumExplicit := rfl

def halfBesideBfloat (H G I : RegionName) : ComputeKernel := triton (H : *fp16, G : *bf16, I : *i32) {
  h = tl.load(H)
  g = tl.load(G)
  c = h < g
  tl.store(I, c.to(tl.int32))
}
def halfBesideBfloatExplicit (H G I : RegionName) : ComputeKernel := triton (H : *fp16, G : *bf16, I : *i32) {
  h = tl.load(H)
  g = tl.load(G)
  c = h < (g).to(tl.float16)
  tl.store(I, c.to(tl.int32))
}
example : halfBesideBfloat = halfBesideBfloatExplicit := rfl

def wideningAnd (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  i = tl.load(I)
  l = tl.load(L)
  r = i & l
  tl.store(L, r)
}
def wideningAndExplicit (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  i = tl.load(I)
  l = tl.load(L)
  r = (i).to(tl.int64) & l
  tl.store(L, r)
}
example : wideningAnd = wideningAndExplicit := rfl

def signedBesideUnsigned (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u32) {
  i = tl.load(I)
  u = tl.load(U)
  r = tl.join(i, u)
  tl.store(U + tl.arange(0, 2), r)
}
def signedBesideUnsignedExplicit (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u32) {
  i = tl.load(I)
  u = tl.load(U)
  r = tl.join(i, (u).to(tl.int32))
  tl.store(U + tl.arange(0, 2), r)
}
example : signedBesideUnsigned = signedBesideUnsignedExplicit := rfl

def boolBesideBfloat (G : RegionName) : ComputeKernel := triton (G : *bf16) {
  g = tl.load(G)
  c = g > 0.0
  r = tl.maximum(c, g)
  tl.store(G, r)
}
def boolBesideBfloatExplicit (G : RegionName) : ComputeKernel := triton (G : *bf16) {
  g = tl.load(G)
  c = g > 0.0
  r = tl.maximum((c).to(tl.float32), (g).to(tl.float32))
  tl.store(G, r)
}
example : boolBesideBfloat = boolBesideBfloatExplicit := rfl

def castToBool (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  c = tl.cast(i, tl.int1)
  tl.store(I, c.to(tl.int32))
}
def castToBoolExplicit (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I)
  c = i != 0
  tl.store(I, c.to(tl.int32))
}
example : castToBool = castToBoolExplicit := rfl

def tupleShape (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  z = tl.zeros((4,), dtype=tl.float32)
  tl.store(X + tl.arange(0, 4), z)
}
def tupleShapeExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  z = tl.zeros([4], dtype=tl.float32)
  tl.store(X + tl.arange(0, 4), z)
}
example : tupleShape = tupleShapeExplicit := rfl

def keywordArguments (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  r = tl.full(value=1.0, shape=(4,), dtype=tl.float32)
  tl.store(X + tl.arange(0, 4), r)
}
def keywordArgumentsExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  r = tl.full([4], 1.0, dtype=tl.float32)
  tl.store(X + tl.arange(0, 4), r)
}
example : keywordArguments = keywordArgumentsExplicit := rfl

def positionalMask (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o, o < 3, 0.0)
  tl.store(X + o, x)
}
def positionalMaskExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o, mask=o < 3, other=0.0)
  tl.store(X + o, x)
}
example : positionalMask = positionalMaskExplicit := rfl

def shapeOf (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  z = tl.zeros(x.shape, dtype=x.dtype)
  tl.store(X + tl.arange(0, 4), z)
}
def shapeOfExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  z = tl.zeros([4], dtype=tl.float32)
  tl.store(X + tl.arange(0, 4), z)
}
example : shapeOf = shapeOfExplicit := rfl

def shapeIndex (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  tl.store(X + x.shape[0], 1.0)
}
def shapeIndexExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  tl.store(X + 4, 1.0)
}
example : shapeIndex = shapeIndexExplicit := rfl

def notNone (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  if X is not None {
    x = x + 1.0
  }
  tl.store(X, x)
}
def notNoneExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  if True {
    x = x + 1.0
  }
  tl.store(X, x)
}
example : notNone = notNoneExplicit := rfl

def maxOfIntegers (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  tl.store(I + o, max(i, 3))
}
def maxOfIntegersExplicit (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  tl.store(I + o, tl.maximum(i, 3))
}
example : maxOfIntegers = maxOfIntegersExplicit := rfl

def andConstant (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  tl.store(I, i and 1)
}
def andConstantExplicit (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  tl.store(I, i)
}
example : andConstant = andConstantExplicit := rfl

def orConstant (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  tl.store(I, 0 or i)
}
def orConstantExplicit (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  tl.store(I, i)
}
example : orConstant = orConstantExplicit := rfl

def transposeAttribute (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(X + tl.arange(0, 4), tl.sum(x.T, axis=0))
}
def transposeAttributeExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(X + tl.arange(0, 4), tl.sum(tl.trans(x), axis=0))
}
example : transposeAttribute = transposeAttributeExplicit := rfl

def pointerSecond (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  tl.store(X + o, tl.load(o + X))
}
def pointerSecondExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  o = tl.arange(0, 4)
  tl.store(X + o, tl.load(X + o))
}
example : pointerSecond = pointerSecondExplicit := rfl

def blockPointerArguments (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, shape=(8, 4), strides=(4, 1), offsets=(0, 0), block_shape=(8, 4), order=(1, 0))
  tl.store(p, tl.load(p) + 1.0)
}
def blockPointerArgumentsExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(base=X, shape=(8, 4), strides=(4, 1), offsets=(0, 0), block_shape=(8, 4), order=(1, 0))
  tl.store(p, tl.load(p) + 1.0)
}
example : blockPointerArguments = blockPointerArgumentsExplicit := rfl

def blockPointerLists (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, [8], [1], [0], [8], [0])
  tl.store(p, tl.load(p) + 1.0)
}
def blockPointerListsExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(base=X, shape=(8,), strides=(1,), offsets=(0,), block_shape=(8,), order=(0,))
  tl.store(p, tl.load(p) + 1.0)
}
example : blockPointerLists = blockPointerListsExplicit := rfl

def fmaRoundsTwice (X H I : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16, I : *i32) {
  x = tl.load(X)
  h = tl.load(H)
  i = tl.load(I)
  tl.store(X, tl.fma(i, h, x))
}
def fmaRoundsTwiceExplicit (X H I : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16, I : *i32) {
  x = tl.load(X)
  h = tl.load(H)
  i = tl.load(I)
  tl.store(X, tl.fma(((i).to(tl.float16)).to(tl.float32), (h).to(tl.float32), x))
}
example : fmaRoundsTwice = fmaRoundsTwiceExplicit := rfl

def int8Bits (Z I : RegionName) : ComputeKernel := triton (Z : *i8, I : *i32) {
  z = tl.load(Z)
  tl.store(Z, z & 1)
}
def int8BitsExplicit (Z I : RegionName) : ComputeKernel := triton (Z : *i8, I : *i32) {
  z = tl.load(Z)
  tl.store(Z, ((z).to(tl.int32) & 1).to(tl.int8))
}
example : int8Bits = int8BitsExplicit := rfl

def xorLiteralFirst (Z I : RegionName) : ComputeKernel := triton (Z : *i8, I : *i32) {
  i = tl.load(I)
  tl.store(I, 1 ^ i)
}
def xorLiteralFirstExplicit (Z I : RegionName) : ComputeKernel := triton (Z : *i8, I : *i32) {
  i = tl.load(I)
  tl.store(I, i ^ 1)
}
example : xorLiteralFirst = xorLiteralFirstExplicit := rfl

def integerBesideDouble (D I : RegionName) : ComputeKernel := triton (D : *fp64, I : *i32) {
  d = tl.load(D)
  i = tl.load(I)
  tl.store(I, tl.where(d < i, i, 0))
}
def integerBesideDoubleExplicit (D I : RegionName) : ComputeKernel := triton (D : *fp64, I : *i32) {
  d = tl.load(D)
  i = tl.load(I)
  tl.store(I, tl.where(d < (i).to(tl.float64), i, 0))
}
example : integerBesideDouble = integerBesideDoubleExplicit := rfl

/-- Both results have the common shape: the sum over the added axis is eight
values, not one. -/
def broadcastLeading (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  y = tl.load(X + tl.arange(0, 8)[:, None] + tl.arange(0, 4)[None, :])
  a, b = tl.broadcast(x, y)
  tl.store(X + tl.arange(0, 8), tl.sum(a, axis=1))
}
def broadcastVariable (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X + tl.arange(0, 4))
  s = tl.load(X)
  r = tl.broadcast(x, s)
  tl.store(X + tl.arange(0, 4), r[0] + r[1])
}

def castKeyword (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  tl.store(X, i.to(dtype=tl.float32))
}
def castKeywordExplicit (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  tl.store(X, i.to(tl.float32))
}
example : castKeyword = castKeywordExplicit := rfl

def maxOfBool (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  tl.store(I, max(i, i > 2))
}
def maxOfBoolExplicit (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I)
  tl.store(I, max(i, (i > 2).to(tl.int32)))
}
example : maxOfBool = maxOfBoolExplicit := rfl

def integerSumKeepDims (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(I + tl.arange(0, 4)[:, None], tl.sum(i, axis=1, keep_dims=True))
}
def integerSumKeepDimsExplicit (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(I + tl.arange(0, 4)[:, None], tl.expand_dims(tl.sum(i, axis=1), 1))
}
example : integerSumKeepDims = integerSumKeepDimsExplicit := rfl

def integerSumDType (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(X + tl.arange(0, 4), tl.sum(i, axis=1, dtype=tl.float32))
}
def integerSumDTypeExplicit (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(X + tl.arange(0, 4), tl.sum((i).to(tl.float32), axis=1))
}
example : integerSumDType = integerSumDTypeExplicit := rfl

def integerSumAxisNone (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(I, tl.sum(i, axis=None))
}
def integerSumAxisNoneExplicit (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(I, tl.sum(i))
}
example : integerSumAxisNone = integerSumAxisNoneExplicit := rfl

def remainderUpdate (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  x %= 1.5
  tl.store(X, x)
}
def remainderUpdateExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  x = x % 1.5
  tl.store(X, x)
}
example : remainderUpdate = remainderUpdateExplicit := rfl

def int8Xor (Z : RegionName) : ComputeKernel := triton (Z : *i8) {
  z = tl.load(Z + tl.arange(0, 4))
  tl.store(Z, tl.xor_sum(z))
}
def int8XorExplicit (Z : RegionName) : ComputeKernel := triton (Z : *i8) {
  z = tl.load(Z + tl.arange(0, 4))
  tl.store(Z, tl.xor_sum(z.to(tl.int32)).to(tl.int8))
}
example : int8Xor = int8XorExplicit := rfl

/-- The least integer is where the negated values are largest. -/
def integerArgmin (I : RegionName) : ComputeKernel := triton (I : *i64) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  r = tl.argmin(i, axis=1)
}
example (I : RegionName) : (integerArgmin I).surfaceBody.getLast? = some
    (.assign .nat [4] "r" (.alg (.argMaxInt (shape := [4, 2]) ⟨1, by decide⟩
      (.sub .int .scalarL (.constInt 0) (.ref .int [4, 2] "i"))))) := rfl

def argmaxKeepDims (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(I + tl.arange(0, 4)[:, None], tl.argmax(i, axis=1, keep_dims=True))
}
def argmaxKeepDimsExplicit (I : RegionName) : ComputeKernel := triton (I : *i32) {
  i = tl.load(I + tl.arange(0, 4)[:, None] + tl.arange(0, 2)[None, :])
  tl.store(I + tl.arange(0, 4)[:, None], tl.expand_dims(tl.argmax(i, axis=1), 1))
}
example : argmaxKeepDims = argmaxKeepDimsExplicit := rfl

def countedWhile (I : RegionName) : ComputeKernel := triton (I : *i32) {
  n = tl.num_programs(0)
  a = tl.program_id(0)
  while a < n {
    tl.store(I + a, a)
    a += 1
  }
}
def countedWhileExplicit (I : RegionName) : ComputeKernel := triton (I : *i32) {
  n = tl.num_programs(0)
  a = tl.program_id(0)
  while a < n {
    tl.store(I + a, a)
    a = a + 1
  }
}
example : countedWhile = countedWhileExplicit := rfl

/-! `tl.atomic_add` broadcasts a value computed as a scalar. -/
def atomicScalar (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  o = tl.arange(0, 4)
  s = tl.load(X)
  tl.atomic_add(X + o, s * 2.0)
  tl.atomic_add(H + o, s)
}

def bothTuples (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  (a, b) = (x, x + 1.0)
  tl.store(X, a * b)
}
def bothTuplesExplicit (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  a, b = x, x + 1.0
  tl.store(X, a * b)
}
example : bothTuples = bothTuplesExplicit := rfl

/-! What Triton rejects stays rejected. -/

/-- error: `n` is annotated as a constexpr and assigned again; the DSL keeps a constexpr fixed -/
#guard_msgs (error) in
def reassignedConstexpr (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  n: tl.constexpr = 4
  n = 5
  tl.store(X + n, 1.0)
}

/-- error: tl.zeros: missing a required argument: 'dtype' -/
#guard_msgs (error, substring := true) in
def tupleWithoutDType : ComputeKernel := triton {
  z = tl.zeros((4,))
}

/-- error: tl.exp: got an unexpected keyword argument 'y' -/
#guard_msgs (error) in
def unknownKeyword (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = tl.exp(y=x)
}

/-- error: conditional expression: under a condition that is a tensor the two branches must have one shape; Triton rejects this (inconsistent types) -/
#guard_msgs (error) in
def conditionalShapes (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  x = tl.load(X + tl.arange(0, 4))
  i = tl.load(I)
  r = x if i > 0 else 0.0
}

/-- error: conditional expression: under a condition that is a tensor the two branches must have one float type; Triton rejects this (inconsistent types) -/
#guard_msgs (error) in
def conditionalTypes (X D : RegionName) : ComputeKernel := triton (X : *fp32, D : *fp64) {
  x = tl.load(X)
  d = tl.load(D)
  r = x if x > 0 else d
}

/-- error: tl.cdiv: with a Bool divisor the dividend becomes a signed integer -/
#guard_msgs (error, substring := true) in
def ceilingByBool (V : RegionName) : ComputeKernel := triton (V : *u8) {
  v = tl.load(V)
  r = tl.cdiv(v, v > 1)
}

end VeriTile.Tests.AcceptedForms
