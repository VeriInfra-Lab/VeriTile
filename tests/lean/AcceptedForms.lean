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
  if i > 0 {
  } else {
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

end VeriTile.Tests.AcceptedForms
