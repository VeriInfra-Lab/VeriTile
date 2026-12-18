import VeriTile.Triton.DSL

/-! Triton 3.7.1 `tl.permute(x, *dims)` takes the permutation as a list, a
tuple or separate arguments, and `tl.trans(x, *dims)` with dims is
`tl.permute` (`language/core.py`). Compiled offline for sm_90 on a 4×4 fp32
tile: `tl.trans(m, 1, 0)`, `tl.trans(m, (1, 0))`, `tl.permute(m, 1, 0)`,
`tl.permute(m, (1, 0))` and `tl.permute(m, [1, 0])` are accepted. Every form
lowers exactly like the list form. -/
namespace VeriTile.Tests.PermuteForms
open VeriTile.Triton

def listForm (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  m = tl.reshape(v, [2, 2, 4])
  y = tl.permute(m, [2, 0, 1])
}

def varargs (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  m = tl.reshape(v, [2, 2, 4])
  y = tl.permute(m, 2, 0, 1)
}

def tuple (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  m = tl.reshape(v, [2, 2, 4])
  y = tl.permute(m, (2, 0, 1))
}

def transVarargs (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  m = tl.reshape(v, [2, 2, 4])
  y = tl.trans(m, 2, 0, 1)
}

def transTuple (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  v = tl.load(X + tl.arange(0, 16))
  m = tl.reshape(v, [2, 2, 4])
  y = tl.trans(m, (2, 0, 1))
}

example (X : RegionName) : (varargs X).surfaceBody = (listForm X).surfaceBody := rfl
example (X : RegionName) : (tuple X).surfaceBody = (listForm X).surfaceBody := rfl
example (X : RegionName) : (transVarargs X).surfaceBody = (listForm X).surfaceBody := rfl
example (X : RegionName) : (transTuple X).surfaceBody = (listForm X).surfaceBody := rfl
example (X : RegionName) : ∃ e, (listForm X).surfaceBody[2]? = some (.assign .real [4, 2, 2] "y" e) := ⟨_, rfl⟩

def matrixList (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.permute(m, [1, 0])
}

def matrixTrans (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  r = tl.arange(0, 4)
  m = tl.load(X + r[:, None] * 4 + r[None, :])
  y = tl.trans(m, 1, 0)
}

example (X : RegionName) : (matrixTrans X).surfaceBody = (matrixList X).surfaceBody := rfl

end VeriTile.Tests.PermuteForms
