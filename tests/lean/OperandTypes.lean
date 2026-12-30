import VeriTile.Triton.DSL

/-! Operand types that Triton 3.7.1 rejects, each checked against the compiler
(see "Python spellings" in `documents/TritonSubset.md`). The accepted form
stands beside the rejected one. -/

namespace VeriTile.Tests.OperandTypes
open VeriTile.Triton

noncomputable section

/-- error: Triton rejects tl.math.exp on the Python integer 1: it needs fp32 or fp64 -/
#guard_msgs in
def expOfInteger : ComputeKernel := triton { y = tl.exp(1) }

def expOfFloat : ComputeKernel := triton { y = tl.exp(1.0) }

/-- error: Triton rejects tl.math.sqrt on the Python integer `K`: it needs fp32 or fp64. This is so if `K` lies between 0 and 18446744073709551615; Triton rejects the kernel in every other case too -/
#guard_msgs in
def sqrtOfConstant (K : Nat) : ComputeKernel := triton { y = tl.sqrt(K) }

/-- error: Triton rejects libdevice.tanh on the Python integer 2: it needs fp32 or fp64 -/
#guard_msgs in
def tanhOfInteger : ComputeKernel := triton { y = libdevice.tanh(2) }

/-- error: Triton rejects tl.math.div_rn between fp32 and int32: a tensor operand must be fp32 -/
#guard_msgs in
def divRnInteger (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.program_id(0)
  y = tl.div_rn(tl.load(X), p)
}

/-- error: Triton rejects tl.join between fp32 and fp64: the types differ; cast one of them -/
#guard_msgs in
def joinPrecisions (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp64) {
  a = tl.load(X)
  b = tl.load(Y)
  y = tl.join(a, b)
}

/-- error: Triton rejects `/` between uint32 and int32: uint32 and int32 differ in signedness; cast one of them -/
#guard_msgs in
def unsignedByProgramId (U : RegionName) : ComputeKernel := triton (U : *u32) {
  p = tl.program_id(0)
  u = tl.load(U)
  y = u / p
}

/-- error: Triton rejects the bitcast of fp64 to int32: fp64 has 64 bits and int32 has 32 -/
#guard_msgs in
def bitcastSize (Y : RegionName) : ComputeKernel := triton (Y : *fp64) {
  b = tl.load(Y)
  y = b.to(tl.int32, bitcast=True)
}

/-- error: `p` is int32, and Triton needs this value while it compiles the kernel -/
#guard_msgs in
def runtimeHint (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.program_id(0)
  y = tl.multiple_of(tl.load(X), p)
}

def constantHint (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *fp32) {
  y = tl.multiple_of(tl.load(X), K)
}

def scalarShape (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.reshape(tl.load(X), [])
}

/-- error: tl.reduce_or: missing a required argument: 'axis' -/
#guard_msgs in
def reduceOrAxis : ComputeKernel := triton {
  o = tl.arange(0, 4)
  y = tl.reduce_or(o)
}

/-- error: Triton rejects `.to` on the Python float 1.0: a Python number has no methods; use tl.cast -/
#guard_msgs in
def numberMember : ComputeKernel := triton { y = (1.0).to(tl.float32) }

/-- error: Triton rejects `.to` on the Python integer `K`: a Python number has no methods; use tl.cast -/
#guard_msgs in
def constantMember (K : Nat) : ComputeKernel := triton { y = K.to(tl.float32) }

/-- error: Triton 3.7.1 assigns to a name only -/
#guard_msgs in
def attributeAssignment : ComputeKernel := triton { x.y = 1 }

/-- error: Triton source writes `True`, not `true` -/
#guard_msgs in
def lowerCaseTrue : ComputeKernel := triton { y = true }

/-- error: Triton rejects the Python float 1.5 as a condition: a Python float cannot decide a branch -/
#guard_msgs in
def floatCondition : ComputeKernel := triton {
  if 1.5:
    y = 1
}

/-! `tl.static_assert` on a constexpr argument: a kernel whose assertion fails
does not compile in Triton, and has no execution here. -/

def asserted (K : Nat) : ComputeKernel := triton {
  tl.static_assert(K == 4)
  y = 1.0
}

/-- error: Triton rejects tl.static_assert of int1: the test must be a Python bool -/
#guard_msgs in
def assertedRuntime : ComputeKernel := triton {
  p = tl.program_id(0)
  tl.static_assert(p == 4)
}

/-! One integer type for a variable. -/

/-- error: Triton rejects the values of `r` after this `if`: it was int32 before and becomes uint32 -/
#guard_msgs in
def branchTypes (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u32) {
  p = tl.program_id(0)
  i = tl.load(I)
  u = tl.load(U)
  r = i
  if p > 1:
    r = u
}

/-- error: Triton rejects the change of `r` in this loop: it is int32 before the loop and becomes uint32 -/
#guard_msgs in
def loopTypes (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u32) {
  i = tl.load(I)
  u = tl.load(U)
  r = i
  for k in range(4):
    r = u
}

end
/-! `.to` on a load reads its target as `.to` on a variable does: another
variable's type converts, and a name that is no type is an error. -/

def loadToVariableType (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  h = tl.load(H)
  y = tl.load(X).to(h.dtype)
  tl.store(H, y)
}
def loadToWrittenType (X H : RegionName) : ComputeKernel := triton (X : *fp32, H : *fp16) {
  h = tl.load(H)
  y = tl.load(X).to(tl.float16)
  tl.store(H, y)
}
example : loadToVariableType = loadToWrittenType := rfl

/-- error: tl.float8e4b15: the DSL does not support this name -/
#guard_msgs in
def loadToUnknownType (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X).to(tl.float8e4b15)
  tl.store(X, y)
}

/-- error: tl.int33: Triton 3.7.1 has no such name -/
#guard_msgs in
def maskedLoadToUnknownType (X : RegionName) : ComputeKernel := triton (X : *i32) {
  y = tl.load(X, mask=tl.program_id(0) > 0, other=0).to(tl.int33)
  tl.store(X, y)
}

end VeriTile.Tests.OperandTypes
