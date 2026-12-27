import VeriTile.Triton.DSL

/-! Operand types that Triton 3.7.1 rejects, each checked against the compiler
(see "Python spellings" in `documents/TritonSubset.md`). The accepted form
stands beside the rejected one. -/

namespace VeriTile.Tests.OperandTypes
open VeriTile.Triton

noncomputable section

/-- error: tl.exp: Triton takes a floating operand here and rejects an integer. Write a float, or convert with tl.cast(x, tl.float32) -/
#guard_msgs in
def expOfInteger : ComputeKernel := triton { y = tl.exp(1) }

def expOfFloat : ComputeKernel := triton { y = tl.exp(1.0) }

/-- error: tl.sqrt: Triton takes a floating operand here and rejects an integer. Write a float, or convert with tl.cast(x, tl.float32) -/
#guard_msgs in
def sqrtOfConstant (K : Nat) : ComputeKernel := triton { y = tl.sqrt(K) }

/-- error: libdevice.tanh: Triton takes a floating operand here and rejects an integer. Write a float, or convert with tl.cast(x, tl.float32) -/
#guard_msgs in
def tanhOfInteger : ComputeKernel := triton { y = libdevice.tanh(2) }

/-- error: tl.div_rn: Triton takes fp32 operands only and rejects an integer tensor; convert it with .to(tl.float32) -/
#guard_msgs in
def divRnInteger (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.program_id(0)
  y = tl.div_rn(tl.load(X), p)
}

/-- error: tl.join: the two tensors have different element types; Triton rejects this. Convert one of them explicitly -/
#guard_msgs in
def joinPrecisions (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp64) {
  a = tl.load(X)
  b = tl.load(Y)
  y = tl.join(a, b)
}

/-- error: true division: Triton rejects `/`, `//` and `%` between a signed and an unsigned integer. Convert one of them explicitly -/
#guard_msgs in
def unsignedByProgramId (U : RegionName) : ComputeKernel := triton (U : *u32) {
  p = tl.program_id(0)
  u = tl.load(U)
  y = u / p
}

/-- error: a bitcast from a type of 64 bits to one of 32 bits; Triton rejects this -/
#guard_msgs in
def bitcastSize (Y : RegionName) : ComputeKernel := triton (Y : *fp64) {
  b = tl.load(Y)
  y = b.to(tl.int32, bitcast=True)
}

/-- error: tl.multiple_of: the value must be an integer known when the kernel is compiled; Triton rejects this -/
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

/-- error: tl.reduce_or: missing a required argument: 'axis'; Triton takes tl.reduce_or(x, axis) -/
#guard_msgs in
def reduceOrAxis : ComputeKernel := triton {
  o = tl.arange(0, 4)
  y = tl.reduce_or(o)
}

/-- error: `1.0` is a constexpr number, which has no members in Triton; write tl.cast(1.0, dtype) -/
#guard_msgs in
def numberMember : ComputeKernel := triton { y = (1.0).to(tl.float32) }

/-- error: `K` is a constexpr number, which has no members in Triton; write tl.cast(K, dtype) -/
#guard_msgs in
def constantMember (K : Nat) : ComputeKernel := triton { y = K.to(tl.float32) }

/-- error: Attribute assignment is not supported in Triton -/
#guard_msgs in
def attributeAssignment : ComputeKernel := triton { x.y = 1 }

/-- error: Triton source writes `True`, not `true` -/
#guard_msgs in
def lowerCaseTrue : ComputeKernel := triton { y = true }

/-- error: a Python float is not a condition in Triton: `if` takes an integer, a Bool or a tensor -/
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

/-- error: tl.static_assert: `p` has no value when the kernel is compiled; Triton rejects this -/
#guard_msgs in
def assertedRuntime : ComputeKernel := triton {
  p = tl.program_id(0)
  tl.static_assert(p == 4)
}

/-! One integer type for a variable. -/

/-- error: if: `r` is an integer of one type on one path through this `if` and of another type on the other; Triton rejects that. Convert one of them explicitly -/
#guard_msgs in
def branchTypes (I U : RegionName) : ComputeKernel := triton (I : *i32, U : *u32) {
  p = tl.program_id(0)
  i = tl.load(I)
  u = tl.load(U)
  r = i
  if p > 1:
    r = u
}

/-- error: loop: `r` enters the loop as an integer of one type and the body assigns it another; Triton rejects that. Convert it explicitly -/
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

/-- error: .to(tl.float8e4b15): this 8-bit type of Triton is not modeled -/
#guard_msgs in
def loadToUnknownType (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.load(X).to(tl.float8e4b15)
  tl.store(X, y)
}

/-- error: .to(tl.int33): `tl.int33` is not a type of Triton 3.7.1 -/
#guard_msgs in
def maskedLoadToUnknownType (X : RegionName) : ComputeKernel := triton (X : *i32) {
  y = tl.load(X, mask=tl.program_id(0) > 0, other=0).to(tl.int33)
  tl.store(X, y)
}

end VeriTile.Tests.OperandTypes
