import VeriTile.Triton
import VeriTile.Meta.StatementAudit
namespace VeriTile.Tests.FPDotRebinding
open VeriTile.Triton

def dotSource (A B : RegionName) : ComputeKernel := triton (A : *fp32, B : *fp32) {
  i = tl.arange(0, 16)
  a = tl.load(A + i[:, None] * 16 + i[None, :])
  b = tl.load(B + i[:, None] * 16 + i[None, :])
  score = tl.dot(a, b, allow_tf32=False)
  square = score * score
}

def isFP32Assignment : Option ComputeStmt → Bool
  | some (.assign _ _ _ (.compute (.alg .fp32 _))) => Bool.true
  | _ => Bool.false

/-- No later fp32 operand conceals lost precision on either the dot or its
result: both use the explicitly supplied source float32 type. -/
theorem dot_and_result_keep_precision (A B : RegionName) :
    isFP32Assignment ((dotSource A B).surfaceBody[3]?) = Bool.true ∧
    isFP32Assignment ((dotSource A B).surfaceBody[4]?) = Bool.true := ⟨rfl,rfl⟩

def reboundSource (dtype : FloatDType) (A B Z S : RegionName) (count : Nat) : ComputeKernel :=
    triton (A : *DTYPE, B : *i32, Z : *i32, S : *DTYPE) {
  a = tl.load(A)
  b = tl.load(B)
  zeros = tl.load(Z)
  scales = tl.load(S)
  nibble = (b >> count) & 15
  zeros = (zeros >> count) & 15
  zeros = zeros.to(DTYPE) * scales
  b = (nibble.to(DTYPE) * scales).to(a.dtype)
}

def isFloatAssignment (dtype : TileDType) : Option ComputeStmt → Bool
  | some (.assign actual _ _ _) => actual == dtype
  | _ => Bool.false

/-- Reusing a signed packed-word name for an explicitly converted half value
must not force the floating expression back through Nat address inference. The first
statement excludes fp8, which Triton rejects here. -/
theorem rebound_registers_keep_float16 (A B Z S : RegionName) (count : Nat) :
    isFloatAssignment .fp16 ((reboundSource .fp16 A B Z S count).surfaceBody[7]?) = Bool.true ∧
    isFloatAssignment .fp16 ((reboundSource .fp16 A B Z S count).surfaceBody[8]?) = Bool.true := ⟨rfl,rfl⟩

#axiomsClean dot_and_result_keep_precision
#axiomsClean rebound_registers_keep_float16
end VeriTile.Tests.FPDotRebinding
