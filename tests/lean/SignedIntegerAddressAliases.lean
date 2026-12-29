import tests.lean.SignedIntegerAddressAliasReference
import VeriTile.Triton.DSL.ScalarInt64While
import VeriTile.Triton.Float.Structural
import VeriTile.Meta.StatementAudit
namespace VeriTile.Tests.SignedIntegerAddressAliases
open VeriTile.Triton FP.Structural
open SignedIntegerAddressAliasReference (signature)
noncomputable section

def scalar (X Y : RegionName) (base B : Nat) : ComputeKernel :=
  with_triton_signature signature pointer_offsets [X := base] in triton {
    offsets = start + stride
    value = tl.load(X + offsets)
    tl.store(Y, value)
  }

def vector (X Y : RegionName) (base B : Nat) : ComputeKernel :=
  with_triton_signature signature pointer_offsets [X := base] in triton {
    columns = tl.arange(0, B).to(tl.int64)
    mask = columns < N
    offsets = start + stride * tl.where(mask, columns, 0)
    values = tl.load(X + offsets, mask=mask, other=0)
    tl.store(Y + columns, values, mask=mask)
  }

theorem scalar_complete : scalar=SignedIntegerAddressAliasReference.scalar := by rfl
theorem vector_complete : vector=SignedIntegerAddressAliasReference.vector := by rfl

/-- A negative signed displacement is added to the caller base before the
complete memory coordinate is projected. Regions may alias arbitrarily. The
int64 sum `start + stride` wraps in Triton; the hypothesis keeps it in range.
The access is at or after the first element of the tensor: before it, the
access has no value. -/
theorem scalar_address {A : Type} [Inhabited A] (M : Algebra A) [M.ExactInt]
    (X Y : RegionName) (base B : Nat) (start stride : Int) (s : State A)
    (hs : s.regs .int [] "start"=some (fun _=>start))
    (ht : s.regs .int [] "stride"=some (fun _=>stride))
    (hr : -9223372036854775808 ≤ start + stride ∧ start + stride < 9223372036854775808)
    (hnn : 0 ≤ (base : Int) + (start + stride)) :
    ∃ t, exec M (scalar X Y base B) s=some t ∧
      t.mem Y 0=.mk .real (M.fp32Load ((s.mem X ((base : Int)+(start+stride)).toNat).read .real)) := by
  simp [scalar,exec,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,store,Option.bind,numeric,bop,Region.cast,
    ComputeDType.eraseDType,State.setReg,State.write,hs,ht,hr,hnn]

/-- error: Triton rejects `+` between a pointer to fp32 and fp32: the offset of a pointer must be an integer -/
#guard_msgs (error) in
example (X Y : RegionName) (base B : Nat) : ComputeKernel :=
  with_triton_signature signature pointer_offsets [X := base] in triton {
    offsets = start + tl.load(X)
    value = tl.load(X + offsets)
    tl.store(Y, value)
  }

#axiomsClean scalar_complete
#axiomsClean vector_complete
#axiomsClean scalar_address
end
end VeriTile.Tests.SignedIntegerAddressAliases
