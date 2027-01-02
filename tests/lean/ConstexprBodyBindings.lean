import VeriTile.Triton.DSL.CallSignature
import VeriTile.Meta.StatementAudit
namespace VeriTile.Tests.ConstexprBodyBindings
open VeriTile.Triton

def aliases (T S BT BS : Nat) : ComputeKernel :=
  with_triton_signature ({constexpr:=["T","S","BT","BS"]} : CallSignature) in triton {
    NS: tl.constexpr = S // BS
    NT: tl.constexpr = T // BT
    count = NS * NT
  }
def explicitConstants (T S BT BS : Nat) : ComputeKernel := lowered_triton {
  count = $((S / BS : Nat)) * $((T / BT : Nat))
}
/-- The two Python divisions are checked before the aliased numbers are used. -/
example (T S BT BS : Nat) : aliases T S BT BS = .mk [] []
    (.ifThen (.lt .nat .nil (.natRequire
      (.constBool (decide (¬ BS = 0 ∧ ¬ BT = 0 ∧ S / BS * (T / BT) ≤ 18446744073709551615)))
      (.constNat 1)) (.constNat 0)) [] :: (explicitConstants T S BT BS).surfaceBody) := rfl

/-- error: `N` is not known when the kernel is compiled, and the value of a constexpr must be; drop the annotation -/
#guard_msgs in
example (B : Nat) : ComputeKernel :=
  with_triton_signature ({scalars:=[("N",.i64)],constexpr:=["B"]} : CallSignature) in triton {
    blocks: tl.constexpr = N // B
    value = blocks
  }

/-- As in Python, an assignment makes `N` a variable of the kernel. -/
example (N : Nat) : ComputeKernel :=
  with_triton_signature ({constexpr:=["N"]} : CallSignature) in triton {
    N = 0
  }

/-- error: `blocks` is read before the statement that defines it -/
#guard_msgs in
example (N : Nat) : ComputeKernel :=
  with_triton_signature ({constexpr:=["N"]} : CallSignature) in triton {
    value = blocks
    blocks: tl.constexpr = N // 2
  }

/-- So does a loop over the name; its bound is read before the loop starts. -/
example (N : Nat) : ComputeKernel :=
  with_triton_signature ({constexpr:=["N"]} : CallSignature) in triton {
    for N in range(0, N):
        value = N
  }
#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Tests.ConstexprBodyBindings
