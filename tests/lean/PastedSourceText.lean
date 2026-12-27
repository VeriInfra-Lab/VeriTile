import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.SourceProcedures
import VeriTile.Triton.DSL.StaticRanges

/-! A body pasted below a call signature binds its names as a handwritten one
does, also with the modules for pasted bodies imported. -/
namespace VeriTile.Tests.PastedSourceText
open VeriTile.Triton VeriTile.Triton.DSL
set_option linter.unusedVariables false

def signature : CallSignature where
  pointers := [("X", .fp32), ("Y", .fp32)]
  constexpr := ["n", "B"]

/-- The body advances its pointer arguments. -/
def pointers (X Y : RegionName) (n B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    for i in range(n):
        x = tl.load(X)
        tl.store(Y, x)
        X += 1
        Y = Y + B
  }
def pointersWritten (X Y : RegionName) (n B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    p = X
    q = Y
    for i in range(n):
        x = tl.load(p)
        tl.store(q, x)
        p += 1
        q = q + B
  }
example (X Y : RegionName) (n B : Nat) :
    (pointers X Y n B).surfaceBody.length = 3 ∧ (pointersWritten X Y n B).surfaceBody.length = 3 := ⟨rfl, rfl⟩

/-- A constexpr that the body assigns is a variable from there on. -/
def constant (X Y : RegionName) (n B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    n = n + 1
    tl.store(Y + n, 1.0)
  }
def constantWritten (X Y : RegionName) (n B : Nat) : ComputeKernel := triton (Y : *fp32) {
  n = n + 1
  tl.store(Y + n, 1.0)
}
example : constant = constantWritten := rfl

/-- Every value on the right is read before a target is assigned. -/
def swap (X Y : RegionName) (n B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    a = 1.0
    b = 2.0
    a, b = b, a
    for i in tl.static_range(tl.cdiv(n, B)):
        tl.store(Y + i, a)
  }

/-- error: a new line or `;` is missing before this statement -/
#guard_msgs (error) in
def oneLine (X Y : RegionName) (n B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    y = 1.0 z = y
    tl.store(Y, z)
  }

/-- The shape of a block as a tuple. -/
def shapes (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  a = tl.zeros((n,), tl.float32)
  b = tl.full((n, 2), 1.0, tl.float32)
  m: tl.constexpr = n * 2
  tl.store(X + tl.arange(0, n), a + m)
}
def shapesWritten (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  a = tl.zeros([n], dtype=tl.float32)
  b = tl.full([n, 2], 1.0, dtype=tl.float32)
  tl.store(X + tl.arange(0, n), a + n * 2)
}
example : shapes = shapesWritten := rfl

/-- A name that Lean reserves. -/
def reserved (X Y : RegionName) (n B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    end = tl.load(X)
    tl.store(Y, end)
  }

end VeriTile.Tests.PastedSourceText
