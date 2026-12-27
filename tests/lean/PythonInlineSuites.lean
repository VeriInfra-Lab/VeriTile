import VeriTile.Triton.DSL.CallSignature
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.PythonInlineSuites
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("X",.fp32),("Y",.fp32)]
  constexpr := ["B","ENABLED"]

def copied (enabled : Bool) (X Y : RegionName) (B : Nat) : ComputeKernel :=
  let ENABLED := enabled
  with_triton_signature signature in triton {
    offsets = tl.arange(0, B,)
    x = tl.load(X + offsets,)
    if ENABLED: x = x * 2.0
    if not ENABLED: x = x + 1.0
    tl.store(Y + offsets, x,)
  }

/-- Both source conditions remain in order. The ordinary constexpr machinery
selects the same complete typed program for every caller flag and shape. -/
theorem complete_program (enabled : Bool) (X Y : RegionName) (B : Nat) :
    copied enabled X Y B =
      (let ENABLED := enabled
       with_triton_signature signature in triton {
         offsets = tl.arange(0, B)
         x = tl.load(X + offsets)
         if ENABLED:
           x = x * 2.0
         if not ENABLED:
           x = x + 1.0
         tl.store(Y + offsets, x)
       }) := rfl

def branches (enabled : Bool) (X Y : RegionName) (B : Nat) : ComputeKernel :=
  let ENABLED := enabled
  with_triton_signature signature in triton {
    offsets = tl.arange(0, B)
    x = tl.load(X + offsets)
    if ENABLED: x = x * 2.0  # keep the original Python comment
    else: x = x + 1.0
    tl.store(Y + offsets, x)
  }

theorem complete_branches (enabled : Bool) (X Y : RegionName) (B : Nat) :
    branches enabled X Y B =
      (let ENABLED := enabled
       with_triton_signature signature in triton {
         offsets = tl.arange(0, B)
         x = tl.load(X + offsets)
         if ENABLED:
           x = x * 2.0
         else:
           x = x + 1.0
         tl.store(Y + offsets, x)
       }) := rfl

/-! A `:` in a string or an index does not end a header, and a name in a string
or a comment is no name. -/

def colons (X Y : RegionName) (B : Nat) : ComputeKernel :=
  let ENABLED := Bool.true
  with_triton_signature signature in triton {
    x = tl.load(X + tl.arange(0, B))
    if tl.sum(x[:, None]) > 0.0: tl.device_print("if a: partial", x)  # partial: x
    tl.store(Y + tl.arange(0, B), x)
  }

example (X Y : RegionName) (B : Nat) : colons X Y B =
    (let ENABLED := Bool.true
     with_triton_signature signature in triton {
       x = tl.load(X + tl.arange(0, B))
       if tl.sum(x[:, None]) > 0.0:
         tl.device_print("if a: partial", x)
       tl.store(Y + tl.arange(0, B), x)
     }) := rfl

def reserved (X Y : RegionName) (B : Nat) : ComputeKernel :=
  let ENABLED := Bool.true
  with_triton_signature signature in triton {
    partial = tl.load(X + tl.arange(0, B))
    tl.store(Y + tl.arange(0, B), partial)
  }

theorem original_identifier (X Y : RegionName) (B : Nat) : reserved X Y B =
    lowered_triton (X : *fp32, Y : *fp32) {
      «partial» = tl.load(X + tl.arange(0, B))
      tl.store(Y + tl.arange(0, B), «partial»)
    } := rfl

#axiomsClean original_identifier

#axiomsClean complete_program
#axiomsClean complete_branches
end VeriTile.Tests.PythonInlineSuites
