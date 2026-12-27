import VeriTile.Triton
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Source

/-!
Forms of a pasted Python source that Triton 3.7.1 compiles and the DSL used
to reject: the Boolean keywords of `tl.range` (with `disable_licm`),
`reverse=`, `descending=`, `return_indices=False`, `bitcast=` on `.to`, a
conditional expression without its own parentheses, and `tl.condition`
around the condition of a `while`. Each was compiled by
Triton 3.7.1 on an RTX 4090.
-/
namespace VeriTile.Tests.PastedSourceKeywords
open VeriTile.Triton
set_option linter.unusedVariables false

def sig : CallSignature where
  pointers := [("A", .fp32), ("I", .i32)]
  scalars := [("N", .i32)]
  readPorts := ["A", "I"]
  writePorts := ["A", "I"]

#guard_msgs in
def rangeKeywords (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    o = tl.arange(0, 8)
    for i in tl.range(0, 4, 1, num_stages=2, flatten=True, warp_specialize=False, disallow_acc_multi_buffer=True, disable_licm=False):
        tl.store(A + o + i * 8, tl.load(A + o))
  }

#guard_msgs in
def scanDirection (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    o = tl.arange(0, 8)
    x = tl.load(A + o)
    tl.store(A + o, tl.cumsum(x, axis=0, reverse=True))
    tl.store(A + o + 8, tl.cumsum(x, axis=0, reverse=False))
  }

#guard_msgs in
def sortDirection (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    o = tl.arange(0, 8)
    x = tl.load(A + o)
    tl.store(A + o, tl.sort(x, descending=True))
    tl.store(A + o + 8, tl.sort(x, descending=False))
  }

#guard_msgs in
def valueOnly (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    o = tl.arange(0, 8)
    x = tl.load(A + o)
    tl.store(A, tl.max(x, axis=0, return_indices=False))
  }

#guard_msgs in
def bitcasts (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    o = tl.arange(0, 8)
    x = tl.load(A + o)
    tl.store(I + o, x.to(tl.int32, bitcast=True))
    tl.store(I + o + 8, x.to(tl.int32, bitcast=False))
  }

#guard_msgs in
def conditionals (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    o = tl.arange(0, 8)
    p = tl.program_id(0)
    x = tl.load(A + o)
    y = x if p > 0 else x + 1.0
    z = 1.0 if p > 0 else 2.0
    q = p + 1 if p > 0 and p < 5 else p
    tl.store(A + o, x * 2.0 if p == 0 else y + z)
    tl.store(I, q)
  }

-- Under a condition that is a tensor a Python integer branch is an int32
-- tensor: it may be added to a pointer.
#guard_msgs in
def integerBranches (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    o = tl.arange(0, 8)
    q = A + (8 if N > 2 else 16)
    tl.store(q + o, tl.load(A + o))
    tl.store(A + (8 if N > 2 else 16) + o, tl.load(A + o))
  }

-- Triton 3.7.1: "Ternary expression with dynamic condition has inconsistent
-- types int32 and uint32".
/--
error: conditional expression: under a condition that is a tensor the two branches must have one integer type; Triton rejects this (inconsistent types)
-/
#guard_msgs in
def mixedBranches (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    p = tl.program_id(0)
    q = p if p > 0 else 3000000000
    tl.store(I, q)
  }

/-- error: tl.max: the DSL keeps the first of equal values only, `return_indices_tie_break_left=True` -/
#guard_msgs in
def fastTieBreak (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    o = tl.arange(0, 8)
    x = tl.load(A + o)
    v, k = tl.max(x, axis=0, return_indices=True, return_indices_tie_break_left=False)
    tl.store(A, v)
    tl.store(I, k)
  }

-- `tl.condition(c, disable_licm)` around the condition of a `while`: the loop
-- tests `c`. Triton takes any second argument and reads it as a compiler
-- hint; on an RTX 4090 each of these loops stores 1, 2, 3, 4 for `N = 4`.
#guard_msgs in
def conditionWrapper (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    i = 0
    while tl.condition(i < N):
        tl.store(I + i, i + 1)
        i += 1
    j = 0
    while tl.condition(j < N, True):
        tl.store(I + j, j + 1)
        j += 1
    k = 0
    while tl.condition(k < N, disable_licm=False):
        tl.store(I + k, k + 1)
        k += 1
    m = 0
    while tl.condition(arg1=m < N, disable_licm=N):
        tl.store(I + m, m + 1)
        m += 1
  }

-- The wrapper changes nothing: the kernel is the one with the bare condition.
def bareCondition (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    i = 0
    while i < N:
        tl.store(I + i, i + 1)
        i += 1
  }

def wrappedCondition (A I : RegionName) (N : Nat) : ComputeKernel :=
  with_triton_call sig call_args [N := N] in triton {
    i = 0
    while tl.condition(i < N, True):
        tl.store(I + i, i + 1)
        i += 1
  }

example (A I : RegionName) (N : Nat) : wrappedCondition A I N = bareCondition A I N := rfl

end VeriTile.Tests.PastedSourceKeywords
