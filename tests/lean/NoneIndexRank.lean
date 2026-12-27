import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature

/-! An index `x[…]` holds any number of `:` and `None`. Triton 3.7.1 reads the
entries from the left and inserts a unit axis at the position of each `None`:
`m[:, None]` of shape `[2, 4]` is `[2, 1, 4]`. The shapes below are the ones
`y.shape` has when Triton 3.7.1 compiles the same expression. -/
namespace VeriTile.Tests.NoneIndexRank
open VeriTile.Triton

private def lastShape (kernel : ComputeKernel) : Option (List Nat) :=
  kernel.surfaceBody.getLast?.map fun statement =>
    match statement with
    | .assign _ shape _ _ => shape
    | _ => []

local syntax "index_shapes " ident ("| " "[" tritonIndex,+,? "]" " => " term)+ : command
set_option hygiene false in
local macro_rules
  | `(index_shapes $value:ident $[| [$index:tritonIndex,*] => $shape:term]*) => do
      let checks ← (index.zip shape).mapM fun (entries, expected) => `(command|
        example : lastShape (lowered_triton (X : *fp32) {
          scalar = tl.load(X)
          vector = tl.load(X + tl.arange(0, 4))
          matrix = tl.reshape(tl.load(X + tl.arange(0, 8)), [2, 4])
          cube = tl.reshape(tl.load(X + tl.arange(0, 16)), [2, 2, 4])
          y = $value:ident[$entries:tritonIndex,*]
        }) = some $expected := rfl)
      return Lean.mkNullNode checks

variable (X : RegionName)

index_shapes scalar
  | [:] => []
  | [None] => [1]
  | [:, :] => []
  | [:, None] => [1]
  | [None, :] => [1]
  | [None, None] => [1, 1]
  | [:, :, :] => []
  | [:, :, None] => [1]
  | [:, None, :] => [1]
  | [None, :, :] => [1]
  | [None, None, :] => [1, 1]
  | [None, None, None] => [1, 1, 1]

index_shapes vector
  | [:] => [4]
  | [None] => [1, 4]
  | [:, :] => [4]
  | [:, None] => [4, 1]
  | [None, :] => [1, 4]
  | [None, None] => [1, 1, 4]
  | [:, :, :] => [4]
  | [:, None, :] => [4, 1]
  | [:, None, None] => [4, 1, 1]
  | [None, :, :] => [1, 4]
  | [None, :, None] => [1, 4, 1]
  | [None, None, :] => [1, 1, 4]
  | [None, None, None] => [1, 1, 1, 4]
  | [:,] => [4]
  | [None,] => [1, 4]
  | [:, None,] => [4, 1]

index_shapes matrix
  | [:] => [2, 4]
  | [None] => [1, 2, 4]
  | [:, :] => [2, 4]
  | [:, None] => [2, 1, 4]
  | [None, :] => [1, 2, 4]
  | [None, None] => [1, 1, 2, 4]
  | [:, :, :] => [2, 4]
  | [:, :, None] => [2, 4, 1]
  | [:, None, :] => [2, 1, 4]
  | [:, None, None] => [2, 1, 1, 4]
  | [None, :, :] => [1, 2, 4]
  | [None, :, None] => [1, 2, 1, 4]
  | [None, None, :] => [1, 1, 2, 4]
  | [None, None, None] => [1, 1, 1, 2, 4]
  | [:, :, :, :] => [2, 4]
  | [:, :, None, :] => [2, 4, 1]
  | [:, :, None, None] => [2, 4, 1, 1]
  | [:, None, :, :] => [2, 1, 4]
  | [:, None, :, None] => [2, 1, 4, 1]
  | [:, None, None, :] => [2, 1, 1, 4]
  | [:, None, None, None] => [2, 1, 1, 1, 4]
  | [None, :, :, :] => [1, 2, 4]
  | [None, :, :, None] => [1, 2, 4, 1]
  | [None, :, None, :] => [1, 2, 1, 4]
  | [None, :, None, None] => [1, 2, 1, 1, 4]
  | [None, None, :, :] => [1, 1, 2, 4]
  | [None, None, :, None] => [1, 1, 2, 1, 4]
  | [None, None, None, :] => [1, 1, 1, 2, 4]
  | [None, None, None, None] => [1, 1, 1, 1, 2, 4]

index_shapes cube
  | [:] => [2, 2, 4]
  | [None] => [1, 2, 2, 4]
  | [:, :] => [2, 2, 4]
  | [:, None] => [2, 1, 2, 4]
  | [None, :] => [1, 2, 2, 4]
  | [None, None] => [1, 1, 2, 2, 4]
  | [:, :, :] => [2, 2, 4]
  | [:, :, None] => [2, 2, 1, 4]
  | [:, None, :] => [2, 1, 2, 4]
  | [:, None, None] => [2, 1, 1, 2, 4]
  | [None, :, :] => [1, 2, 2, 4]
  | [None, :, None] => [1, 2, 1, 2, 4]
  | [None, None, :] => [1, 1, 2, 2, 4]
  | [None, None, None] => [1, 1, 1, 2, 2, 4]

/-- The index is `tl.expand_dims` at each `None`, precision included. -/
def indexed (X : RegionName) : ComputeKernel := triton (X : *bf16) {
  v = tl.load(X + tl.arange(0, 4))
  y = v[None, :, None] + v[:, None, None]
}

def expanded (X : RegionName) : ComputeKernel := triton (X : *bf16) {
  v = tl.load(X + tl.arange(0, 4))
  y = tl.expand_dims(tl.expand_dims(v, 0), 2) + tl.expand_dims(tl.expand_dims(v, 1), 2)
}

example : indexed X = expanded X := rfl

/-- Offsets of a rank-4 load, written with one index each. -/
def rankFour (X O : RegionName) : ComputeKernel := triton (X : *fp32, O : *fp32) {
  o = tl.arange(0, 2)
  p = o[:, None, None, None] * 8 + o[None, :, None, None] * 4 + o[None, None, :, None] * 2 + o[None, None, None, :]
  tl.store(O + p, tl.load(X + p))
}

/-- error: index: `None` at position 2 of a tensor of rank 1; Triton rejects this -/
#guard_msgs in
def pastLastAxis (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  v = tl.load(X + tl.arange(0, 4))
  y = v[:, :, None]
}

/-- error: index: `None` at position 2 of a tensor of rank 1; Triton rejects this -/
#guard_msgs in
def scalarPastLastAxis (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  s = tl.load(X)
  y = s[:, None, None]
}

/-- error: index: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def pythonInteger (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = (3)[None]
}

/-- error: index: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def pythonFloat (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = (1.5)[None]
}

/-- error: index: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def constexprIndex (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = K[None]
}

/-- error: index: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def constexprSlice (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = K[:]
}

/-- error: index: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def constexprArithmetic (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = (K * 2)[None]
}

/-- error: index: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def constexprComparison (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = (K == 5)[None]
}

/-- error: index: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def staticRangeIndex (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  for i in tl.static_range(0, 3):
    y = i[None]
}

/-- error: tl.reshape: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def constexprReshape (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = tl.reshape(K, [1])
}

/-- error: tl.broadcast_to: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def constexprBroadcast (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = tl.broadcast_to(K, [1])
}

/-- error: tl.unsqueeze: a compile-time constant is not a tensor; Triton rejects this. Assign it to a variable first -/
#guard_msgs in
def constexprUnsqueeze (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  y = tl.unsqueeze(K, 0)
}

/-- error: tl.reshape: a scalar tensor cannot be reshaped; Triton rejects this. Use tl.expand_dims -/
#guard_msgs in
def scalarReshape (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  s = tl.load(X)
  y = tl.reshape(s, [1])
}

/-- error: tl.unsqueeze: a scalar tensor cannot be reshaped; Triton rejects this. Use tl.expand_dims -/
#guard_msgs in
def scalarUnsqueeze (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  s = tl.load(X)
  y = tl.unsqueeze(s, 0)
}

/-- A variable holding the constant is a tensor, `tl.expand_dims` takes the
constant itself, and a runtime argument is a tensor. -/
def constexprVariable (X : RegionName) (K : Nat) : ComputeKernel := triton (X : *i32) {
  a = K
  y = a[None] + tl.expand_dims(K, 0)
  tl.store(X + tl.arange(0, 1), y)
}

def signature : VeriTile.Triton.CallSignature where
  pointers := [("X", .i32)]
  scalars := [("n", .i32)]
  writePorts := ["X"]

def runtimeArgument (X : RegionName) (n : Int) : ComputeKernel :=
  with_triton_call signature call_args [n := n] in triton {
    tl.store(X + tl.arange(0, 1), n[None])
  }

end VeriTile.Tests.NoneIndexRank
