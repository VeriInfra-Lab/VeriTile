import VeriTile.Triton.DSL

namespace VeriTile.Tests.ForwardPointerJoinNegative
open VeriTile.Triton

/-- error: pointer `B` has no element type. Triton takes it from the call: declare it before the body, `triton (B : *fp32) { … }`, or in the call signature -/
#guard_msgs in
def unknownBound (A B Y : RegionName) (flag : Bool) : ComputeKernel :=
    triton (A : *fp16, Y : *fp16) {
      if flag:
        p = A + 0
      else:
        p = B + 0
      value = tl.load(p)
      tl.store(Y, (value).to(tl.float16))
    }

/-- Each value of a compile-time condition is a program of its own, and the load
has the type of the pointer in that program. -/
def nestedTypes (A B Y : RegionName) (outer innerLeft innerRight : Bool) : ComputeKernel :=
    triton (A : *fp16, B : *bf16, Y : *fp16) {
      if outer:
        if innerLeft:
          p = A + 0
      else:
        if innerRight:
          p = B + 0
      value = tl.load(p)
      tl.store(Y, (value).to(tl.float16))
    }

/-- The type of each load assigned to a register, on both sides of a choice. -/
@[simp] def loads : List ComputeStmt → List TileDType
  | [] => []
  | .assign d _ _ (.alg (.load ..)) :: rest => d :: loads rest
  | .ifThenElse _ yes no :: rest => loads yes ++ loads no ++ loads rest
  | _ :: rest => loads rest

example (A B Y : RegionName) (outer innerLeft innerRight : Bool) :
    loads (nestedTypes A B Y outer innerLeft innerRight).surfaceBody = [.fp16, .bf16] := by
  simp [nestedTypes, ComputeKernel.surfaceBody, loads]

/-- error: Triton rejects the values of `p` after this `if`: it is a pointer to fp16 in one arm and a pointer to bf16 in the other -/
#guard_msgs in
def runtimeConflict (A B Y : RegionName) (N : Int) : ComputeKernel :=
    triton (A : *fp16, B : *bf16, Y : *fp16, N : i32 := N) {
      if N > 0:
        p = A + 0
      else:
        p = B + 0
      value = tl.load(p)
      tl.store(Y, (value).to(tl.float16))
    }

end VeriTile.Tests.ForwardPointerJoinNegative
