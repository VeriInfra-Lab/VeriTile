import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.InlineAsmWordAdd

/-! The modelled `add.u32 $0, $1, $2;` inline assembly adds the 32-bit
patterns of its operands. Triton 3.7.1 passes an fp32 operand's bits to the
assembly; the source language used to add the float values and convert the
sum. Only int32 and uint32 operands are accepted now. -/
namespace VeriTile.Tests.InlineAsmWordOperands
open VeriTile.Triton

def signature : CallSignature where
  pointers := [("I", .i32), ("X", .fp32), ("O", .i32)]
  constexpr := ["B"]
  readPorts := ["I", "X"]
  writePorts := ["O"]

def onInts (I X O : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    off = tl.arange(0, B)
    i = tl.load(I + off)
    e = tl.inline_asm_elementwise("add.u32 $0, $1, $2;", constraints="=r,r,r", args=[i, i], dtype=tl.int32, is_pure=True, pack=1)
    tl.store(O + off, e)
  }

def onIntsExplicit (I X O : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    off = tl.arange(0, B)
    i = tl.load(I + off)
    e = ((i + i).to(tl.uint32)).to(tl.int32)
    tl.store(O + off, e)
  }

example (I X O : RegionName) (B : Nat) :
    (onInts I X O B).surfaceBody = (onIntsExplicit I X O B).surfaceBody := rfl

/-- error: tl.inline_asm_elementwise: an operand that is not a 32-bit integer; the assembly adds its bit pattern, which is modelled only for int32 and uint32 operands -/
#guard_msgs in
def onFloats (I X O : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    off = tl.arange(0, B)
    x = tl.load(X + off)
    e = tl.inline_asm_elementwise("add.u32 $0, $1, $2;", constraints="=r,r,r", args=[x, x], dtype=tl.int32, is_pure=True, pack=1)
    tl.store(O + off, e)
  }

end VeriTile.Tests.InlineAsmWordOperands
