import VeriTile.Triton.DSL.CallSignature

/-! Spellings that Triton 3.7.1 rejects and that would change the kernel are
rejected, in a handwritten body and in a pasted one. -/
namespace VeriTile.Tests.TritonOnlySpellings
open VeriTile.Triton
open Lean Elab Command

/-- `#rejects_source "…" "…"`: the text does not parse, with this message. A
pasted body is read as raw text, so its rejections are parse errors. -/
elab "#rejects_source " source:str message:str : command => do
  match Parser.runParserCategory (← getEnv) `command source.getString with
  | .ok _ => throwErrorAt source "the source is accepted"
  | .error error =>
      unless (error.splitOn message.getString).length > 1 do
        throwErrorAt source "another error: {error}"

/-! A fill without a dtype. -/

/-- error: tl.zeros: missing a required argument: 'dtype'; Triton takes tl.zeros(shape, dtype) -/
#guard_msgs (error) in
def zeros : ComputeKernel := triton {
  z = tl.zeros([4])
}

/-- error: tl.full: missing a required argument: 'dtype'; Triton takes tl.full(shape, value, dtype) -/
#guard_msgs (error) in
def full : ComputeKernel := triton {
  z = tl.full([4], 1.0)
}

/-! `-inf` is the negation of a variable `inf`, as in Python. -/

/-- error: Unknown identifier `inf` -/
#guard_msgs (error) in
def infinity (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  y = tl.where(x > 0.0, x, -inf)
}

def infinityVariable (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  inf = float("inf")
  x = tl.load(X)
  y = tl.where(x > 0.0, x, -inf)
}

/-! `tl.toReal` is not a function. -/

/-- error: tl.toReal: Triton 3.7.1 has no such function; write x.to(tl.float32) -/
#guard_msgs (error) in
def toReal (X : RegionName) : ComputeKernel := triton (X : *i32) {
  x = tl.load(X)
  y = tl.toReal(x)
}

/-! The same names in a pasted body. A comment or a string is not source. -/

def signature : Triton.CallSignature where
  pointers := [("X", .fp32), ("O", .fp32)]

def commented (X O : RegionName) : ComputeKernel :=
  with_triton_signature signature in triton {
    # not tl.toReal(x), not tl.bitcast(x, tl.int32)
    x = tl.load(X)
    tl.store(O, x)
  }

/-- error: tl.zeros: missing a required argument: 'dtype'; Triton takes tl.zeros(shape, dtype) -/
#guard_msgs (error) in
def pastedZeros (X O : RegionName) : ComputeKernel :=
  with_triton_signature signature in triton {
    x = tl.load(X)
    z = tl.zeros((4,))
    tl.store(O, x)
  }

#rejects_source "def a := with_triton_signature signature in triton {
    y = tl.toReal(tl.load(X))
  }" "tl.toReal: Triton 3.7.1 has no such function"
#rejects_source "def a := with_triton_signature signature in triton {
    y = tl.logical_not(tl.load(X) > 0.0)
  }" "tl.logical_not: Triton 3.7.1 has no such function"
#rejects_source "def a := with_triton_signature signature in triton {
    y = tl.bitcast(tl.load(X), tl.int32)
  }" "tl.bitcast: Triton 3.7.1 has no such function"
#rejects_source "def a := with_triton_signature signature in triton {
    tl.ports inputs=[X], outputs=[O]
  }" "tl.ports is not Triton source"
#rejects_source "def a := with_triton_signature signature in triton {
    tl.param n : tl.int64
  }" "tl.param is not Triton source"

/-! A shape of one dimension is the tuple `(4,)`. -/

def oneDimension (X O : RegionName) : ComputeKernel :=
  with_triton_signature signature in triton {
    z = tl.zeros((4,), tl.float32)
    w = tl.full((4,), 1.0, tl.float32)
    y = tl.reshape(z + w, (4,))
    tl.store(O + tl.arange(0, 4), y)
  }

/-! `tl.split` is a statement with two results. -/

def halves (X O : RegionName) : ComputeKernel := triton (X : *fp32, O : *fp32) {
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  if tl.program_id(0) > 0:
    left, right = tl.split(tl.reshape(x, [2, 2]))
    x = tl.join(right, left).reshape(4)
  _, last = tl.split(tl.reshape(x, [2, 2]))
  tl.store(O + tl.arange(0, 2), last)
}

/-- The operand is read before either name is assigned. -/
def reusedName (X O : RegionName) : ComputeKernel := triton (X : *fp32, O : *fp32) {
  x = tl.reshape(tl.load(X + tl.arange(0, 4)), [2, 2])
  x, y = tl.split(x)
  tl.store(O + tl.arange(0, 2), x + y)
}

/-- error: expected ')' -/
#guard_msgs (error) in
def splitAxis : ComputeKernel := triton {
  y = tl.split(tl.zeros([2, 2], tl.float32), 0)
}

/-! Names the passes of the DSL use between themselves. -/

/-- error: tl.source_integer is internal to the DSL; Triton has no such name: state the type of the argument in the header, `triton (seed : i32 := value) { … }`, or in the call signature -/
#guard_msgs (error) in
def sourceInteger (s : Int) : ComputeKernel := triton {
  seed = s
  tl.source_integer seed = tl.int32
}

/-- error: tl.call_signature is internal to the DSL; Triton has no such name: use `with_triton_call` -/
#guard_msgs (error) in
def callSignature : ComputeKernel := triton {
  tl.call_signature
}

/-- error: tl.lowered_while is internal to the DSL; Triton has no such name: write the `while` loop -/
#guard_msgs (error) in
def loweredWhile : ComputeKernel := triton {
  i = 0
  for i in range(i, 4):
    tl.lowered_while i
    i += 1
}

/-- error: tl.__split_part is internal to the DSL; Triton has no such name -/
#guard_msgs (error) in
def splitPart (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  y = tl.__split_part(tl.reshape(tl.load(X + tl.arange(0, 4)), [2, 2]), 0)
}

#rejects_source "def a := with_triton_signature signature in triton {
    tl.store(O, tl.implicit_store_cast(tl.load(X), tl.float32))
  }" "tl.implicit_store_cast is internal to the DSL"
#rejects_source "def a := with_triton_signature signature in triton {
    y = tl.__unsanitized(tl.program_id(0))
  }" "is internal to the DSL"

/-! An integer argument with its value stands in the header. -/

def seeded (Y : RegionName) (s : Int) (n : Nat) : ComputeKernel :=
  triton (Y : *fp32, seed : i32 := s, count : u32 := n) {
    o = tl.arange(0, 4)
    tl.store(Y + o, tl.rand(seed, o))
  }

/-- error: a value in the header is for an integer argument of type i32, i64, u32 or u64 -/
#guard_msgs (error) in
def floatValue (q : Int) : ComputeKernel := triton (gain : fp32 := q) {
  y = gain
}

end VeriTile.Tests.TritonOnlySpellings
