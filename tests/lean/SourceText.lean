import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature

/-! The text inside `triton { … }` is Triton source: it is read as Python, and
a spelling of Lean is rejected where it stands. -/
namespace VeriTile.Tests.SourceText
open VeriTile.Triton
open Lean Elab Command
set_option linter.unusedVariables false

/-! Suites, comments, continued lines and `;`. -/

def suites (X Y : RegionName) (n B : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  # A comment with { braces }, $(marks) and := in it.
  offs = tl.arange(0, B)
  for i in range(0, n):
    x = tl.load(X + i * B + offs)  # x
    if i > 0:
      x = x + 1.0; x = x * 2.0
    elif i == 3: x = x - 1.0
    else:
      x = \
        x + 3.0
    tl.store(
      Y + i * B + offs,
      x)
}

def suitesLowered (X Y : RegionName) (n B : Nat) : ComputeKernel :=
  lowered_triton (X : *fp32, Y : *fp32) {
    offs = tl.arange(0, $(B))
    for i in range($(0), $(n)) {
      x = tl.load($(X) + i * $(B) + offs)
      if i > 0 {
        x = x + 1.0
        x = x * 2.0
      } else {
        if i == 3 {
          x = x - 1.0
        } else {
          x = x + 3.0
        }
      }
      tl.store($(Y) + i * $(B) + offs, x)
    }
  }
example : suites = suitesLowered := rfl

/-! Every form of `range`. -/

def ranges (Y : RegionName) (n k : Nat) : ComputeKernel := triton (Y : *i32) {
  for a in range(0, n): tl.store(Y + a, a)
  for b in range(0, n, 1): tl.store(Y + b, b)
  for c in range(n): tl.store(Y + c, c)
  for d in range(1, n + 1, k): tl.store(Y + d, d)
}
def rangesLowered (Y : RegionName) (n k : Nat) : ComputeKernel := lowered_triton (Y : *i32) {
  for a in range($(0), $(n)) { tl.store($(Y) + a, a) }
  for b in range($(0), $(n), 1) { tl.store($(Y) + b, b) }
  for c in range($(n)) { tl.store($(Y) + c, c) }
  for d in range(1, $(n) + 1, $(k)) { tl.store($(Y) + d, d) }
}
example : ranges = rangesLowered := rfl

/-! A Lean value enters by its name, with its type. -/

def constants (Y : RegionName) (k : Int) (r : ℝ) (b : Bool) : ComputeKernel := triton (Y : *fp32) {
  x = tl.full([4], r, tl.float32) * k
  if b:
    x = x + r
  tl.store(Y + tl.arange(0, 4), x)
}
def constantsLowered (Y : RegionName) (k : Int) (r : ℝ) (b : Bool) : ComputeKernel :=
  lowered_triton (Y : *fp32) {
    x = tl.full([4], $((r : ℝ)), tl.float32) * $((k : Int))
    if $((b : Bool)) {
      x = x + $((r : ℝ))
    }
    tl.store($(Y) + tl.arange(0, 4), x)
  }
example : constants = constantsLowered := rfl

/-- An assigned name belongs to the kernel, also when a Lean value has it. -/
def shadowed (Y : RegionName) (r : ℝ) : ComputeKernel := triton (Y : *fp32) {
  r = 2.0
  tl.store(Y, r + 1.0)
}
def shadowedExplicit (Y : RegionName) : ComputeKernel := triton (Y : *fp32) {
  r = 2.0
  tl.store(Y, r + 1.0)
}
example (Y : RegionName) (r : ℝ) : shadowed Y r = shadowedExplicit Y := rfl

/-! An argument that the body assigns is a variable from there on. A loop or an
`if` carries the new value, and a read before it is still the constexpr. -/

def pointerInLoop (X Y : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  for i in range(0, n):
    tl.store(Y + i, tl.load(X))
    X += 4
}
def pointerInLoopNamed (X Y : RegionName) (n : Nat) : ComputeKernel :=
  lowered_triton (X : *fp32, Y : *fp32) {
    X = $(X) + 0
    for i in range(0, $(n)) {
      tl.store($(Y) + i, tl.load(X))
      X += 4
    }
  }
example : pointerInLoop = pointerInLoopNamed := rfl

def countInIf (Y : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  o = tl.arange(0, n)
  if b:
    n = 2
  tl.store(Y + o, n)
}
/-- The path that assigns `n` reads the variable, the other one the constexpr. -/
def countInIfNamed (Y : RegionName) (k : Nat) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  o = tl.arange(0, k)
  if b:
    n = 2
    tl.store(Y + o, n)
  else:
    tl.store(Y + o, k)
}
example : countInIf = countInIfNamed := rfl

def updated (Y : RegionName) (n : Nat) (k : Int) (r : ℝ) : ComputeKernel := triton (Y : *fp32) {
  x = r
  n = n + 1
  n += 4
  k *= 2
  r *= 2.0
  tl.store(Y, x + r + n + k)
}

/-- A sum of a constexpr is a number, not an address: `m` is an int32 variable,
and beside an fp32 tensor it is converted. -/
def sumBesideFloat (Y : RegionName) (n : Nat) : ComputeKernel := triton (Y : *fp32) {
  x = tl.load(Y)
  m = n + 1
  tl.store(Y, x * m)
}
example (Y : RegionName) (n : Nat) : (sumBesideFloat Y n).surfaceBody.length = 3 := rfl

/-- Nothing reads the argument here: every path assigns it first. -/
def replaced (Y : RegionName) (_n : Nat) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  if b:
    _n = 2
  else:
    _n = 3
  tl.store(Y, _n)
}
example (Y : RegionName) (n : Nat) (b : Bool) : (replaced Y n b).surfaceBody.length = 1 := rfl

/-- Another name for a pointer argument. -/
def alias' (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  p = X
  p += 4
  tl.store(Y, tl.load(p))
}
def aliasExplicit (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  p = X + 0
  p += 4
  tl.store(Y, tl.load(p))
}
example : alias' = aliasExplicit := rfl

/-! Names that Lean reserves. -/

def reserved (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  partial = tl.load(X + tl.arange(0, 4))
  section = partial + 1.0
  for _ in range(0, 2):
    section = section * partial
  o = tl.arange(0, 4)
  at = tl.where(o[None, :] > 1, section[None, :], partial[None, :])
  tl.store(Y + o, at.sum(0))
}

/-- Words of the DSL's grammar are ordinary names where the grammar has none. -/
def ordinaryNames (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  end = 2
  axis=1
  to = end + axis
  scope=5
  tree=-2.0
  x = tl.load(X + tl.arange(0, 4))
  tl.store(Y, tl.sum(x, axis=0) * tree + to + scope)
}

/-- Forms of Python's layout and tokens that Lean's lexer would read otherwise. -/
def layout (X Y : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  """ A docstring with \sum in it. """
  z =	.5 + 1.
  if(n!=1):
    "only a string"
  elif(n > 3):
    z = 2.0
  else :
    z = (1.0
      --2.0)
  i = 0
  while(i < 3): i += 1
  if i<-1:
    z = 0.0
  tl.store(Y, z)
}

/-! The length of a tensor is an expression of constexpr names. -/

def lengths (X Y : RegionName) (B D : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, 2 * B * (D + 1))
  p = tl.arange(0, tl.cdiv(B, D) + B // D)
  z = tl.zeros([B * D, 4], tl.float32)
  tl.store(Y + o, tl.load(X + o))
}
def lengthsLowered (X Y : RegionName) (B D : Nat) : ComputeKernel :=
  lowered_triton (X : *fp32, Y : *fp32) {
    o = tl.arange(0, $(2 * B * (D + 1)))
    p = tl.arange(0, $((B + D - 1) / D + B / D))
    z = tl.zeros([$(B * D), 4], tl.float32)
    tl.store($(Y) + o, tl.load($(X) + o))
  }
/-- The Python expression needs a check before the same three lengths
can be used. Lean's division in `lengthsLowered` is already total. -/
example (X Y : RegionName) (B D : Nat) : ∃ ok : Bool,
    lengths X Y B D = .mk [X] [Y]
      (.ifThen (.lt .nat .nil (.natRequire (.constBool ok) (.constNat 1)) (.constNat 0)) [] ::
        (lengthsLowered X Y B D).surfaceBody) := ⟨_, rfl⟩

example (X Y : RegionName) : (lengths X Y 1 0).surfaceBody.head? = some
    (.ifThen (.lt .nat .nil (.natRequire (.constBool Bool.false) (.constNat 1)) (.constNat 0)) []) := rfl

/-! An expression of constexpr names and numbers is computed as Python computes
it, before a tensor type applies. -/

def computed (X Y : RegionName) (k : Int) (r : ℝ) : ComputeKernel := triton (X : *fp16, Y : *fp16) {
  o = tl.arange(0, 8) + k // 2
  x = tl.load(X + o, mask=o < 64, other=0.0) * (r * 3)
  tl.store(Y + o, x, mask=o % 2 == k % 2)
}

def computedLowered (X Y : RegionName) (k : Int) (r : ℝ) : ComputeKernel :=
  lowered_triton (X : *fp16, Y : *fp16) {
    o = tl.arange(0, 8) + $((Int.fdiv k 2 : Int))
    x = tl.load(X + o, mask=o < 64, other=0.0) * $((r * 3 : ℝ))
    tl.store(Y + o, x, mask=o % 2 == $((Int.fmod k 2 : Int)))
  }

example : computed = computedLowered := rfl

/-- In a pasted body as well. -/
def pastedNames (Y : RegionName) (k : Int) (r : ℝ) : ComputeKernel :=
  with_triton_signature {pointers := [("Y", .fp32)]} in triton {
    tl.store(Y, tl.cast(k // 2, tl.float32) + tl.cast(1.0, tl.float32) * (r * 3))
  }

/-- Beside fp16 an integer is an int32 tensor that is converted, so 2049 is
compared as the fp16 number 2048. `tl.clamp` promotes its bounds with each other
first, so a `k` below 0 beside an `n` of 2^31 or more has no value. -/
def besideFP16 (X Y : RegionName) (n : Nat) (k : Int) : ComputeKernel := triton (X : *fp16, Y : *fp16) {
  x = tl.load(X)
  y = tl.maximum(x, n) + tl.minimum(x, k) + tl.clamp(x, k, n)
  tl.store(Y, y, mask=(x < n) & (x == 2049))
}

def besideFP16Explicit (X Y : RegionName) (n : Nat) (k : Int) : ComputeKernel :=
  lowered_triton (X : *fp16, Y : *fp16) {
    x = tl.load(X)
    y = tl.maximum(x, tl.cast($((n : Int)), tl.float16)) + tl.minimum(x, tl.cast($((k : Int)), tl.float16)) +
      tl.clamp(x, tl.cast(tl.__python_integer(k, tl.int32), tl.float16), tl.cast(tl.__python_integer(n, tl.int32), tl.float16))
    tl.store(Y, y, mask=(x < tl.cast($((n : Int)), tl.float16)) & (x == tl.cast($((2049 : ℝ)), tl.float16)))
  }

example : besideFP16 = besideFP16Explicit := rfl

/-! A definition of the file is a constexpr, as an argument is. -/

def LIMIT : Int := -5
def SCALE : ℝ := 2
def COUNT : Nat := 8

def definitions (X Y : RegionName) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, COUNT)
  x = tl.load(X + o, mask=o > LIMIT, other=0.0)
  tl.store(Y + o, x * SCALE)
}

def definitionsAsArguments (X Y : RegionName) (LIMIT : Int) (SCALE : ℝ) (COUNT : Nat) : ComputeKernel :=
  triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, COUNT)
  x = tl.load(X + o, mask=o > LIMIT, other=0.0)
  tl.store(Y + o, x * SCALE)
}

example (X Y : RegionName) : definitions X Y = definitionsAsArguments X Y LIMIT SCALE COUNT := rfl

/-- The inner of two Lean values with one name counts. -/
example (Y : RegionName) (n : Int) (m : Nat) :
    (let n : Nat := m; triton (Y : *i32) { tl.store(Y, n) }) = triton (Y : *i32) { tl.store(Y, m) } := rfl

/-- A flag is a condition, and a loop can start below zero. -/
def flagged (Y : RegionName) (n : Nat) (lo : Int) (flag : Bool) : ComputeKernel := triton (Y : *i32) {
  s = 0
  if flag:
    for i in range(lo, n):
      s += i
  for j in tl.static_range(n):
    s += j
  tl.store(Y, s)
}

/-- A target in parentheses. -/
def targets (Y : RegionName) : ComputeKernel := triton (Y : *i32) {
  (a, b) = (1, 2)
  (c, d) = (a, b)
  tl.store(Y, c + d)
}

/-! What is not Triton source. In a handwritten body it is an error at its
place; in a pasted one it is a parse error. -/

/-- error: `$` is not Triton source; write the name, the number or the expression itself -/
#guard_msgs (error) in
def splice (n : Nat) : ComputeKernel := triton {
  x = $(n)
}

/-- error: Triton source assigns with `=`, not `:=` -/
#guard_msgs (error) in
def walrus : ComputeKernel := triton {
  x := 1
}

/-- error: Triton source writes `:` and an indented suite, not braces -/
#guard_msgs (error) in
def braces (n : Nat) : ComputeKernel := triton {
  for i in range(0, n) {
    x = i
  }
}

/-- error: `tl.for` is not Triton source; write `for` -/
#guard_msgs (error) in
def prefixedFor (n : Nat) : ComputeKernel := triton {
  tl.for i in n:
    x = i
}

/-- error: `tl.if` is not Triton source; write `if` -/
#guard_msgs (error) in
def prefixedIf (b : Bool) : ComputeKernel := triton {
  tl.if b:
    x = 1
}

/-- error: Triton source writes `for i in tl.static_range(n):` -/
#guard_msgs (error) in
def prefixedRange (n : Nat) : ComputeKernel := triton {
  tl.static_range i in n:
    x = i
}

/-- error: Triton source writes the name without `«»` -/
#guard_msgs (error) in
def quoted : ComputeKernel := triton {
  «partial» = 1
}

/-- error: a comment in Triton source starts with `#` -/
#guard_msgs (error) in
def leanComment : ComputeKernel := triton {
  -- one
  x = 1
}

/-- error: a Lean type is not Triton source; write `boundary_check=(0,)` -/
#guard_msgs (error) in
def ascribed (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, (4,), (1,), (0,), (4,), (0,))
  x = tl.load(p, boundary_check=([0] : List Nat))
}

/-- error: tl.make_block_ptr: multiple values for argument 'base' -/
#guard_msgs (error) in
def twoBases (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  p = tl.make_block_ptr(X, base=5, shape=[4], strides=[1], offsets=[0], block_shape=[4])
}

/-- error: an operator or the end of the statement is missing before `y` -/
#guard_msgs (error) in
def oneLine : ComputeKernel := triton {
  x = 1 y = 2
}

/-- error: expected an indented Triton suite -/
#guard_msgs (error) in
def missingIndent (n : Nat) : ComputeKernel := triton {
  for i in range(0, n):
  x = i
}

/-! A line end ends a statement, and the layout is Python's. -/

/-- error: a statement starts with a name; continue an expression inside brackets or after a backslash -/
#guard_msgs (error) in
def nextLine (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  z = 5
  -2
  tl.store(Y, z)
}

/-- error: this statement is not complete; continue an expression inside brackets or after a backslash -/
#guard_msgs (error) in
def openLine (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  z = 1 +
  2
}

/-- error: unexpected indentation in Triton body -/
#guard_msgs (error) in
def extraIndent (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  z = 1
      tl.store(Y, z)
}

/-- error: a compound statement starts on its own line -/
#guard_msgs (error) in
def ifAfterSemicolon (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  z = 1; if b:
    tl.store(Y, z)
}

/-- error: a compound statement starts on its own line -/
#guard_msgs (error) in
def forInIfLine (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  if b: for i in range(0, 3):
    tl.store(Y + i, i)
}

/-- error: unexpected indentation in Triton body -/
#guard_msgs (error) in
def afterInlineSuite (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  if b: z = 1
   tl.store(Y, 2)
}

/-- error: Python has no decimal integer with leading zeros -/
#guard_msgs (error) in
def leadingZero (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  tl.store(Y, 010)
}

/-- error: `?` does not occur in a Python name or operator -/
#guard_msgs (error) in
def leanName (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  z? = 2
}

/-- error: a statement is missing before `;` -/
#guard_msgs (error) in
def emptyStatement (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  z = 1;;
}

elab "#rejects_source " source:str message:str : command => do
  match Parser.runParserCategory (← getEnv) `command source.getString with
  | .ok _ => throwErrorAt source "the source is accepted"
  | .error error =>
      unless (error.splitOn message.getString).length > 1 do
        throwErrorAt source "another error: {error}"

#rejects_source "def a := with_triton_signature signature in triton { x = $(n) }" "`$` is not Triton source"
#rejects_source "def a := with_triton_signature signature in triton { x := 1 }" "not `:=`"
#rejects_source "def a := with_triton_signature signature in triton { if b { x = 1 } }" "not braces"
#rejects_source "def a := with_triton_signature signature in triton { «partial» = 1 }" "without `«»`"

#rejects_source "def a := with_triton_signature signature in triton {\n  z = 5\n  -2\n}" "a statement starts with a name"
#rejects_source "def a := with_triton_signature signature in triton {\n  y = 1.0 z = y\n}" "the end of the statement is missing before `z`"
#rejects_source "def a := with_triton_signature signature in triton {\n  value = 11.0 if a > 0\n}" "a conditional expression needs `else`"

/-! A name that the kernel assigns is a variable, so it is no length. -/

/-- error: Triton rejects tl.arange from the Python integer 0 to int32: both ends must be Python integers -/
#guard_msgs (error) in
def assignedLength (Y : RegionName) (n : Nat) : ComputeKernel := triton (Y : *i32) {
  n = 4
  o = tl.arange(0, n)
  tl.store(Y + o, o)
}

/-! The text of a body does not follow the names of a hygienic macro. -/

macro "inner_kernel" : term => `(fun (Z : RegionName) => triton (Z : *i32) { tl.store(Z, 1) })

/-- error: the text of a `triton` body does not follow the names of a hygienic macro; write `lowered_triton { … }` in the macro -/
#guard_msgs (error) in
def fromMacro : RegionName → ComputeKernel := inner_kernel

/-! The position of an error is the place in the file. -/

/-- error: `missing` is not defined -/
#guard_msgs (error) in
def position (X : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32) {
  for i in range(0, n):  # a loop
    if i > 0: x = tl.load(X + missing)
}

/--
@ +7:6...13
error: `missing` is not defined
-/
#guard_msgs (error, positions := true) in
def positionAfterChanges (Y : RegionName) (n : Nat) : ComputeKernel := triton (Y : *i32) {
  partial = 1
  if partial > 1:
    z = 1
  elif n > partial:
    z = partial + partial + tl.load(Y +  # a comment
      missing)
}

/-! Space around the `.` of a member and before the bracket of a call or a
subscript has no meaning, also when it is a line end inside brackets. -/

def members (X Y : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, n)
  x = (tl.load (X + o)  # a comment
       # another one
       .to(tl.float32))
  y = x \
    .sum()
  z = (
    x.
      sum ()
  )
  w = o [None, :] . to(tl.float32)
  v = y if (n > 1) else (z)
  tl.store(Y + o, x + y + z + w.sum(0) + v)
}
def membersOneLine (X Y : RegionName) (n : Nat) : ComputeKernel := triton (X : *fp32, Y : *fp32) {
  o = tl.arange(0, n)
  x = (tl.load(X + o).to(tl.float32))
  y = x.sum()
  z = (x.sum())
  w = o[None, :].to(tl.float32)
  v = y if (n > 1) else (z)
  tl.store(Y + o, x + y + z + w.sum(0) + v)
}
example : members = membersOneLine := rfl

def membersPasted (X Y : RegionName) (n : Nat) : ComputeKernel :=
  with_triton_signature {pointers := [("X", .fp32), ("Y", .fp32)]} in triton {
    o = tl.arange(0, 4)
    x = (tl.load(X + o)
         .to(tl.float32))
    tl.store(Y, x \
      .sum())
  }
def membersPastedOneLine (X Y : RegionName) (n : Nat) : ComputeKernel :=
  with_triton_signature {pointers := [("X", .fp32), ("Y", .fp32)]} in triton {
    o = tl.arange(0, 4)
    x = (tl.load(X + o).to(tl.float32))
    tl.store(Y, x.sum())
  }
example : membersPasted = membersPastedOneLine := rfl

/-! A trailing comma in a list, a tuple or a call. -/

def trailingCommas (Y : RegionName) (n : Nat) : ComputeKernel := triton (Y : *fp32) {
  x = tl.zeros([
    n,
  ], tl.float32)
  a, c = (
    1.0,
    2.0,  # the last one
  )
  o = tl.arange(0, n,)
  y = x[None, :,]
  tl.store(
    Y + o,
    x + a + c + y.sum(0),
  )
}
def noTrailingCommas (Y : RegionName) (n : Nat) : ComputeKernel := triton (Y : *fp32) {
  x = tl.zeros([n], tl.float32)
  a, c = (1.0, 2.0)
  o = tl.arange(0, n)
  y = x[None, :]
  tl.store(Y + o, x + a + c + y.sum(0))
}
example : trailingCommas = noTrailingCommas := rfl

def trailingCommasPasted (Y : RegionName) : ComputeKernel :=
  with_triton_signature {pointers := [("Y", .fp32)]} in triton {
    x = tl.zeros([
      4,
    ], tl.float32)
    a, c = (1.0, 2.0,)
    tl.store(Y + tl.arange(0, 4), x + a + c)
  }
def noTrailingCommasPasted (Y : RegionName) : ComputeKernel :=
  with_triton_signature {pointers := [("Y", .fp32)]} in triton {
    x = tl.zeros([4], tl.float32)
    a, c = (1.0, 2.0)
    tl.store(Y + tl.arange(0, 4), x + a + c)
  }
example : trailingCommasPasted = noTrailingCommasPasted := rfl

/-! Tabs: a blank line and a comment have no indentation, and a tab counts up to
the next multiple of 8. -/

def tabs (Y : RegionName) (n : Nat) : ComputeKernel := triton (Y : *i32) {
	
	for i in range(n):
		if i > 1:
		    tl.store(Y + i, 1)
  	# a comment
		else:
			tl.store(Y + i, 2)
}
def noTabs (Y : RegionName) (n : Nat) : ComputeKernel := triton (Y : *i32) {
  for i in range(n):
    if i > 1:
      tl.store(Y + i, 1)
    else:
      tl.store(Y + i, 2)
}
example : tabs = noTabs := rfl

def tabsPasted (Y : RegionName) : ComputeKernel :=
  with_triton_signature {pointers := [("Y", .i32)]} in triton {
	
	for i in range(3):
		tl.store(Y + i, i)
  }
def noTabsPasted (Y : RegionName) : ComputeKernel :=
  with_triton_signature {pointers := [("Y", .i32)]} in triton {
    for i in range(3):
      tl.store(Y + i, i)
  }
example : tabsPasted = noTabsPasted := rfl

/-! Numbers of Python. -/

def numbers (Y : RegionName) : ComputeKernel := triton (Y : *fp32) {
  a = 1_000 + 00
  tl.store(Y, 1e-05 + 1.5e+03 + 010.5 + 1.e2 + a)
}
def numbersPlain (Y : RegionName) : ComputeKernel := triton (Y : *fp32) {
  a = 1000 + 0
  tl.store(Y, 1e-5 + 1.5e3 + 10.5 + 1.0e2 + a)
}
example : numbers = numbersPlain := rfl

/-- Keywords at the places Python has them. -/
def keywords (Y : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  x = 1 if b and not n == 2 else 2
  assert n > 1
  if b: pass
  tl.store(Y, x)
}

/-- error: Triton 3.7.1 assigns to no list of names; write `a, b = …` -/
#guard_msgs (error) in
def listTarget (Y : RegionName) : ComputeKernel := triton (Y : *fp32) {
  [a, c] = 1.0, 2.0
  tl.store(Y, a + c)
}

/-- error: Python has no decimal integer with leading zeros -/
#guard_msgs (error) in
def leadingZeroLast (Y : RegionName) : ComputeKernel := triton (Y : *i32) {
  x = 010
  tl.store(Y, x)
}

/-- error: `lambda` is a keyword of Python, not a name -/
#guard_msgs (error) in
def keywordTarget (Y : RegionName) : ComputeKernel := triton (Y : *fp32) {
  lambda = 1.0
  tl.store(Y, 1.0)
}

/-- error: inconsistent use of tabs and spaces in the indentation -/
#guard_msgs (error) in
def mixedTabs (Y : RegionName) (b : Bool) : ComputeKernel := triton (Y : *i32) {
  if b:
	x = 1
        tl.store(Y, x)
}

#rejects_source "def a := with_triton_signature signature in triton {\n  [a, b] = 1, 2\n}" "assigns to no list of names"
#rejects_source "def a := with_triton_signature signature in triton {\n  a, [b, c] = 1, (2, 3)\n}" "assigns to no list of names"
#rejects_source "def a := with_triton_signature signature in triton {\n  x = 08\n}" "leading zeros"
#rejects_source "def a := with_triton_signature signature in triton {\n  x // = 8\n}" "one operator in Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  x + = 8\n}" "one operator in Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  x = 1__0\n}" "`1__0` is not a number in Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  x = 1_\n}" "`1_` is not a number in Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  x = 5x\n}" "`5x` is not a number in Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  assert = 1\n}" "`assert` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  async = 1\n}" "`async` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  await = 1\n}" "`await` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  del = 1\n}" "`del` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  global = 1\n}" "`global` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  nonlocal = 1\n}" "`nonlocal` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  raise = 1\n}" "`raise` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  except = 1\n}" "`except` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  as = 1\n}" "`as` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  yield = 1\n}" "`yield` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  True = 1\n}" "`True` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  None = 1\n}" "`None` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  a, True = 1, 2\n}" "`True` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  for lambda in range(3):\n    x = 1\n}" "`lambda` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  for True in range(3):\n    x = 1\n}" "`True` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  x = lambda + 1\n}" "no such expression"
#rejects_source "def a := with_triton_signature signature in triton {\n  x = y.is + 1\n}" "`is` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  x = y + (in)\n}" "`in` is a keyword of Python"
#rejects_source "def a := with_triton_signature signature in triton {\n  del x\n}" "has no `del` statement"
#rejects_source "def a := with_triton_signature signature in triton {\n  x = 1, 2,\n}" "a trailing comma ends this statement"
#rejects_source "def a := with_triton_signature signature in triton {\n  if b:\n\tx = 1\n        y = 2\n}" "inconsistent use of tabs and spaces"

end VeriTile.Tests.SourceText
