import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature

/-! The functions of Triton 3.7.1's `random.py` beside `tl.rand` and
`tl.philox` (#221): `randint`, `randint4x`, `rand4x`, `randn`, `randn4x`,
`pair_uniform_to_normal` and `philox_impl`, with the optional round count.

Each is lowered to its definition there:

* `randint4x(seed, offset)` is `philox(seed, offset_lo, offset_hi, _0, _0)`
  with `offset_lo = offset.to(tl.uint32)` and `_0 = offset_lo * 0`;
  `offset_hi` is `(offset >> 32).to(tl.uint32)` for a 64-bit offset and `_0`
  otherwise. `randint` is its first word.
* `rand4x` applies `uint_to_uniform_float` to each word.
* `pair_uniform_to_normal(u1, u2)` is `(r * cos(th), r * sin(th))` with
  `r = sqrt(-2.0 * log(maximum(1.0e-7, u1)))` and `th = 6.283185307179586 * u2`.
* `randn` is the first result of the pair of the first two uniform values;
  `randn4x` is the pairs of values (1, 2) and (3, 4).
* `philox_impl(c0, c1, c2, c3, k0, k1)` is its rounds, statement by
  statement, with the uint32 or the uint64 constants by the type of `c0`.

A round count is a literal or another constexpr, and the calls may stand in a
loop body or in the bounds of a loop.

The statements below compare lowered kernels; nothing was run on a GPU. -/
namespace VeriTile.Tests.RandomLibraryFunctions
open VeriTile.Triton

/-! ### The expected terms, at zero rounds -/

def profile : Random.Direct.Profile :=
  { seedType := .i32, c0Type := .u32, c1Type := .u32, c2Type := .u32, c3Type := .u32 }

def seedRef : Op .int [] := Op.ref .int [] "seed_arg"

/-- `offset.to(tl.uint32)` for the offsets `o = tl.arange(0, 4)`. -/
def offsetLo : Op .int [4] := Op.castNatToInt (Op.natToUnsigned 32 (Op.ref .nat [4] "o"))

/-- `offset_lo * 0`, a uint32 product. -/
def zeroWord : Op .int [4] :=
  Op.castNatToInt (Op.intToUnsigned 32
    (Op.mul NumericDType.int Broadcast.scalarR offsetLo (Op.constInt 0)))

abbrev shapes : Random.Direct.Shapes := ⟨[4], [4], [4], [4]⟩

/-- A word of `philox(seed, offset_lo, _0, _0, _0)`. -/
def word (field : Random.Direct.Field) : Op .nat (shapes.at field) :=
  Op.philox4x32 (ins := shapes) (outs := shapes) (rounds := 0) profile
    Random.Direct.Plan.done field seedRef offsetLo zeroWord zeroWord zeroWord

def uniform (field : Random.Direct.Field) : Op .real (shapes.at field) :=
  Op.uniform32 (word field)

/-- One result of `pair_uniform_to_normal`, by its trigonometric function. -/
def normal (trig : Op .real [4] → Op .real [4]) (u1 u2 : Op .real [4]) : Op .real [4] :=
  Op.mul NumericDType.real Broadcast.nil.consSame
    (Op.sqrt (Op.mul NumericDType.real Broadcast.scalarL (Op.const (-2.0))
      (Op.log (Op.maximumFloat FloatDType.real Broadcast.scalarL (Op.const 1.0e-7) u1))))
    (trig (Op.mul NumericDType.real Broadcast.scalarL (Op.const 6.283185307179586) u2))

def fp32 (value : Op .real [4]) : ComputeExpr .real [4] :=
  .compute (ComputeOp.alg ComputeDType.fp32 value)

def header (seed : Int) : List ComputeStmt :=
  [.assign .int [] "seed_arg" (.alg (.constInt seed)),
   .assign .nat [4] "o" (.alg (Op.arange 4))]

/-! ### Integer words -/

def randint4x (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a, b, c, d = tl.randint4x(seed_arg, o, 0)
}

theorem randint4x_is_philox_of_the_offset_words (seed : Int) :
    (randint4x seed).surfaceBody = header seed ++
      [.assign .nat [4] "a" (.alg (word .c0)), .assign .nat [4] "b" (.alg (word .c1)),
       .assign .nat [4] "c" (.alg (word .c2)), .assign .nat [4] "d" (.alg (word .c3))] := rfl

def randint (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a = tl.randint(seed_arg, o, n_rounds=0)
}

theorem randint_is_the_first_word (seed : Int) :
    (randint seed).surfaceBody = header seed ++ [.assign .nat [4] "a" (.alg (word .c0))] := rfl

/-- A 64-bit offset: the second counter is its upper half. -/
def wideOffset (seed offset : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int64
  offset_arg = $((offset : Int))
  tl.source_integer offset_arg = tl.int64
  r = tl.randint(seed_arg, offset_arg, 0)
}

def wideLo : Op .int [] := Op.castNatToInt (Op.intToUnsigned 32 (Op.ref .int [] "offset_arg"))

def wideZero : Op .int [] :=
  Op.castNatToInt (Op.intToUnsigned 32 (Op.mul NumericDType.int Broadcast.nil wideLo (Op.constInt 0)))

theorem wide_offset_passes_its_upper_half (seed offset : Int) :
    (wideOffset seed offset).surfaceBody.getLast? = some
      (.assign .nat [] "r" (.alg
        (Op.philox4x32 (ins := ⟨[], [], [], []⟩) (outs := ⟨[], [], [], []⟩) (rounds := 0)
          { seedType := .i64, c0Type := .u32, c1Type := .u32, c2Type := .u32, c3Type := .u32 }
          Random.Direct.Plan.done .c0 seedRef wideLo
          (Op.castNatToInt (Op.intToUnsigned 32
            (Op.intShiftRight Broadcast.nil (Op.ref .int [] "offset_arg") (Op.constNat 32))))
          wideZero wideZero))) := rfl

/-! ### The round count -/

def defaultRounds (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a = tl.randint(seed_arg, o)
  w, x, y, z = tl.philox(seed_arg, o, o, o, o)
}

def tenRounds (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a = tl.randint(seed_arg, o, 10)
  w, x, y, z = tl.philox(seed_arg, o, o, o, o, n_rounds=10)
}

theorem default_is_ten_rounds (seed : Int) : defaultRounds seed = tenRounds seed := rfl

def threeRounds (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a = tl.randint(seed_arg, o, n_rounds=3)
}

def roundsOf : ComputeStmt → Option Nat
  | .assign _ _ _ (.alg (.philox4x32 (rounds := rounds) _ _ _ _ _ _ _ _)) => some rounds
  | _ => none

theorem literal_round_count_is_kept (seed : Int) :
    (threeRounds seed).surfaceBody.getLast?.bind roundsOf = some 3 := rfl

/-! ### Uniform and normal values -/

def rand4x (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a, b, c, d = tl.rand4x(seed_arg, o, 0)
}

theorem rand4x_converts_each_word (seed : Int) :
    (rand4x seed).surfaceBody = header seed ++
      [.assign .real [4] "a" (fp32 (uniform .c0)), .assign .real [4] "b" (fp32 (uniform .c1)),
       .assign .real [4] "c" (fp32 (uniform .c2)), .assign .real [4] "d" (fp32 (uniform .c3))] := rfl

def pair : ComputeKernel := triton {
  u = tl.zeros([4], dtype=tl.float32)
  v = tl.zeros([4], dtype=tl.float32)
  a, b = tl.pair_uniform_to_normal(u, v)
}

def pairWritten : ComputeKernel := triton {
  u = tl.zeros([4], dtype=tl.float32)
  v = tl.zeros([4], dtype=tl.float32)
  a = tl.sqrt(-2.0 * tl.log(tl.maximum(1.0e-7, u))) * tl.cos(6.283185307179586 * v)
  b = tl.sqrt(-2.0 * tl.log(tl.maximum(1.0e-7, u))) * tl.sin(6.283185307179586 * v)
}

theorem pair_is_the_box_muller_source : pair = pairWritten := rfl

theorem pair_terms :
    pair.surfaceBody.drop 2 =
      [.assign .real [4] "a" (fp32 (normal Op.cos (.ref .real [4] "u") (.ref .real [4] "v"))),
       .assign .real [4] "b" (fp32 (normal Op.sin (.ref .real [4] "u") (.ref .real [4] "v")))] := rfl

/-- A target that is also an argument: both results are computed first. -/
def pairInPlace : ComputeKernel := triton {
  u = tl.zeros([4], dtype=tl.float32)
  v = tl.zeros([4], dtype=tl.float32)
  u, v = tl.pair_uniform_to_normal(u, v)
}

theorem in_place_pair_is_simultaneous :
    pairInPlace.surfaceBody.drop 2 =
      [.assign .real [4] "__veritile_random_lib_0"
         (fp32 (normal Op.cos (.ref .real [4] "u") (.ref .real [4] "v"))),
       .assign .real [4] "__veritile_random_lib_1"
         (fp32 (normal Op.sin (.ref .real [4] "u") (.ref .real [4] "v"))),
       .assign .real [4] "u" (fp32 (.ref .real [4] "__veritile_random_lib_0")),
       .assign .real [4] "v" (fp32 (.ref .real [4] "__veritile_random_lib_1"))] := rfl

def randn4x (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a, b, c, d = tl.randn4x(seed_arg, o, 0)
}

/-- `randn` inside a larger expression, and bound to a name. -/
def randn (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a = tl.randn(seed_arg, o, 0)
  scaled = tl.randn(seed_arg, o, 0) * 0.5 + 1.0
}

theorem randn_is_the_first_result_of_randn4x (seed : Int) :
    (randn seed).surfaceBody[2]? = (randn4x seed).surfaceBody[2]? := rfl

/-- The values of `randn4x` as a kernel that names the uniform values first. -/
def randn4xWritten (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  u1, u2, u3, u4 = tl.rand4x(seed_arg, o, 0)
  a, b = tl.pair_uniform_to_normal(u1, u2)
  c, d = tl.pair_uniform_to_normal(u3, u4)
}

def targets (kernel : ComputeKernel) : List (Option RegName) :=
  kernel.surfaceBody.map fun
    | .assign _ _ name _ => some name
    | _ => none

theorem randn4x_targets (seed : Int) :
    targets (randn4x seed) = [some "seed_arg", some "o", some "a", some "b", some "c", some "d"] ∧
    targets (randn4xWritten seed) = [some "seed_arg", some "o", some "u1", some "u2", some "u3",
      some "u4", some "a", some "b", some "c", some "d"] := ⟨rfl, rfl⟩

/-! ### A 64-bit unsigned offset -/

def unsignedWideOffset (seed : Int) (offset : Nat) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int64
  offset_arg = $((offset : Nat))
  tl.source_integer offset_arg = tl.uint64
  r = tl.randint(seed_arg, offset_arg, 0)
}

def unsignedLo : Op .int [] := Op.castNatToInt (Op.natToUnsigned 32 (Op.ref .nat [] "offset_arg"))

def unsignedZero : Op .int [] :=
  Op.castNatToInt (Op.intToUnsigned 32 (Op.mul NumericDType.int Broadcast.nil unsignedLo (Op.constInt 0)))

/-- The upper half of a uint64 offset is its value shifted down, which for an
unsigned value fills with zeros. -/
theorem unsigned_wide_offset_passes_its_upper_half (seed : Int) (offset : Nat) :
    (unsignedWideOffset seed offset).surfaceBody.getLast? = some
      (.assign .nat [] "r" (.alg
        (Op.philox4x32 (ins := ⟨[], [], [], []⟩) (outs := ⟨[], [], [], []⟩) (rounds := 0)
          { seedType := .i64, c0Type := .u32, c1Type := .u32, c2Type := .u32, c3Type := .u32 }
          Random.Direct.Plan.done .c0 seedRef unsignedLo
          (Op.castNatToInt (Op.intToUnsigned 32
            (Op.intShiftRight Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "offset_arg"))
              (Op.constNat 32))))
          unsignedZero unsignedZero))) := rfl

/-! ### A round count that is not a literal -/

def symbolicRounds (seed : Int) (rounds : Nat) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a = tl.randint(seed_arg, o, n_rounds=$(_root_.VeriTile.Triton.Random.roundsConstexpr rounds))
}

/-- The four counters of `randint` have one shape, so every round is the same
step and the plan is defined for any count. -/
theorem symbolic_round_count_is_the_count_of_the_plan (seed : Int) (rounds : Nat) :
    (symbolicRounds seed rounds).surfaceBody = header seed ++
      [.assign .nat [4] "a" (.alg
        (Op.philox4x32 (ins := shapes) (outs := shapes) profile
          (Random.Direct.samePlan [4] (Random.roundsConstexpr rounds)) .c0
          seedRef offsetLo zeroWord zeroWord zeroWord))] := rfl

/-! ### Calls in a loop -/

def straightLine (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  x = tl.rand(seed_arg, o)
  y = tl.randn(seed_arg, o)
}

def inLoop (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  for i in range(3) {
    x = tl.rand(seed_arg, o)
    y = tl.randn(seed_arg, o)
  }
}

def loopBody : ComputeStmt → Option (List ComputeStmt)
  | .forLoop _ _ body | .forRangeDyn _ _ _ _ body => some body
  | _ => none

/-- A call in a loop body is the call outside it: the seed and the offsets
are not assigned in the loop, so they keep their types. -/
theorem loop_body_is_the_straight_line_code (seed : Int) :
    (inLoop seed).surfaceBody.getLast?.bind loopBody = some ((straightLine seed).surfaceBody.drop 2) := rfl

/-- A call in the bounds of a loop: Python evaluates them once, before the
first iteration, so this is the loop over the named value. -/
def inBounds (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  for i in range(tl.randint(seed_arg, tl.program_id(0), 0) % 3) {
    x = tl.rand(seed_arg, o)
  }
}

def namedBounds (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  for i in range((tl.randint(seed_arg, tl.program_id(0), 0)) % 3) {
    x = tl.rand(seed_arg, o)
  }
}

theorem bounds_call_lowers (seed : Int) : inBounds seed = namedBounds seed := rfl

/-- A `while` loop reaches the kernel as a `for` loop, so its body is treated
the same way. -/
def inWhile (S : RegionName) (stride : Nat) : ComputeKernel :=
  with_triton_signature ({pointers:=[("S",.i64)],scalars:=[("N",.i64)],constexpr:=["stride"]} : CallSignature) in triton {
    N = tl.cast(N, tl.uint64)
    o = tl.arange(0, 4)
    i = tl.full((), 0, tl.uint64)
    acc = tl.rand(tl.load(S).to(tl.uint32), o)
    while i < N {
      acc = acc + tl.rand(tl.load(S).to(tl.uint32), o)
      i += stride
    }
  }

def afterWhile (S : RegionName) : ComputeKernel :=
  with_triton_signature ({pointers:=[("S",.i64)],scalars:=[("N",.i64)]} : CallSignature) in triton {
    N = tl.cast(N, tl.uint64)
    o = tl.arange(0, 4)
    i = tl.full((), 0, tl.uint64)
    acc = tl.rand(tl.load(S).to(tl.uint32), o)
    acc = acc + tl.rand(tl.load(S).to(tl.uint32), o)
  }

def assigns (name : RegName) : ComputeStmt → Bool
  | .assign _ _ target _ => target == name
  | _ => Bool.false

theorem while_body_is_the_straight_line_statement (S : RegionName) (stride : Nat) :
    ((inWhile S stride).surfaceBody.getLast?.bind loopBody).bind (·.find? (assigns "acc")) =
      (afterWhile S).surfaceBody.getLast? := rfl

/-- A scalar argument of the call signature has its declared type, so it is
a seed as it stands. -/
def signatureSeed : ComputeKernel :=
  with_triton_signature ({scalars:=[("seed",.i64)]} : CallSignature) in triton {
    o = tl.arange(0, 4)
    x = tl.rand(seed, o)
  }

theorem signature_scalar_is_a_seed :
    signatureSeed.surfaceBody.getLast? = some (.assign .real [4] "x" (.compute (ComputeOp.alg ComputeDType.fp32
      (Op.rand { seedType := .i64, offsetType := .i32 } (Op.ref .int [] "seed")
        (Op.castNatToInt (Op.ref .nat [4] "o")))))) := rfl

/-- A statement of another kind takes the type only of the names it mentions. -/
def afterOtherStatements (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  tl.debug_barrier()
  tl.static_assert(1 < 2)
  x = tl.rand(seed_arg, o)
  y = tl.randn(seed_arg, o)
}

theorem other_statements_keep_the_types (seed : Int) :
    (afterOtherStatements seed).surfaceBody.drop ((afterOtherStatements seed).surfaceBody.length - 2) =
      (straightLine seed).surfaceBody.drop 2 := rfl

/-- Branches of an `if` with `elif`. -/
def inBranches (seed : Int) (n : Nat) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  if $(n) == 0 {
    x = tl.rand(seed_arg, o)
  } elif $(n) == 1 {
    x = tl.randn(seed_arg, o)
  } else {
    x = tl.rand(seed_arg, o) * 2.0
  }
}

def nestedBranches (seed : Int) (n : Nat) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  if $(n) == 0 {
    x = tl.rand(seed_arg, o)
  } else {
    if $(n) == 1 {
      x = tl.randn(seed_arg, o)
    } else {
      x = tl.rand(seed_arg, o) * 2.0
    }
  }
}

theorem elif_branches_lower (seed : Int) (n : Nat) : inBranches seed n = nestedBranches seed n := rfl

/-- A call inside a statement that is not an assignment. -/
def inAtomic (seed : Int) (Y : RegionName) : ComputeKernel := triton {
  tl.region Y = tl.float32
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  tl.atomic_add(Y + o, tl.rand(seed_arg, o))
}

theorem atomic_statement_lowers (seed : Int) (Y : RegionName) :
    (inAtomic seed Y).surfaceBody.length = 3 := rfl

/-! ### `tl.philox` on counters of different shapes

Each round broadcasts the counters into one another, so from the fourth
round on the four shapes agree. A count known to be at least four is the
first four rounds and then the same step for the rest. -/

def atLeastFour (seed : Int) (extra : Nat) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a, b, c, d = tl.philox(seed_arg, 0, 0, 0, o,
    n_rounds=$(_root_.VeriTile.Triton.Random.roundsAtLeast 4 extra))
}

def fourRounds (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a, b, c, d = tl.philox(seed_arg, 0, 0, 0, o, n_rounds=4)
}

def sixRounds (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a, b, c, d = tl.philox(seed_arg, 0, 0, 0, o, n_rounds=6)
}

/-- At a known count it is the kernel that writes that count. -/
theorem at_least_four_is_the_literal_count (seed : Int) :
    atLeastFour seed 0 = fourRounds seed ∧ atLeastFour seed 2 = sixRounds seed := ⟨rfl, rfl⟩

/-- error: after 3 rounds the four counters still differ in shape; they agree from the fourth round on, so the count must be known to be at least four -/
#guard_msgs in
def atLeastThree (seed : Int) (extra : Nat) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a, b, c, d = tl.philox(seed_arg, 0, 0, 0, o,
    n_rounds=$(_root_.VeriTile.Triton.Random.roundsAtLeast 3 extra))
}

/-- error: a round count that is not a literal requires four counters of one shape, or a count known to be at least four (roundsAtLeast): below four rounds the result shapes depend on the count -/
#guard_msgs in
def anyCount (seed : Int) (rounds : Nat) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  a, b, c, d = tl.philox(seed_arg, 0, 0, 0, o,
    n_rounds=$(_root_.VeriTile.Triton.Random.roundsConstexpr rounds))
}

/-! ### `philox_impl` -/

section PhiloxImpl

/-- One round of `philox_impl` on `[4]` operands, from the names it reads to
the names it assigns: `width` is 32 or 64, `wrap` the unchecked product or
sum of that width. -/
def roundOf (width roundA roundB keyA keyB : Nat) (wrap : Op .nat [4] → Op .nat [4])
    (c0 c1 c2 c3 k0 k1 n0 n1 n2 n3 m0 m1 : RegName) : List ComputeStmt :=
  let read (name : RegName) : Op .nat [4] := Op.ref .nat [4] name
  let high (constant : Nat) (value : Op .nat [4]) : Op .nat [4] :=
    Op.shiftRight Broadcast.scalarR
      (Op.mul NumericDType.nat Broadcast.scalarL (Op.full [] (Op.constNat constant)) value)
      (Op.constNat width)
  let low (constant : Nat) (value : Op .nat [4]) : Op .nat [4] :=
    wrap (Op.mul NumericDType.nat Broadcast.scalarL (Op.constNat constant) value)
  let raise (key : Op .nat [4]) (constant : Nat) : Op .nat [4] :=
    wrap (Op.add NumericDType.nat Broadcast.scalarR key (Op.constNat constant))
  let mix (a b c : Op .nat [4]) : Op .nat [4] :=
    Op.bitXor Broadcast.nil.consSame (Op.bitXor Broadcast.nil.consSame a b) c
  [.assign .nat [4] n0 (.alg (mix (high roundB (read c2)) (read c1) (read k0))),
   .assign .nat [4] n2 (.alg (mix (high roundA (read c0)) (read c3) (read k1))),
   .assign .nat [4] n1 (.alg (low roundB (read c2))),
   .assign .nat [4] n3 (.alg (low roundA (read c0))),
   .assign .nat [4] m0 (.alg (raise (read k0) keyA)),
   .assign .nat [4] m1 (.alg (raise (read k1) keyB))]

/-- uint32: the unchecked result keeps its low 32 bits in every configuration. -/
def round32 := roundOf 32 0xD2511F53 0xCD9E8D57 0x9E3779B9 0xBB67AE85
  (Op.natFit ⟨IntType.u32, FitKind.wraps⟩)

/-- uint64: a 64-bit result is never checked. -/
def round64 := roundOf 64 0xD2E7470EE14C6C93 0xCA5A826395121157 0x9E3779B97F4A7C15 0xBB67AE8584CAA73B
  (fun value => Op.mod IntegralDType.nat Broadcast.scalarR value (Op.constNat 18446744073709551616))

def copy (target source : RegName) : ComputeStmt :=
  .assign .nat [4] target (.alg (Op.ref .nat [4] source))

def hold (slot round : Nat) : RegName := s!"__veritile_random_lib_{slot}_{round}"

def results (round : Nat) : List ComputeStmt :=
  [copy "r0" (hold 0 round), copy "r1" (hold 1 round), copy "r2" (hold 2 round), copy "r3" (hold 3 round)]

def impl32 (X K : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32, K = tl.uint32
  o = tl.arange(0, 4)
  c0 = tl.load(X + o)
  c1 = tl.load(X + o + 4)
  c2 = tl.load(X + o + 8)
  c3 = tl.load(X + o + 12)
  k0 = tl.load(K + o)
  k1 = tl.load(K + o + 4)
  r0, r1, r2, r3 = tl.philox_impl(c0, c1, c2, c3, k0, k1, 2)
}

def operands : List ComputeStmt :=
  [copy (hold 0 0) "c0", copy (hold 1 0) "c1", copy (hold 2 0) "c2", copy (hold 3 0) "c3",
   copy (hold 4 0) "k0", copy (hold 5 0) "k1"]

def step
    (make : RegName → RegName → RegName → RegName → RegName → RegName →
      RegName → RegName → RegName → RegName → RegName → RegName → List ComputeStmt)
    (index : Nat) : List ComputeStmt :=
  make (hold 0 index) (hold 1 index) (hold 2 index) (hold 3 index) (hold 4 index) (hold 5 index)
    (hold 0 (index + 1)) (hold 1 (index + 1)) (hold 2 (index + 1)) (hold 3 (index + 1))
    (hold 4 (index + 1)) (hold 5 (index + 1))

/-- Two rounds on uint32 operands with tensor keys: the operands are read
once, each round is the source's six statements, and the results are the
counters after the last round. -/
theorem philox_impl_is_its_rounds (X K : RegionName) :
    (impl32 X K).surfaceBody.drop 7 =
      operands ++ step round32 0 ++ step round32 1 ++ results 2 := rfl

def impl64 (X K : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint64, K = tl.uint64
  o = tl.arange(0, 4)
  c0 = tl.load(X + o)
  c1 = tl.load(X + o + 4)
  c2 = tl.load(X + o + 8)
  c3 = tl.load(X + o + 12)
  k0 = tl.load(K + o)
  k1 = tl.load(K + o + 4)
  r0, r1, r2, r3 = tl.philox_impl(c0, c1, c2, c3, k0, k1, n_rounds=1)
}

/-- uint64 operands take the 64-bit constants and the 64-bit high product. -/
theorem philox_impl_uint64_round (X K : RegionName) :
    (impl64 X K).surfaceBody.drop 7 = operands ++ step round64 0 ++ results 1 := rfl

def implDefault (X K : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32, K = tl.uint32
  o = tl.arange(0, 4)
  c = tl.load(X + o)
  k = tl.load(K + o)
  r0, r1, r2, r3 = tl.philox_impl(c, c, c, c, k, k)
}

def implTen (X K : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32, K = tl.uint32
  o = tl.arange(0, 4)
  c = tl.load(X + o)
  k = tl.load(K + o)
  r0, r1, r2, r3 = tl.philox_impl(c, c, c, c, k, k, 10)
}

theorem philox_impl_default_is_ten_rounds (X K : RegionName) : implDefault X K = implTen X K := rfl

def implSymbolic (X K : RegionName) (rounds : Nat) : ComputeKernel := triton {
  tl.region X = tl.uint32, K = tl.uint32
  o = tl.arange(0, 4)
  c0 = tl.load(X + o)
  c1 = tl.load(X + o + 4)
  c2 = tl.load(X + o + 8)
  c3 = tl.load(X + o + 12)
  k0 = tl.load(K + o)
  k1 = tl.load(K + o + 4)
  r0, r1, r2, r3 = tl.philox_impl(c0, c1, c2, c3, k0, k1,
    n_rounds=$(_root_.VeriTile.Triton.Random.roundsConstexpr rounds))
}

/-- A constexpr count that is not a literal is the `static_range` loop of the
source: `_c0, _c2 = c0, c2`, then the six statements on the same names. -/
theorem philox_impl_symbolic_rounds_is_the_source_loop (X K : RegionName) (rounds : Nat) :
    (implSymbolic X K rounds).surfaceBody.drop 7 = operands ++
      [.forLoop "__veritile_random_lib_round" (Random.roundsConstexpr rounds)
        ([copy (hold 0 1) (hold 0 0), copy (hold 2 1) (hold 2 0)] ++
          round32 (hold 0 1) (hold 1 0) (hold 2 1) (hold 3 0) (hold 4 0) (hold 5 0)
            (hold 0 0) (hold 1 0) (hold 2 0) (hold 3 0) (hold 4 0) (hold 5 0))] ++ results 0 := rfl

def implAtLeastFour (X K : RegionName) (extra : Nat) : ComputeKernel := triton {
  tl.region X = tl.uint32, K = tl.uint32
  o = tl.arange(0, 4)
  c = tl.load(X)
  wide = tl.load(X + o)
  k = tl.load(K)
  r0, r1, r2, r3 = tl.philox_impl(c, c, c, wide, k, k,
    n_rounds=$(_root_.VeriTile.Triton.Random.roundsAtLeast 4 extra))
}

def loopCount : ComputeStmt → Option Nat
  | .forLoop _ count _ => some count
  | _ => none

/-- Counters of different shapes with a count known to be at least four: the
first four rounds are listed, and one loop runs the rest. -/
theorem philox_impl_at_least_four_loops_over_the_rest (X K : RegionName) (extra : Nat) :
    ((implAtLeastFour X K extra).surfaceBody.filterMap loopCount) = [extra] ∧
    (targets (implAtLeastFour X K extra)).drop 35 = [some "r0", some "r1", some "r2", some "r3"] :=
  ⟨rfl, rfl⟩

/-- Scalar keys with tensor counters. -/
def implScalarKeys (X K : RegionName) : ComputeKernel := triton {
  tl.region X = tl.uint32, K = tl.uint32
  o = tl.arange(0, 4)
  c = tl.load(X + o)
  k0 = tl.load(K)
  k1 = tl.load(K + 1)
  r0, r1, r2, r3 = tl.philox_impl(c, c, c, c, k0, k1, 1)
}

theorem scalar_keys_results (X K : RegionName) :
    (targets (implScalarKeys X K)).drop 16 = [some "r0", some "r1", some "r2", some "r3"] := rfl

end PhiloxImpl

/-! ### Rejected forms -/

/-- error: tl.randn: seed has no supported source integer profile; annotate a direct external scalar binding with tl.source_integer -/
#guard_msgs in
def unprofiledSeed (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  o = tl.arange(0, 4)
  r = tl.randn(seed_arg, o)
}

/-- error: tl.philox_impl: the first counter requires a uint32 or uint64 source profile; Triton rejects every other type -/
#guard_msgs in
def signedCounter (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  c = tl.arange(0, 4)
  w, x, y, z = tl.philox_impl(c, c, c, c, seed_arg, seed_arg)
}

-- A name the loop assigns has no type on entry to the body: an earlier
-- iteration may have left something else in it.
/-- error: tl.rand: seed has no supported source integer profile; annotate a direct external scalar binding with tl.source_integer -/
#guard_msgs in
def seedAssignedInLoop (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  o = tl.arange(0, 4)
  for i in range(3) {
    x = tl.rand(seed_arg, o)
    seed_arg = 1.5
  }
}

/-! Triton calls `offset.to(tl.uint32)`, so the offset must be a tensor.
Checked on Triton 3.7.1. -/

/-- error: tl.randint: the offset is a Python integer; Triton rejects this (the offset must be a tensor) -/
#guard_msgs in
def integerOffset (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  x = tl.randint(seed_arg, 127)
}

/-- error: tl.rand: the offset is a Python integer; Triton rejects this (the offset must be a tensor) -/
#guard_msgs in
def integerOffsetRand (seed : Int) : ComputeKernel := triton {
  seed_arg = $((seed : Int))
  tl.source_integer seed_arg = tl.int32
  x = tl.rand(seed_arg, 127)
}

end VeriTile.Tests.RandomLibraryFunctions
