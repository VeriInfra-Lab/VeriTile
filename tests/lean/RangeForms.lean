import VeriTile.Triton
import tests.lean.StaticRangesReference

/-!
`tl.range` and the multi-argument `tl.static_range`, as Triton 3.7.1 compiles
them (compile-only, `GPUTarget("cuda", 90, 32)`).

`tl.range(a, b, c)` produces the same loop as `range(a, b, c)`; its keywords
only attach scheduling attributes (`tt.num_stages`, `tt.loop_unroll_factor`,
`tt.flatten`, `tt.disallow_acc_multi_buffer`, `tt.warp_specialize`) to it.
`tl.static_range(1, 8, 3)` is unrolled with the index bound to the Python
integers 1, 4, 7; `tl.static_range(5, 0, -2)` to 5, 3, 1. A zero step is
rejected by Python, and a bound that is not a constexpr by Triton. With a
bound that is a constant of the kernel the loop is kept, counting from the
start by the step.
-/

namespace VeriTile.Tests.RangeForms

open VeriTile.Triton

/-! ### `tl.range` -/

def rangeStop (X : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  acc = tl.load(X)
  for i in range($(n)) { acc = acc + tl.load(X + i) }
  tl.store(X, acc)
}

def tlRangeStop (X : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  acc = tl.load(X)
  for i in tl.range($(n)) { acc = acc + tl.load(X + i) }
  tl.store(X, acc)
}

def tlRangeKeywords (X : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  acc = tl.load(X)
  for i in tl.range($(n), num_stages=3, loop_unroll_factor=2, flatten=True,
      disallow_acc_multi_buffer=False, warp_specialize=True) {
    acc = acc + tl.load(X + i)
  }
  tl.store(X, acc)
}

example (X : RegionName) (n : Nat) : tlRangeStop X n = rangeStop X n := rfl
example (X : RegionName) (n : Nat) : tlRangeKeywords X n = rangeStop X n := rfl

def rangeStartStop (X N : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, N = tl.int32
  n = tl.load(N)
  acc = tl.load(X)
  for i in range(2, n) { acc = acc + tl.load(X + i) }
  tl.store(X, acc)
}

def tlRangeStartStop (X N : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, N = tl.int32
  n = tl.load(N)
  acc = tl.load(X)
  for i in tl.range(2, n, num_stages=2) { acc = acc + tl.load(X + i) }
  tl.store(X, acc)
}

example (X N : RegionName) : tlRangeStartStop X N = rangeStartStop X N := rfl

def rangeStep (X N : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, N = tl.int32
  n = tl.load(N)
  acc = tl.load(X)
  for i in range(2, n, 3) { acc = acc + tl.load(X + i) }
  tl.store(X, acc)
}

def tlRangeStep (X N : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, N = tl.int32
  n = tl.load(N)
  acc = tl.load(X)
  for i in tl.range(2, n, 3, flatten=False) { acc = acc + tl.load(X + i) }
  tl.store(X, acc)
}

example (X N : RegionName) : tlRangeStep X N = rangeStep X N := rfl

/-- A `tl.range` loop nested in an `if` and in another loop is rewritten too. -/
def nested (X : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  acc = tl.load(X)
  if acc > 0.0 {
    for i in tl.range($(n)) {
      for j in tl.range($(n), num_stages=1) { acc = acc + tl.load(X + j) }
    }
  }
  tl.store(X, acc)
}

def nestedPlain (X : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  acc = tl.load(X)
  if acc > 0.0 {
    for i in range($(n)) {
      for j in range($(n)) { acc = acc + tl.load(X + j) }
    }
  }
  tl.store(X, acc)
}

example (X : RegionName) (n : Nat) : nested X n = nestedPlain X n := rfl

/-! ### `tl.static_range` with a start or a step -/

def startStopStep (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  x = tl.load(X)
  a = x
  for j in tl.static_range(1, 8, 3) { a = a * x + j }
  tl.store(O, a)
}

/-- The index is the Python integer of each iteration: 1, 4, 7. -/
example (X O : RegionName) : (startStopStep X O).surfaceBody = [
    .assign .real [] "x" (.compute (.load .fp32 (.region X (.constNat 0)) .none)),
    .assign .real [] "a" (.compute (.alg .fp32 (.ref .real [] "x"))),
    .assign .int [] "j" (.alg (.constInt 1)),
    .assign .real [] "a" (.compute (.alg .fp32
      (.add .real .nil (.mul .real .nil (.ref .real [] "a") (.ref .real [] "x")) (.const 1)))),
    .assign .int [] "j" (.alg (.constInt 4)),
    .assign .real [] "a" (.compute (.alg .fp32
      (.add .real .nil (.mul .real .nil (.ref .real [] "a") (.ref .real [] "x")) (.const 4)))),
    .assign .int [] "j" (.alg (.constInt 7)),
    .assign .real [] "a" (.compute (.alg .fp32
      (.add .real .nil (.mul .real .nil (.ref .real [] "a") (.ref .real [] "x")) (.const 7)))),
    .store .real [] (.region O (.constNat 0)) (.compute (.alg .fp32 (.ref .real [] "a"))) .none] := rfl

def descending (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  a = tl.load(X)
  for j in tl.static_range(5, 0, -2) { a = a + tl.load(X + j) }
  tl.store(O, a)
}

/-- `range(5, 0, -2)` is 5, 3, 1: the loads read `X + 5`, `X + 3`, `X + 1`. -/
example (X O : RegionName) : (descending X O).surfaceBody = [
    .assign .real [] "a" (.compute (.load .fp32 (.region X (.constNat 0)) .none)),
    .assign .nat [] "j" (.alg (.constNat 5)),
    .assign .real [] "a" (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "a")
      (.load .real (.region X (.constNat 5)) .none)))),
    .assign .nat [] "j" (.alg (.constNat 3)),
    .assign .real [] "a" (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "a")
      (.load .real (.region X (.constNat 3)) .none)))),
    .assign .nat [] "j" (.alg (.constNat 1)),
    .assign .real [] "a" (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "a")
      (.load .real (.region X (.constNat 1)) .none)))),
    .store .real [] (.region O (.constNat 0)) (.compute (.alg .fp32 (.ref .real [] "a"))) .none] := rfl

/-- The index keeps its last value after the loop, as in Python. -/
def indexAfter (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  a = tl.load(X)
  for j in tl.static_range(2, 4) { a = a + a }
  tl.store(O, a + j)
}

example (X O : RegionName) : (indexAfter X O).surfaceBody.getLast? = some
    (.store .real [] (.region O (.constNat 0)) (.compute (.alg .fp32
      (.add .real .nil (.ref .real [] "a") (.const 3)))) .none) := rfl

/-- `range(3, 3)` and `range(4, 1)` are empty: the body does not run. -/
def empty (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  a = tl.load(X)
  for j in tl.static_range(3, 3) { a = a + a }
  for j in tl.static_range(4, 1) { a = a + a }
  tl.store(O, a)
}

def emptyWritten (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  a = tl.load(X)
  tl.store(O, a)
}

example (X O : RegionName) : (empty X O).surfaceBody = (emptyWritten X O).surfaceBody := rfl

/-- A start of 0 and no step is the one-argument loop. -/
def zeroStart (X O : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  a = tl.load(X)
  for j in tl.static_range(0, 3) { a = a + tl.load(X + j) }
  for j in tl.static_range(0, $(N)) { a = a + tl.load(X + j) }
  tl.store(O, a)
}

def oneArgument (X O : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  a = tl.load(X)
  for j in tl.static_range(3) { a = a + tl.load(X + j) }
  for j in tl.static_range($(N)) { a = a + tl.load(X + j) }
  tl.store(O, a)
}

example (X O : RegionName) (N : Nat) : zeroStart X O N = oneArgument X O N := rfl

/-! ### Pasted Python source -/

open StaticRangesReference in
def pastedTlRange (Out : RegionName) (HEAD_DIM KCACHE_X : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    for i in tl.range(0, HEAD_DIM, num_stages=2):
        tl.store(Out + i, i)
  }

open StaticRangesReference in
def pastedRange (Out : RegionName) (HEAD_DIM KCACHE_X : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    for i in range(0, HEAD_DIM):
        tl.store(Out + i, i)
  }

example (Out : RegionName) (H K : Nat) : pastedTlRange Out H K = pastedRange Out H K := rfl

open StaticRangesReference in
def pastedStaticRange (Out : RegionName) (HEAD_DIM KCACHE_X : Nat) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    for i in tl.static_range(1, 6, 2):
        tl.store(Out + i, i)
  }

/-- The iterations of `range(1, 6, 2)`: the index and the stored value are 1, 3, 5. -/
example (Out : RegionName) (H K : Nat) : (pastedStaticRange Out H K).surfaceBody = [
    .assign .nat [] "i" (.alg (.constNat 1)),
    .store .int [] (.region (Region.cast Out) (.ref .nat [] "i"))
      (.alg (.floatToInt none .real 32 (.const 1))) .none,
    .assign .nat [] "i" (.alg (.constNat 3)),
    .store .int [] (.region (Region.cast Out) (.ref .nat [] "i"))
      (.alg (.floatToInt none .real 32 (.const 3))) .none,
    .assign .nat [] "i" (.alg (.constNat 5)),
    .store .int [] (.region (Region.cast Out) (.ref .nat [] "i"))
      (.alg (.floatToInt none .real 32 (.const 5))) .none] := rfl

/-! ### Rejected forms -/

/-- error: tl.static_range: the step must not be zero (Python rejects range() with a zero step) -/
#guard_msgs in
def zeroStep (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range(0, 4, 0) { a = a + a }
}

/-- error: tl.static_range: with a start or a step, each bound is an integer literal -/
#guard_msgs in
def runtimeBound (X N : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, N = tl.int32
  n = tl.load(N)
  a = tl.load(X)
  for j in tl.static_range(1, n) { a = a + a }
}

/-! ### Bounds that are constants of the kernel, and negative index values -/

def symbolicStop (X : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range(1, $(N), 2) { a = a * j }
  tl.store(X, a)
}

/-- The loop is kept: it counts from 1 by 2 below `N`. -/
example (X : RegionName) (N : Nat) : ∃ body, (symbolicStop X N).surfaceBody[1]? = some
    (.forRange "j" 1 N 2 body) := ⟨_, rfl⟩

def symbolicStopStatic (X : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range($(N)) { a = a * j }
  tl.store(X, a)
}

def symbolicStopFromZero (X : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range(0, $(N), 1) { a = a * j }
  tl.store(X, a)
}

example (X : RegionName) (N : Nat) :
    (symbolicStopFromZero X N).surfaceBody = (symbolicStopStatic X N).surfaceBody := rfl

def negativeIndex (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range(1, -2, -1) { a = a * j }
  tl.store(X, a)
}

/-- The index takes the Python integers 1, 0, -1; the last copy multiplies by -1. -/
example (X : RegionName) : (negativeIndex X).surfaceBody[6]? = some
    (.assign .real [] "a" (.compute (.alg .fp32
      (.mul .real .nil (.ref .real [] "a") (.const (-1)))))) := rfl

/-! ### Signed bounds and a count downwards beside a kernel constant

`tl.static_range($(N), 0, -2)` counts `N, N - 2, …` while the index is above
0. The loop is kept: `-j` counts up from `-N` to below `-0`, and the index is
its negation. A negative literal beside a constant counts up over integers. -/

def symbolicDescending (X : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range($(N), 0, -2) { a = a + tl.load(X + j) }
}

example (X : RegionName) (N : Nat) : (symbolicDescending X N).surfaceBody[1]? = some
    (.forRangeInt "__rev_j" (.constInt (-(N : Int))) (.constInt (-0)) (.constNat 2)
      [.assign .int [] "j" (.alg (.sub .int .nil (.constInt 0) (.ref .int [] "__rev_j"))),
       .assign .real [] "a" (.compute (.alg .fp32
         (.add .real .nil (.ref .real [] "a")
           (.load .real (.region X (Op.accessOffset (.ref .int [] "j"))) .none))))]) := rfl

def symbolicBelowZero (X : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range($(N), -3, -1) { a = a * j }
}

example (X : RegionName) (N : Nat) : (symbolicBelowZero X N).surfaceBody[1]? = some
    (.forRangeInt "__rev_j" (.constInt (-(N : Int))) (.constInt (-(-3))) (.constNat 1)
      [.assign .int [] "j" (.alg (.sub .int .nil (.constInt 0) (.ref .int [] "__rev_j"))),
       .assign .real [] "a" (.compute (.alg .fp32
         (.mul .real .nil (.ref .real [] "a") (.intToReal (.ref .int [] "j")))))]) := rfl

def negativeStart (X : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range(-2, $(N), 3) { a = a * j }
}

example (X : RegionName) (N : Nat) : (negativeStart X N).surfaceBody[1]? = some
    (.forRangeInt "j" (.constInt (-2)) (.constInt (N : Int)) (.constNat 3)
      [.assign .real [] "a" (.compute (.alg .fp32
         (.mul .real .nil (.ref .real [] "a") (.intToReal (.ref .int [] "j")))))]) := rfl

/-- error: tl.static_range: the step must not be zero (Python rejects range() with a zero step) -/
#guard_msgs in
def symbolicZeroStep (X : RegionName) (N : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  a = tl.load(X)
  for j in tl.static_range($(N), 0, 0) { a = a + a }
}

end VeriTile.Tests.RangeForms
