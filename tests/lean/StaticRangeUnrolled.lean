import VeriTile.Triton

/-!
Triton 3.7.1 unrolls `tl.static_range`. A variable may change type between
iterations, and a variable first assigned in the body, like the index, is
defined after the loop. The DSL expands the iterations one after another in
those cases and keeps a loop otherwise.
-/

namespace VeriTile.Tests.StaticRangeUnrolled

open VeriTile.Triton

/-- An int32 value becomes fp32 in the first iteration. -/
def typeChange (X I O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32, O = tl.float32
  x = tl.load(X)
  a = tl.load(I)
  for j in tl.static_range(2) { a = a * x }
  tl.store(O, a)
}

/-- Iteration 0 converts the integer; iteration 1 multiplies two fp32 values. -/
example (X I O : RegionName) : (typeChange X I O).surfaceBody[3]? = some (.assign .real [] "a"
    (.compute (.alg .fp32 (.mul .real .nil (.intToReal (.ref .int [] "a")) (.ref .real [] "x"))))) := rfl

example (X I O : RegionName) : (typeChange X I O).surfaceBody[5]? = some (.assign .real [] "a"
    (.compute (.alg .fp32 (.mul .real .nil (.ref .real [] "a") (.ref .real [] "x"))))) := rfl

/-- A variable first assigned in the body is read after the loop. -/
def definedAfter (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  x = tl.load(X)
  for j in tl.static_range(2) { a = x + j }
  tl.store(O, a)
}

example (X O : RegionName) : (definedAfter X O).surfaceBody[4]? = some (.assign .real [] "a"
    (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "x") (.const 1))))) := rfl

/-- A loop whose variables keep their types stays a loop. -/
def stable (X O : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, O = tl.float32
  x = tl.load(X)
  a = x
  for j in tl.static_range(3) { a = a * x }
  tl.store(O, a)
}

example (X O : RegionName) : (stable X O).surfaceBody[2]? = some (.forLoop "j" 3
    [.assign .real [] "a" (.compute (.alg .fp32 (.mul .real .nil (.ref .real [] "a") (.ref .real [] "x"))))]) := rfl

/-! ### Precision changes

fp32 and fp64 share the `.real` register and differ in their recorded
precision. Triton 3.7.1 unrolls the loop, so after
`for j in tl.static_range(N): a = a.to(tl.float64)` the variable is fp64 when
`N ≥ 1` and `b = a + 1.0; c = b - a` is fp64 arithmetic (`cvt.f64.f32`,
`add.f64`, `sub.f64`, `cvt.rn.f32.f64` at the store), and fp32 when `N = 0`.
With `a = 16777216` the fp64 difference is 1 and the fp32 one 0. See
`experiments/floating_point/triton_source_facts/control_flow_precision.txt`. -/

def toFP64Twice (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X)
  for j in tl.static_range(2) { a = a.to(tl.float64) }
  b = a + 1.0
  c = b - a
  tl.store(Y, c)
}

/-- The first iteration converts the fp32 value, the second converts an fp64
value to fp64. -/
example (X Y : RegionName) : (toFP64Twice X Y).surfaceBody[2]? = some (.assign .real [] "a"
    (.compute (.alg .fp64 (.castFloat .real .real (.withPrecision .real .fp32 (.ref .real [] "a")))))) := rfl

example (X Y : RegionName) : (toFP64Twice X Y).surfaceBody[4]? = some (.assign .real [] "a"
    (.compute (.alg .fp64 (.castFloat .real .real (.ref .real [] "a"))))) := rfl

/-- After the loop the sum and the difference are fp64 operations. -/
example (X Y : RegionName) : ∃ e, (toFP64Twice X Y).surfaceBody[5]? =
    some (.assign .real [] "b" (.compute (.alg .fp64 (.add .real .nil (.ref .real [] "a") e)))) := ⟨_, rfl⟩

example (X Y : RegionName) : (toFP64Twice X Y).surfaceBody[6]? = some (.assign .real [] "c"
    (.compute (.alg .fp64 (.sub .real .nil (.ref .real [] "b") (.ref .real [] "a"))))) := rfl

/-- The store into the fp32 region rounds the fp64 difference. -/
example (X Y : RegionName) : ∃ m, (toFP64Twice X Y).surfaceBody[7]? = some (.store .real [] m
    (.compute (.alg .fp32 (.castFloat .real .real (.withPrecision .real .fp64 (.ref .real [] "c")))))
    .none) := ⟨_, rfl⟩

def toFP64Once (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X)
  for j in tl.static_range(1) { a = a.to(tl.float64) }
  b = a + 1.0
  tl.store(Y, b)
}

example (X Y : RegionName) : ∃ e, (toFP64Once X Y).surfaceBody[3]? =
    some (.assign .real [] "b" (.compute (.alg .fp64 (.add .real .nil (.ref .real [] "a") e)))) := ⟨_, rfl⟩

/-- With no iteration the variable keeps its fp32 type. -/
def toFP64Never (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X)
  for j in tl.static_range(0) { a = a.to(tl.float64) }
  b = a + 1.0
  tl.store(Y, b)
}

example (X Y : RegionName) : ∃ e, (toFP64Never X Y).surfaceBody[1]? =
    some (.assign .real [] "b" (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "a") e)))) := ⟨_, rfl⟩

/-- An inner loop that changes the precision unrolls the outer one too. -/
def toFP64Nested (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X)
  for i in tl.static_range(2) {
    for j in tl.static_range(2) { a = a.to(tl.float64) }
  }
  b = a + 1.0
  tl.store(Y, b)
}

example (X Y : RegionName) : ∃ e, (toFP64Nested X Y).surfaceBody.getLast? = some (.store .real [] e
    (.compute (.alg .fp32 (.castFloat .real .real (.withPrecision .real .fp64 (.ref .real [] "b")))))
    .none) := ⟨_, rfl⟩

/-- An fp64 value converted to fp32 in the body is fp32 after the loop. -/
def toFP32 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X).to(tl.float64)
  for j in tl.static_range(2) { a = a.to(tl.float32) }
  b = a + 1.0
  tl.store(Y, b)
}

example (X Y : RegionName) : ∃ e, (toFP32 X Y).surfaceBody[5]? =
    some (.assign .real [] "b" (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "a") e)))) := ⟨_, rfl⟩

/-- An fp16 conversion in the body leaves an fp16 variable. -/
def toFP16 (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X)
  for j in tl.static_range(2) { a = a.to(tl.float16) }
  b = a + 1.0
  tl.store(Y, b)
}

example (X Y : RegionName) : ∃ e, (toFP16 X Y).surfaceBody[5]? = some (.assign .fp16 [] "b" e) := ⟨_, rfl⟩

/-- A conversion to fp64 and back keeps every carried type: the loop stays a
loop, and its body computes in fp64 before rounding back. -/
def roundTrip (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X)
  for j in tl.static_range(3) {
    a = a.to(tl.float64)
    a = a.to(tl.float32)
  }
  b = a + 1.0
  tl.store(Y, b)
}

example (X Y : RegionName) : (roundTrip X Y).surfaceBody[1]? = some (.forLoop "j" 3
    [.assign .real [] "a"
      (.compute (.alg .fp64 (.castFloat .real .real (.withPrecision .real .fp32 (.ref .real [] "a"))))),
     .assign .real [] "a"
      (.compute (.alg .fp32 (.castFloat .real .real (.withPrecision .real .fp64 (.ref .real [] "a")))))]) := rfl

example (X Y : RegionName) : ∃ e, (roundTrip X Y).surfaceBody[2]? =
    some (.assign .real [] "b" (.compute (.alg .fp32 (.add .real .nil (.ref .real [] "a") e)))) := ⟨_, rfl⟩

/-- An fp64 accumulator of fp32 values keeps its type and stays a loop. -/
def accumulate (X Y : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X)
  s = a.to(tl.float64)
  for j in tl.static_range(4) { s = s + a }
  tl.store(Y, s)
}

example (X Y : RegionName) : ∃ body, (accumulate X Y).surfaceBody[2]? = some (.forLoop "j" 4 body) :=
  ⟨_, rfl⟩

/- A count that is not a literal cannot be unrolled, so a precision change
in the body is rejected. -/
/-- error: loop: `a` enters the loop with one type or shape and is assigned another in the body; Triton rejects that in a `range` loop, and a `tl.static_range` loop that does it is expanded only when its count is a literal. Give it one type before the loop -/
#guard_msgs (error) in
example (X Y : RegionName) (n : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32, Y = tl.float32
  a = tl.load(X)
  for j in tl.static_range($(n)) { a = a.to(tl.float64) }
  tl.store(Y, a)
}

end VeriTile.Tests.StaticRangeUnrolled
