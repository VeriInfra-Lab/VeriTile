import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.IntegerCallSyntax

/-! The index of a `tl.static_range` loop in arithmetic with a Python float.
Triton 3.7.1 unrolls the loop and the index is a Python integer, so `j * 0.1`,
`j + 0.5` and `j / 3` are Python double arithmetic. The result is a Python
float: Triton makes it an fp32 constant, and a narrow tensor beside it gets
that fp32 value converted to its type, except that a division or `tl.maximum`
widens the tensor to fp32 and a comparison is made in fp32. In arithmetic
with an fp64 tensor, as the other branch of its `tl.where` and as the fill of
an fp64 `tl.full`, the constant is the double itself ("a tl.static_range index
in Python float arithmetic" and "Python float beside an fp64 tensor" in
`experiments/floating_point/triton_source_facts/report.txt`). -/
namespace VeriTile.Tests.StaticRangePythonFloat
open VeriTile.Triton

/-- `j * 0.1` in double precision. -/
abbrev tenth : Op .real [] := .mul .real .nil (.natToReal (.ref .nat [] "j")) (.const 0.1)

/-- A Python double as the fp32 constant Triton makes of it. -/
abbrev asFP32 (d : Op .real []) : Op .fp32 [] := .castFloat .real .fp32 (.withPrecision .real .fp64 d)

def beside32 (X : RegionName) (N : Nat) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  for j in tl.static_range(N):
    r = x * (j * 0.1)
    s = x + (0.5 + j)
    t = x - j / 3
    u = x * (j * 0.1 + 0.5)
    v = x * j * 0.1
    w = tl.where(x > j * 0.1, x, j * 0.1)
}

example (X : RegionName) (N : Nat) :
    (beside32 X N).surfaceBody[1]? = some (.forLoop "j" N
      [.assign .real [] "r" (.compute (.alg .fp32
          (.mul .real .nil (.ref .real [] "x") (.castFloat .fp32 .real (asFP32 tenth))))),
       .assign .real [] "s" (.compute (.alg .fp32
          (.add .real .nil (.ref .real [] "x") (.castFloat .fp32 .real
            (asFP32 (.add .real .nil (.const 0.5) (.natToReal (.ref .nat [] "j")))))))),
       .assign .real [] "t" (.compute (.alg .fp32
          (.sub .real .nil (.ref .real [] "x") (.castFloat .fp32 .real
            (asFP32 (.div .real .nil (.natToReal (.ref .nat [] "j")) (.const 3))))))),
       .assign .real [] "u" (.compute (.alg .fp32
          (.mul .real .nil (.ref .real [] "x") (.castFloat .fp32 .real
            (asFP32 (.add .real .nil tenth (.const 0.5))))))),
       -- `x * j * 0.1` is `(x * j) * 0.1`: fp32 tensor arithmetic throughout.
       .assign .real [] "v" (.compute (.alg .fp32
          (.mul .real .nil (.mul .real .nil (.ref .real [] "x") (.natToReal (.ref .nat [] "j")))
            (.const 0.1)))),
       .assign .real [] "w" (.compute (.alg .fp32
          (.where (.gt .real .nil (.ref .real [] "x") (.castFloat .fp32 .real (asFP32 tenth)))
            (.ref .real [] "x") (.castFloat .fp32 .real (asFP32 tenth)))))]) := rfl

def besideBF16 (X : RegionName) (N : Nat) : ComputeKernel := triton (X : *bf16) {
  x = tl.load(X)
  for j in tl.static_range(N):
    r = x * (j * 0.1)
    t = x / (j * 0.1)
    w = tl.where(x > j * 0.1, x, j * 0.1)
    y = tl.maximum(x, j * 0.1)
    c = tl.cast(j * 0.1, tl.bfloat16)
}

example (X : RegionName) (N : Nat) :
    (besideBF16 X N).surfaceBody[1]? = some (.forLoop "j" N
      [.assign .bf16 [] "r" (.alg
          (.mul .bf16 .nil (.ref .bf16 [] "x") (.castFloat .fp32 .bf16 (asFP32 tenth)))),
       .assign .real [] "t" (.alg
          (.div .real .nil
            (.withPrecision .real .fp32 (.castFloat .bf16 .real (.ref .bf16 [] "x")))
            (.withPrecision .real .fp32 (.castFloat .fp32 .real (asFP32 tenth))))),
       .assign .bf16 [] "w" (.alg
          (.where (.gt .real .nil (.castFloat .bf16 .real (.ref .bf16 [] "x"))
              (.castFloat .fp32 .real (asFP32 tenth)))
            (.ref .bf16 [] "x") (.castFloat .fp32 .bf16 (asFP32 tenth)))),
       .assign .fp32 [] "y" (.alg
          (.maximumFloat .fp32 .nil
            (.withPrecision .fp32 .fp32 (.castFloat .bf16 .fp32 (.ref .bf16 [] "x")))
            (.withPrecision .fp32 .fp32 (asFP32 tenth)))),
       .assign .bf16 [] "c" (.alg
          (.castFloat .real .bf16
            (.withPrecision .real .fp32 (.castFloat .fp32 .real (asFP32 tenth)))))]) := rfl

/-- Beside an fp64 tensor the constant is the double itself in arithmetic and
as a `tl.where` branch. A comparison, `tl.maximum` and `tl.cast` take the fp32
constant and widen it. -/
def beside64 (X : RegionName) (N : Nat) : ComputeKernel := triton (X : *fp64) {
  x = tl.load(X)
  for j in tl.static_range(N):
    r = x * (j * 0.1)
    w = tl.where(x > j * 0.1, x, j * 0.1)
    y = tl.maximum(x, j * 0.1)
    c = tl.cast(j * 0.1, tl.float64)
}

example (X : RegionName) (N : Nat) :
    (beside64 X N).surfaceBody[1]? = some (.forLoop "j" N
      [.assign .real [] "r" (.compute (.alg .fp64
          (.mul .real .nil (.ref .real [] "x") tenth))),
       .assign .real [] "w" (.compute (.alg .fp64
          (.where (.gt .real .nil (.ref .real [] "x")
              (.castFloat .fp32 .real (.castFloat .real .fp32 tenth)))
            (.ref .real [] "x") tenth))),
       .assign .real [] "y" (.compute (.alg .fp64
          (.maximumFloat .real .nil (.ref .real [] "x")
            (.withPrecision .real .fp32 (.castFloat .fp32 .real (asFP32 tenth)))))),
       .assign .real [] "c" (.compute (.alg .fp64
          (.castFloat .real .real
            (.withPrecision .real .fp32 (.castFloat .fp32 .real (asFP32 tenth))))))]) := rfl

/-- An fp64 fill is the double; a value stored without a tensor beside it is
the fp32 constant, widened. -/
def into64 (X : RegionName) : ComputeKernel := triton (X : *fp64) {
  for j in tl.static_range(4):
    tl.store(X, tl.full([], j * 0.1, dtype=tl.float64))
    tl.store(X, j * 0.1)
}

example (X : RegionName) :
    (into64 X).surfaceBody[0]? = some (.forLoop "j" 4
      [.store .real [] (.region X (.constNat 0))
          (.alg (.full [] (.withPrecision .real .fp64 tenth))) .none,
       .store .real [] (.region X (.constNat 0))
          (.alg (.castFloat .fp32 .real (asFP32 tenth))) .none]) := rfl

/-! A Python float kept in a variable stays a Python constant in Triton and
takes a type only where a tensor uses it. -/

/--
error: a Python float computed from a tl.static_range index stays a Python constant in Triton and takes its type where it is used; write the expression where the tensor uses it
-/
#guard_msgs in
def assigned (X : RegionName) (N : Nat) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  for j in tl.static_range(N):
    w = j * 0.1
}

/-- The element type of the pointer is the dtype of the constant. -/
def openFill (X : RegionName) (N : Nat) : ComputeKernel := triton (X : *fp32) {
  for j in tl.static_range(N):
    tl.store(X, tl.full([], j * 0.1, dtype=X.dtype.element_ty))
}
def openFillWritten (X : RegionName) (N : Nat) : ComputeKernel := triton (X : *fp32) {
  for j in tl.static_range(N):
    tl.store(X, tl.full([], j * 0.1, dtype=tl.float32))
}
example (X : RegionName) (N : Nat) : openFill X N = openFillWritten X N := rfl

/-- With a literal count the loop is expanded as Triton unrolls it: each
iteration fills with the Python product of its own index. -/
def openFillUnrolled (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  for j in tl.static_range(2):
    tl.store(X, tl.full([], j * 0.1, dtype=X.dtype.element_ty))
}

/-! Pasted source: the index of a source `tl.static_range` loop is the same
Python integer, while the index of a source `range` loop over a constexpr
bound is not. -/

def signature : CallSignature where
  pointers := [("Y",.fp32)]
  scalars := [("n",.i32)]
  constexpr := ["COUNT","BLOCK"]
  writePorts := ["Y"]

def pasted (Y : RegionName) (n COUNT BLOCK : Nat) (hB : Random.ArangeSizeDomain BLOCK) : ComputeKernel :=
  with_triton_call signature call_args [n := n] integer_args [] arange_args [BLOCK := hB] in triton {
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for q in tl.static_range(tl.cdiv(COUNT, BLOCK)):
      acc = acc + (q * 0.1)
    tl.store(Y + tl.arange(0, BLOCK), acc, mask=tl.arange(0, BLOCK) < n)
  }

example (Y : RegionName) (n COUNT BLOCK : Nat) (hB : Random.ArangeSizeDomain BLOCK) :
    (pasted Y n COUNT BLOCK hB).surfaceBody[1]? = some (.forLoop "q" ((COUNT + BLOCK - 1) / BLOCK)
      [.assign .real [Random.i32ArangeSize BLOCK hB] "acc" (.compute (.alg .fp32
        (.add .real .scalarR (.ref .real [Random.i32ArangeSize BLOCK hB] "acc")
          (.castFloat .fp32 .real (asFP32
            (.mul .real .nil (.natToReal (.ref .nat [] "q")) (.const 0.1)))))))]) := rfl

/-- The index of a `range` loop is an int32 tensor, so the product is fp32
tensor arithmetic. -/
def pastedRange (Y : RegionName) (n COUNT BLOCK : Nat) (hB : Random.ArangeSizeDomain BLOCK) : ComputeKernel :=
  with_triton_call signature call_args [n := n] integer_args [] arange_args [BLOCK := hB] in triton {
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for q in range(COUNT):
      acc = acc + (q * 0.1)
    tl.store(Y + tl.arange(0, BLOCK), acc, mask=tl.arange(0, BLOCK) < n)
  }

example (Y : RegionName) (n COUNT BLOCK : Nat) (hB : Random.ArangeSizeDomain BLOCK) :
    (pastedRange Y n COUNT BLOCK hB).surfaceBody[1]? = some (.forLoop "q" COUNT
      [.assign .real [Random.i32ArangeSize BLOCK hB] "acc" (.compute (.alg .fp32
        (.add .real .scalarR (.ref .real [Random.i32ArangeSize BLOCK hB] "acc")
          (.mul .real .nil (.natToReal (.ref .nat [] "q")) (.const 0.1)))))]) := rfl

end VeriTile.Tests.StaticRangePythonFloat
