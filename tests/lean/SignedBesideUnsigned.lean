import VeriTile.Triton.DSL

/-! A signed integer beside a value read from `tl.uint32` storage. Triton 3.7.1
converts the signed operand to uint32 (and rejects `//` and `%`); see "int32
beside uint32" in `experiments/floating_point/triton_source_facts/report.txt`.
The conversion is not modeled, so the DSL rejects the mix. -/
namespace VeriTile.Tests.SignedBesideUnsigned
open VeriTile.Triton

/-- error: arithmetic: a signed integer beside a uint32 value is converted to uint32 in Triton and wraps when negative; this conversion is not modeled -/
#guard_msgs in
def add (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  i = tl.load(I)
  u = tl.load(U)
  r = i + u
}

/-- error: runtime integer division: a signed integer beside a uint32 value is converted to uint32 in Triton and wraps when negative; this conversion is not modeled -/
#guard_msgs in
def floorDivide (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  i = tl.load(I)
  u = tl.load(U)
  r = i // u
}

/-- error: tl.maximum: a signed integer beside a uint32 value is converted to uint32 in Triton and wraps when negative; this conversion is not modeled -/
#guard_msgs in
def maximum (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  i = tl.load(I)
  u = tl.load(U)
  r = tl.maximum(i, u)
}

/-- error: comparison: a signed integer beside a uint32 value is converted to uint32 in Triton and wraps when negative; this conversion is not modeled -/
#guard_msgs in
def compare (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  i = tl.load(I)
  u = tl.load(U)
  r = i < u
}

def rebound (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  i = tl.load(I)
  u = tl.load(U)
  u = tl.program_id(0)
  r = i + u
}

/-- The fact belongs to one binding. `tl.program_id` is int32 in Triton, so
the sum after the rebinding is an ordinary signed sum. -/
example (I U : RegionName) :
    (rebound I U).surfaceBody[3]? = some (.assign .int [] "r"
      (.alg (.add .int .nil (.ref .int [] "i") (.castNatToInt (.ref .nat [] "u"))))) := rfl

def complement (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U)
  r = ~u
}

/-- The complement of a uint32 value is `2^32 - 1 - u`. -/
example (U : RegionName) :
    (complement U).surfaceBody[1]? = some (.assign .nat [] "r"
      (.alg (.sub .nat .nil (.constNat 4294967295) (.ref .nat [] "u")))) := rfl

def negateAndNarrow (U O : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, O = tl.bfloat16
  u = tl.load(U)
  n = -u
  tl.store(O, u)
}

/-- The negation of a uint32 value wraps modulo 2^32. -/
example (U O : RegionName) :
    (negateAndNarrow U O).surfaceBody[1]? = some (.assign .nat [] "n"
      (.alg (.mod .nat .nil (.sub .nat .nil (.constNat 4294967296) (.ref .nat [] "u"))
        (.constNat 4294967296)))) := rfl

/-- A uint32 value stored through a bf16 pointer is rounded once; it is exact
in fp64. -/
example (U O : RegionName) :
    (negateAndNarrow U O).surfaceBody[2]? = some (.store .bf16 []
      (.region (Region.cast O) (.constNat 0))
      (.alg (.castFloat .real .bf16 (.withPrecision .real .fp64 (.natToReal (.ref .nat [] "u")))))
      .none) := rfl

end VeriTile.Tests.SignedBesideUnsigned
