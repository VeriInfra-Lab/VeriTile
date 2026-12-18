import VeriTile.Triton.DSL

/-! Values read from `tl.uint32` storage: the record belongs to one binding,
and the complement, the negation and a narrowing store follow the unsigned
type. A signed integer beside such a value is converted, as Triton 3.7.1
does; `tests/lean/SignedUnsignedConversion.lean` states that. -/
namespace VeriTile.Tests.SignedBesideUnsigned
open VeriTile.Triton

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
      (.alg (.intFit IntType.i32 (.add .int .nil (.ref .int [] "i") (.castNatToInt (.ref .nat [] "u")))))) := rfl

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

/-- The negation of a uint32 value is `0 - u`, a checked uint32 result:
debug mode stops the program unless `u = 0`, and otherwise it wraps. -/
example (U O : RegionName) :
    (negateAndNarrow U O).surfaceBody[1]? = some (.assign .nat [] "n"
      (.alg (.castIntToNat (.intFit IntType.u32
        (.sub .int .nil (.constInt 0) (.castNatToInt (.ref .nat [] "u"))))))) := rfl

/-- A uint32 value stored through a bf16 pointer is rounded once; it is exact
in fp64. -/
example (U O : RegionName) :
    (negateAndNarrow U O).surfaceBody[2]? = some (.store .bf16 []
      (.region (Region.cast O) (.constNat 0))
      (.alg (.castFloat .real .bf16 (.withPrecision .real .fp64 (.natToReal (.ref .nat [] "u")))))
      .none) := rfl

/-! An int8 value beside a uint8 or uint16 value is converted to that
unsigned type, as C's usual arithmetic conversions give and Triton 3.7.1
compiles: the sum is a uint8 or uint16 result, so an int8 -1 plus a uint8 0
is 255. An int32 beside uint8 keeps its type. The results record their Triton
type (`natFit`, `intFit`), which each machine mode reads. -/

def narrowMixed (A B U V : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8, B = tl.int32, U = tl.uint8, V = tl.uint16
  a = tl.load(A)
  b = tl.load(B)
  u = tl.load(U)
  v = tl.load(V)
  s = a + u
  t = v + a
  w = b + u
  c = a < u
}

example (A B U V : RegionName) :
    (narrowMixed A B U V).surfaceBody[4]? = some (.assign .nat [] "s"
      (.alg (.natFit ⟨IntType.u8, .checked⟩
        (.add .nat .nil (.intToUnsigned 8 (.ref .int [] "a")) (.ref .nat [] "u"))))) := rfl

example (A B U V : RegionName) :
    (narrowMixed A B U V).surfaceBody[5]? = some (.assign .nat [] "t"
      (.alg (.natFit ⟨IntType.u16, .checked⟩
        (.add .nat .nil (.ref .nat [] "v") (.intToUnsigned 16 (.ref .int [] "a")))))) := rfl

example (A B U V : RegionName) :
    (narrowMixed A B U V).surfaceBody[6]? = some (.assign .int [] "w"
      (.alg (.intFit ⟨IntType.i32, .checked⟩
        (.add .int .nil (.ref .int [] "b") (.castNatToInt (.ref .nat [] "u")))))) := rfl

/-- The comparison is unsigned too: an int8 -1 is not below a uint8 0. -/
example (A B U V : RegionName) :
    (narrowMixed A B U V).surfaceBody[7]? = some (.assign .bool [] "c"
      (.alg (.lt .nat .nil (.intToUnsigned 8 (.ref .int [] "a")) (.ref .nat [] "u")))) := rfl

/-- The converted int8 -1 is 255. -/
example : (BitVec.ofInt 8 (-1)).toNat = 255 := by decide

/-- A uint64 value converted to int64 is reinterpreted, as Triton's
same-width integer cast is: one of 2^63 or more becomes negative. -/
def reinterpret64 (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint64
  u = tl.load(U)
  s = u.to(tl.int64)
}

example (U : RegionName) :
    (reinterpret64 U).surfaceBody[1]? = some (.assign .int [] "s"
      (.alg (.intToSigned 64 (.castNatToInt (.ref .nat [] "u"))))) := rfl

/-- An inline load of int8 storage beside uint8 is converted too, as Triton
makes the sum uint8. -/
def inlineByte (A U : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8, U = tl.uint8
  u = tl.load(U)
  s = tl.load(A) + u
}

example (A U : RegionName) : ∃ a,
    (inlineByte A U).surfaceBody[1]? = some (.assign .nat [] "s"
      (.alg (.natFit ⟨IntType.u8, .checked⟩
        (.add .nat .nil (.intToUnsigned 8 a) (.ref .nat [] "u"))))) := ⟨_, rfl⟩

/-- An int16 value beside uint16 is converted to uint16, as Triton makes the
sum uint16: a loaded int16, an inline load of int16 storage and an int16
conversion. -/
def shortMixed (A U : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int16, U = tl.uint16
  a = tl.load(A)
  u = tl.load(U)
  s = a + u
  t = tl.load(A) + u
}

example (A U : RegionName) :
    (shortMixed A U).surfaceBody[2]? = some (.assign .nat [] "s"
      (.alg (.mod .nat .nil (.add .nat .nil (.intToUnsigned 16 (.ref .int [] "a")) (.ref .nat [] "u"))
        (.constNat 65536)))) := rfl

example (A U : RegionName) : ∃ a,
    (shortMixed A U).surfaceBody[3]? = some (.assign .nat [] "t"
      (.alg (.mod .nat .nil (.add .nat .nil (.intToUnsigned 16 a) (.ref .nat [] "u"))
        (.constNat 65536)))) := ⟨_, rfl⟩

/-- Beside uint8 an int16 keeps its type, as in Triton. -/
def shortBesideByte (A U : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int16, U = tl.uint8
  a = tl.load(A)
  u = tl.load(U)
  s = a + u
}

example (A U : RegionName) : ∃ e,
    (shortBesideByte A U).surfaceBody[2]? = some (.assign .int [] "s" e) := ⟨_, rfl⟩

/-- `^` converts an int8 beside uint8 as `|` does: Triton makes both uint8. -/
def byteXor (A U : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8, U = tl.uint8
  a = tl.load(A)
  u = tl.load(U)
  s = a ^ u
}

example (A U : RegionName) :
    (byteXor A U).surfaceBody[2]? = some (.assign .nat [] "s"
      (.alg (.bitXor .nil (.intToUnsigned 8 (.ref .int [] "a")) (.ref .nat [] "u")))) := rfl

end VeriTile.Tests.SignedBesideUnsigned
