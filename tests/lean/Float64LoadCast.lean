import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.Float64LoadCast
open VeriTile.Triton

def direct (x : RegionName) : ComputeKernel := triton {
  tl.region x = tl.float64
  value = tl.load(x).to(tl.float64)
}

def parenthesized (x : RegionName) : ComputeKernel := triton {
  tl.region x = tl.float64
  value = (tl.load(x)).to(tl.float64)
}

def narrowDirect (x : RegionName) : ComputeKernel := triton {
  tl.region x = tl.float64
  value = tl.load(x).to(tl.float32)
}

def narrowParenthesized (x : RegionName) : ComputeKernel := triton {
  tl.region x = tl.float64
  value = (tl.load(x)).to(tl.float32)
}

def legacyNarrow (x : RegionName) : ComputeKernel := triton {
  value = tl.load(x).to(tl.float32)
}

def legacyAnnotated (x : Region .real) : ComputeKernel := triton {
  value = tl.load($((x : Region .real))).to(tl.float32)
}

/-- A mathematical region parameter is not an explicit fp64 storage declaration. -/
example (x : RegionName) : (legacyNarrow x).surfaceBody =
    [.assign .real [] "value" (.compute (.load .fp32
      (.region x (.constNat 0)) .none))] := rfl

example (x : Region .real) : (legacyAnnotated x).surfaceBody =
    (legacyNarrow x).surfaceBody := rfl

def narrowViaAlias (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float64
  ptr = x + tl.arange(0, $(B))
  value = tl.load(ptr).to(tl.float32)
}

def narrowOverwrittenAlias (x y : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float64
  ptr = x + tl.arange(0, $(B))
  ptr = y + tl.arange(0, $(B))
  value = tl.load(ptr).to(tl.float32)
}

/-- Declared fp64 provenance follows an offset pointer alias. -/
example (x : RegionName) (B : Nat) : (narrowViaAlias x B).surfaceBody.getLast? =
    some (.assign .real [B] "value" (.compute (.alg .fp32
      (.castFloat .real .real
        (.withPrecision .real .fp64
          (.load .real (.ptr (.ref .ptr [B] "ptr")) .none)))))) := rfl

/-- Overwriting that alias with a mathematical pointer removes its fp64 provenance. -/
example (x y : RegionName) (B : Nat) :
    (narrowOverwrittenAlias x y B).surfaceBody.getLast? =
      some (.assign .real [B] "value" (.compute (.load .fp32
        (.ptr (.ref .ptr [B] "ptr")) .none))) := rfl

/-- Narrowing a double load invokes the conversion, not the fp32-load backend. -/
example (x : RegionName) :
    (narrowDirect x).surfaceBody = (narrowParenthesized x).surfaceBody := rfl

example (x : RegionName) : (narrowDirect x).surfaceBody =
    [.assign .real [] "value" (.compute (.alg .fp32
      (.castFloat .real .real (.withPrecision .real .fp64
        (.load .real (.region x (.constNat 0)) .none)))))] := rfl

/-- Parentheses cannot erase the requested fp64 computation profile. -/
example (x : RegionName) : (direct x).surfaceBody = (parenthesized x).surfaceBody := rfl

private def hasFP64Profile : ComputeStmt → Bool
  | .assign _ _ _ (.compute (.alg .fp64 _)) => Bool.true
  | _ => Bool.false

/-- The matching syntax forms both retain an explicit fp64 computation profile. -/
example (x : RegionName) :
    (direct x).surfaceBody.length = 1 ∧
      (direct x).surfaceBody.all hasFP64Profile = Bool.true := ⟨rfl, rfl⟩

def maskedDirect (x : RegionName) (N B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float64
  offsets = tl.arange(0, $(B))
  value = tl.load(x + offsets, mask=offsets < $(N), other=0).to(tl.float64)
}

def maskedParenthesized (x : RegionName) (N B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float64
  offsets = tl.arange(0, $(B))
  value = (tl.load(x + offsets, mask=offsets < $(N), other=0)).to(tl.float64)
}

def maskedPositional (x : RegionName) (N B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float64
  offsets = tl.arange(0, $(B))
  value = tl.load(x + offsets, offsets < $(N), other=0).to(tl.float64)
}

/-- Mask spelling and parentheses preserve the offset load, padding and fp64 cast. -/
example (x : RegionName) (N B : Nat) :
    (maskedDirect x N B).surfaceBody = (maskedParenthesized x N B).surfaceBody ∧
      (maskedDirect x N B).surfaceBody = (maskedPositional x N B).surfaceBody ∧
      (maskedDirect x N B).surfaceBody.getLast?.map hasFP64Profile = some Bool.true :=
  ⟨rfl, rfl, rfl⟩

/-- Triton makes a Python float `other` an fp32 constant before converting
it to the element type: beside fp64 storage `other=0.1` is the fp32 value of
0.1 widened. Beside fp16 storage both roundings of 0.1 agree, so it stays. -/
def floatOther (D H : RegionName) : ComputeKernel := triton {
  tl.region D = tl.float64, H = tl.float16
  o = tl.arange(0, 4)
  d = tl.load(D + o, mask=o < 2, other=0.1)
  h = tl.load(H + o, mask=o < 2, other=0.1)
}

example (D H : RegionName) :
    (floatOther D H).surfaceBody[1]? = some (.assign .real [4] "d"
      (.compute (.alg .fp64 (.load .real (.region D (.ref .nat [4] "o"))
        (.maskOther (.lt .nat .scalarR (.ref .nat [4] "o") (.constNat 2))
          ((Op.castFloat .fp32 .real (.constFloat .fp32 0.1)).broadcast [4])))))) := rfl

example (D H : RegionName) :
    (floatOther D H).surfaceBody[2]? = some (.assign .fp16 [4] "h"
      (.alg (.load .fp16 (.region (Region.cast H) (.ref .nat [4] "o"))
        (.maskOther (.lt .nat .scalarR (.ref .nat [4] "o") (.constNat 2))
          ((Op.castFloat .real .fp16 (.const 0.1)).broadcast [4]))))) := rfl

/-! An explicit `dtype=` fixes the storage, so a floating `.to` after it is a
conversion of the loaded value, as `x.to(...)` is in Triton. It must not be
dropped or turned into a load of the target type. -/

def widenKwarg (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float32
  offsets = tl.arange(0, $(B))
  value = tl.load(x + offsets).to(tl.float64)
}

def widenKwargParenthesized (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float32
  offsets = tl.arange(0, $(B))
  value = (tl.load(x + offsets)).to(tl.float64)
}

def widenRegion (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float32
  offsets = tl.arange(0, $(B))
  value = tl.load(x + offsets).to(tl.float64)
}

/-- The keyword spelling agrees with the parenthesized one and with storage
declared on the region: an fp32 load widened in fp64. -/
example (x : RegionName) (B : Nat) :
    (widenKwarg x B).surfaceBody = (widenKwargParenthesized x B).surfaceBody ∧
      (widenKwarg x B).surfaceBody.getLast? = (widenRegion x B).surfaceBody.getLast? ∧
      (widenKwarg x B).surfaceBody.getLast? =
        some (.assign .real [B] "value" (.compute (.alg .fp64
          (.castFloat .real .real (.withPrecision .real .fp32
            (.load .real (.region x (.ref .nat [B] "offsets")) .none)))))) :=
  ⟨rfl, rfl, rfl⟩

def widenKwargNested (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float32
  offsets = tl.arange(0, $(B))
  value = tl.load(x + offsets).to(tl.float64) * 2.0
}

def widenKwargNestedParenthesized (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float32
  offsets = tl.arange(0, $(B))
  value = (tl.load(x + offsets)).to(tl.float64) * 2.0
}

/-- Inside arithmetic the product is computed in fp64. -/
example (x : RegionName) (B : Nat) :
    (widenKwargNested x B).surfaceBody = (widenKwargNestedParenthesized x B).surfaceBody ∧
      (widenKwargNested x B).surfaceBody.getLast?.map hasFP64Profile = some Bool.true :=
  ⟨rfl, rfl⟩

def widenKwargDot (x y : RegionName) : ComputeKernel := triton {
  tl.region x = tl.float32, y = tl.float32
  i = tl.arange(0, 16)
  offsets = i[:, None] * 16 + i[None, :]
  c = tl.dot(tl.load(x + offsets).to(tl.float64),
    tl.load(y + offsets).to(tl.float64))
}

/-- A following `tl.dot` sees fp64 operands and is an fp64 dot, as in Triton. -/
example (x y : RegionName) :
    (widenKwargDot x y).surfaceBody.getLast?.map hasFP64Profile = some Bool.true := rfl

def narrowKwargFP16 (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float32
  offsets = tl.arange(0, $(B))
  value = tl.load(x + offsets).to(tl.float16)
}

def narrowKwargFP16Parenthesized (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float32
  offsets = tl.arange(0, $(B))
  value = (tl.load(x + offsets)).to(tl.float16)
}

def widenKwargFP16 (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float16
  offsets = tl.arange(0, $(B))
  value = tl.load(x + offsets).to(tl.float32)
}

def widenKwargFP16Parenthesized (x : RegionName) (B : Nat) : ComputeKernel := triton {
  tl.region x = tl.float16
  offsets = tl.arange(0, $(B))
  value = (tl.load(x + offsets)).to(tl.float32)
}

/-- Narrowing to fp16 and widening from fp16 keep their conversions too. -/
example (x : RegionName) (B : Nat) :
    (narrowKwargFP16 x B).surfaceBody = (narrowKwargFP16Parenthesized x B).surfaceBody ∧
      (widenKwargFP16 x B).surfaceBody = (widenKwargFP16Parenthesized x B).surfaceBody :=
  ⟨rfl, rfl⟩

/-- An integer beside an fp64 value is converted to fp64 in one step, as
Triton 3.7.1 emits `sitofp ... to f64`; it is not rounded to fp32 first. -/
def integerBesideDouble (A B : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int64, B = tl.float64
  a = tl.load(A)
  b = tl.load(B)
  r = a + b
  q = b / a
}

example (A B : RegionName) : (integerBesideDouble A B).surfaceBody.drop 2 =
    [.assign .real [] "r" (.compute (.alg .fp64
      (.add .real .nil (.intToReal (.ref .int [] "a")) (.ref .real [] "b")))),
     .assign .real [] "q" (.compute (.alg .fp64
      (.div .real .nil (.ref .real [] "b") (.intToReal (.ref .int [] "a")))))] := rfl

#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Tests.Float64LoadCast
