import VeriTile.Triton
import VeriTile.Meta.StatementAudit

/-!
`llrint` and a bitcast have no form in the exact expressions. Inside another
expression the DSL assigns them to a variable first, as a kernel may write it.
A store and an assignment compute one as their whole value.
-/

namespace VeriTile.Tests.InPlaceComputeOperations

open VeriTile.Triton

/-- The registers a program assigns, in order. -/
def assigned (kernel : ComputeKernel) : List String :=
  kernel.surfaceBody.filterMap fun
    | .assign _ _ name _ => some name
    | _ => none

/-- The int64 result of `llrint` converts to the element type of the pointer. -/
def inPlace (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  tl.store(X, tl.extra.cuda.libdevice.llrint(tl.load(X)))
}

/-- The program of `llrint` of the first element. -/
abbrev rounded (X : RegionName) : ComputeStmt := .assign .int [] "__held_value_0"
  (.llrint (.compute (.load .fp32 (.region X (.constNat 0)) .none)))

theorem in_place (X : RegionName) : (inPlace X).surfaceBody =
    [rounded X, .store .real [] (.region X (.constNat 0))
      (.compute (.alg .fp32 (.intToReal (.ref .int [] "__held_value_0")))) .none] := rfl

/-- The variable is an int64 register: arithmetic, a comparison, a conversion
and a store read it. -/
def roundedVariable (X L : RegionName) : ComputeKernel := triton (X : *fp32, L : *i64) {
  y = tl.extra.cuda.libdevice.llrint(tl.load(X))
  z = y
  c = tl.where(y > 127, 127, y)
  f = y.to(tl.float32) * 0.5
  tl.store(L, y + 1)
}

example (X L : RegionName) : (roundedVariable X L).surfaceBody[1]? =
    some (.assign .int [] "z" (.alg (.ref .int [] "y"))) := rfl

/-- One inside another: the inner one is assigned, and the store computes the outer one. -/
def nested (X L : RegionName) : ComputeKernel := triton (X : *fp32, L : *i64) {
  tl.store(L, tl.extra.cuda.libdevice.llrint(tl.extra.cuda.libdevice.llrint(tl.load(X)).to(tl.float32) * 1.5))
}

example (X L : RegionName) : (nested X L).surfaceBody =
    [rounded X, .store .int [] (.region (Region.cast L) (.constNat 0))
      (.llrint (.compute (.alg .fp32 (.mul .real .nil
        (.intToReal (.ref .int [] "__held_value_0")) (.const 1.5))))) .none] := rfl

/-- A condition of an `if`. -/
def condition (X L : RegionName) : ComputeKernel := triton (X : *fp32, L : *i64) {
  if tl.extra.cuda.libdevice.llrint(tl.load(X)) > 0:
    tl.store(L, 1)
}

example (X L : RegionName) : assigned (condition X L) = ["__held_value_0"] := rfl

/-- The condition of a `while` is computed again after each iteration. -/
def loop (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  while tl.extra.cuda.libdevice.llrint(tl.load(X)) < 4:
    tl.store(X, tl.load(X) + 1.0)
}

theorem loop_computes_again (X : RegionName) : (loop X).surfaceBody =
    [rounded X, .whileLoop (.lt .int .nil (.ref .int [] "__held_value_0") (.constInt 4))
      [.store .real [] (.region X (.constNat 0)) (.compute (.alg .fp32
          (.add .real .nil (.load .real (.region X (.constNat 0)) .none) (.const 1.0)))) .none,
       rounded X]] := rfl

/-- The bits of a float, stored and in integer arithmetic. -/
def bits (X I : RegionName) : ComputeKernel := triton (X : *fp32, I : *i32) {
  tl.store(I, tl.load(X).to(tl.int32, bitcast=True))
  tl.store(I + 1, tl.cast(tl.load(X), tl.int32, bitcast=True) + 1)
}

/-- The fp32 word of the first element as an int32. -/
abbrev word (X : RegionName) : ComputeExpr .int [] :=
  .compute (.bitcast .fp32 .int32 rfl (.alg .fp32 (.load .real (.region X (.constNat 0)) .none)))

theorem bits_are_read (X I : RegionName) : (bits X I).surfaceBody =
    [.store .int [] (.region (Region.cast I) (.constNat 0)) (word X) .none,
     .assign .int [] "__held_value_0" (word X),
     .store .int [] (.region (Region.cast I) (.constNat 1)) (.alg (.intFit IntType.i32
       (.add .int .nil (.ref .int [] "__held_value_0") (.constInt 1)))) .none] := rfl

/-- error: tl.extra.cuda.libdevice.llrint: Triton takes a floating operand here and rejects an integer. Write a float, or convert with tl.cast(x, tl.float32) -/
#guard_msgs in
def integerOperand (I L : RegionName) : ComputeKernel := triton (I : *i32, L : *i64) {
  tl.store(L, tl.extra.cuda.libdevice.llrint(tl.load(I)))
}

/-- error: `&`: a signed integer does not combine with a float -/
#guard_msgs in
def bitwiseWithFloat (X L : RegionName) : ComputeKernel := triton (X : *fp32, L : *i64) {
  tl.store(L, tl.extra.cuda.libdevice.llrint(tl.load(X)) & 1.0)
}

/-- error: a negative Python integer beside a uint32 tensor: Triton rejects this. Convert one of them explicitly -/
#guard_msgs in
def negativeBesideUnsigned (X L : RegionName) : ComputeKernel := triton (X : *fp32, L : *i64) {
  tl.store(L, tl.load(X).to(tl.uint32, bitcast=True) * -1)
}

#axiomsClean in_place
#axiomsClean loop_computes_again
#axiomsClean bits_are_read

end VeriTile.Tests.InPlaceComputeOperations
