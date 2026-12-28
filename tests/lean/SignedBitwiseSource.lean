import VeriTile.Triton
import VeriTile.Triton.Float.FixedInteger
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.SignedBitwiseSource
open VeriTile.Triton FP.Structural
set_option maxRecDepth 12000
set_option maxHeartbeats 1000000
set_option linter.unusedSimpArgs false

/-- A named count of a shift: an int32 beside the operand. -/
abbrev count32 (count : Nat) : Op .int [] :=
  .castNatToInt (.natFit ⟨IntType.i32, FitKind.undefined⟩ (.constNat count))

/-- A packed native int32 must remain signed through the shift. -/
def source (X : RegionName) (count : Nat) : ComputeKernel := triton (X : *i32) {
  packed = tl.load(X)
  shifted = packed >> count
  nibble = shifted & 15
}

theorem source_keeps_signed_ops (X : RegionName) (count : Nat) :
    (source X count).surfaceBody[1]? = some
      (.assign .int [] "shifted" (.alg (Op.shiftIn .i32 Bool.false .nil
        (.ref .int [] "packed") (count32 count)))) ∧
    (source X count).surfaceBody[2]? = some
      (.assign .int [] "nibble" (.alg (Op.intBitAnd 32 .nil
        (.ref .int [] "shifted") (.constInt 15)))) := by
  exact ⟨rfl, rfl⟩

/-- End-to-end negative-word regression. A Nat clamp would produce zero,
whereas arithmetic shift followed by the low-nibble mask produces 15. -/
theorem source_value {α : Type} [Inhabited α] (M : Algebra α) [M.ExactInt]
    (X : RegionName) (s : State α) (hword : (s.mem X 0).read .int = -1) :
    ∃ t, FP.Structural.exec M (source X 28) s = some t ∧
      t.regs .int [] "nibble" = some (fun _ => (15 : Int)) := by
  have hload : FP.Structural.evalOp M none
      (Op.load .int (.region (Region.cast (d' := .int) X) (.constNat 0)) .none) s =
      some (fun _ => (s.mem X 0).read .int) := by rfl
  have href (t : State α) (n : RegName) :
      FP.Structural.evalOp M none (Op.ref .int [] n) t = t.regs .int [] n := rfl
  have hnat (t : State α) (n : Nat) :
      FP.Structural.evalOp M none (Op.constNat n) t = some (fun _ => n) := rfl
  have hcount (t : State α) :
      FP.Structural.evalOp M none (count32 28) t = some (fun _ => (28 : Int)) := by
    simp [count32, FP.Structural.evalOp_unfold]
  have hshift (t : State α) (a b : Op .int []) :
      FP.Structural.evalOp M none (.shiftIn .i32 Bool.false .nil a b) t = (do
        let x ← FP.Structural.evalOp M none a t
        let y ← FP.Structural.evalOp M none b t
        some fun i => t.shiftLane .i32 Bool.false i (x i) (y i)) := by
    rw [FP.Structural.evalOp_unfold]; rfl
  have hint (t : State α) (n : Int) :
      FP.Structural.evalOp M none (Op.constInt n) t = some (fun _ => n) := rfl
  simp only [source, ComputeKernel.surfaceBody, FP.Structural.exec, run, step, evalExpr,
    hload, hshift, FP.Structural.eval_intBitAnd, href, hcount, hnat, hint,
    Option.bind_some, pure, bind, State.setReg, ↓reduceIte]
  simp [hword, State.shiftLane, IntType.shift]
  funext i
  exact (by decide : (↑(((-1 : Int) >>> 28 % 4294967296).toNat &&& 15) : Int).bmod 4294967296 = 15)

theorem negative_word_nibble :
    ((BitVec.ofInt 32 ((-1 : Int) >>> 28)) &&& (BitVec.ofNat 32 15)).toInt = 15 := by
  decide

def nested (X Z : RegionName) (count shiftZero : Nat) : ComputeKernel :=
    triton (X : *i32, Z : *i32) {
  packed = tl.load(X)
  zero = tl.load(Z)
  value = (((packed >> count) & 15) - ((zero >> shiftZero) & 15)).to(tl.float32)
}

/-- Nested nibble extraction retains signed shifts before its explicit
unsigned low-bit encoding, including under integer-to-float conversion. -/
theorem nested_keeps_signed_ops (X Z : RegionName) (count shiftZero : Nat) :
    (nested X Z count shiftZero).surfaceBody[2]? = some
      (.assign .real [] "value" (.compute (.alg .fp32 (Op.intToReal (.intFit IntType.i32
        (Op.sub .int .nil
          (Op.intBitAnd 32 .nil
            (Op.shiftIn .i32 Bool.false .nil (.ref .int [] "packed") (count32 count)) (.constInt 15))
          (Op.intBitAnd 32 .nil
            (Op.shiftIn .i32 Bool.false .nil (.ref .int [] "zero") (count32 shiftZero)) (.constInt 15)))))))) := by
  rfl

#axiomsClean source_keeps_signed_ops
#axiomsClean source_value
#axiomsClean negative_word_nibble
#axiomsClean nested_keeps_signed_ops

/-- A later conversion to float32 must not reclassify a named signed nibble as Nat. -/
def namedConversion (X : RegionName) (count : Nat) : ComputeKernel := triton (X : *i32) {
  packed = tl.load(X)
  nibble = (packed >> count) & 15
  value = nibble.to(tl.float32)
}

theorem named_conversion_keeps_signed_ops (X : RegionName) (count : Nat) :
    (namedConversion X count).surfaceBody[1]? = some
      (.assign .int [] "nibble" (.alg (Op.intBitAnd 32 .nil
        (Op.shiftIn .i32 Bool.false .nil (.ref .int [] "packed") (count32 count)) (.constInt 15)))) ∧
    (namedConversion X count).surfaceBody[2]? = some
      (.assign .real [] "value" (.compute (.alg .fp32 (Op.intToReal (.ref .int [] "nibble"))))) := by
  exact ⟨rfl, rfl⟩

#axiomsClean named_conversion_keeps_signed_ops

/-- Packed int32 fields retain their width after a left shift, including the
sign bit. The following OR must still be a signed machine-word operation. -/
def packedFields : ComputeKernel := triton {
  sign = tl.cast(1, tl.int32) << 31
  payload = tl.cast(1, tl.int32) << 0
  combined = sign | payload
}

theorem packed_fields_wrap_before_or :
    packedFields.surfaceBody[0]? = some
      (.assign .int [] "sign" (.alg (Op.intToSigned 32
        (.mul .int .nil (.intToSigned 32 (.castNatToInt (.constNat 1)))
          (.castNatToInt (.shiftLeft .nil (.full [] (.constNat 1)) (.constNat 31))))))) ∧
    packedFields.surfaceBody[2]? = some
      (.assign .int [] "combined" (.alg (Op.unsignedToInt 32 (.bitOr .nil
        (.intToUnsigned 32 (.ref .int [] "sign"))
        (.intToUnsigned 32 (.ref .int [] "payload")))))) := by
  exact ⟨rfl, rfl⟩

#axiomsClean packed_fields_wrap_before_or
end VeriTile.Tests.SignedBitwiseSource
