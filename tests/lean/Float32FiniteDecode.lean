import VeriTile.Triton.DSL
import VeriTile.Triton.Float.DecoderCompatibility
import VeriTile.Triton.Semantics.EvalOp

/-! Regression for the algorithm-facing constant-bitcast path. -/
namespace VeriTile.Bench.Tests.Float32FiniteDecode
open VeriTile.Triton

-- Both signed zeros and both extreme positive subnormals must elaborate
-- through the actual public DSL, including the Option.get proof guard.
def finiteBitcasts (outReg : RegionName) : ComputeKernel := triton (outReg : *fp32) {
  positiveZero := tl.cast(0x00000000, tl.float32, bitcast=True)
  negativeZero := tl.cast(0x80000000, tl.float32, bitcast=True)
  smallest := tl.cast(0x00000001, tl.float32, bitcast=True)
  negativeSmallest := tl.cast(0x80000001, tl.float32, bitcast=True)
  largest := tl.cast(0x007fffff, tl.float32, bitcast=True)
  normal := tl.cast(0x00800000, tl.float32, bitcast=True)
  tl.store($(outReg), positiveZero)
  tl.store($(outReg) + 1, negativeZero)
  tl.store($(outReg) + 2, smallest)
  tl.store($(outReg) + 3, negativeSmallest)
  tl.store($(outReg) + 4, largest)
  tl.store($(outReg) + 5, normal)
}

example (outReg : RegionName) : (finiteBitcasts outReg).toAlgorithm?.isOk = Bool.true := by
  simp [finiteBitcasts, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeOp.constOpToAlgorithm?, ComputeOp.constPayload?, ComputeOp.bitcastPayload,
    ComputeOp.constToAlgorithm?, FP.DecoderCompatibility.positive_zero,
    FP.DecoderCompatibility.negative_zero, FP.DecoderCompatibility.smallest_subnormal,
    FP.DecoderCompatibility.negative_subnormal, FP.DecoderCompatibility.largest_subnormal,
    FP.DecoderCompatibility.smallest_normal, bind, Except.bind, Except.isOk]
  rfl

-- Exponent field 255 is an infinity or NaN: each has a value.
def infinityBitcast : ComputeKernel := triton {
  x := tl.cast(0x7f800000, tl.float32, bitcast=True)
}

def negativeInfinityBitcast : ComputeKernel := triton {
  x := tl.cast(0xff800000, tl.float32, bitcast=True)
}

def nanBitcast : ComputeKernel := triton {
  x := tl.cast(0x7fc00001, tl.float32, bitcast=True)
}

example : ComputeOp.constToAlgorithm? .fp32 ⟨0x7f800000#32⟩ = .ok Op.posInf := by
  have h : Float32Bits.decodeRat ⟨0x7f800000#32⟩ = none := by decide +kernel
  simp only [ComputeOp.constToAlgorithm?, h]; rfl

example : ComputeOp.constToAlgorithm? .fp32 ⟨0xff800000#32⟩ = .ok Op.negInf := by
  have h : Float32Bits.decodeRat ⟨0xff800000#32⟩ = none := by decide +kernel
  simp only [ComputeOp.constToAlgorithm?, h]; rfl

/-- The three values these patterns evaluate to. -/
example (s : BlockState) :
    evalOp Op.posInf s = some (Tile.scalar Ext.posInf) ∧
    evalOp Op.negInf s = some (Tile.scalar Ext.negInf) ∧
    evalOp Op.nan s = some (Tile.scalar Ext.nan) :=
  ⟨evalOp_posInf s, evalOp_negInf s, evalOp_nan s⟩

end VeriTile.Bench.Tests.Float32FiniteDecode

namespace VeriTile.Bench.Tests.Float32FiniteVectorRegression
open VeriTile.Triton

def vectorBitcastStores (outReg : RegionName) (N : Nat) : ComputeKernel :=
    triton (outReg : *fp32) {
  offsets := tl.arange(0, $(N))
  negativeZero := tl.cast(0x80000000, tl.float32, bitcast=True)
  smallest := tl.cast(0x00000001, tl.float32, bitcast=True)
  tl.store($(outReg) + offsets, negativeZero)
  tl.store($(outReg) + $(N) + offsets, smallest)
}

theorem vector_store_projection (outReg : RegionName) (N : Nat) :
    (vectorBitcastStores outReg N).toAlgorithm?.isOk = Bool.true := by
  simp [vectorBitcastStores, ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?,
    ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
    ComputeOp.constOpToAlgorithm?, ComputeOp.constPayload?, ComputeOp.bitcastPayload,
    ComputeOp.constToAlgorithm?, FP.DecoderCompatibility.negative_zero,
    FP.DecoderCompatibility.smallest_subnormal, bind, Except.bind, Except.isOk]
  rfl

/-- The actual expansion stores [N]-element vectors and broadcasts both finite
fp32 scalars; this is not merely another scalar-store elaboration check. -/
theorem vector_store_shapes (outReg : RegionName) (N : Nat) :
    (match vectorBitcastStores outReg N with | .mk _ _ body => body).drop 3 =
      [ ComputeStmt.store .real [N]
          (.region outReg (.ref .nat [N] "offsets"))
          (.compute (.full [N] (.alg .fp32 (.castFloat .real .real (.ref .real [] "negativeZero"))))) .none,
        ComputeStmt.store .real [N]
          (.region outReg (.add .nat .scalarL (.constNat N) (.ref .nat [N] "offsets")))
          (.compute (.full [N] (.alg .fp32 (.castFloat .real .real (.ref .real [] "smallest"))))) .none ] := by
  rfl

#print axioms vector_store_projection
#print axioms vector_store_shapes
end VeriTile.Bench.Tests.Float32FiniteVectorRegression
