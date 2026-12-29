import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.LocalPrecisionDSL
open VeriTile.Triton
set_option maxRecDepth 6000

/-- An fp64 pointer gives fp64 arithmetic. -/
def raw64 (W : RegionName) := triton (W : *fp64) {
  w = tl.load(W + tl.arange(0, 2))
  y = w * w
}

theorem raw64_exact (W : RegionName) : (raw64 W).surfaceBody = [
    .assign .real [2] "w" (.compute (.alg .fp64
      (.load .real (.region W (.arange 2)) .none))),
    .assign .real [2] "y" (.compute (.alg .fp64
      (.mul .real (.consSame .nil) (.ref .real [2] "w") (.ref .real [2] "w"))))] := rfl

def nested := triton {
  x = tl.cast(2.0, tl.float32)
  w = tl.cast(5.0, tl.float64)
  y = (x * x).to(tl.float64) * w
}

theorem nested_local_boundary : nested.surfaceBody.drop 2 = [
    .assign .real [] "y" (.compute (.alg .fp64
      (.mul .real .nil
        (.castFloat .real .real (.withPrecision .real .fp32
          (.mul .real .nil (.ref .real [] "x") (.ref .real [] "x"))))
        (.ref .real [] "w"))))] := rfl

def mixedHalf (X W : RegionName) := triton (X : *fp16, W : *bf16) {
  x = tl.load(X + tl.arange(0, 2))
  w = tl.load(W + tl.arange(0, 2))
  y = x * w
}

/-- Triton prefers fp16 for the fp16/bf16 pair (its usual tensor promotion rule). -/
theorem mixed_half_prefers_fp16 (X W : RegionName) : (mixedHalf X W).surfaceBody.drop 2 = [
    .assign .fp16 [2] "y" (.alg
      (.mul .fp16 (.consSame .nil) (.withPrecision .fp16 .fp32 (.ref .fp16 [2] "x"))
        (.withPrecision .fp16 .fp32
          (.castFloat .bf16 .fp16 (.ref .bf16 [2] "w")))))] := rfl

def halfBeforeWeight := triton {
  x = tl.cast(2.0, tl.float32)
  w = tl.cast(5.0, tl.float64)
  y = (x * x).to(tl.float16) * w
}

theorem half_cast_stays_before_weight : halfBeforeWeight.surfaceBody.drop 2 = [
    .assign .real [] "y" (.compute (.alg .fp64
      (.mul .real .nil
        (.castFloat .fp16 .real (.withPrecision .fp16 .fp32
          (.castFloat .real .fp16
            (.mul .real .nil (.ref .real [] "x") (.ref .real [] "x")))))
        (.ref .real [] "w"))))] := rfl

def halfBeforeWeight32 := triton {
  x = tl.cast(2.0, tl.float32)
  w = tl.cast(5.0, tl.float32)
  y = (x * x).to(tl.float16) * w
}

/-- Homogeneous fp32 composition introduces no redundant precision scope. -/
theorem half_cast_under_fp32 : halfBeforeWeight32.surfaceBody.drop 2 = [
    .assign .real [] "y" (.compute (.alg .fp32
      (.mul .real .nil
        (.castFloat .fp16 .real (.castFloat .real .fp16
          (.mul .real .nil (.ref .real [] "x") (.ref .real [] "x"))))
        (.ref .real [] "w"))))] := rfl

def scalarPromoted := triton {
  x = tl.cast(2.0, tl.float64)
  y = x * 3.0
}

/-- An unannotated scalar literal takes the fp64 tensor context. -/
theorem scalar_literal_promotes : scalarPromoted.surfaceBody.drop 1 = [
    .assign .real [] "y" (.compute (.alg .fp64
      (.mul .real .nil (.ref .real [] "x") (.const 3.0))))] := rfl

#guard_msgs (drop info) in
#auditModuleAxioms
/-- Beside an fp64 tensor the branches of a choice on constexprs are fp64
constants, as a single number is. -/
example (G : RegionName) (n : Nat) : (triton (G : *fp64) {
    g = tl.load(G)
    r = g + (0.1 if n > 3 else 0.2)
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    r = g + (tl.full([], 0.1, tl.float64) if n > 3 else tl.full([], 0.2, tl.float64))
  }).surfaceBody := rfl

example (G : RegionName) (n : Nat) : (triton (G : *fp64) {
    g = tl.load(G)
    g /= 0.1 if n > 3 else 0.2
  }).surfaceBody = (triton (G : *fp64) {
    g = tl.load(G)
    g = g / (0.1 if n > 3 else 0.2)
  }).surfaceBody := rfl

example (n : Nat) : (triton {
    r = tl.full([], 0.1 if n > 3 else 0.2, tl.float64)
  }).surfaceBody = (triton {
    r = tl.full([], 0.1, tl.float64) if n > 3 else tl.full([], 0.2, tl.float64)
  }).surfaceBody := rfl

/-- A choice of choices of numbers takes the type of the tensor beside it too. -/
example (H : RegionName) (n : Nat) (b : Bool) : ComputeKernel := triton (H : *fp16) {
  h = tl.load(H)
  tl.store(H + 8, h + (0.5 if n > 3 else (0.1 if b else 0.3)))
  z = tl.full([4], 0.5 if n > 3 else (0.1 if b else 0.3), tl.float32)
}

end VeriTile.Tests.LocalPrecisionDSL
