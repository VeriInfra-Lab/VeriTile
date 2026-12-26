import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

/-! External scalar declarations retain the precision of uses, emit no
assignment/cast/literal, and reject accidental redeclarations. Invocation
arguments, rather than a fabricated source assignment, supply their values. -/
namespace RuntimeScalarArgumentDSLTests
open VeriTile.Triton

def external32 := triton (eps : fp32) {
  y = eps + 1.0
}

theorem fp32_reads_argument : external32.surfaceBody = [
    .assign .real [] "y" (.compute (.alg .fp32
      (.add .real .nil (.ref .real [] "eps") (.const 1.0))))] := rfl

def external64 := triton (eps : fp64) {
  y = eps + 1.0
}

theorem fp64_reads_argument : external64.surfaceBody = [
    .assign .real [] "y" (.compute (.alg .fp64
      (.add .real .nil (.ref .real [] "eps") (.const 1.0))))] := rfl

def declarationOnly := triton (eps : fp32) {
}

example : declarationOnly.surfaceBody = [] := rfl

def externalInt64 := triton (total_classes : i64) {
  classes = total_classes
}

/-- An incoming signed index is read directly, without a dummy assignment
or a conversion through floating point. -/
theorem int64_reads_argument : externalInt64.surfaceBody = [
    .assign .int [] "classes" (.alg (.ref .int [] "total_classes"))] := rfl

example : (triton (total_classes : i64) { }).surfaceBody = [] := rfl

def mixedFloatInteger := triton (gain : fp32, n : i64) {
  output = gain / n
}

/-- An integer ABI argument must not force a floating computation into the
integer channel. This is the cross-entropy runtime class-count pattern. -/
theorem mixed_argument_precision : mixedFloatInteger.surfaceBody = [
    .assign .real [] "output" (.compute (.alg .fp32
      (.div .real .nil (.ref .real [] "gain")
        (.intToReal (.ref .int [] "n")))))] := rfl

/-- error: argument `eps` is declared twice -/
#guard_msgs in
example : ComputeKernel := triton (eps : fp32, eps : fp64) {
  y = eps
}

/-- error: a scalar argument of the header has type fp32, fp64 or i64; give an int32 or unsigned argument its value, `n : i32 := value`, or use a call signature -/
#guard_msgs in
example : ComputeKernel := triton (eps : i32) {
  y = eps
}

/-- error: Triton has no `tl.param`: the type of a scalar argument comes from the call. Declare it before the body, `triton (n : i64) { … }`, or in the call signature -/
#guard_msgs in
example : ComputeKernel := triton {
  tl.param eps : tl.float32
  y = eps
}

#guard_msgs (drop info) in
#auditModuleAxioms
end RuntimeScalarArgumentDSLTests
