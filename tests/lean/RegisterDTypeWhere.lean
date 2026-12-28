import VeriTile.Triton.DSL
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Float.ProfiledSoundness
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.RegisterDTypeWhere
open VeriTile.Triton FP.Structural FP.ProfiledRewrite
set_option maxHeartbeats 2000000

set_option hygiene false in
macro "registerCast%" "[" dt:tritonDType "]" : term =>
  `(fun (X : RegionName) => triton (X : *$dt) {
    g = tl.load(X)
    zero = float(0)
    z = (zero).to(g.dtype)
  })

set_option hygiene false in
macro "explicitCast%" "[" dt:tritonDType "]" : term =>
  `(fun (X : RegionName) => lowered_triton (X : *$dt) {
    g = tl.load(X)
    zero = float(0)
    z = (zero).to($dt:tritonDType)
  })

/-- A register's dtype selects the same conversion as the explicit source type,
including the separate fp32/fp64 precision profiles. -/
theorem all_register_casts :
    registerCast%[tl.float64] = explicitCast%[tl.float64] ∧
    registerCast%[tl.float32] = explicitCast%[tl.float32] ∧
    registerCast%[tl.float16] = explicitCast%[tl.float16] ∧
    registerCast%[tl.bfloat16] = explicitCast%[tl.bfloat16] ∧
    registerCast%[tl.float8e4nv] = explicitCast%[tl.float8e4nv] ∧
    registerCast%[tl.float8e5] = explicitCast%[tl.float8e5] :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

def wideWhere (X : RegionName) : ComputeKernel := triton (X : *fp64) {
  g = tl.load(X)
  y = tl.where(True, g, g)
  out = y + y
}

def initial {α : Type} [Inhabited α] (value : α) : State α where
  mem := fun _ _ => .mk .real value
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun dtype _ _ => defaultValue dtype

/-- The consumer of where still computes in fp64 under any floating algebra. -/
theorem where_preserves_fp64 {α : Type} [Inhabited α] (M : Algebra α) (value : α) :
    ∃ t, run (engine M) (wideWhere "X").surfaceBody (initial value) = some t ∧
      t.regs .real [] "out" = some (fun _ =>
        M.binary (some .fp64) .real .add value value) := by
  simp [wideWhere, ComputeKernel.surfaceBody, run, step,
    FP.Structural.evalExpr, evalComputeOp, evalOp_unfold, initial,
    State.setReg, Cell.read, Region.cast, engine,
    Algebra.withDefaultPrecision, resolvePrecision, ComputeDType.eraseDType,
    Option.bind, FP.Structural.numeric, FP.Structural.bop]
  funext i
  rfl

def mixedWhere (X Y : RegionName) : ComputeKernel := triton (X : *fp16, Y : *bf16) {
  x = tl.load(X)
  y = tl.load(Y)
  out = tl.where(True, x, y)
}

/-- Mixed fp16/bf16 branches retain fp16 storage and explicit bf16 conversion.
The narrow result has no outer compute tag, so each operand keeps its fp32
child context; erasing these scopes would change the cast backend profile. -/
theorem mixed_half_where (X Y : RegionName) :
    (mixedWhere X Y).surfaceBody.getLast? = some
      (.assign .fp16 [] "out" (.alg (.where (.constBool Bool.true)
        (.withPrecision .fp16 .fp32 (.ref .fp16 [] "x"))
        (.withPrecision .fp16 .fp32 (.castFloat .bf16 .fp16 (.ref .bf16 [] "y")))))) := rfl

def directLoadCasts (input output : FloatDType) (X Y : RegionName) : ComputeKernel :=
  with_triton_signature ({floatingPointers := [("X",input),("Y",output)]} : CallSignature) in triton {
    y = tl.load(Y)
    plain = tl.load(X).to(y.dtype)
    masked = tl.load(X, mask=True, other=0).to(y.dtype)
    positional = tl.load(X, True, other=0).to(y.dtype)
  }

def groupedLoadCasts (input output : FloatDType) (X Y : RegionName) : ComputeKernel :=
  with_triton_signature ({floatingPointers := [("X",input),("Y",output)]} : CallSignature) in triton {
    y = tl.load(Y)
    plain = (tl.load(X)).to(y.dtype)
    masked = (tl.load(X, mask=True, other=0)).to(y.dtype)
    positional = (tl.load(X, True, other=0)).to(y.dtype)
  }

/-- Register-dtype casts after direct loads retain the complete typed program,
including both mask spellings and the nested-load evaluation order. -/
theorem direct_load_register_casts (input output : FloatDType) (X Y : RegionName) :
    directLoadCasts input output X Y = groupedLoadCasts input output X Y := rfl

theorem direct_load_cast_target (input output : FloatDType) (X Y : RegionName) :
    ((directLoadCasts input output X Y).surfaceBody.getLast?.map fun st =>
      match st with
      | .assign dtype _ _ _ => dtype
      | _ => .bool) = some output.toTileDType := rfl

def directPointerLoadCast (input output : FloatDType) (X Y : RegionName) : ComputeKernel :=
  with_triton_signature ({floatingPointers := [("X",input),("Y",output)]} : CallSignature) in triton {
    converted = tl.load(X).to(Y.dtype.element_ty)
  }

/-- Pointer-element casts keep their existing typed lowering path. -/
theorem direct_pointer_cast_target (input output : FloatDType) (X Y : RegionName) :
    ((directPointerLoadCast input output X Y).surfaceBody.getLast?.map fun st =>
      match st with
      | .assign dtype _ _ _ => dtype
      | _ => .bool) = some output.toTileDType := rfl

/-! ## A type query that names an integer type

The kernels compiled on an RTX 4090 with Triton 3.7.1; `foo.dtype` and
`tl.float31` were rejected there. The query used to be dropped. -/

set_option hygiene false in
macro "convertTo%" "[" value:tritonExpr "]" : term =>
  `(fun (X I Z U L Q : RegionName) =>
    lowered_triton (X : *fp32, I : *i32, Z : *i8, U : *u32, L : *i64, Q : *i64) {
      x = tl.load(X)
      i = tl.load(I)
      z = tl.load(Z)
      u = tl.load(U)
      l = tl.load(L)
      r = $value:tritonExpr
      tl.store(Q, r.to(tl.int64))
    })

/-- float to int32 -/
example : convertTo%[x.to(i.dtype)] = convertTo%[x.to(tl.int32)] := rfl
/-- float to int8 -/
example : convertTo%[(x + 1.0).to(z.dtype)] = convertTo%[(x + 1.0).to(tl.int8)] := rfl
/-- int32 to int8 -/
example : convertTo%[i.to(z.dtype)] = convertTo%[i.to(tl.int8)] := rfl
/-- int32 to uint32 -/
example : convertTo%[i.to(u.dtype)] = convertTo%[i.to(tl.uint32)] := rfl
/-- int32 to int64 -/
example : convertTo%[i.to(l.dtype)] = convertTo%[i.to(tl.int64)] := rfl
/-- element type of a pointer -/
example : convertTo%[x.to(Z.dtype.element_ty)] = convertTo%[x.to(tl.int8)] := rfl
/-- int8 to float -/
example : convertTo%[z.to(x.dtype)] = convertTo%[z.to(tl.float32)] := rfl

/-- the element type of a float tensor and of an integer tensor -/
example (X H Z O : RegionName) :
    (triton (X : *fp32, H : *fp16, Z : *i8, O : *fp32) {
      o = tl.arange(0, 4)
      x = tl.load(X)
      h = tl.load(H + o)
      z = tl.load(Z + o)
      tl.store(O, x.to(h.type.element_ty))
      tl.store(O, x.to(z.type.element_ty))
    } : ComputeKernel) = triton (X : *fp32, H : *fp16, Z : *i8, O : *fp32) {
      o = tl.arange(0, 4)
      x = tl.load(X)
      h = tl.load(H + o)
      z = tl.load(Z + o)
      tl.store(O, x.to(h.dtype))
      tl.store(O, x.to(z.dtype))
    } := rfl

/-- error: .to(z.type.element_ty): a tensor without dimensions has no `.type.element_ty`; Triton rejects this. Write `.dtype` -/
#guard_msgs in
example (X Z : RegionName) : ComputeKernel := triton (X : *fp32, Z : *i8) {
  x = tl.load(X)
  z = tl.load(Z)
  r = x.to(z.type.element_ty)
}

/-- error: .to(foo.dtype): `foo` is not a tensor with a known type here -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = x.to(foo.dtype)
}

/-- error: .to(tl.float31): `tl.float31` is not a type of Triton 3.7.1 -/
#guard_msgs in
example (X : RegionName) : ComputeKernel := triton (X : *fp32) {
  x = tl.load(X)
  r = (x + 1.0).to(tl.float31)
}


#axiomsClean all_register_casts
#axiomsClean where_preserves_fp64
#axiomsClean mixed_half_where
#axiomsClean direct_load_register_casts
#axiomsClean direct_load_cast_target
#axiomsClean direct_pointer_cast_target
end VeriTile.Tests.RegisterDTypeWhere
