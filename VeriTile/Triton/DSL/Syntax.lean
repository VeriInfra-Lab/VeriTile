import VeriTile.Triton.DSL.StatementStart

/-
VeriTile.Triton.DSL.Syntax

Surface syntax declarations for the Lean-embedded Triton subset.
-/

namespace VeriTile.Triton.DSL

/-! ## Syntax declarations -/

declare_syntax_cat tritonExpr
declare_syntax_cat tritonStmt
/-- One entry of an index `x[…]`: `:` keeps an axis, `None` inserts one. -/
declare_syntax_cat tritonIndex
declare_syntax_cat tritonKwarg
declare_syntax_cat tritonMemKwarg
declare_syntax_cat tritonReduceKwarg
declare_syntax_cat tritonScanOp
declare_syntax_cat tritonDType

-- Emitted by the external call interface; no runtime instruction.
syntax (name := tritonCallSignature) "tl.call_signature" : tritonStmt

-- Expressions
syntax num : tritonExpr
syntax scientific : tritonExpr
syntax "true" : tritonExpr
syntax "false" : tritonExpr
syntax "None" : tritonExpr
syntax ":" : tritonIndex
syntax "None" : tritonIndex
syntax str : tritonExpr
-- `:max` so trailing parsers (e.g. the slicer postfix `e[:, None]`) chain
-- on bare register identifiers without the user wrapping them in parens.
syntax:max ident : tritonExpr
-- Pointer dtype tests use type names as compile-time expression values.
syntax "tl.float16" : tritonExpr
syntax "tl.bfloat16" : tritonExpr
syntax "tl.float32" : tritonExpr
syntax "tl.float64" : tritonExpr
syntax "tl.float8e4nv" : tritonExpr
syntax "tl.float8e5" : tritonExpr
syntax "$(" term ")" : tritonExpr
syntax "(" tritonExpr ")" : tritonExpr
syntax "tl.program_id(" tritonExpr ")" : tritonExpr
syntax "tl.program_id(axis=" tritonExpr ")" : tritonExpr
syntax "tl.num_programs(" tritonExpr ")" : tritonExpr
syntax "tl.num_programs(axis=" tritonExpr ")" : tritonExpr
syntax "tl.arange(" tritonExpr ")" : tritonExpr
syntax "tl.arange(" tritonExpr ", " tritonExpr ")" : tritonExpr
-- Random source calls retain their original arguments and constexpr round count.
syntax (name := tritonRand) "tl.rand(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax (name := tritonRandRounds) "tl.rand(" tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonExpr
syntax (name := tritonRandRoundsKw) "tl.rand(" tritonExpr ", " tritonExpr "," "n_rounds=" tritonExpr ")" : tritonExpr
-- Generated only by the source-profile prepass; a direct surface use is rejected.
syntax (name := tritonRandProfiled) "tl.__rand_profiled(" term ", " tritonExpr ", " tritonExpr ")" : tritonExpr
-- Only explicitly bound source helpers are admitted by the random prepass.
syntax (name := tritonSourceHelperCall) (priority := low) ident "(" tritonExpr ")" : tritonExpr
-- A Triton tensor method `x.f(args)` is `tl.f(x, args)` (Triton 3.7.1 binds
-- each tensor member with `_tensor_member_fn`). These forms are only parsed
-- here; the `triton { }` elaborator rewrites them to the function call before
-- expansion. Specific method forms such as `.to(...)` take precedence.
declare_syntax_cat tritonMethodArg
syntax tritonExpr : tritonMethodArg
syntax ident "=" tritonExpr : tritonMethodArg
syntax ident "=" tritonDType : tritonMethodArg
syntax ident "=" str : tritonMethodArg
syntax "(" tritonExpr,*,? ")" : tritonMethodArg
syntax "[" tritonExpr,* "]" : tritonMethodArg
syntax tritonReduceKwarg : tritonMethodArg
syntax tritonMemKwarg : tritonMethodArg
syntax:max (name := tritonTensorMethodCall) (priority := 50)
  tritonExpr:max noWs "." ident noWs "(" tritonMethodArg,* ")" : tritonExpr
syntax:max (name := tritonDottedTensorMethodCall) (priority := 50)
  ident noWs "(" tritonMethodArg,* ")" : tritonExpr
-- Tensor descriptors. `d = tl.make_tensor_descriptor(…)` names a descriptor;
-- `d.load([…])`, `d.store([…], v)`, `d.atomic_add([…], v)` and the other
-- methods are resolved against that name before expansion and leave the two
-- internal forms below, which source kernels do not write.
syntax (name := tritonMakeTensorDescriptor) "tl.make_tensor_descriptor(" tritonExpr ", " ident "=" "[" tritonExpr,* "]" ", "
  ident "=" "[" tritonExpr,* "]" ", " ident "=" "[" tritonExpr,* "]"
  ("," "padding_option=" str)? ")" : tritonExpr
syntax (name := tritonMakeTensorDescriptorPositional) "tl.make_tensor_descriptor(" tritonExpr ", " "[" tritonExpr,* "]" ", "
  "[" tritonExpr,* "]" ", " "[" tritonExpr,* "]" ("," "padding_option=" str)? ")" : tritonExpr
syntax (name := tritonDescriptorRead) "tl.__descriptor_read(" tritonExpr ", " tritonExpr
  ("," tritonExpr)? ")" : tritonExpr
syntax (name := tritonDescriptorWrite) "tl.__descriptor_write(" str ", " tritonExpr ", "
  tritonExpr ", " tritonExpr ", " tritonExpr ("," tritonExpr)? ")" : tritonStmt
syntax (name := tritonDescriptorCall) (priority := 50)
  ident noWs "(" tritonMethodArg,* ")" : tritonStmt
syntax (name := tritonUniform32Profiled) "tl.__uniform32_profiled(" tritonExpr ")" : tritonExpr
syntax (name := tritonUnsignedAddProfiled) "tl.__unsigned_add_profiled(" num ", " term ", " term ", " tritonExpr ", " tritonExpr ")" : tritonExpr
syntax (name := tritonUnsignedMulProfiled) "tl.__unsigned_mul_profiled(" num ", " term ", " term ", " tritonExpr ", " tritonExpr ")" : tritonExpr
syntax (name := tritonSignedAnd64Profiled) "tl.__signed_and64_profiled(" term ", " tritonExpr ", " tritonExpr ")" : tritonExpr
syntax (name := tritonSignedShift64Profiled) "tl.__signed_shift64_profiled(" tritonExpr ", " num ")" : tritonExpr
syntax "tl.div_rn(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.fdiv(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.fdiv(" tritonExpr ", " tritonExpr ", " ident "=" tritonExpr ")" : tritonExpr
syntax "tl.sqrt_rn(" tritonExpr ")" : tritonExpr
syntax "tl.exp(" tritonExpr ")" : tritonExpr
syntax "libdevice.exp(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.exp(" tritonExpr ")" : tritonExpr
syntax "libdevice.log(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.log(" tritonExpr ")" : tritonExpr
syntax "libdevice.expm1(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.expm1(" tritonExpr ")" : tritonExpr
syntax "libdevice.log1p(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.log1p(" tritonExpr ")" : tritonExpr
syntax "tl.exp2(" tritonExpr ")" : tritonExpr
syntax "tl.math.exp2(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.pow(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.log(" tritonExpr ")" : tritonExpr
syntax "tl.log2(" tritonExpr ")" : tritonExpr
syntax "tl.math.log2(" tritonExpr ")" : tritonExpr
syntax "tl.sigmoid(" tritonExpr ")" : tritonExpr
syntax "tl.sqrt(" tritonExpr ")" : tritonExpr
syntax "tl.math.rsqrt(" tritonExpr ")" : tritonExpr
syntax "tl.rsqrt(" tritonExpr ")" : tritonExpr
syntax "libdevice.rsqrt(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.rsqrt(" tritonExpr ")" : tritonExpr
syntax "tl.tanh(" tritonExpr ")" : tritonExpr
syntax "libdevice.tanh(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.tanh(" tritonExpr ")" : tritonExpr
syntax "tl.sin(" tritonExpr ")" : tritonExpr
syntax "tl.math.sin(" tritonExpr ")" : tritonExpr
syntax "tl.cos(" tritonExpr ")" : tritonExpr
syntax "tl.tan(" tritonExpr ")" : tritonExpr
syntax "tl.atan(" tritonExpr ")" : tritonExpr
syntax "tl.cosh(" tritonExpr ")" : tritonExpr
syntax "tl.sinh(" tritonExpr ")" : tritonExpr
syntax "libdevice.tan(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.tan(" tritonExpr ")" : tritonExpr
syntax "libdevice.atan(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.atan(" tritonExpr ")" : tritonExpr
syntax "libdevice.cosh(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.cosh(" tritonExpr ")" : tritonExpr
syntax "libdevice.sinh(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.sinh(" tritonExpr ")" : tritonExpr
syntax "tl.erf(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.erf(" tritonExpr ")" : tritonExpr
syntax "tl.abs(" tritonExpr ")" : tritonExpr
syntax "tl.clamp(" tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.floor(" tritonExpr ")" : tritonExpr
syntax "tl.ceil(" tritonExpr ")" : tritonExpr
syntax "tl.logical_and(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.logical_or(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.logical_not(" tritonExpr ")" : tritonExpr
syntax "tl.cdiv(" tritonExpr ", " tritonExpr ")" : tritonExpr
-- `tl.add`, `tl.sub` and `tl.mul` are what `+`, `-` and `*` call in Triton
-- 3.7.1; the expansion rewrites them to those operators.
syntax "tl.add(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.sub(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.mul(" tritonExpr ", " tritonExpr ")" : tritonExpr
/-- `sanitize_overflow` of `tl.add`, `tl.sub` and `tl.mul`. With `False` the
debug configuration does not check the result, which keeps its low bits. -/
declare_syntax_cat tritonSanitizeArg
syntax "sanitize_overflow=" ident : tritonSanitizeArg
syntax (name := tritonAddSanitize) "tl.add(" tritonExpr ", " tritonExpr ", " tritonSanitizeArg ")" : tritonExpr
syntax (name := tritonSubSanitize) "tl.sub(" tritonExpr ", " tritonExpr ", " tritonSanitizeArg ")" : tritonExpr
syntax (name := tritonMulSanitize) "tl.mul(" tritonExpr ", " tritonExpr ", " tritonSanitizeArg ")" : tritonExpr

/-- `propagate_nan` of `tl.minimum`, `tl.maximum` and `tl.clamp`, by keyword or
as the last positional argument. `tl.PropagateNan.NONE` is the default: a NaN
operand is ignored when the other is a number. With `tl.PropagateNan.ALL` a
NaN operand is the result (in `tl.clamp`, a NaN `x`). -/
declare_syntax_cat tritonPropagateNanArg
syntax "tl.PropagateNan.ALL" : tritonPropagateNanArg
syntax "tl.PropagateNan.NONE" : tritonPropagateNanArg
syntax "propagate_nan=" "tl.PropagateNan.ALL" : tritonPropagateNanArg
syntax "propagate_nan=" "tl.PropagateNan.NONE" : tritonPropagateNanArg
syntax (name := tritonMaximumNan) "tl.maximum(" tritonExpr ", " tritonExpr ", " tritonPropagateNanArg ")" : tritonExpr
syntax (name := tritonMinimumNan) "tl.minimum(" tritonExpr ", " tritonExpr ", " tritonPropagateNanArg ")" : tritonExpr
syntax (name := tritonClampNan) "tl.clamp(" tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonPropagateNanArg ")" : tritonExpr
syntax (name := tritonUnsanitized) "tl.__unsanitized(" tritonExpr ")" : tritonExpr
syntax "min(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "max(" tritonExpr ", " tritonExpr ")" : tritonExpr
/-- `triton.cdiv` of the host package: on constants of the kernel only. -/
syntax "triton.cdiv(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.maximum(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.minimum(" tritonExpr ", " tritonExpr ")" : tritonExpr
-- Explicit fused arithmetic remains a compute operation. Initial support is
-- direct assignment/store RHSs; nested arithmetic must first materialize it.
syntax (name := tritonFma) "tl.fma(" tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonExpr
-- Element-wise select. All three operands must broadcast to a common
-- shape; the macro lifts scalars via `Op.broadcast`.
syntax "tl.where(" tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonExpr
syntax (priority := high) "(" tritonExpr:36 " if " tritonExpr:36 " else " tritonExpr ")" : tritonExpr
/-- Python's conditional expression without parentheses. It binds weaker than
every operator; `PythonForms` writes the parentheses. -/
syntax:35 tritonExpr:40 atomic(" if " tritonExpr:40 " else ") tritonExpr:35 : tritonExpr
syntax "tl.cast(" tritonExpr ", " tritonDType ")" : tritonExpr
/- Triton 3.7.1 `fp_downcast_rounding` ("rtne" or "rtz") on a narrowing
floating conversion. -/
syntax "tl.cast(" tritonExpr ", " tritonDType ", " &"fp_downcast_rounding" "=" str ")" : tritonExpr
-- Internal call-signature lowering of the destination conversion. Unlike an
-- explicit source cast, storing a value already in that dtype is an identity.
syntax "tl.implicit_store_cast(" tritonExpr ", " tritonDType ")" : tritonExpr
-- Internal: an operand of the modelled `add.u32` inline assembly. It is the
-- operand itself, and only a 32-bit integer is accepted.
syntax "tl.asm_word32_operand(" tritonExpr ")" : tritonExpr
syntax "tl.bitcast(" tritonExpr ", " tritonDType ")" : tritonExpr
-- Triton 3.7.1 spells a bitcast `tl.cast(x, dtype, bitcast=True)`; the
-- elaborator rewrites it to the internal `tl.bitcast` form above.
syntax (name := tritonCastBitcast) "tl.cast(" tritonExpr ", " tritonDType ", " "bitcast=True" ")" : tritonExpr
-- Pasted Python sources reach the DSL with `True` spelled `true`. Existing
-- tokens only: a new `bitcast=true` atom would change how every source lexes.
syntax (name := tritonCastBitcastLower) "tl.cast(" tritonExpr ", " tritonDType ", " &"bitcast" "=" "true" ")" : tritonExpr
syntax:max (name := tritonMethodBitcast) tritonExpr:max noWs "." "to" "(" tritonDType "," "bitcast=True" ")" : tritonExpr
syntax:max (name := tritonIdentMethodBitcast) ident noWs "." "to" "(" tritonDType "," "bitcast=True" ")" : tritonExpr
syntax (name := tritonIdentMethodBitcastSpaced) ident "." "to" "(" tritonDType "," "bitcast=True" ")" : tritonExpr
syntax:max (name := tritonDottedIdentMethodBitcast) ident noWs "(" tritonDType "," "bitcast=True" ")" : tritonExpr

syntax "tl.extra.cuda.libdevice.llrint(" tritonExpr ")" : tritonExpr
-- Compute-only classifiers are initially supported as direct assignment RHSs.
-- Nested use is rejected until Bool compute-expression composition is modeled.
syntax "tl.extra.cuda.libdevice.finitef(" tritonExpr ")" : tritonExpr
syntax "tl.extra.cuda.libdevice.isfinited(" tritonExpr ")" : tritonExpr
syntax "libdevice.finitef(" tritonExpr ")" : tritonExpr
syntax "libdevice.isfinited(" tritonExpr ")" : tritonExpr
syntax:max (name := tritonMethodCastDTypeIdent) tritonExpr:max noWs "." "to" "(" ident "." ident ")" : tritonExpr
syntax:max (name := tritonIdentMethodCastDTypeIdent) ident noWs "." "to" "(" ident "." ident ")" : tritonExpr
syntax (name := tritonIdentMethodCastDTypeIdentSpaced) ident "." "to" "(" ident "." ident ")" : tritonExpr
syntax:max (name := tritonMethodCast) tritonExpr:max noWs "." "to" "(" tritonDType ")" : tritonExpr
syntax:max (name := tritonIdentMethodCast) ident noWs "." "to" "(" tritonDType ")" : tritonExpr
syntax (name := tritonIdentMethodCastSpaced) ident "." "to" "(" tritonDType ")" : tritonExpr
syntax:max (name := tritonMethodCastRounding) tritonExpr:max noWs "." "to" "("
  tritonDType ", " &"fp_downcast_rounding" "=" str ")" : tritonExpr
syntax:max (name := tritonDottedIdentMethodCastRounding) ident noWs "("
  tritonDType ", " &"fp_downcast_rounding" "=" str ")" : tritonExpr
syntax:max (name := tritonDottedIdentMethodCast) ident noWs "(" tritonDType ")" : tritonExpr
-- `x.to(dtype=t)`, rewritten to `x.to(t)` before expansion.
syntax:max (name := tritonMethodCastKeyword) (priority := high) tritonExpr:max noWs "." "to" "("
  &"dtype" "=" tritonMethodArg ("," tritonMethodArg)* ")" : tritonExpr
syntax:max (name := tritonMethodCastElementTy) tritonExpr:max noWs "." "to" "(" term ")" : tritonExpr
syntax:max (name := tritonMethodCastElementTyIdent) tritonExpr:max noWs "." "to" "(" ident "." ident "." ident ")" : tritonExpr
syntax:max (name := tritonIdentMethodCastElementTyIdent) ident noWs "." "to" "(" ident "." ident "." ident ")" : tritonExpr
syntax (name := tritonIdentMethodCastElementTyIdentSpaced) ident "." "to" "(" ident "." ident "." ident ")" : tritonExpr
-- Layout hints: one value, or one value for each axis as a list or a tuple.
syntax "tl.multiple_of(" tritonExpr ", " "[" tritonExpr,* "]" ")" : tritonExpr
syntax "tl.multiple_of(" tritonExpr ", " "(" tritonExpr ", " tritonExpr,*,? ")" ")" : tritonExpr
syntax "tl.max_contiguous(" tritonExpr ", " "[" tritonExpr,* "]" ")" : tritonExpr
syntax "tl.max_contiguous(" tritonExpr ", " "(" tritonExpr ", " tritonExpr,*,? ")" ")" : tritonExpr
syntax "tl.max_constancy(" tritonExpr ", " "[" tritonExpr,* "]" ")" : tritonExpr
syntax "tl.max_constancy(" tritonExpr ", " "(" tritonExpr ", " tritonExpr,*,? ")" ")" : tritonExpr
syntax "tl.multiple_of(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.max_constancy(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.unsqueeze(" tritonExpr ", " num ")" : tritonExpr
syntax "tl.unsqueeze(" tritonExpr ", " "-" num ")" : tritonExpr
syntax "tl.unsqueeze(" tritonExpr ", " &"dim" "=" num ")" : tritonExpr
syntax "tl.unsqueeze(" tritonExpr ", " &"dim" "=" "-" num ")" : tritonExpr
syntax "tl.squeeze(" tritonExpr ", " num ")" : tritonExpr
syntax "tl.squeeze(" tritonExpr ", " "-" num ")" : tritonExpr
syntax "tl.squeeze(" tritonExpr ", " &"dim" "=" num ")" : tritonExpr
syntax "tl.squeeze(" tritonExpr ", " &"dim" "=" "-" num ")" : tritonExpr
syntax "tl.cat(" tritonExpr ", " tritonExpr (atomic("," &"can_reorder") "=" ident)? ("," &"dim" "=" num)? ")" : tritonExpr
syntax "tl.xor_sum(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.topk(" tritonExpr ", " num ("," &"dim" "=" num)? ")" : tritonExpr
syntax "tl.histogram(" tritonExpr ", " num ("," &"mask" "=" tritonExpr)? ")" : tritonExpr
syntax "tl.bitonic_merge(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.gather(" tritonExpr ", " tritonExpr ", " num ")" : tritonExpr
syntax "tl.gather(" tritonExpr ", " tritonExpr ", " "-" num ")" : tritonExpr
syntax "tl.gather(" tritonExpr ", " tritonExpr ", " "axis" "=" num ")" : tritonExpr
syntax "tl.gather(" tritonExpr ", " tritonExpr ", " "axis" "=" "-" num ")" : tritonExpr
syntax "tl.reduce_or(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.to_tensor(" tritonExpr ")" : tritonExpr
syntax "tl.umulhi(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.max_contiguous(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "-" "float" "(" term ")" : tritonExpr
syntax "float" "(" term ")" : tritonExpr
-- Keep the builtin literal distinct from an explicitly bound source helper.
-- Only exact zero is admitted by the expander; arbitrary Python conversion
-- and large integer-to-host-float rounding are separate semantics.
syntax (name := tritonFloatNatLiteral) (priority := high) "float" "(" num ")" : tritonExpr

syntax "tl.float64" : tritonDType
syntax "tl.float32" : tritonDType
syntax "tl.float16" : tritonDType
syntax "tl.bfloat16" : tritonDType
syntax "tl.float8e4nv" : tritonDType
syntax "tl.float8e5" : tritonDType
syntax "tl.int1" : tritonDType
syntax "tl.int8" : tritonDType
syntax "tl.int16" : tritonDType
syntax "tl.int32" : tritonDType
syntax "tl.int64" : tritonDType
syntax "tl.uint8" : tritonDType
syntax "tl.uint16" : tritonDType
syntax "tl.uint32" : tritonDType
syntax "tl.uint64" : tritonDType
/-- Storage read through the natural-number carrier whose Triton type is not
unsigned: a nonnegative view of signed storage. Written by
`with_triton_natural_reads`, not by Triton source. -/
syntax "tl.natural_view" : tritonDType
syntax "storage_dtype(" ident ")" : tritonDType
syntax "OUT_DTYPE" : tritonDType
syntax "DTYPE" : tritonDType

-- Block-level matrix multiply.
syntax "tl.dot(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.dot(" tritonExpr ", " tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.dot(" tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.dot(" tritonExpr ", " tritonExpr ", " tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr

syntax (priority := high) ident "=" tritonDType : tritonMemKwarg
syntax (priority := high) ident " = " tritonDType : tritonMemKwarg
-- kwarg: `name = expr`. Used for `mask=` / `other=` in tl.load / tl.store.
syntax ident " = " tritonExpr : tritonKwarg
syntax ident " = " tritonExpr : tritonMemKwarg
syntax "boundary_check=" term : tritonMemKwarg
syntax "boundary_check=(" term ")" : tritonMemKwarg
syntax "boundary_check=([" num,* "]" ":" term ")" : tritonMemKwarg
syntax "boundary_check=(" num,*,? ")" : tritonMemKwarg
syntax "padding_option=" str : tritonMemKwarg
syntax "eviction_policy=\"evict_last\"" : tritonMemKwarg
syntax "eviction_policy=\"evict_first\"" : tritonMemKwarg
syntax "eviction_policy=" str : tritonMemKwarg
-- Cache and volatility hints. Triton 3.7.1 checks their values and they do
-- not change what a load reads or a store writes.
syntax "cache_modifier=" str : tritonMemKwarg
-- The memory order and scope of an atomic. Triton 3.7.1 accepts `sem` in
-- {relaxed, acquire, release, acq_rel} and `scope` in {gpu, cta, sys}.
syntax "sem=" str : tritonMemKwarg
syntax "scope=" str : tritonMemKwarg
syntax "volatile=True" : tritonMemKwarg
/-- The integer element type of the pointer, on a load that leaves a lane
undefined. The expansion writes it; a source does not. -/
syntax "tl.__element_type=" tritonDType : tritonMemKwarg
syntax "volatile=False" : tritonMemKwarg

syntax "axis" "=" num : tritonReduceKwarg
-- A negative axis counts from the end, as Triton's `_wrap_axis` does.
syntax "axis" "=" "-" num : tritonReduceKwarg
syntax "-" num : tritonReduceKwarg
syntax "axis" "=" "None" : tritonReduceKwarg
syntax num : tritonReduceKwarg
syntax "keep_dims" "=" "false" : tritonReduceKwarg
syntax "keep_dims" "=" "true" : tritonReduceKwarg
-- Python's spelling, as one token (like `return_indices=True`) so that
-- `True`/`False` stay ordinary names elsewhere.
syntax "keep_dims=True" : tritonReduceKwarg
syntax "keep_dims=False" : tritonReduceKwarg
syntax "keep_dims" "=" &"True" : tritonReduceKwarg
syntax "keep_dims" "=" &"False" : tritonReduceKwarg
syntax "return_indices=True" : tritonReduceKwarg
syntax "return_indices=False" : tritonReduceKwarg
syntax "reverse=True" : tritonReduceKwarg
syntax "reverse=False" : tritonReduceKwarg
syntax "out_dtype=" tritonDType : tritonReduceKwarg
syntax (priority := high) ident "=" tritonDType : tritonReduceKwarg
syntax "input_precision=" str : tritonReduceKwarg
syntax ident "=" tritonExpr : tritonReduceKwarg

syntax "tl.sum(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
/-- Explicit source-selected tree for the single-row ordered reduction. The
tree annotation records the compiler configuration; it supplies no FP law. -/
syntax "tl.sum(" tritonExpr ", " "axis" "=" num ", " "tree=" "$(" term ")"
  ", " "keep_dims" "=" "true" ")" : tritonExpr
syntax "tl.max(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.softmax(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.min(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.max(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax ident : tritonScanOp
syntax "tl.cumsum(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.cumprod(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.associative_scan(" tritonExpr ", " tritonScanOp ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.argmax(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.argmin(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.sort(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr

syntax "tl.load(" tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
syntax "tl.load(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
-- The conversion is read whole or not at all: `.to(dtype=t)` is the method call.
syntax:max "tl.load(" tritonExpr ("," tritonMemKwarg)* ")" atomic(noWs "." "to" "(" tritonDType ")") : tritonExpr
syntax:max "tl.load(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" atomic(noWs "." "to" "(" tritonDType ")") : tritonExpr
syntax:max "tl.load(" tritonExpr ("," tritonMemKwarg)* ")" atomic(noWs "." "to" "("
  tritonDType ", " &"fp_downcast_rounding" "=" str ")") : tritonExpr
syntax:max "tl.load(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" atomic(noWs "." "to" "("
  tritonDType ", " &"fp_downcast_rounding" "=" str ")") : tritonExpr
syntax:max "tl.load(" tritonExpr ("," tritonMemKwarg)* ")" atomic(noWs "." "to" "(" ident ")") : tritonExpr
syntax:max "tl.load(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" atomic(noWs "." "to" "(" ident ")") : tritonExpr
syntax:max "tl.load(" tritonExpr ("," tritonMemKwarg)* ")" atomic(noWs "." "to" "(" ident "." ident ")") : tritonExpr
syntax:max "tl.load(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" atomic(noWs "." "to" "(" ident "." ident ")") : tritonExpr
syntax "tl.make_block_ptr(" tritonExpr ", " ident "=" tritonExpr ", " ident "=" "[" tritonExpr,*
  "]" ", " ident "=" "[" tritonExpr,* "]" ", " ident "=" "[" tritonExpr,* "]"
  ", " ident "=" "[" tritonExpr,* "]" ")" : tritonExpr
syntax "tl.make_block_ptr(" ident "=" tritonExpr ", " ident "=" "(" tritonExpr,*,?
  ")" ", " ident "=" "(" tritonExpr,*,? ")" ", " ident "=" "(" tritonExpr,*,? ")"
  ", " ident "=" "(" tritonExpr,*,? ")" ", " ident "=" "(" num,*,? ")" ")" : tritonExpr
syntax "tl.make_block_ptr(" ident "=" tritonExpr ", " ident "=" "(" tritonExpr,*,?
  ")" ", " ident "=" "(" tritonExpr,*,? ")" ", " ident "=" "(" tritonExpr,*,? ")"
  ", " ident "=" "(" tritonExpr,*,? ")" ")" : tritonExpr
syntax "tl.advance(" tritonExpr ", " "[" tritonExpr,* "]" ")" : tritonExpr
syntax "tl.advance(" tritonExpr ", " "(" tritonExpr,*,? ")" ")" : tritonExpr
syntax "tl.advance(" tritonExpr ", " ident "=" "(" tritonExpr,*,? ")" ")" : tritonExpr

syntax:max tritonExpr:max noWs "[" num "]" : tritonExpr
syntax:max tritonExpr:max noWs "[" "-" num "]" : tritonExpr
-- A component of a tuple chosen by a named constant: `t[K]`.
syntax:max tritonExpr:max noWs "[" ident "]" : tritonExpr
-- An index of unit axes: any number of `:` and `None`, as Triton reads
-- `x[:, None, :]`. A trailing comma is Python's one-entry tuple.
syntax:max tritonExpr:max noWs "[" tritonIndex,+,? "]" : tritonExpr
syntax "tl.expand_dims(" tritonExpr ", " tritonReduceKwarg ")" : tritonExpr
syntax "tl.expand_dims(" tritonExpr ", " num ")" : tritonExpr

syntax "tl.trans(" tritonExpr ")" : tritonExpr
syntax "tl.permute(" tritonExpr ", " "[" num,* "]" ")" : tritonExpr
-- Triton 3.7.1 also takes the permutation as separate arguments or as a
-- tuple, and `tl.trans` with explicit dims is `tl.permute`.
syntax "tl.permute(" tritonExpr ", " num ", " num,+ ")" : tritonExpr
syntax "tl.permute(" tritonExpr ", " "(" num ", " num,+ ")" ")" : tritonExpr
syntax "tl.trans(" tritonExpr ", " num ", " num,+ ")" : tritonExpr
syntax "tl.trans(" tritonExpr ", " "(" num ", " num,+ ")" ")" : tritonExpr
syntax "tl.reshape(" tritonExpr ", " "[" tritonExpr,* "]" ")" : tritonExpr
-- Triton 3.7.1 also takes the shape as a tuple, as separate arguments or as
-- one number, and accepts `can_reorder=False`; each is the list form.
syntax "tl.reshape(" tritonExpr ", " "(" tritonExpr,*,? ")" ")" : tritonExpr
syntax "tl.reshape(" tritonExpr ", " "(" tritonExpr "," ")" ")" : tritonExpr
syntax "tl.reshape(" tritonExpr ", " num ")" : tritonExpr
syntax "tl.reshape(" tritonExpr ", " tritonExpr ", " tritonExpr,+ ")" : tritonExpr
syntax "tl.reshape(" tritonExpr ", " "[" tritonExpr,* "]" ", " &"can_reorder" "=" ident ")" : tritonExpr
syntax "tl.reshape(" tritonExpr ", " "(" tritonExpr,*,? ")" ", " &"can_reorder" "=" ident ")" : tritonExpr
syntax "tl.view(" tritonExpr ", " "[" tritonExpr,* "]" ")" : tritonExpr
syntax "tl.ravel(" tritonExpr ")" : tritonExpr
syntax "tl.flip(" tritonExpr ", " num ")" : tritonExpr
syntax "tl.flip(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonExpr
syntax "tl.join(" tritonExpr ", " tritonExpr ")" : tritonExpr
syntax "tl.interleave(" tritonExpr ", " tritonExpr ")" : tritonExpr
-- One of the two results of `a, b = tl.split(x)`. Triton has only the statement.
syntax "tl.__split_part(" tritonExpr ", " num ")" : tritonExpr
syntax "tl.broadcast(" tritonExpr ", " tritonExpr ")" : tritonExpr
-- `tl.broadcast_to(e, [dims*])` — broadcast `e` to an explicit target shape
-- (literal dims, like `tl.zeros`' shape list). Attribute-style shape
-- arguments (`mask.shape`) are respelled to their literal dims by ports.
syntax "tl.broadcast_to(" tritonExpr ", " "[" tritonExpr,* "]" ")" : tritonExpr

syntax "tl.full(" "[" tritonExpr,* "]" ", " tritonExpr ")" : tritonExpr
-- Triton 3.7.1 `tl.full(shape, value, dtype)` with a positional dtype. The
-- kind keeps the name the optional constexpr adapters already match on.
syntax (name := FloatDTypeConstants.fullPositionalType) "tl.full(" "[" tritonExpr,* "]" ", "
  tritonExpr ", " tritonDType ")" : tritonExpr
syntax (priority := low) "tl.full(" "[" tritonExpr,* "]" ", " tritonExpr ", " ident "=" tritonDType ")" : tritonExpr
-- `triton.language.full(shape, value, dtype)` also takes the dtype positionally.
syntax (priority := low) "tl.full(" "[" tritonExpr,* "]" ", " tritonExpr ", " tritonDType ")" : tritonExpr
syntax (priority := high) "tl.full(" "[" tritonExpr,* "]" ", " tritonExpr ", " ident "=" ident ")" : tritonExpr
syntax "tl.full(" "[" tritonExpr,* "]" ", " tritonExpr ", " ident "=" ident "." ident "." ident ")" : tritonExpr
syntax (priority := low) "tl.full(" "[" tritonExpr,* "]" ", " ident "=" tritonDType ", " ident "=" tritonExpr ")" : tritonExpr
syntax (priority := low) "tl.full(" "[" tritonExpr,* "]" ", " ident "=" tritonExpr ", " ident "=" tritonDType ")" : tritonExpr
syntax (priority := high) "tl.full(" "[" tritonExpr,* "]" ", " ident "=" ident ", " ident "=" tritonExpr ")" : tritonExpr
syntax (priority := high) "tl.full(" "[" tritonExpr,* "]" ", " ident "=" tritonExpr ", " ident "=" ident ")" : tritonExpr
syntax "tl.full(" "[" tritonExpr,* "]" ", " ident "=" ident "." ident "." ident ", " ident "=" tritonExpr ")" : tritonExpr
syntax "tl.full(" "[" tritonExpr,* "]" ", " ident "=" tritonExpr ", " ident "=" ident "." ident "." ident ")" : tritonExpr
syntax "tl.zeros(" "[" tritonExpr,* "]" ")" : tritonExpr
syntax "tl.zeros(" "[" tritonExpr,* "]" ", " tritonDType ")" : tritonExpr
syntax (priority := high) "tl.zeros(" "[" tritonExpr,* "]" ", " ident "=" term ")" : tritonExpr
syntax "tl.zeros(" "[" tritonExpr,* "]" ", " ident "=" tritonDType ")" : tritonExpr
syntax "tl.zeros_like(" tritonExpr ")" : tritonExpr

syntax:50 tritonExpr:51 " < "  tritonExpr:51 : tritonExpr
syntax:50 tritonExpr:51 " <= " tritonExpr:51 : tritonExpr
syntax:50 tritonExpr:51 " == " tritonExpr:51 : tritonExpr
syntax:50 tritonExpr:51 " > "  tritonExpr:51 : tritonExpr
syntax:50 tritonExpr:51 " >= " tritonExpr:51 : tritonExpr
syntax:50 tritonExpr:51 " != " tritonExpr:51 : tritonExpr

/-- `p.dtype.element_ty == tl.int32`: a test of the element type of a pointer,
which Triton decides when it compiles the kernel. -/
syntax:50 (name := tritonElementTypeIs) atomic(ident " == " tritonDType) : tritonExpr
syntax:50 (name := tritonElementTypeIsNot) atomic(ident " != " tritonDType) : tritonExpr

syntax:60 tritonExpr:60 " + " tritonExpr:61 : tritonExpr
syntax:60 tritonExpr:60 " - " tritonExpr:61 : tritonExpr
syntax:55 tritonExpr:55 " & " tritonExpr:56 : tritonExpr
syntax:45 tritonExpr:45 " and " tritonExpr:46 : tritonExpr
syntax:40 tritonExpr:40 " or " tritonExpr:41 : tritonExpr
syntax:55 tritonExpr:55 " ^ " tritonExpr:56 : tritonExpr
syntax:54 tritonExpr:54 " | " tritonExpr:55 : tritonExpr
syntax:75 "~" tritonExpr:76 : tritonExpr
-- Python: `not a == b` is `not (a == b)`.
syntax:48 "not " tritonExpr:48 : tritonExpr
syntax:75 "-" tritonExpr:76 : tritonExpr
syntax:65 tritonExpr:65 " << " tritonExpr:66 : tritonExpr
syntax:65 tritonExpr:65 " >> " tritonExpr:66 : tritonExpr
syntax:70 tritonExpr:70 " * " tritonExpr:71 : tritonExpr
syntax:70 tritonExpr:70 " / " tritonExpr:71 : tritonExpr
syntax:70 tritonExpr:70 " // " tritonExpr:71 : tritonExpr
syntax:70 tritonExpr:70 " % " tritonExpr:71 : tritonExpr
syntax "tl.atomic_add(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
syntax "tl.atomic_xchg(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
syntax "tl.atomic_max(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
syntax "tl.atomic_min(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
syntax "tl.atomic_and(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
syntax "tl.atomic_or(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
syntax "tl.atomic_xor(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr
syntax "tl.atomic_cas(" tritonExpr ", " tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonExpr

-- Statements

/-- The element type of a pointer, as the lowerings pass it to the expansion.
It is not a source spelling: a kernel gets its pointer types from its call,
through a call signature or the header `triton (X : *fp32) { … }`, which write
this statement. It produces no statement of the kernel. -/
syntax "tl.region " ident " = " tritonDType ("," ident " = " tritonDType)* : tritonStmt
syntax "while " tritonExpr " { " tritonStmt* " }" : tritonStmt

/-- The ordered region interface of a call signature (`readPorts`,
`writePorts`), as the lowering passes it to the body's expansion. It emits no
instruction and supplies no values or safety facts. Source does not write it:
a kernel without a call signature uses `ComputeKernel.withPorts`. -/
syntax (name := tritonPorts) "tl.ports " &"inputs" "=" "[" term,* "]" ","
  &"outputs" "=" "[" term,* "]" : tritonStmt

/-- The type of a scalar argument, as the header or the call signature passes
it to the body's expansion. It emits no assignment: the launch supplies the
value, and uses keep its FP32/FP64 precision or signed Int64 type. Source does
not write it. -/
syntax "tl.param " ident " : " tritonDType : tritonStmt

/-- Source ABI metadata for a preceding direct external Int/Nat scalar binding.
It supplies no value and emits no execution statement. RandomProfile rejects
annotations on arbitrary computed values and invalidates them on reassignment. -/
syntax (name := tritonSourceInteger) "tl.source_integer " ident " = " tritonDType : tritonStmt
syntax (name := tritonSourceUniformHelper) "tl.source_helper " ident " = "
  "tl.uint_to_uniform_float" : tritonStmt

/-- Checked finite-helper source metadata. The helper keeps its exact return
expression; the prepass verifies every alias and parameter occurrence. -/
syntax (name := tritonSourceFiniteAlias) "tl.source_alias " ident " = " ident : tritonStmt
syntax (name := tritonSourceFiniteHelper) "tl.source_helper " ident "(" ident ")" " {"
  "return " tritonExpr "}" : tritonStmt
-- Parse x.dtype.is_fp64 as one dotted identifier without reserving dtype
-- globally. Only the checked helper consumes this form and validates its suffix.
syntax:max (name := tritonSourceIsFP64Dotted) ident noWs "(" ")" : tritonExpr
-- Generated only after the complete helper declaration has been checked.
syntax (name := tritonFiniteHelperResolved) "tl.__finite_helper_resolved(" tritonExpr ")" : tritonExpr

-- Direct Philox retains all five inputs and simultaneously assigns four words.
syntax (name := tritonPhiloxTuple) ident ", " ident ", " ident ", " ident " = "
  "tl.philox(" tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonStmt
-- Only the profile prepass may construct this form.
syntax (name := tritonPhiloxTupleProfiled) ident ", " ident ", " ident ", " ident " = "
  "tl.__philox_profiled(" term ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonStmt

/-- The optional round count of a Philox call, positional or as `n_rounds=`:
a literal or another known constexpr, as for `tl.rand`. -/
declare_syntax_cat tritonRoundsArg
syntax "," tritonExpr : tritonRoundsArg
syntax "," "n_rounds=" tritonExpr : tritonRoundsArg
syntax (name := tritonPhiloxTupleRounds) ident ", " ident ", " ident ", " ident " = "
  "tl.philox(" tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr tritonRoundsArg ")" : tritonStmt
-- Only the profile prepass may construct the two forms below.
syntax (name := tritonPhiloxTupleRoundsProfiled) ident ", " ident ", " ident ", " ident " = "
  "tl.__philox_rounds_profiled(" term ", " term ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonStmt
syntax (name := tritonPhiloxFieldProfiled)
  "tl.__philox_field_profiled(" term ", " term ", " num ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonExpr

syntax (name := tritonUnsignedShift64Profiled)
  "tl.__unsigned_shift64_profiled(" tritonExpr ", " num ")" : tritonExpr

-- The functions of Triton 3.7.1's `random.py` beside `tl.rand` and
-- `tl.philox`. The profile prepass replaces each by its definition there.
syntax (name := tritonRandint) "tl.randint(" tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonExpr
syntax (name := tritonRandn) "tl.randn(" tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonExpr
syntax (name := tritonRandint4x) ident ", " ident ", " ident ", " ident " = "
  "tl.randint4x(" tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonStmt
syntax (name := tritonRand4x) ident ", " ident ", " ident ", " ident " = "
  "tl.rand4x(" tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonStmt
syntax (name := tritonRandn4x) ident ", " ident ", " ident ", " ident " = "
  "tl.randn4x(" tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonStmt
syntax (name := tritonPairUniformToNormal) ident ", " ident " = "
  "tl.pair_uniform_to_normal(" tritonExpr ", " tritonExpr ")" : tritonStmt
syntax (name := tritonPhiloxImpl) ident ", " ident ", " ident ", " ident " = "
  "tl.philox_impl(" tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonStmt

/-- A call of `random.py` that returns a tuple, for `t = tl.rand4x(…)`. -/
declare_syntax_cat tritonTupleCall
syntax "tl.philox(" tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonTupleCall
syntax "tl.philox_impl(" tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonTupleCall
syntax "tl.randint4x(" tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonTupleCall
syntax "tl.rand4x(" tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonTupleCall
syntax "tl.randn4x(" tritonExpr ", " tritonExpr (tritonRoundsArg)? ")" : tritonTupleCall
syntax (name := tritonPairCall) "tl.pair_uniform_to_normal(" tritonExpr ", " tritonExpr ")" : tritonTupleCall
/-- A variable that holds such a tuple; `Expansion/PythonForms.lean` rewrites it. -/
syntax (name := tritonTupleCallVariable) ident " = " tritonTupleCall : tritonStmt

/-- `a, b = tl.split(x)`: the two halves of a last axis of length 2. -/
syntax (name := tritonSplitTuple) (ident <|> "_") ", " (ident <|> "_") " = "
  "tl.split(" tritonExpr ")" : tritonStmt
syntax ident ", " ident " = " "tl.broadcast(" tritonExpr ", " tritonExpr ")" : tritonStmt
syntax ident ", " ident " = " "tl.swizzle2d(" tritonExpr ", " tritonExpr ", " tritonExpr ", "
  tritonExpr ", " tritonExpr ")" : tritonStmt
-- A variable that holds a tuple: `t = tl.swizzle2d(…)`, `t = a, b`,
-- `t = (a, b)`; read by `t[0]` and unpacked by `a, b = t`.
syntax ident " = " "tl.swizzle2d(" tritonExpr ", " tritonExpr ", " tritonExpr ", "
  tritonExpr ", " tritonExpr ")" : tritonStmt
syntax (name := tritonTupleBind) ident " = " tritonExpr ", " tritonExpr (", " tritonExpr)* : tritonStmt
syntax (name := tritonTupleBindParen) ident " = " "(" tritonExpr ", " tritonExpr (", " tritonExpr)* ")" : tritonStmt
syntax (name := tritonTupleUnpack) ident ", " ident (", " ident)* " = " ident : tritonStmt
syntax ident ", " ident " := " "tl.broadcast(" tritonExpr ", " tritonExpr ")" : tritonStmt
syntax ident ", " "_" " = " "tl.broadcast(" tritonExpr ", " tritonExpr ")" : tritonStmt
syntax ident ", " "_" " := " "tl.broadcast(" tritonExpr ", " tritonExpr ")" : tritonStmt
syntax ident ", " ident " = " ident "(" tritonExpr,* ")" : tritonStmt
syntax ident ", " ident ", " ident " = " ident "(" tritonExpr,* ")" : tritonStmt
/-- Transparent expansions of the selected Triton Welford helper source. -/
syntax ident ", " ident ", " ident " = " "triton_helpers.welford_reduce("
  tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ", " tritonExpr ")" : tritonStmt
syntax ident ", " ident ", " ident " = " "triton_helpers.welford("
  tritonExpr ", " tritonExpr ", " tritonExpr ", " num ", " "tree=" "$(" term ")" ")" : tritonStmt
syntax ident ", " ident ", " "_" " = " ident "(" tritonExpr,* ")" : tritonStmt
syntax ident ", " ident (", " ident)* " := "
  tritonExpr ", " tritonExpr (", " tritonExpr)* : tritonStmt
syntax ident ", " ident (", " ident)* " = "
  tritonExpr ", " tritonExpr (", " tritonExpr)* : tritonStmt
syntax ident " % " tritonExpr : tritonStmt
-- Python forms that `Expansion/PythonForms.lean` rewrites.
syntax (name := tritonIsNotNone) ident &" is " "not " "None" : tritonExpr
syntax (name := tritonIsNone) ident &" is " "None" : tritonExpr
syntax (name := tritonSemicolon) ";" : tritonStmt
syntax (name := tritonSplitVariable) (priority := low) ident " = " "tl.split(" tritonExpr ")" : tritonStmt
/-- The word `assert`, which stays an ordinary name in Lean. -/
def assertWord : Lean.ParserDescr := .nonReservedSymbol "assert" Bool.true
syntax (name := tritonAssert) assertWord tritonExpr (", " str)? : tritonStmt
syntax (name := tritonAnnAssign) ident " : " (tritonDType <|> ident) " = " tritonExpr : tritonStmt
syntax (name := tritonTargetTuple) "(" (ident <|> "_") ", " (ident <|> "_") (", " (ident <|> "_"))* ")" " = "
  tritonExpr (", " tritonExpr)* : tritonStmt
syntax (name := tritonTargetTupleOfTuple) "(" (ident <|> "_") ", " (ident <|> "_") (", " (ident <|> "_"))* ")" " = "
  "(" tritonExpr ", " tritonExpr (", " tritonExpr)* ")" : tritonStmt
syntax (name := tritonTupleOfTuple) ident ", " ident (", " ident)* " = "
  "(" tritonExpr ", " tritonExpr (", " tritonExpr)* ")" : tritonStmt
syntax (name := tritonPass) statementStart "pass" : tritonStmt
/-- A docstring: Lean reads `"""text"""` as three strings. -/
syntax (name := tritonDocstring) statementStart str+ : tritonStmt
/-- An expression alone on its line. -/
syntax (name := tritonExprStmt) (priority := 10) statementStart tritonExpr : tritonStmt
syntax ident " := " "tl.max(" tritonExpr ", " num ")" : tritonStmt
syntax ident " = " "tl.max(" tritonExpr ", " num ")" : tritonStmt
syntax ident " := " tritonExpr : tritonStmt
syntax ident " = " tritonExpr : tritonStmt
syntax ident " += " tritonExpr : tritonStmt
syntax ident " -= " tritonExpr : tritonStmt
syntax ident " *= " tritonExpr : tritonStmt
syntax ident " /= " tritonExpr : tritonStmt
-- The other augmented assignments of Python: `a op= e` is `a = a op e`. The
-- operator and `=` are two tokens here, so that no new token enters Lean's
-- own grammar; `>>=` is one of Lean's. A pass that writes a body as text may put a
-- blank between the two; the reader rejects one in the text of an author.
syntax (name := tritonAugFloorDiv) ident " // " "= " tritonExpr : tritonStmt
syntax (name := tritonAugMod) ident " % " "= " tritonExpr : tritonStmt
syntax (name := tritonAugAnd) ident " & " "= " tritonExpr : tritonStmt
syntax (name := tritonAugOr) ident " | " "= " tritonExpr : tritonStmt
syntax (name := tritonAugXor) ident " ^ " "= " tritonExpr : tritonStmt
syntax (name := tritonAugShl) ident " << " "= " tritonExpr : tritonStmt
syntax (name := tritonAugShr) ident " >>= " tritonExpr : tritonStmt
syntax "tl.store(" tritonExpr ", " tritonExpr ")" : tritonStmt
syntax "tl.store(" tritonExpr ", " tritonExpr ", " tritonMemKwarg ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.store(" tritonExpr ", " tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.atomic_add(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.atomic_max(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.atomic_min(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.atomic_and(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.atomic_or(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.atomic_xor(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.atomic_xchg(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.atomic_cas(" tritonExpr ", " tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax ident ", " ident " = " "tl.max(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonStmt
syntax ident ", " ident " := " "tl.max(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonStmt
syntax ident ", " ident " = " "tl.min(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonStmt
syntax ident ", " ident " := " "tl.min(" tritonExpr ("," tritonReduceKwarg)* ")" : tritonStmt
syntax "tl.async_copy(" tritonExpr ", " tritonExpr ("," tritonMemKwarg)* ")" : tritonStmt
syntax "tl.async_wait()" : tritonStmt
syntax "tl.debug_barrier()" : tritonStmt
syntax "tl.static_print(" term ")" : tritonStmt
syntax "tl.static_assert(" tritonExpr ("," str)? ")" : tritonStmt
syntax "tl.device_assert(" tritonExpr ("," str)? ("," &"mask" "=" tritonExpr)? ")" : tritonStmt
syntax "tl.assume(" tritonExpr ")" : tritonStmt
syntax "tl.device_print(" str (atomic("," tritonExpr notFollowedBy("=")))* ("," &"hex" "=" ident)? ")" : tritonStmt
syntax (name := tritonReturn) "return" : tritonStmt
syntax "tl.for " ident " in " "$(" term ")" " { " tritonStmt* " }" : tritonStmt
syntax "tl.for " ident " in " num " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "range(" tritonExpr ")" " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "range(" "$(" term ")" ", " "$(" term ")" ", " "$(" term ")" ")" " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "range(" tritonExpr ", " tritonExpr ")" " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "range(" tritonExpr ", " tritonExpr ", " tritonExpr ")" " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "tl.static_range(" "$(" term ")" ")" " { " tritonStmt* " }" : tritonStmt
syntax "for " ident " in " "tl.static_range(" num ")" " { " tritonStmt* " }" : tritonStmt
syntax "tl.static_range " ident " in " "$(" term ")" " { " tritonStmt* " }" : tritonStmt
syntax "tl.static_range " ident " in " num " { " tritonStmt* " }" : tritonStmt
syntax "tl.if " tritonExpr " { " tritonStmt* " }" : tritonStmt
syntax "tl.if " tritonExpr " { " tritonStmt* " }" " else " " { " tritonStmt* " }" : tritonStmt
-- Python-style alias: `if cond { body }` (and `if-else`) without the `tl.` prefix.
-- Within `triton { ... }` the parser is in `tritonStmt` mode, so `if` here is a
-- DSL token, distinct from Lean's term-level `if`.
syntax "if " tritonExpr " { " tritonStmt* " }" " elif " tritonExpr " { " tritonStmt* " }"
  " else " " { " tritonStmt* " }" : tritonStmt
syntax "if " tritonExpr " { " tritonStmt* " }" " elif " tritonExpr " { " tritonStmt* " }"
  " elif " tritonExpr " { " tritonStmt* " }" " else " " { " tritonStmt* " }" : tritonStmt
syntax "if " tritonExpr " { " tritonStmt* " }" " elif " tritonExpr " { " tritonStmt* " }"
  " elif " tritonExpr " { " tritonStmt* " }" " elif " tritonExpr " { " tritonStmt* " }"
  " else " " { " tritonStmt* " }" : tritonStmt
syntax "if " tritonExpr " { " tritonStmt* " }" " elif " tritonExpr " { " tritonStmt* " }" : tritonStmt
syntax "if " tritonExpr " { " tritonStmt* " }" " elif " tritonExpr " { " tritonStmt* " }"
  " elif " tritonExpr " { " tritonStmt* " }" : tritonStmt
syntax "if " tritonExpr " { " tritonStmt* " }" " elif " tritonExpr " { " tritonStmt* " }"
  " elif " tritonExpr " { " tritonStmt* " }" " elif " tritonExpr " { " tritonStmt* " }" : tritonStmt
syntax "if " tritonExpr " { " tritonStmt* " }" : tritonStmt
syntax "if " tritonExpr " { " tritonStmt* " }" " else " " { " tritonStmt* " }" : tritonStmt

/-- The internal form of a kernel body. The passes of the DSL write and match
it; its grammar has marks that Python does not have (`$(term)` for a Lean term
and braces around a suite). A kernel is written with `triton { … }`. -/
syntax (name := tritonBlock) "lowered_triton " "{" tritonStmt* "}" : term
/-- An argument and the type the call gives it, spelled as Triton 3.7.1 prints
it: `X : *fp32` is a pointer (`*i64`, `*u8`, `*bf16`, …), and `gain : fp32` or
`n : i64` is a scalar that the launch supplies. -/
syntax tritonArgument := ident " : " ("*")? (tritonDType <|> ident) (" := " term)?
/-- The internal form of `triton (X : *fp32) { … }`. -/
syntax (name := tritonTypedBlock) "lowered_triton " "(" tritonArgument,+ ")" " {" tritonStmt* "}" : term

end VeriTile.Triton.DSL
