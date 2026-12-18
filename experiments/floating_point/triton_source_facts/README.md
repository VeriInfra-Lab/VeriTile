# Triton source-language facts

`probe.py` compiles small kernels with Triton 3.7.1 for an NVIDIA target and
records facts that the VeriTile source language follows. No kernel is run
and no GPU is used. `report.txt` is its standard output
(`python probe.py > report.txt 2>/dev/null`; the compiler's diagnostics on
standard error name local paths and are not recorded).

- **`/` on integers is true division.** Two integer operands, or an integer
  operand and an integer literal, are each converted to fp32 and divided as
  fp32 values; the quotient has type fp32. `//` and `%` keep the integer type
  and truncate toward zero. The source language expands integer `/` the same
  way (`tests/lean/IntegerTrueDivision.lean`).
- **`tl.tanh`, `tl.tan`, `tl.atan`, `tl.cosh` and `tl.sinh` do not exist.**
  These functions are `libdevice` functions. The names are also absent from
  `triton.language` in the 2.0.0, 2.1.0 and 3.0.0 wheels (checked by reading
  the package sources, not by this script). The source language rejects the
  `tl.` spellings and accepts the `libdevice.` ones
  (`tests/lean/LibdeviceTanh.lean`).

- **`tl.maximum` and `tl.minimum` promote differently from operators.** A
  Python float argument becomes an fp32 tensor, so beside a bf16, fp16 or fp8
  operand the result has type fp32, while `x + 1` and `x * 0.1` keep the type
  of `x`. Two bf16 operands, or bf16 and an integer literal, also give fp32;
  two fp16 operands, or fp16 and an integer literal, give fp16. The source
  language assigns the same types (`tests/lean/NarrowExtremumTypes.lean`).
- **fp8 operands.** With two fp8 operands, or an fp8 operand and a literal,
  `+`, `*`, `-x`, `<`, `tl.maximum` and `tl.sum` fail in the NVIDIA backend
  (`PassManager::run failed`). Conversions, `tl.abs`, comparison with a float
  literal, and `tl.maximum`/`tl.minimum` with a float literal compile. The
  source language rejects the failing forms
  (`tests/lean/Float8ArithmeticReject.lean`).

The division instruction Triton emits for fp32 is `div.full.f32`, an
approximate division. The abstract floating semantics leaves division
uninterpreted; the software fp32 backend rounds it correctly and makes no GPU
conformance claim.

## Mixed operand types and stores

- **Negative literals, Bool products, inline loads.** A negative Python
  integer beside an int32 value keeps int32 (`pid + -1`, `pid > -1`,
  `tl.maximum(pid, -1)`, `tl.where(c, pid, -1)`); beside a uint32 tensor
  Triton rejects it in arithmetic and `tl.where`, and treats it as uint32 in a
  comparison and `tl.maximum` (`arith.cmpi ugt` and `arith.maxui` against
  the 32-bit pattern of the literal; section "uint32 beside a negative
  literal"). A Bool tensor times a Python float is fp32, and
  times an integer literal int32. A load used inline has its pointer's
  element type, and `tl.load(L).to(tl.float32)` on int64 storage is a signed
  conversion. Section "negative literals, Bool products and inline loads".
- **An integer beside a float.** In a comparison, `tl.maximum`, `tl.minimum`
  and `tl.where`, an int32 operand beside a Python float or an fp32 tensor is
  converted with `arith.sitofp` and the operation is the fp32 one. Triton
  rejects `tl.clamp`, `tl.sqrt` and `tl.exp` on an integer. Section "an
  integer beside a float".
- **Range loops.** After a `range` loop its index is `ub.poison`, even when
  the name was assigned before the loop. A constant step of 0 is compiled as
  `scf.for` with step 0. A bound reassigned in the body does not change the
  loop: `scf.for` reads the bounds once. A negative constant step runs an
  ascending `scf.for` and computes the index by subtraction. Section "range
  loops".
- **Branches.** A variable assigned under a runtime `if` must have one dtype
  and shape on both paths; Triton rejects a mismatch and a variable assigned
  on one path only. Section "a variable assigned under a runtime if".
- **Loop-carried variables.** A variable that enters a `range` loop must
  leave its body with the same dtype and shape; a variable first assigned in
  the body is not defined after the loop. `tl.static_range` is unrolled and
  accepts a type change. Section "a variable carried through a loop".
- **Scalar conditions.** `if x` with a numeric scalar compares it with zero
  (`cmpi ne` or `cmpf une`); a tensor with more than one element is rejected.
  Section "a numeric scalar as an if condition".
- **uint32 reductions.** The sum, maximum and minimum of uint32 values are
  uint32: the combine operations are `addi`, `maxui`, `minui` on i32 and the
  result is zero-extended in later arithmetic. Section "uint32 reductions".
- **Unsigned widths.** Arithmetic, shifts, negation and complement of a
  uint8, uint16 or uint64 value run at that width and wrap. Two unsigned
  operands give the wider type. A Python integer takes the tensor's type in
  arithmetic and in `tl.where`, but is int32 in a comparison and in
  `tl.maximum`. An int32 tensor beside uint8 or uint16 gives int32; beside
  uint32 or uint64 it is converted to the unsigned type. `tl.sum` of uint8 or
  uint16 is uint32, their `tl.max` and `tl.min` are int32, and uint64 keeps
  its type. Section "unsigned widths".
- **Python integer range.** In arithmetic, a bitwise operation, a shift and
  `tl.where`, a Python integer must fit the type of the integer tensor beside
  it: 256 beside uint8, any negative integer beside an unsigned tensor,
  2147483648 beside int32 and 200 beside int8 are rejected. A comparison and
  `tl.maximum` accept them. Section "a Python integer beside an integer
  tensor".
- **Literal variables.** A variable assigned an integer literal is a Python
  integer. Where a runtime `if` or a `range` loop carries it, Triton makes it
  int32: assigning an int32 tensor or another integer literal is accepted,
  assigning a float (tensor or literal) is rejected. `acc = 0` followed by
  `acc += x` on fp32 is rejected in a `range` loop and accepted in a
  `tl.static_range` loop. Section "a variable assigned a literal".
- **`tl.static_range` is unrolled.** No `scf.for` is emitted. A variable may
  change dtype or shape from one iteration to the next, a variable first
  assigned in the body and the index are defined after the loop, and with
  zero iterations a variable first assigned in the body is undefined.
  Section "tl.static_range is unrolled".
- **Bool operands.** Two Bool tensors are added, subtracted and multiplied
  in one bit (`addi`, `subi`, `muli` on i1), so the sum and the difference
  are exclusive or and the product is conjunction. A Bool beside another
  type is zero-extended or converted to it and the operation runs there:
  `c * x` on fp32 is `mulf` of `uitofp c` and `x`, not a selection, so a
  false mask times an infinity is NaN. `.to(tl.int1)` compares with zero.
  Section "Bool (i1) operands".
- **A counter after its loop.** After `while i < n: ...; i += 1` the counter
  holds its final value. After `for i in range(i, n): ...; i += 1`, the same
  shape written as a `range` loop, the name is `ub.poison`. Section "a
  counter read after its loop".
- **A signed tensor beside an unsigned one.** Beside uint64 every signed
  type is converted to uint64 (sign extension, then the same bits). Beside
  uint32 an int8 or int32 is converted to uint32, and an int64 keeps its type
  while the uint32 is zero-extended. Arithmetic, comparisons, `tl.maximum`,
  bitwise operations and `tl.where` then run on the common type, so a
  comparison is unsigned. A right shift whose left operand was signed stays
  arithmetic (`shrsi`). `/`, `//` and `%` are rejected for every pair of a
  signed and an unsigned type. Section "a signed tensor beside an unsigned
  one".
- **An integer literal variable through an `if`.** Where the paths join the
  literal is an int32 tensor: an int32 tensor on the other path is accepted
  and any other integer type is rejected. After the join the variable is
  int32, so `a + i` is `addi` on i32 and `a / 2` converts to fp32 and
  divides there. Section "an integer literal variable carried through an
  `if`".
- **An update of a variable.** `a += e` is `a = a + e` for every type. On
  int32, uint8 and uint32, `a += 1` and `a *= 3` stay in the integer type,
  `a += 1.5` converts `a` to fp32 and adds there, and `a /= 2` converts both
  operands to fp32 and divides there. On bf16, `a += 1` and `a += 1.5` are
  bf16 arithmetic and `a /= 2` widens to fp32 and divides there. Section "an
  update of a variable, by its type".
- **`True`, `False` and more Bool operands.** Beside a tensor, `True` and
  `False` are 1 and 0 of the tensor's type: `i + True` adds 1 in int32,
  `u + True` in uint8, and `c + True` on a Bool `c` is the one-bit sum. A
  Bool beside a value of an unsigned type is zero-extended to that type.
  `tl.maximum` and `tl.minimum` of two Bool tensors are `maxui` and `minui`
  on i1. `tl.max` of a Bool tensor widens to int32 first. `c // d` on two
  Bool tensors is `divui` on i1, and `c // i` is rejected. Section "Bool
  beside an unsigned value".
- **`tl.full` with an integer type.** A fill value outside the type's range
  keeps its low bits: 300 into uint8 is 44, 200 into int8 is -56. A negative
  value or a float into an unsigned type is rejected. Section "`tl.full`
  with an integer type and a fill value outside its range".
- **A literal variable and a program index through `if`.** After `a = 1`,
  a branch that assigns `tl.program_id(0)`, `pid + 1` or an int32 argument
  is accepted and the joined value is int32. Section "`a = 1`, then a
  branch assigns a program index".
- **Loads inside a stored value or `other`.** A `tl.load` written inside
  the value of `tl.store`, or as `other`, reads its own pointer's element
  type and is then converted: an int32 load stored to fp32 is `sitofp`, a
  bf16 load is `extf`. An integer `other` is truncated to the element type
  (300 beside uint8 storage is 44). `tl.arange` is rejected when its length
  is not a power of 2 or its end is not above its start. Section "a load
  inside a stored value or `other`".
- **`tl.dot` operands.** Two bf16 operands give an fp32 result. Operands of
  two floating types are rejected, and so are int32 operands. On CUDA the
  inner dimension must be at least 16, and 32 for int8. Section "tl.dot
  operands: types and inner dimension".
- **Python-level forms.** `tl.minimum(i, 3)` and `min(i, 3)` on an int32
  tensor are `minsi` on i32. `x if c else x * 2` computes the product as
  `mulf f32`. Branches of two types are rejected, and so are a chained
  comparison and a `return` inside a loop. Section "Python-level forms".
- **After an operation that moves elements.** `tl.flip`, `tl.sort`,
  `tl.join`, `tl.trans`, `tl.permute`, `tl.broadcast_to`, `tl.ravel`,
  `tl.zeros_like` and `tl.reshape` keep the operand's type, fp32 or bf16,
  and later arithmetic is in that type. `tl.cumsum` and `tl.cumprod` keep
  fp32 and widen bf16 to fp32. Section "arithmetic after an operation that
  only moves or accumulates elements".
- **A variable assigned a Python float.** `r = 0.1` makes `r` an fp32
  constant. `r * 2.5`, `r * 3` and `i * r` are `mulf f32`, and `h * r` with
  bf16 `h` widens `h` and multiplies in fp32, where `h * 0.1` stays bf16.
  Section "a variable assigned a Python float".
- **A variable assigned an integer literal.** `a = 1` makes `a` an int32
  constant tensor, not a Python integer: `u + a` on uint8 widens to i32
  where `u + 1` stays i8, `h * a` on bf16 is an fp32 product where `h * 3`
  stays bf16, `a * 2.5` and `a / 7` are fp32 operations, and
  `tl.arange(0, a)` is rejected. Sections "a variable assigned an integer
  literal" and "a bf16 or fp16 tensor beside an integer tensor".
- **Atomics.** The operand is converted to the pointer's element type: an
  int32 operand of an fp32 atomic is `sitofp`, a float operand of an int32
  atomic is `fptosi`, an fp32 operand of a bf16 `tl.atomic_add` is `truncf`.
  Atomics exist for fp32, fp64 and 32-bit and 64-bit integers;
  `tl.atomic_add` also for fp16 and bf16. Sections "atomics: the operand is
  converted to the element type" and "atomics: element types".
- **Integer literal arithmetic and assigned floats.** `h * (1 + 2)` is a
  bf16 product by 3; `r = 2 * 3` is an int32 constant. An assigned float
  outside the normal fp32 range (`1e-45`, `3e-39`, `1e40`) is an fp64
  constant and the arithmetic beside it is fp64; inline, the same literal is
  an fp32 constant. Section "arithmetic on integer literals, and assigned
  floats outside the fp32 range".
- **`tl.broadcast_to`.** A scalar tensor broadcasts to any shape; any other
  tensor only to a shape of its own rank; a Python number is rejected.
  Section "tl.broadcast_to and rank".
- **Bool and integer operands of `tl.where` and `tl.fma`.** A floating
  condition is compared with zero; a Bool branch is converted to the other
  branch's type; an integer or Bool operand of `tl.fma` beside fp32 is
  converted to fp32. Section "tl.where
  and tl.fma: Bool and integer operands".
- **Reductions.** `tl.max` and `tl.min` of bf16 or fp16 give fp32, so a later
  product with the narrow tensor is an fp32 product; `tl.sum` keeps the
  narrow type. Integer `tl.max`, `tl.min` and `tl.sum` of 8-bit operands give
  32-bit results, and `tl.argmax` gives int32. The DSL follows the floating
  rules; it rejects integer `tl.max`, `tl.min` and `tl.sum`. Section
  "reductions: result type".
- `tl.maximum` and `tl.minimum` on one bf16 and one fp16 operand give fp32;
  `+` and `tl.where` on the same pair give fp16.
- An integer tensor times a Python float is fp32, as is `tl.where` with an
  integer branch and a float literal.
- `tl.store` converts the value to the pointer's element type: fp32 into a
  bf16 or fp16 pointer is `cvt.rn`, fp32 into an int32 pointer is `cvt.rzi`
  (truncation), int32 into an fp32 pointer is `cvt.rn`, and fp32 into an fp8
  pointer is a saturating conversion.

## What the compiler does to floating-point operations

VeriTile reads kernels under the reference configuration
(`../reference_configuration/`), which turns fusion off. This section records
both settings.

With the default `enable_fp_fusion=True`, `a * b + c` (also through a named
product, and inside a `tl.sum` step) is one `fma`, and the remaining
multiplications and additions carry no rounding modifier. With
`enable_fp_fusion=False` every operation is `mul.rn` / `add.rn` / `sub.rn`.
fp32 `/` is `div.full.f32` under both settings; `tl.div_rn` is `div.rn.f32`.

## Reduction order

`tl.sum` is lowered to warp shuffles with butterfly strides from the widest
down to 1, each followed by an addition. Above 32 lanes there are additions
within a thread first, and with `num_warps=4` further shuffles and a
shared-memory read. The summation tree therefore depends on the lane count
and `num_warps`.

## `tl.dot` input precision

A default `tl.dot` on fp32 operands carries `inputPrecision = tf32`;
`input_precision="ieee"` removes it. `acc += tl.dot(a, b)` is one dot with
`acc` as its accumulator operand.

## `tl.fma` and `tl.clamp`

`tl.fma` on three bf16 or three fp16 operands is one fused instruction at that
type; operands of different types are converted to a common type first (fp32
when any operand is fp32, fp16 for bf16 beside fp16). `tl.clamp` has the same
result type and instructions as `tl.minimum(tl.maximum(x, lo), hi)` and
rejects an integer operand with integer bounds.

## Integer shifts, complement, integer-to-narrow stores, floating `%`

int32 `<<`, `>>`, `~` are `shl.b32`, `shr.s32` (arithmetic), `not.b32`; the
unsigned right shift is `shr.u32`. An integer stored through a bf16 or fp16
pointer is rounded once (`cvt.rn.bf16.s32`). Floating `%` is
`fma(-trunc(x / y), y, x)` in fp32, with `x` returned when `y` is infinite;
bf16 and fp16 operands are widened and the result is fp32.

A shift by a tensor count is LLVM `shl`, `ashr` or `lshr`, whose result is
poison for a count of the bit width or more; a literal count of 40 or 33 makes
the stored value `poison` outright ("shift count: the LLVM instruction").

## int32 beside uint32

Triton converts the signed operand to uint32: `i + u`, `i - u`,
`tl.maximum(i, u)` and `tl.where(c, i, u)` are uint32, and `i // u`, `i % u`
are rejected. The DSL rejects a signed operand beside a uint32 value; see
"Unsigned integers" in `documents/TritonSubset.md`.

## Integer division by zero

`//` and `%` on integer tensors are LLVM `sdiv`/`udiv` and `srem`/`urem`,
undefined for a zero divisor; a literal `x // 0` or `x % 0` stores `poison`.
The DSL gives such a division no value.

## A difference of nonnegative integers

`1 - pid` and `tl.arange(0, 4) - pid` are int32 (`arith.subi`), negative when
the subtrahend is larger; a constexpr `N - 1` with `N = 0` is the Python
integer -1. The DSL's natural carrier gives such a difference no value.

## uint32 arithmetic

`+`, `-`, `*` and `<<` on uint32 values are the 32-bit `addi`, `subi`, `muli`
and `shli`, which wrap modulo 2^32; `//`, `%`, `>>` and `<` are the unsigned
`divui`, `remui`, `shrui` and `cmpi ult`.

## `tl.floor` and `tl.ceil`

On fp32 they are `cvt.rmi.ftz.f32.f32` and `cvt.rpi.ftz.f32.f32`: exact
rounding to an integer, except that a subnormal input is flushed to zero
first. bf16 and fp16 operands are rejected.

## Square roots

`tl.sqrt` on fp32 is `sqrt.approx.ftz.f32`; `tl.sqrt_rn` is `sqrt.rn.f32` and
accepts fp32 only.

## Loop index beside a Python float

A `range` loop stays a loop (`scf.for`) over compile-time bounds; its index is
an int32 tensor and `j * 0.1` is `sitofp` followed by an fp32 product. A
`tl.static_range` loop is unrolled and `j * 0.1` is folded in Python doubles
to one fp32 constant per iteration.

## A `tl.static_range` index in Python float arithmetic

`j * 0.1`, `j + 0.5` and `j / 3` are folded in Python doubles (`16777217 +
0.5` becomes the fp32 value `0x4B800001`, which fp32 arithmetic on the index
would not give) and the result is used as any Python float is: an fp32
constant beside an fp32 tensor; beside a bf16 tensor a bf16 constant in `+`,
`*` and `tl.where`, and the fp32 constant with the tensor widened in `/` and
a comparison; stored or cast without a tensor beside it, the fp32 constant
converted to the destination. An fp64 `tl.full` holds the double.

## Python float beside an fp64 tensor

Arithmetic and the other branch of `tl.where` take the double
(`1.000000e-01 : f64`). A comparison, `tl.maximum` and `tl.minimum` take the
fp32 value widened (`0.10000000149011612 : f64`).

## Python float beside a narrow tensor

The literal is rounded to fp32 and then to the tensor's type. `1.00390626`
beside a bf16 tensor becomes `1.0`, not the nearest bf16 value `1.0078125`,
because its fp32 value is the midpoint `1.00390625`.

## Python arithmetic on literals

`0.1 * 0.3`, `0.1 + 0.7` and `1 / 3` are evaluated by Python in doubles; Triton
receives one float, and the result type is that of the tensor operand. The
fill value of `tl.full` with a narrow dtype goes through fp32 as well.

## Comparison of a narrow tensor

A bf16 tensor compared with a Python float or an fp32 tensor is widened and
compared in fp32 (`cmpf ... : f32`); the Python float is an fp32 constant.

## Constants beside a narrow tensor

A constexpr float behaves as a literal: beside a bf16 tensor in `*`, `+` and
`tl.where` it is a bf16 constant; in `/`, a comparison and `tl.maximum` it is
an fp32 constant and the tensor is widened.

## fp8 constants

`tl.full` with an fp8 fill value builds an fp32 constant and a scalar `truncf`
to fp8. The NVIDIA backend compiles it only when the fp32 value is an fp8
value (three significant bits up to 57344 for `float8e5`); a zero fill value
is a null constant. `other=`, `tl.cast` and a stored Python float
build an fp32 constant and convert it with `fp_to_fp`, round to nearest even.
The source IR is read before the backend passes.

## Precision through control flow and integer operands

`control_flow_precision.py` compiles the cases of this section; its output is
`control_flow_precision.txt`
(`python control_flow_precision.py > control_flow_precision.txt 2>/dev/null`).

- **`tl.static_range` follows the unrolled iterations.** After
  `a = tl.load(X)` on fp32 and `for j in tl.static_range(N): a = a.to(tl.float64)`,
  `a` is fp32 for `N = 0` and fp64 for `N ≥ 1`; `b = a + 1.0; c = b - a` is
  then `cvt.f64.f32`, `add.f64`, `sub.f64` and `cvt.rn.f32.f64` at the store.
  Nested loops, an fp64 value converted to fp32 in the body, and an fp16
  conversion in the body behave the same way. A body that converts to fp64
  and back leaves `a` fp32. The source language expands such a loop
  iteration by iteration and keeps a loop when every carried variable keeps
  its type (`tests/lean/StaticRangeUnrolled.lean`).
- **A runtime `if`, `range` and `while` keep the type of a variable bound
  before them.** `if tl.program_id(0) > 0: a = a.to(tl.float64)`, the same
  conversion in a `range` or `while` body, and an `if`/`else` whose two
  branches both assign an fp16 load to an fp32 `a` are rejected
  (`initial value for a is of type fp32[], but the then block redefines it as
  fp16[]`; `Loop-carried variable a has initial type fp32 but is re-assigned
  to fp64 in loop!`). A conversion to fp64 and back, and an fp64 temporary
  converted back to fp32, are accepted. A constexpr `if` is resolved before
  the check, and after it `a` is fp64 (`tests/lean/BranchVariableTypes.lean`,
  `tests/lean/LoopCarriedVariableTypes.lean`).
- **A zero-dimensional integer tensor beside bf16 or fp16.** A variable
  assigned an integer literal, a load, `tl.program_id`, a conversion, and
  arithmetic on them are int32 tensors: beside bf16 both operands become fp32
  (`h * a`, `h * (a)`, `h * tl.load(I)`, `h * tl.program_id(0)`,
  `h * (i + 1)`), beside fp16 the integer becomes fp16 (`f * a`). A literal,
  `(1 + 2)`, a constexpr, `tl.cdiv` of constexprs, a `tl.static_range` index
  and arithmetic on it are Python integers and `h * 3` stays bf16. A
  Python float assigned to a variable is an fp32 tensor, so `r = 0.1; h * r`
  is fp32 while `h * 0.1` is bf16. A comparison, `tl.maximum`, `tl.minimum`
  and `tl.where` follow the same classification; `/` and `%` are fp32 for
  both narrow types (`tests/lean/NarrowBesideIntegerTensor.lean`).
