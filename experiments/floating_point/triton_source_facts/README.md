# Triton source-language facts

`probe.py` compiles small kernels with Triton 3.7.1 for an NVIDIA target and
records facts that the VeriTile source language follows. No kernel is run
and no GPU is used. `report.txt` is its output.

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
