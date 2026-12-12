# Triton source-language facts

`probe.py` compiles small kernels with Triton 3.7.1 for an NVIDIA target and
records two facts that the VeriTile source language follows. No kernel is run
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

The division instruction Triton emits for fp32 is `div.full.f32`, an
approximate division. The abstract floating semantics leaves division
uninterpreted; the software fp32 backend rounds it correctly and makes no GPU
conformance claim.
