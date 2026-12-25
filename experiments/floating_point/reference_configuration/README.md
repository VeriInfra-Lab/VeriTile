# The reference compiler configuration

VeriTile reads a kernel's floating-point operations as Triton 3.7.1 compiles
them under the configuration in [`../triton-reference.txt`](../triton-reference.txt):

- `TRITON_DEFAULT_FP_FUSION=0`: no multiply-add fusion.
- `TRITON_F32_DEFAULT=ieee`: `tl.dot` on fp32 operands takes fp32 inputs, not TF32.
- `DISABLE_PTXAS_OPT=1`: ptxas assembles without optimization.
  With its optimizer on, ptxas turns `neg.s16` (or `abs.s16`) followed by
  `cvt.s64.s16` on -32768 into 32768; without it the result is -32768, the
  value of the PTX as written (seen on an RTX 4090, Triton 3.7.1).
- `TRITON_DEBUG=1`: device assertions are kept, so a signed overflow in
  `+`, `-` or `*` narrower than 64 bits stops the kernel instead of wrapping.

`probe.py` reads the configuration from that file, sets it before importing
Triton, compiles small kernels for an NVIDIA target and writes what the
compiler emitted to `report.txt`:

    python probe.py > report.txt

No GPU is used and nothing is executed. The report shows that every written
`+ - *` is one `.rn` instruction, that the LLVM IR carries no fast-math
flags, that `tl.dot` has no TF32 input precision, and that debug mode adds
the overflow assertions for int32 (none for int64) without changing a
floating-point instruction. It also shows what no
setting changes: `/` is `div.full.f32`, and `tl.sqrt`, `tl.rsqrt` and
`tl.exp` are approximate instructions.

`scripts/test_triton_reference_version.py` checks that the configuration,
this report and `documents/TritonSubset.md` agree.
