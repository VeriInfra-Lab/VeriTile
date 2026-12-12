# bf16 arithmetic lowering

`FP.Structural.bf16Binary` defines `a op b` on bf16 values as: widen both
operands to fp32, apply the fp32 operation, narrow the result to bf16. This
directory records the evidence for that definition.

`compare_ptx.py` compiles two kernels per operation and compares the PTX:

- native: `out = a op b` with `a`, `b` loaded as bf16;
- widened: `out = (a.to(float32) op b.to(float32)).to(bfloat16)`.

`report.txt` is its output for Triton 3.7.1, targets sm90, sm80 and sm75.
Addition, subtraction, multiplication and division emit identical arithmetic
and conversion instructions in both spellings on all three targets. A
three-operation chain (`a*b`, `+c`, `-a`) also matches, with FP fusion on
and off.

```sh
pip install triton==3.7.1
python compare_ptx.py > report.txt     # exits 1 if any pair differs
```

## Scope

- The comparison is of emitted code. No kernel was executed on a GPU.
- Only Triton 3.7.1 was compiled. Other versions need their own report.
- Only bf16 is covered. fp16 and the fp8 types were not compared.
- `tl.sum(..., dtype=tl.bfloat16)` and other reductions are not covered.

## What the report also shows

- Division `/` emits `div.full.f32`, the approximate fp32 division, between
  the two conversions. It is not `tl.div_rn`.
- With FP fusion on (the Triton default), `a*b + c` emits one `fma`: the
  product is not narrowed to bf16 before the addition. The definition models
  each operation separately, which is what Triton emits with
  `enable_fp_fusion=False`. Fusion is the subject of the `FMA-CONTRACT` rule.
