# Lowering of bf16 and fp16 operations

`FP.Structural` defines an operation on two bf16 or fp16 values as: widen both
operands to fp32, apply the fp32 operation, narrow the result
(`narrowBinary`, `narrowFP32Binary`, `narrowCompare`, `floatMaximum`,
`floatMinimum`). bf16 and fp16 addition, subtraction and multiplication
(`narrowFP32Binary`) carry the explicit fp32 precision on the widening casts
and the operation, as the widened spelling below does. This directory records
the evidence for those definitions.

`compare_ptx.py` compiles two kernels per operation and compares the PTX:

- native: `out = a op b` with `a`, `b` loaded in the narrow type `T`;
- widened: `out = (a.to(float32) op b.to(float32)).to(T)`.

`report.txt` is its output for Triton 3.7.1. For bf16 and fp16, on sm90, sm80
and sm75, both spellings emit identical instructions for addition,
subtraction, multiplication, `tl.maximum`, `tl.minimum`, `<`, `<=` and `==`.
A three-operation chain (`a*b`, `+c`, `-a`) also matches, with FP fusion on
and off.

```sh
pip install triton==3.7.1
python compare_ptx.py > report.txt     # exits 1 if any pair differs
```

## What else the report records

- **Result types.** `x / y` and `x / 2.0` on a narrow `x` have type fp32: the
  operands are widened, divided with `div.full.f32` (the approximate fp32
  division, not `tl.div_rn`), and nothing narrows the quotient. `x * 2.0` and
  `x + 0.000001` keep the type of `x`. bf16 with fp16 gives fp16. A narrow
  value with an fp32 value gives fp32. The source language assigns the same
  types.
- **Type of `tl.maximum` and `tl.minimum`.** The PTX comparison stores each
  result at the operand type, so it does not show the result type. Triton
  gives the maximum or minimum of two bf16 values the type fp32 (fp16 stays
  fp16), and of any narrow value and a Python float the type fp32. Those
  types are recorded in `../triton_source_facts/report.txt`.
- **Negation.** `-x` emits `0 - x` at bf16, fp16 and fp32: a subtraction
  from the positive zero of that type. The negation of `+0` is therefore
  `+0`. `FP.Structural.floatNegate` is defined the same way.
- **Math intrinsics.** Triton rejects a bf16 or fp16 operand of `tl.exp`,
  `tl.exp2`, `tl.log`, `tl.log2`, `tl.sin`, `tl.cos`, `tl.sqrt`, `tl.rsqrt`,
  `tl.sigmoid`, `tl.erf`, `tl.div_rn` and of the `libdevice` functions; it
  accepts all of them at fp32. It accepts narrow operands of `tl.abs`,
  `tl.fma`, negation and reductions. The source language rejects and accepts
  the same operands (`tests/lean/NarrowMathOperandReject.lean`).
- **FP fusion.** With fusion on (the Triton default), `a*b + c` emits one
  `fma`: the product is not narrowed before the addition. The definitions
  model each operation separately, which is what Triton emits with
  `enable_fp_fusion=False`. Fusion is the subject of the `FMA-CONTRACT` rule.

## Scope

- The comparison is of emitted code. No kernel was executed on a GPU.
- Only Triton 3.7.1 was compiled. Other versions need their own report.
- Only bf16 and fp16 are covered. The fp8 types were not compared.
- Reductions are not covered. `tl.sum` over a narrow tile accumulates in the
  narrow type and emits different code from a sum of the widened tile.
