# Differential test against Triton on a GPU

Runs the same kernels through Triton 3.7.1 on a GPU and through the DSL, and
compares every buffer afterwards.

## What is compared

- `cases.py`: 271 kernel forms, each with 23 Python integers around the
  limits of the integer types. `gen.py` writes each one as Triton source and
  as DSL source, followed by a store of its result.
- `gen2.py`: 221 further kernels: block pointers, the atomics, tuple variables, loops that
  count down, shifts, divisions, conversions, reductions and stores.
- `inputs.py`: three input sets (ordinary values, the least and greatest
  value of each type, small positive values). A kernel that writes its
  inputs runs as one program; the others run as four.

The DSL side is not run by Lean: the model's execution functions are not
computable. `dump_prelude.lean` prints the expansion of each kernel, with the
derived operations unfolded, and `mirror.py` evaluates that tree. `mirror.py`
is a transcription of `evalOpR` and `stepStmtR` in the wrapping integer mode
(`VeriTile/Triton/Float/EvalOpR.lean`, `StepR.lean`). The comparison
therefore checks the expansion of each kernel exactly, and the meaning of
each operation as transcribed. Floats are evaluated as exact rationals, so a
float result agrees either exactly or up to rounding. A float converted to an
integer is evaluated by truncation, which `evalOpR` itself does not define.

## Running it

```sh
export WORK=/path/to/scratch
python3 gen.py first                       # kernels without the result store
for f in $WORK/first/*.lean; do lake env lean $f > ${f%.lean}.out 2>&1; done
python3 gen.py && python3 gen2.py          # kernels with the result store
for b in batch1 batch2; do
  for f in $WORK/$b/lean/*.lean; do
    lake env lean $f > $WORK/$b/out/$(basename $f .lean).log 2>&1
  done
  python3 driver.py plan $WORK/$b          # the model's result for each launch
done
```

On the GPU machine, with `triton==3.7.1` and PyTorch, copy `inputs.py`,
`gpu_run.py` and each batch's `kern.py` and `plan.json`:

```sh
python gpu_run.py plan.json gpu.jsonl 8
```

Copy `gpu.jsonl` back beside its `plan.json` and compare:

```sh
python3 driver.py compare $WORK/batch1
```

A launch is planned only when the model's addresses stay inside the test
buffers. A kernel whose pointer the model reads as inside and Triton reads as
outside stops the CUDA context, and the launches after it in the same worker
are reported as Triton errors.

## Result of 2026-12-25

Triton 3.7.1, RTX 4090, 9960 launches.

| | batch 1 | batch 2 |
| --- | --- | --- |
| same | 8628 | 605 |
| same up to float rounding | 136 | 9 |
| different | 0 | 4 |
| model has no value | 524 | 24 |
| model has no value, Triton stops | 30 | 0 |

- The 30 are accesses before the start of a tensor (`tl.load(X - 1)` with a
  large offset): the model gives them no value and the GPU stops the CUDA
  context. Whether such an access stops the context depends on what memory
  lies before the buffer: the run of 2026-12-24 stopped on 84 of them. A
  context that stops also fails the launches after it in the same worker;
  the 150 such launches were run again, each in its own process, and agree.
- The 4 are `-h` and `tl.abs(h)` for an int16 -32768 widened to int64: the
  model, Triton's LLVM IR and its PTX (`neg.s16`, `cvt.s64.s16`) give
  -32768; the optimizer of NVIDIA's assembler ptxas turns it into 32768.
  With `DISABLE_PTXAS_OPT=1` the GPU gives -32768 and the 4 agree.
- "No value" is an access before the start of a tensor, a shift by the width
  or more or by a negative count, a division by zero, the least value divided
  by -1 and a negative float converted to an unsigned type, all undefined in
  LLVM.
- Batch 2 includes pointer variables that step below their tensor and come
  back (`p = X - 1; tl.load(p + 1 + o)`, a masked read through `X - 2`,
  `p += 1`, `p -= 2`): the model and the GPU agree on all of them.
- Batch 2 includes 16 block-pointer kernels with signed positions: an
  advance to a negative offset and back, a negative offset from
  `tl.program_id`, a base below the tensor, a negative stride, a checked
  load that pads the lanes before the tensor and after it, and a checked
  store that skips the lanes before the tensor. The model and the GPU agree
  on all of them. The two that read before the tensor without a check have
  no value in the model; the GPU returns whatever memory is there.

`documents/TritonSubset.md` records these under "Unsupported or Not Yet
Faithfully Modeled".

The run found three expansions that differed from Triton (a Python integer of
2^31 or more in both branches of `tl.where`, as uint32 and as uint64, and
`tl.cdiv` on an unsigned tensor), two forms the DSL rejected though Triton
accepts them, and three results Triton defines that the model did not: a
negative difference of int32 indices, a sum, product, shift or `tl.cdiv` of
int32 indices that leaves int32 (98 launches, which now agree), and a float
converted to an integer. `tests/lean/GpuCheckedForms.lean`,
`tests/lean/NaturalSubtraction.lean` and
`tests/lean/SignedIndexArithmetic.lean` keep them.
