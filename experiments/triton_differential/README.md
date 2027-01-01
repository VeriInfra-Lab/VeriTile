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
buffers. When a loop would enter with step zero, the model records no value
and the planner skips the launch. An empty loop with the same step leaves
the launch in the plan. A kernel whose pointer the model reads as inside and
Triton reads as outside stops the CUDA context, and the launches after it in
the same worker are reported as Triton errors.

## Result of 2026-12-25

Triton 3.7.1, RTX 4090, 10284 launches, run under the reference
configuration's `DISABLE_PTXAS_OPT=1` (see `documents/TritonSubset.md`):

```sh
DISABLE_PTXAS_OPT=1 python gpu_run.py plan.json gpu.jsonl 8
```

| | batch 1 | batch 2 |
| --- | --- | --- |
| same | 8784 | 679 |
| same up to float rounding | 166 | 9 |
| one of the orders the model allows | 0 | 8 |
| different | 0 | 0 |
| model has no value | 563 | 24 |
| model has no value, Triton stops | 30 | 0 |
| rejected by Triton and by the DSL | 21 | 0 |

- The 30 are accesses before the start of a tensor (`tl.load(X - 1)` with a
  large offset): the model gives them no value and the GPU stops the CUDA
  context. Whether such an access stops the context depends on what memory
  lies before the buffer. A context that stops also fails the launches after
  it in the same worker; those launches were run again, each in its own
  process, and agree.
- With ptxas optimizing (Triton's default) 4 launches differ: `-h` and
  `tl.abs(h)` for an int16 -32768 widened to int64. The model, Triton's LLVM
  IR and its PTX (`neg.s16`, `cvt.s64.s16`) give -32768; the ptxas optimizer
  turns it into 32768. Everything else is the same under both settings.
- The mirror evaluates every operation the cases use, including `gather`,
  the Philox random functions, `tl.flip`, `tl.fma`, the indexed maximum, the
  float `tl.cumsum` and float division by zero (an infinity or NaN on both
  sides). It skips only a kernel whose address the model places outside the
  test buffers and a store of an undetermined lane.
- Batch 2 includes 8 counted `while` loops written as Python source
  (`with_triton_call`): counting up and down, each comparison, the counter
  on either side, a loop that never runs, a bound read from memory and a
  store in the body. The model and the GPU agree on all of them.
- Batch 2 includes 13 kernels in which the 4 programs of a grid work on the
  same cells with `tl.atomic_add`, `max`, `min`, `and`, `or`, `xor`, `xchg`
  and `cas`. The model's result is computed for every order of the
  programs. Where every order gives the same memory the GPU gives that
  memory. Where the orders differ (`tl.atomic_xchg`, `tl.atomic_cas` and the
  value `tl.atomic_add` returns) the GPU's memory is that of one of the
  orders.
- The 21 are `tl.randint(7, c)` with a Python integer `c`: Triton calls
  `offset.to(tl.uint32)` and rejects it, and so does the DSL.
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

The run of 2026-12-25 found two more: the DSL accepted a Python integer as
the offset of a random function, which Triton rejects, and rejected a written
number or an index value as an operand of `tl.atomic_cas`, which Triton
accepts when its own type is the pointer's element type. Both are fixed
(`tests/lean/RandomLibraryFunctions.lean`, `tests/lean/AtomicCasOperands.lean`).
