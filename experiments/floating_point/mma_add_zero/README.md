# MMA-ADD-ZERO — evidence for the tensor-core zero rule

Rule row `MMA-ADD-ZERO` in `VeriTile/Triton/Float/Rounded/KernelPair.lean`; Lean
property `MmaAddZero` in `VeriTile/Triton/Float/Rounded/Core.lean`:

- **idempotence:** `round mma x = fin y → round mma y = fin y`. A tensor-core
  step returns a value it then leaves unchanged; in particular, adding a zero
  product to its output changes nothing.
- **zero:** `round mma 0 = fin 0`.

Like the other rows, this rests on a bias/variance experiment, not on bit
exactness. The receipt shows 0 bit differences, which is stronger than the
gates require, but the rule is admitted through the gates.

## Files

- `mma_add_zero.py` — the experiment (Triton kernels plus gates).
- `receipt.json` — the run recorded below; `source_sha256` is the hash of the script that produced it.
- `export_receipt.py` — writes `VeriTile/Triton/Float/Rounded/MmaAddZeroReceipt.lean` (key, description and configuration) from the receipt.

## Relations tested (per 32×32 output tile, K = 32)

1. `acc` vs `tl.dot(a, z, acc)`: an arbitrary fp32 accumulator plus one dot of zero products.
2. `acc = tl.dot(a, b)` vs `tl.dot(a2, z, acc)`: a tensor-core output plus a dot of zero products.
3. `tl.dot(a, b)` over K = 32 vs `tl.dot([a|0], [b;0])` over K = 64: zero padding.

The zero operands are loaded from memory at run time, so the compiler cannot
fold them away.

## Gates

These use the same thresholds as the published two-gates profile.

- **Bias:** take one observation per tile, the mean signed fp32-ULP difference (candidate − reference). Accept if |mean| + 5·SE ≤ 0.05 ULP.
- **Peak:** max |candidate − oracle| ≤ 10 × max |reference − oracle|. The oracle uses FP64 products and an FP64 sum.

## Run (2026-12-05)

This run used Triton 3.8.0. The release VeriTile follows is 3.7.1
(`../triton-reference.txt`); the experiment has not been repeated on it, nor
under the reference compiler configuration.

- Hardware and software: NVIDIA GeForce RTX 4090 (sm_89), Triton 3.8.0, torch 2.14.1+cu132, CUDA 13.2.
- Scale: 2^26 tiles per configuration, which is 6.87e10 lanes per relation.
- Seed and runtime: seed 20261205, 419 s in total.
- Distribution: operands are Normal(1,1), cast to the input format. The accumulator is 32·Normal(1,1).

| input format | relation | bias stat | peak ratio | bit differences |
|---|---|---|---|---|
| fp32, tf32 | acc + zero dot | 0 | 0 | 0 |
| fp32, tf32 | mma output + zero dot | 0 | 1 | 0 |
| fp32, tf32 | K padding 32→64 | 0 | 1 | 0 |
| fp32, ieee* | acc + zero dot | 0 | 0 | 0 |
| fp32, ieee* | mma output + zero dot | 0 | 1 | 0 |
| fp32, ieee* | K padding 32→64 | 0 | 1 | 0 |
| bf16 | all three | 0 | ≤ 1 | 0 |
| fp16 | all three | 0 | ≤ 1 | 0 |

Decision: **ACCEPT** (all 12 gates pass).

In relation 1 the peak ratio is 0 because the reference *is* the oracle, and
the candidate matched it exactly.

\* **Caveat:** in the `fp32_ieee` configuration only relation 1 uses
`input_precision="ieee"`. Relations 2 and 3 run on Triton's default, which is
tf32 for fp32 inputs, so they repeat the tf32 row. IEEE-precision dots were
therefore exercised only for the accumulator-plus-zero relation.

## Special values (outside the model, recorded for completeness)

The checks used fp32-tf32 and bf16, with the accumulator filled with each value.

- **`dot(0, 0)`:** gives `+0` in every lane, which supports the zero half of the rule.
- **`±max`, `±inf`, smallest subnormal:** unchanged bit for bit.
- **`-0` accumulator:** becomes `+0` (IEEE `-0 + +0 = +0`). Values in the model carry no zero sign, so this is not a counterexample.
- **NaN accumulator:** stays NaN but its payload changes. The model has a single NaN.
