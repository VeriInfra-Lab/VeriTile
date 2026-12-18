"""MMA-ADD-ZERO two-gates experiment.

Relation (per 32x32 output tile, K = 32):
  P (reference): acc                       -- the accumulator, stored unchanged
  Q (candidate): tl.dot(a, z, acc)         -- one more tensor-core accumulation of zero products
and, for zero padding:
  P: tl.dot(a, b)            over K = 32
  Q: tl.dot([a|0], [b;0])    over K = 64, the extra lanes loaded from memory as zeros
The zero operands are runtime memory, so the compiler cannot fold them.

Gates (same thresholds as the published two-gates profile):
  bias: one observation per whole tile = mean signed output-ULP difference Q-P;
        accept if |mean| + 5*SE <= 0.05 ULP
  peak: max |Q - oracle| <= 10 * max |P - oracle|   (oracle: FP64 products, FP64 sum)
Bitwise differences and special-value diagnostics are reported separately. The
special-value check compares values (NaN with NaN); a zero-sign change (-0 + 0 = +0
in IEEE) is counted separately, as the rounded model's values carry no zero sign.
"""
import json, math, sys, time, hashlib
import torch, triton, triton.language as tl

DEV = "cuda"
T = 32


@triton.jit
def acc_zero_kernel(A, Z, C, P, Q, DTYPE_IN: tl.constexpr, PREC: tl.constexpr):
    g = tl.program_id(0)
    r = tl.arange(0, 32)
    off = g * 1024 + r[:, None] * 32 + r[None, :]
    a = tl.load(A + off)
    z = tl.load(Z + off)
    acc = tl.load(C + off)
    tl.store(P + off, acc)
    if PREC == 0:
        q = tl.dot(a, z, acc, input_precision="tf32")
    elif PREC == 1:
        q = tl.dot(a, z, acc, input_precision="ieee")
    else:
        q = tl.dot(a, z, acc)
    tl.store(Q + off, q)


@triton.jit
def mma_then_zero_kernel(A, B, A2, Z, P, Q, PREC: tl.constexpr):
    """acc is itself a tensor-core output; then add one dot of zero products."""
    g = tl.program_id(0)
    r = tl.arange(0, 32)
    off = g * 1024 + r[:, None] * 32 + r[None, :]
    a = tl.load(A + off)
    b = tl.load(B + off)
    a2 = tl.load(A2 + off)
    z = tl.load(Z + off)
    if PREC == 0:
        acc = tl.dot(a, b, input_precision="tf32")
        q = tl.dot(a2, z, acc, input_precision="tf32")
    else:
        acc = tl.dot(a, b)
        q = tl.dot(a2, z, acc)
    tl.store(P + off, acc)
    tl.store(Q + off, q)


@triton.jit
def pad_kernel(A, B, AP, BP, P, Q, PREC: tl.constexpr):
    g = tl.program_id(0)
    r = tl.arange(0, 32)
    k64 = tl.arange(0, 64)
    a = tl.load(A + g * 1024 + r[:, None] * 32 + r[None, :])
    b = tl.load(B + g * 1024 + r[:, None] * 32 + r[None, :])
    ap = tl.load(AP + g * 2048 + r[:, None] * 64 + k64[None, :])
    bp = tl.load(BP + g * 2048 + k64[:, None] * 32 + r[None, :])
    if PREC == 0:
        p = tl.dot(a, b, input_precision="tf32")
        q = tl.dot(ap, bp, input_precision="tf32")
    else:
        p = tl.dot(a, b)
        q = tl.dot(ap, bp)
    off = g * 1024 + r[:, None] * 32 + r[None, :]
    tl.store(P + off, p)
    tl.store(Q + off, q)


def ulp32(x):
    """FP32 ULP spacing at |x| (subnormal spacing near zero)."""
    ax = x.abs().clamp(min=2.0 ** -126)
    e = torch.floor(torch.log2(ax))
    return torch.pow(2.0, e - 23).to(torch.float64)


class Gate:
    def __init__(self):
        self.n = 0; self.s = 0.0; self.s2 = 0.0
        self.peak_p = 0.0; self.peak_q = 0.0; self.bits = 0; self.lanes = 0

    def add(self, p, q, oracle):
        p64, q64 = p.double(), q.double()
        d = ((q64 - p64) / ulp32(p)).reshape(-1, 1024).mean(dim=1)  # one observation per tile
        self.n += d.numel(); self.s += d.sum().item(); self.s2 += (d * d).sum().item()
        if oracle is not None:
            self.peak_p = max(self.peak_p, (p64 - oracle).abs().max().item())
            self.peak_q = max(self.peak_q, (q64 - oracle).abs().max().item())
        self.bits += (p.view(torch.int32) != q.view(torch.int32)).sum().item()
        self.lanes += p.numel()

    def result(self):
        mean = self.s / self.n
        var = max(self.s2 / self.n - mean * mean, 0.0)
        se = math.sqrt(var / self.n)
        bias = abs(mean) + 5 * se
        ratio = (self.peak_q / self.peak_p) if self.peak_p > 0 else (0.0 if self.peak_q == 0 else math.inf)
        return dict(tiles=self.n, lanes=self.lanes, bias_mean_ulp=mean, bias_se=se,
                    bias_stat=bias, bias="PASS" if bias <= 0.05 else "FAIL",
                    peak_ref=self.peak_p, peak_cand=self.peak_q, peak_ratio=ratio,
                    vars="PASS" if ratio <= 10 else "FAIL", bit_differences=self.bits)


def normal(g, shape, dtype):
    return torch.randn(shape, generator=g, device=DEV, dtype=torch.float64).add_(1.0).to(dtype)


def run(tiles_total, chunk, seed):
    out = {}
    configs = [("fp32_tf32", torch.float32, 0), ("fp32_ieee", torch.float32, 1),
               ("bf16", torch.bfloat16, 2), ("fp16", torch.float16, 2)]
    for name, dt, prec in configs:
        g = torch.Generator(device=DEV); g.manual_seed(seed)
        gate_acc, gate_chain, gate_pad = Gate(), Gate(), Gate()
        done = 0
        while done < tiles_total:
            n = min(chunk, tiles_total - done)
            a = normal(g, (n, 32, 32), dt)
            b = normal(g, (n, 32, 32), dt)
            a2 = normal(g, (n, 32, 32), dt)
            z = torch.zeros((n, 32, 32), device=DEV, dtype=dt)
            acc = normal(g, (n, 32, 32), torch.float32) * 32
            P = torch.empty((n, 32, 32), device=DEV, dtype=torch.float32); Q = torch.empty_like(P)
            # 1. arbitrary fp32 accumulator plus one dot of zero products
            acc_zero_kernel[(n,)](a, z, acc, P, Q, DTYPE_IN=0, PREC=prec)
            gate_acc.add(P, Q, acc.double())
            # 2. accumulator produced by a tensor-core dot, then zero products
            mma_then_zero_kernel[(n,)](a, b, a2, z, P, Q, PREC=0 if prec == 0 else 2)
            oracle = torch.matmul(a.double(), b.double())
            gate_chain.add(P, Q, oracle)
            # 3. zero padding K = 32 -> 64
            ap = torch.cat([a, torch.zeros_like(a)], dim=2).contiguous()
            bp = torch.cat([b, torch.zeros_like(b)], dim=1).contiguous()
            pad_kernel[(n,)](a, b, ap, bp, P, Q, PREC=0 if prec == 0 else 2)
            gate_pad.add(P, Q, oracle)
            done += n
        out[name] = {"acc_plus_zero_dot": gate_acc.result(),
                     "mma_output_plus_zero_dot": gate_chain.result(),
                     "zero_padding_k32_to_k64": gate_pad.result()}
        print(name, json.dumps(out[name], indent=1), flush=True)
    return out


def specials():
    """mma(0) = 0 and special accumulator values, fp32 tf32 and bf16."""
    vals = [0.0, -0.0, math.inf, -math.inf, math.nan, torch.finfo(torch.float32).max, -torch.finfo(torch.float32).max, 1.401298464324817e-45]
    res = []
    for name, dt, prec in [("fp32_tf32", torch.float32, 0), ("bf16", torch.bfloat16, 2)]:
        for v in vals:
            a = torch.randn((1, 32, 32), device=DEV).to(dt); z = torch.zeros_like(a)
            acc = torch.full((1, 32, 32), v, device=DEV, dtype=torch.float32)
            P = torch.empty_like(acc); Q = torch.empty_like(acc)
            acc_zero_kernel[(1,)](a, z, acc, P, Q, DTYPE_IN=0, PREC=prec)
            same = bool(((P == Q) | (P.isnan() & Q.isnan())).all())
            sign = int(((P == 0) & (Q == 0) & (P.view(torch.int32) != Q.view(torch.int32))).sum())
            res.append({"format": name, "acc": repr(v), "value_equal_or_both_nan": same,
                        "bit_differences": int((P.view(torch.int32) != Q.view(torch.int32)).sum()),
                        "zero_sign_differences": sign})
        # mma(0) = 0: all-zero operands and zero accumulator
        a = torch.zeros((1, 32, 32), device=DEV, dtype=dt); b = torch.zeros_like(a)
        P = torch.empty((1, 32, 32), device=DEV); Q = torch.empty_like(P)
        pad_kernel[(1,)](a, b, torch.zeros((1, 32, 64), device=DEV, dtype=dt),
                         torch.zeros((1, 64, 32), device=DEV, dtype=dt), P, Q, PREC=prec if prec == 0 else 2)
        res.append({"format": name, "case": "dot(0, 0) == +0", "all_zero": bool((P == 0).all() and (Q == 0).all()),
                    "positive_zero": bool((P.view(torch.int32) == 0).all() and (Q.view(torch.int32) == 0).all())})
    return res


if __name__ == "__main__":
    tiles = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 20
    chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 15
    seed = 20261205
    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    report = {
        "rule": "MMA-ADD-ZERO",
        "backend": {"device": props.name, "capability": list(torch.cuda.get_device_capability()),
                    "torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda},
        "profile": {"tile": [32, 32, 32], "tiles_per_config": tiles, "seed": seed,
                    "distribution": "independent Normal(1,1) operands cast to the input format; "
                                    "fp32 accumulator 32*Normal(1,1)",
                    "gates": {"bias_tolerance_ulp": 0.05, "bias_se_multiplier": 5.0, "peak_ratio_limit": 10.0},
                    "observation": "one whole 32x32 tile; mean signed fp32-ULP shift; max abs FP64-oracle error"},
        "source_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
    }
    report["results"] = run(tiles, chunk, seed)
    report["special"] = specials()
    report["seconds"] = round(time.time() - t0, 1)
    ok = all(v["bias"] == "PASS" and v["vars"] == "PASS"
             for cfg in report["results"].values() for v in cfg.values())
    ok = ok and all(s.get("value_equal_or_both_nan", True) and s.get("positive_zero", True) for s in report["special"])
    report["decision"] = "ACCEPT" if ok else "REJECT"
    json.dump(report, open("mma_add_zero_receipt.json", "w"), indent=1)
    print("decision:", report["decision"], "seconds:", report["seconds"])
