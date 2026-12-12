"""Compare the PTX that Triton emits for bf16 arithmetic written two ways.

native:   out = a op b                       with a, b loaded as bf16
widened:  out = (a.to(float32) op b.to(float32)).to(bfloat16)

Compilation needs no GPU. Run with the Triton version under test:

    python compare_ptx.py > report.txt

The report lists, per target and operation, the arithmetic and conversion
instructions of both kernels and whether they are identical.
"""
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

OPS = ("add", "sub", "mul", "div")
TARGETS = (90, 80, 75)
ADDRESSING = ("%tid", "cvta", "shl.", "mul.wide", "add.s64", "and.b32", "setp", "ld.global",
              "st.global", "mov.pred", "ld.param", "shr.", "cvt.u64", "cvt.s64", "or.b32")


@triton.jit
def single(A, B, O, N: tl.constexpr, OP: tl.constexpr, WIDE: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(A + i)
    b = tl.load(B + i)
    if WIDE:
        a = a.to(tl.float32)
        b = b.to(tl.float32)
    if OP == 0:
        out = a + b
    elif OP == 1:
        out = a - b
    elif OP == 2:
        out = a * b
    else:
        out = a / b
    if WIDE:
        out = out.to(tl.bfloat16)
    tl.store(O + i, out)


@triton.jit
def chain(A, B, C, O, N: tl.constexpr, WIDE: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(A + i)
    b = tl.load(B + i)
    c = tl.load(C + i)
    if WIDE:
        p = (a.to(tl.float32) * b.to(tl.float32)).to(tl.bfloat16)
        s = (p.to(tl.float32) + c.to(tl.float32)).to(tl.bfloat16)
        out = (s.to(tl.float32) - a.to(tl.float32)).to(tl.bfloat16)
    else:
        p = a * b
        s = p + c
        out = s - a
    tl.store(O + i, out)


def instructions(ptx):
    """Arithmetic and conversion instructions, register names erased."""
    kept = []
    for line in ptx.splitlines():
        line = line.strip()
        if not line or line.startswith((".", "//", "{", "}", ")")) or line.endswith(":"):
            continue
        if line.split()[0] in ("ld.param.u64", "mov.u32", "mov.u16", "ret;", "mov.b32"):
            continue
        if any(token in line for token in ADDRESSING):
            continue
        kept.append(re.sub(r"\s+", " ", re.sub(r"%\w+", "%r", line)))
    return kept


def emitted(fn, constexprs, pointers, capability, fusion):
    signature = {name: "*bf16" for name in pointers}
    signature.update({name: "constexpr" for name in constexprs})
    source = ASTSource(fn=fn, constexprs=constexprs, signature=signature)
    compiled = compile(source, target=GPUTarget("cuda", capability, 32),
                       options={"enable_fp_fusion": fusion})
    return instructions(compiled.asm["ptx"])


def report(label, native, widened):
    print(f"{label}: identical={native == widened}")
    print("  native : " + " | ".join(native))
    if native != widened:
        print("  widened: " + " | ".join(widened))
    return native == widened


def main():
    print(f"triton {triton.__version__}")
    same = True
    for capability in TARGETS:
        for index, name in enumerate(OPS):
            pair = [emitted(single, {"N": 64, "OP": index, "WIDE": wide}, "ABO", capability, True)
                    for wide in (0, 1)]
            same &= report(f"sm{capability} {name}", *pair)
        for fusion in (True, False):
            pair = [emitted(chain, {"N": 64, "WIDE": wide}, "ABCO", capability, fusion)
                    for wide in (0, 1)]
            same &= report(f"sm{capability} mul-add-sub fusion={fusion}", *pair)
    print(f"all identical: {same}")
    raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
