"""Compare the PTX that Triton emits for bf16 and fp16 operations written two ways.

native:   out = a op b                       with a, b loaded in the narrow type T
widened:  out = (a.to(float32) op b.to(float32)).to(T)

for addition, subtraction, multiplication, maximum, minimum, `<`, `<=` and `==`. Also
report the result type Triton assigns to mixed and literal operands, and the
unary functions it rejects on narrow inputs. Compilation needs no GPU:

    python compare_ptx.py > report.txt

The script exits 1 if any native/widened pair differs.
"""
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

TYPES = ("bf16", "fp16")
OPS = ("add", "sub", "mul", "max", "min", "lt", "le", "eq")
TARGETS = (90, 80, 75)
UNARY = ("exp", "log", "sqrt", "rsqrt")
ADDRESSING = ("%tid", "cvta", "shl.", "mul.wide", "add.s64", "and.b32", "ld.global",
              "st.global", "mov.pred", "ld.param", "shr.", "cvt.u64", "cvt.s64", "or.b32")


@triton.jit
def single(A, B, O, N: tl.constexpr, OP: tl.constexpr, WIDE: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(A + i)
    b = tl.load(B + i)
    T = a.dtype
    if WIDE:
        a = a.to(tl.float32)
        b = b.to(tl.float32)
    if OP == "add":
        out = a + b
    elif OP == "sub":
        out = a - b
    elif OP == "mul":
        out = a * b
    elif OP == "max":
        out = tl.maximum(a, b)
    elif OP == "min":
        out = tl.minimum(a, b)
    elif OP == "lt":
        out = tl.where(a < b, a, b)
    elif OP == "le":
        out = tl.where(a <= b, a, b)
    else:
        out = tl.where(a == b, a, b)
    if WIDE:
        out = out.to(T)
    tl.store(O + i, out)


@triton.jit
def chain(A, B, C, O, N: tl.constexpr, WIDE: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(A + i)
    b = tl.load(B + i)
    c = tl.load(C + i)
    T = a.dtype
    if WIDE:
        p = (a.to(tl.float32) * b.to(tl.float32)).to(T)
        s = (p.to(tl.float32) + c.to(tl.float32)).to(T)
        out = (s.to(tl.float32) - a.to(tl.float32)).to(T)
    else:
        p = a * b
        s = p + c
        out = s - a
    tl.store(O + i, out)


@triton.jit
def typing(A, H, O, N: tl.constexpr, CASE: tl.constexpr):
    i = tl.arange(0, N)
    x = tl.load(A + i)
    h = tl.load(H + i)
    if CASE == "x / x":
        y = x / x
    elif CASE == "x / 2.0":
        y = x / 2.0
    elif CASE == "x * 2.0":
        y = x * 2.0
    elif CASE == "x + 0.000001":
        y = x + 0.000001
    elif CASE == "x + other narrow type":
        y = x + h
    elif CASE == "x * x.to(float32)":
        y = x * x.to(tl.float32)
    else:
        y = -x
    tl.static_print(CASE, "->", y.dtype)
    tl.store(O + i, y.to(tl.float32))


@triton.jit
def unary(A, O, N: tl.constexpr, OP: tl.constexpr):
    i = tl.arange(0, N)
    x = tl.load(A + i)
    if OP == "exp":
        y = tl.exp(x)
    elif OP == "log":
        y = tl.log(x)
    elif OP == "sqrt":
        y = tl.sqrt(x)
    else:
        y = tl.rsqrt(x)
    tl.store(O + i, y.to(tl.float32))


def instructions(ptx):
    """Arithmetic, comparison and conversion instructions, register names erased."""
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


def build(fn, constexprs, pointers, capability=90, fusion=False):
    signature = dict(pointers)
    signature.update({name: "constexpr" for name in constexprs})
    source = ASTSource(fn=fn, constexprs=constexprs, signature=signature)
    return compile(source, target=GPUTarget("cuda", capability, 32),
                   options={"enable_fp_fusion": fusion})


def report(label, native, widened):
    print(f"{label}: identical={native == widened}")
    print("  native : " + " | ".join(native))
    if native != widened:
        print("  widened: " + " | ".join(widened))
    return native == widened


def main():
    print(f"triton {triton.__version__}")
    same = True
    print("\n== native and widened spellings")
    for capability in TARGETS:
        for dtype in TYPES:
            pointers = {name: f"*{dtype}" for name in "ABO"}
            for op in OPS:
                pair = [instructions(build(single, {"N": 8, "OP": op, "WIDE": wide}, pointers,
                                           capability).asm["ptx"]) for wide in (0, 1)]
                same &= report(f"sm{capability} {dtype} {op}", *pair)
            pointers["C"] = f"*{dtype}"
            for fusion in (True, False):
                pair = [instructions(build(chain, {"N": 8, "WIDE": wide}, pointers, capability,
                                           fusion).asm["ptx"]) for wide in (0, 1)]
                same &= report(f"sm{capability} {dtype} mul-add-sub fusion={fusion}", *pair)

    print("\n== result types (printed by tl.static_print during compilation)")
    for dtype, other in (("bf16", "fp16"), ("fp16", "bf16")):
        print(f"x : {dtype}, other narrow type : {other}")
        for case in ("x / x", "x / 2.0", "x * 2.0", "x + 0.000001", "x + other narrow type",
                     "x * x.to(float32)", "-x"):
            build(typing, {"N": 8, "CASE": case}, {"A": f"*{dtype}", "H": f"*{other}", "O": "*fp32"})

    print("\n== division and negation, sm90")
    for dtype in TYPES:
        for case in ("x / x", "-x"):
            ptx = build(typing, {"N": 8, "CASE": case},
                        {"A": f"*{dtype}", "H": f"*{dtype}", "O": "*fp32"}).asm["ptx"]
            print(f"{dtype} {case}: " + " | ".join(instructions(ptx)))

    print("\n== unary functions on narrow inputs")
    for dtype in TYPES:
        for op in UNARY:
            try:
                build(unary, {"N": 8, "OP": op}, {"A": f"*{dtype}", "O": "*fp32"})
                print(f"tl.{op}({dtype}): accepted")
            except Exception as error:
                print(f"tl.{op}({dtype}): rejected: {str(error).strip().splitlines()[-1]}")

    print(f"\nall native/widened pairs identical: {same}")
    raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
