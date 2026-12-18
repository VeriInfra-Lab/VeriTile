"""Types that flow through control flow and mixed-type operands in Triton.

Compiles small kernels with Triton 3.7.1 for an NVIDIA target (no GPU is
used) and reports, for each case, whether the front end accepts it, the
dtype of the result (`tl.static_print`) and the floating instructions of the
PTX.

    python control_flow_precision.py > control_flow_precision.txt 2>/dev/null
"""
import contextlib
import io
import os
import re

# The front end, and with it tl.static_print, runs only on a cache miss.
os.environ["TRITON_ALWAYS_COMPILE"] = "1"

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

TARGET = GPUTarget("cuda", 90, 32)


@triton.jit
def static_range_precision(X, Y, CASE: tl.constexpr, N: tl.constexpr):
    a = tl.load(X)
    if CASE == "to fp64 in the body":
        for j in tl.static_range(N):
            a = a.to(tl.float64)
    elif CASE == "to fp64 then back to fp32":
        for j in tl.static_range(N):
            a = a.to(tl.float64)
            a = a.to(tl.float32)
    elif CASE == "nested, inner to fp64":
        for i in tl.static_range(N):
            for j in tl.static_range(N):
                a = a.to(tl.float64)
    elif CASE == "fp64 to fp32 in the body":
        a = a.to(tl.float64)
        for j in tl.static_range(N):
            a = a.to(tl.float32)
    elif CASE == "to fp16 in the body":
        for j in tl.static_range(N):
            a = a.to(tl.float16)
    elif CASE == "accumulate in fp64":
        b = a.to(tl.float64)
        for j in tl.static_range(N):
            b = b + a
        a = b
    b = a + 1.0
    c = b - a
    tl.static_print(CASE, N, "a ->", a.dtype, "c ->", c.dtype)
    tl.store(Y, c)


@triton.jit
def runtime_precision(X, H, Y, n, CASE: tl.constexpr, K: tl.constexpr):
    a = tl.load(X)
    if CASE == "runtime if, to fp64":
        if tl.program_id(0) > 0:
            a = a.to(tl.float64)
    elif CASE == "runtime if, to fp64 then back":
        if tl.program_id(0) > 0:
            a = a.to(tl.float64)
            a = a.to(tl.float32)
    elif CASE == "runtime if/else, both fp16 loads":
        if tl.program_id(0) > 0:
            a = tl.load(H)
        else:
            a = tl.load(H + 1)
    elif CASE == "runtime if/else, both to fp64":
        if tl.program_id(0) > 0:
            a = a.to(tl.float64)
        else:
            a = a.to(tl.float64) + 1.0
    elif CASE == "constexpr if, to fp64":
        if K > 0:
            a = a.to(tl.float64)
    elif CASE == "range, to fp64":
        for j in range(0, n):
            a = a.to(tl.float64)
    elif CASE == "range, to fp64 then back":
        for j in range(0, n):
            a = a.to(tl.float64)
            a = a.to(tl.float32)
    elif CASE == "range, fp64 temporary":
        for j in range(0, n):
            t = a.to(tl.float64)
            a = (t * 2.0).to(tl.float32)
    elif CASE == "while, to fp64":
        j = 0
        while j < n:
            a = a.to(tl.float64)
            j += 1
    b = a + 1.0
    tl.static_print(CASE, "a ->", a.dtype, "b ->", b.dtype)
    tl.store(Y, b.to(tl.float32))


@triton.jit
def mixed_operands(H, F, I, Y, n, CASE: tl.constexpr, C: tl.constexpr):
    h = tl.load(H)
    f = tl.load(F)
    r = h
    if CASE == "static_range: h * j":
        for j in tl.static_range(2):
            r = h * j
    elif CASE == "static_range: h * (j + 1)":
        for j in tl.static_range(2):
            r = h * (j + 1)
    elif CASE == "h * n (int32 argument)":
        r = h * n
    elif CASE == "h * tl.cdiv(C, 2)":
        r = h * tl.cdiv(C, 2)
    elif CASE == "h * (C + 1)":
        r = h * (C + 1)
    elif CASE == "i = tl.load(I); h * (i + 1)":
        i = tl.load(I)
        r = h * (i + 1)
    elif CASE == "h * tl.load(I).to(tl.int64)":
        r = h * tl.load(I).to(tl.int64)
    elif CASE == "a = 3; f % a":
        a = 3
        r = f % a
    elif CASE == "f % tl.load(I)":
        r = f % tl.load(I)
    elif CASE == "a = 3; h * a":
        a = 3
        r = h * a
    elif CASE == "a = 3; h * (a)":
        a = 3
        r = h * (a)
    elif CASE == "a = 3; (a) * h":
        a = 3
        r = (a) * h
    elif CASE == "h * tl.load(I)":
        r = h * tl.load(I)
    elif CASE == "tl.load(I) * h":
        r = tl.load(I) * h
    elif CASE == "h * (tl.load(I))":
        r = h * (tl.load(I))
    elif CASE == "h * tl.program_id(0)":
        r = h * tl.program_id(0)
    elif CASE == "i = tl.load(I); h + i":
        i = tl.load(I)
        r = h + i
    elif CASE == "i = tl.load(I); h - i":
        i = tl.load(I)
        r = h - i
    elif CASE == "i = tl.load(I); i - h":
        i = tl.load(I)
        r = i - h
    elif CASE == "a = 3; f * a":
        a = 3
        r = f * a
    elif CASE == "f * tl.load(I)":
        r = f * tl.load(I)
    elif CASE == "h * 3":
        r = h * 3
    elif CASE == "h * (3)":
        r = h * (3)
    elif CASE == "h * (1 + 2)":
        r = h * (1 + 2)
    elif CASE == "h * 0.1":
        r = h * 0.1
    elif CASE == "r = 0.1; h * r":
        s = 0.1
        r = h * s
    elif CASE == "h * C":
        r = h * C
    elif CASE == "h * (C)":
        r = h * (C)
    elif CASE == "a = 3; h < a":
        a = 3
        r = h < a
    elif CASE == "h < tl.load(I)":
        r = h < tl.load(I)
    elif CASE == "h < 3":
        r = h < 3
    elif CASE == "a = 3; tl.maximum(h, a)":
        a = 3
        r = tl.maximum(h, a)
    elif CASE == "tl.minimum(tl.load(I), h)":
        r = tl.minimum(tl.load(I), h)
    elif CASE == "a = 3; tl.where(h < h, h, a)":
        a = 3
        r = tl.where(h < h, h, a)
    elif CASE == "tl.where(h < h, tl.load(I), h)":
        r = tl.where(h < h, tl.load(I), h)
    elif CASE == "tl.where(h < h, h, 3)":
        r = tl.where(h < h, h, 3)
    elif CASE == "a = 3; f < a":
        a = 3
        r = f < a
    elif CASE == "a = 3; tl.maximum(f, a)":
        a = 3
        r = tl.maximum(f, a)
    elif CASE == "a = 3; tl.where(f < f, f, a)":
        a = 3
        r = tl.where(f < f, f, a)
    elif CASE == "a = 3; h / a":
        a = 3
        r = h / a
    elif CASE == "a = 3; f / a":
        a = 3
        r = f / a
    elif CASE == "i = tl.load(I); h < i":
        i = tl.load(I)
        r = h < i
    elif CASE == "a = 3; h % a":
        a = 3
        r = h % a
    tl.static_print(CASE, "->", r.dtype)
    tl.store(Y, r.to(tl.float32))


def float_instructions(ptx):
    kept = []
    for line in ptx.splitlines():
        word = line.strip().split("\t")[0].split(" ")[0]
        if re.match(r"(cvt|add|sub|mul|fma|setp|ld\.global|st\.global)\.", word):
            if word not in kept:
                kept.append(word)
    return kept


def run(fn, constexprs, signature):
    """Compile; return (accepted, printed text, PTX or error)."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            ptx = compile(ASTSource(fn=fn, constexprs=constexprs, signature=signature),
                          target=TARGET).asm["ptx"]
        return True, out.getvalue().strip(), ptx
    except Exception as error:
        lines = [line for line in str(error).strip().splitlines() if line.strip()]
        message = lines[-1] if lines else type(error).__name__
        return False, out.getvalue().strip(), re.sub(r"\s+", " ", message)[:160]


def source_ops(fn, constexprs, signature):
    """The arithmetic of the IR Triton builds from the source, before any
    backend pass: each operation with its operand type."""
    from triton.compiler.compiler import make_backend
    from triton._C.libtriton import ir
    backend = make_backend(TARGET)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    with contextlib.redirect_stdout(io.StringIO()):
        text = str(ASTSource(fn=fn, constexprs=constexprs, signature=signature).make_ir(
            TARGET, options, backend.get_codegen_implementation(options),
            backend.get_module_map(), context))
    ops = []
    for line in text.splitlines():
        match = re.search(r"= arith\.(\w+) (?:\w+, )?[^:]*: (\w+)(?: to (\w+))?", line)
        if match and match.group(1) != "constant":
            ops.append(match.group(1) + " " + match.group(2) + (" to " + match.group(3) if match.group(3) else ""))
    return ops


def printed(text):
    """The tl.static_print line, without the case name."""
    return text.splitlines()[-1] if text else ""


def main():
    if triton.__version__ != "3.7.1":
        raise SystemExit(f"this evidence is pinned to triton 3.7.1; installed: {triton.__version__}")
    print(f"triton {triton.__version__}")

    print("\n== tl.static_range: a variable that changes precision in the body (X is *fp32)")
    for case in ("to fp64 in the body", "to fp64 then back to fp32", "nested, inner to fp64",
                 "fp64 to fp32 in the body", "to fp16 in the body", "accumulate in fp64"):
        for n in (0, 1, 2):
            ok, text, ptx = run(static_range_precision, {"CASE": case, "N": n},
                                {"X": "*fp32", "Y": "*fp32", "CASE": "constexpr", "N": "constexpr"})
            if ok:
                print(f"  {case}, N={n}: {printed(text)} | " + " ".join(float_instructions(ptx)))
            else:
                print(f"  {case}, N={n}: rejected: {ptx}")

    print("\n== runtime if, constexpr if, range and while (X is *fp32, H is *fp16)")
    for case in ("runtime if, to fp64", "runtime if, to fp64 then back",
                 "runtime if/else, both fp16 loads", "runtime if/else, both to fp64",
                 "constexpr if, to fp64", "range, to fp64", "range, to fp64 then back",
                 "range, fp64 temporary", "while, to fp64"):
        ok, text, ptx = run(runtime_precision, {"CASE": case, "K": 1},
                            {"X": "*fp32", "H": "*fp16", "Y": "*fp32", "n": "i32",
                             "CASE": "constexpr", "K": "constexpr"})
        if ok:
            print(f"  {case}: accepted: {printed(text)}")
        else:
            print(f"  {case}: rejected: {ptx}")

    print("\n== mixed operands (H is *bf16, F is *fp16, I is *i32, n is an i32 argument, C is constexpr 3)")
    # The cases are the branches of `mixed_operands`, in source order.
    source = open(__file__).read().split("def mixed_operands")[1].split("def float_instructions")[0]
    for case in re.findall(r'^\s*(?:el)?if CASE == "(.*)":$', source, re.M):
        ok, text, ptx = run(mixed_operands, {"CASE": case, "C": 3},
                            {"H": "*bf16", "F": "*fp16", "I": "*i32", "Y": "*fp32", "n": "i32",
                             "CASE": "constexpr", "C": "constexpr"})
        if ok:
            ops = source_ops(mixed_operands, {"CASE": case, "C": 3},
                             {"H": "*bf16", "F": "*fp16", "I": "*i32", "Y": "*fp32", "n": "i32",
                              "CASE": "constexpr", "C": "constexpr"})
            print(f"  {case}: {printed(text).split('->')[-1].strip()} | source IR: " + "; ".join(ops))
        else:
            print(f"  {case}: rejected: {ptx}")


if __name__ == "__main__":
    main()
