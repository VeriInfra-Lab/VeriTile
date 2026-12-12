"""Facts about the Triton source language that the VeriTile DSL follows.

Compiles small kernels with the installed Triton for an NVIDIA target (no GPU
is used) and reports: the result type and PTX of `/` on integer operands, and
which math function names exist under `tl`, `tl.math` and `libdevice`.

    python probe.py > report.txt
"""
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile
from triton.language.extra import libdevice


@triton.jit
def divide(A, B, O, CASE: tl.constexpr):
    x = tl.load(A)
    y = tl.load(B)
    if CASE == "x / y":
        r = x / y
    elif CASE == "x / 2":
        r = x / 2
    elif CASE == "arange / 2":
        r = tl.arange(0, 4) / 2
    elif CASE == "x // y":
        r = x // y
    else:
        r = x % y
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, tl.sum(r.to(tl.float32) + tl.zeros([4], dtype=tl.float32), axis=0))


def instructions(ptx):
    kept = []
    for line in ptx.splitlines():
        line = line.strip()
        if any(key in line for key in ("div.", "rem.", "cvt.rn.f32")):
            kept.append(re.sub(r"%\w+", "%r", line))
    return kept


def main():
    print(f"triton {triton.__version__}")
    print("\n== `/`, `//` and `%` on integer operands (result type, then PTX)")
    for dtype in ("i32", "u32", "i64", "i8"):
        for case in ("x / y", "x / 2", "arange / 2", "x // y", "x % y"):
            ptx = compile(
                ASTSource(fn=divide, constexprs={"CASE": case},
                          signature={"A": f"*{dtype}", "B": f"*{dtype}", "O": "*fp32", "CASE": "constexpr"}),
                target=GPUTarget("cuda", 90, 32)).asm["ptx"]
            print(f"{dtype} {case}: " + " | ".join(instructions(ptx)))

    print("\n== math function names")
    for name in ("tanh", "tan", "atan", "cosh", "sinh", "exp", "log", "sqrt", "rsqrt", "sin", "cos", "erf"):
        print(f"{name}: tl={hasattr(tl, name)} tl.math={hasattr(tl.math, name)} "
              f"libdevice={hasattr(libdevice, name)}")


if __name__ == "__main__":
    main()
