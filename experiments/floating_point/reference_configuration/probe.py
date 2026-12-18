"""What Triton emits under the reference compiler configuration.

The configuration is read from `../triton-reference.txt` and set in the
environment before Triton is imported. Kernels are compiled for an NVIDIA
target; no GPU is used and nothing is executed.

    python probe.py > report.txt
"""
import os
import pathlib
import re


def reference(prefix):
    path = pathlib.Path(__file__).resolve().parent.parent / "triton-reference.txt"
    return [line[len(prefix):].strip() for line in path.read_text().splitlines() if line.startswith(prefix)]


CONFIG = dict(entry.split("=", 1) for entry in reference("config:"))
os.environ["TRITON_ALWAYS_COMPILE"] = "1"
os.environ.update(CONFIG)

import triton
import triton.language as tl
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile
from triton.compiler.compiler import make_backend

CASES = ("a * b + c", "c - a * b", "a + b + c", "(a + b) - b", "a * 2.0", "tl.fma(a, b, c)",
         "a / b", "tl.div_rn(a, b)", "tl.sqrt(a)", "tl.sqrt_rn(a)", "tl.rsqrt(a)", "tl.exp(a)",
         "tl.log(a)", "tl.sum(a * b, axis=0)")


@triton.jit
def arithmetic(A, B, C, O, CASE: tl.constexpr):
    o = tl.arange(0, 16)
    a = tl.load(A + o)
    b = tl.load(B + o)
    c = tl.load(C + o)
    if CASE == "a * b + c":
        r = a * b + c
    elif CASE == "c - a * b":
        r = c - a * b
    elif CASE == "a + b + c":
        r = a + b + c
    elif CASE == "(a + b) - b":
        r = (a + b) - b
    elif CASE == "a * 2.0":
        r = a * 2.0
    elif CASE == "tl.fma(a, b, c)":
        r = tl.fma(a, b, c)
    elif CASE == "a / b":
        r = a / b
    elif CASE == "tl.div_rn(a, b)":
        r = tl.div_rn(a, b)
    elif CASE == "tl.sqrt(a)":
        r = tl.sqrt(a)
    elif CASE == "tl.sqrt_rn(a)":
        r = tl.sqrt_rn(a)
    elif CASE == "tl.rsqrt(a)":
        r = tl.rsqrt(a)
    elif CASE == "tl.exp(a)":
        r = tl.exp(a)
    elif CASE == "tl.log(a)":
        r = tl.log(a)
    elif CASE == "tl.sum(a * b, axis=0)":
        r = tl.sum(a * b, axis=0) + c
    tl.store(O + o, r)


@triton.jit
def integers(I, J, O):
    o = tl.arange(0, 16)
    i = tl.load(I + o)
    j = tl.load(J + o)
    tl.store(O + o, i * 3 + j - 7)


@triton.jit
def wide_integers(I, J, O):
    o = tl.arange(0, 16)
    i = tl.load(I + o)
    j = tl.load(J + o)
    tl.store(O + o, i * 3 + j - 7)


@triton.jit
def dot(A, B, O):
    o = tl.arange(0, 16)
    a = tl.load(A + o[:, None] * 16 + o[None, :])
    b = tl.load(B + o[:, None] * 16 + o[None, :])
    tl.store(O + o[:, None] * 16 + o[None, :], tl.dot(a, b))


FAST_MATH = r"(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)"


def main():
    pinned = reference("triton==")
    if [triton.__version__] != pinned:
        raise SystemExit(f"this evidence is pinned to triton {pinned}; installed: {triton.__version__}")
    print(f"triton {triton.__version__}")
    target = GPUTarget("cuda", 90, 32)
    # `TRITON_DEBUG` reaches a kernel through the launcher; a direct compile
    # passes the same value as the `debug` option.
    debug = {"debug": bool(knobs.runtime.debug)}
    options = make_backend(target).parse_options(dict(debug))

    print("\n== the reference configuration, as Triton reads it")
    for entry in sorted(CONFIG.items()):
        print("  %s=%s" % entry)
    print(f"  enable_fp_fusion option: {options.enable_fp_fusion}")
    print(f"  default fp32 dot input precision: {knobs.language.fp32_default}")
    print(f"  ptxas optimization disabled: {bool(knobs.nvidia.disable_ptxas_opt)}")
    print(f"  debug option: {options.debug}")

    print("\n== fp32 arithmetic: PTX instructions; LLVM fast-math flags")
    signature = {"A": "*fp32", "B": "*fp32", "C": "*fp32", "O": "*fp32", "CASE": "constexpr"}
    for case in CASES:
        result = compile(ASTSource(fn=arithmetic, constexprs={"CASE": case}, signature=signature), target=target,
                         options=dict(debug))
        instructions = [line.split()[0] for line in result.asm["ptx"].splitlines()
                        if re.match(r"\s+(fma|mul|add|sub|div|sqrt|rsqrt|ex2|lg2|rcp|neg)\.\S*f32", line)]
        flags = sorted(set(re.findall(rf"= (?:tail )?(?:call|f\w+) ((?:{FAST_MATH} )+)", result.asm["llir"])))
        print(f"  {case}: {' '.join(instructions)}; fast-math flags: {' '.join(flags) or 'none'}")

    print("\n== signed integer overflow: the device assertions Triton emits (TTIR)")
    for name, fn, element in (("int32 i * 3 + j - 7", integers, "i32"), ("int64 i * 3 + j - 7", wide_integers, "i64")):
        for mode in (True, False):
            result = compile(ASTSource(fn=fn, constexprs={},
                                       signature={"I": "*" + element, "J": "*" + element, "O": "*" + element}),
                             target=target, options={"debug": mode})
            messages = re.findall(r'tt\.assert[^"]*"([^"]*)"', result.asm["ttir"])
            print(f"  {name}, debug={mode}: {'; '.join(messages) or 'no assertion'}")

    print("\n== debug mode leaves the floating-point instructions unchanged")
    for case in ("a * b + c", "a / b", "tl.sum(a * b, axis=0)"):
        sequences = []
        for mode in (True, False):
            result = compile(ASTSource(fn=arithmetic, constexprs={"CASE": case}, signature=signature),
                             target=target, options={"debug": mode})
            sequences.append([line.split()[0] for line in result.asm["ptx"].splitlines()
                              if re.match(r"\s+(fma|mul|add|sub|div|sqrt|rsqrt|ex2|lg2|rcp|neg)\.\S*f32", line)])
        print(f"  {case}: {'same' if sequences[0] == sequences[1] else 'DIFFERENT'}")

    print("\n== tl.dot on fp32 operands with no input_precision argument (TTIR)")
    result = compile(ASTSource(fn=dot, constexprs={}, signature={"A": "*fp32", "B": "*fp32", "O": "*fp32"}),
                     target=target, options=dict(debug))
    for line in result.asm["ttir"].splitlines():
        if "tt.dot" in line:
            text = re.sub(r" loc\(.*", "", line.strip())
            print("  " + re.sub(r"%\w+", "%r", text))
            print("  TF32 input precision: " + ("yes" if "tf32" in text else "no"))

    print("\n== the machine code is produced by ptxas without optimization")
    print(f"  cubin produced: {'cubin' in result.asm}")


if __name__ == "__main__":
    main()
