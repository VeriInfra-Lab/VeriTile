"""Facts about the Triton source language that the VeriTile DSL follows.

Compiles small kernels with the installed Triton for an NVIDIA target (no GPU
is used) and reports: the result type and PTX of `/` on integer operands, the
result type of operations on bf16, fp16 and fp8 operands and whether they
compile, and which math function names exist under `tl`, `tl.math` and
`libdevice`.

    python probe.py > report.txt
"""
import pathlib
import contextlib
import io
import re

import os

# The front end, and with it tl.static_print, runs only on a cache miss.
os.environ["TRITON_ALWAYS_COMPILE"] = "1"

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile
from triton.compiler.compiler import make_backend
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


@triton.jit
def narrow(A, B, O, CASE: tl.constexpr):
    x = tl.load(A)
    y = tl.load(B)
    if CASE == "tl.maximum(x, 0.0)":
        r = tl.maximum(x, 0.0)
    elif CASE == "tl.maximum(0.0, x)":
        r = tl.maximum(0.0, x)
    elif CASE == "tl.maximum(x, 0)":
        r = tl.maximum(x, 0)
    elif CASE == "tl.minimum(x, 1.0)":
        r = tl.minimum(x, 1.0)
    elif CASE == "tl.clamp(x, 0.0, 1.0)":
        r = tl.clamp(x, 0.0, 1.0)
    elif CASE == "tl.maximum(x, y)":
        r = tl.maximum(x, y)
    elif CASE == "x + 1":
        r = x + 1
    elif CASE == "x * 0.1":
        r = x * 0.1
    elif CASE == "x + y":
        r = x + y
    elif CASE == "x * y":
        r = x * y
    elif CASE == "-x":
        r = -x
    elif CASE == "x < y":
        r = x < y
    elif CASE == "x > 0.5":
        r = x > 0.5
    elif CASE == "tl.abs(x)":
        r = tl.abs(x)
    elif CASE == "x.to(tl.float16) * y.to(tl.float16)":
        r = x.to(tl.float16) * y.to(tl.float16)
    else:
        r = tl.sum(x + tl.zeros([4], dtype=x.dtype), axis=0)
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, r.to(tl.float32))


@triton.jit
def mixed(A, B, O, CASE: tl.constexpr):
    x = tl.load(A)
    y = tl.load(B)
    if CASE == "tl.maximum(x, y)":
        r = tl.maximum(x, y)
    elif CASE == "tl.minimum(x, y)":
        r = tl.minimum(x, y)
    elif CASE == "x + y":
        r = x + y
    elif CASE == "tl.where(x < x, x, y)":
        r = tl.where(x < x, x, y)
    elif CASE == "x * 1.5":
        r = x * 1.5
    else:
        r = tl.where(x < x, x, 1.5)
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, r.to(tl.float32))


@triton.jit
def store(A, O):
    tl.store(O, tl.load(A))


def conversions(ptx):
    kept = []
    for line in ptx.splitlines():
        line = line.strip()
        if line.startswith(("cvt.", "setp.", "selp.", "st.")):
            kept.append(re.sub(r"%\w+", "%r", line.split("\t")[0].split(" ")[0]))
    return kept


@triton.jit
def fusion(A, B, C, O, CASE: tl.constexpr):
    a = tl.load(A)
    b = tl.load(B)
    c = tl.load(C)
    if CASE == "a * b + c":
        r = a * b + c
    elif CASE == "c - a * b":
        r = c - a * b
    elif CASE == "t = a * b; t + c":
        t = a * b
        r = t + c
    elif CASE == "a * b + c * c":
        r = a * b + c * c
    elif CASE == "(a + b) * c":
        r = (a + b) * c
    elif CASE == "a / b + c":
        r = a / b + c
    elif CASE == "tl.div_rn(a, b)":
        r = tl.div_rn(a, b)
    else:
        i = tl.arange(0, 4)
        r = tl.sum(tl.load(A + i) * tl.load(B + i), axis=0)
    tl.store(O, r)


@triton.jit
def reduce_sum(A, O, N: tl.constexpr):
    tl.store(O, tl.sum(tl.load(A + tl.arange(0, N)), axis=0))


def reduction_steps(llir):
    steps = []
    for line in llir.splitlines():
        shuffle = re.search(r"shfl\.sync\.(\w+)\.i32\(i32 -1, i32 %\S+, i32 (\d+), i32 \d+\)", line)
        if shuffle:
            steps.append(f"{shuffle.group(1)}({shuffle.group(2)})")
        elif re.search(r"= fadd ", line):
            steps.append("fadd")
        elif "load" in line and "addrspace(3)" in line:
            steps.append("shared-memory-load")
    return steps


@triton.jit
def dot(A, B, O, MODE: tl.constexpr):
    rows = tl.arange(0, 16)
    a = tl.load(A + rows[:, None] * 16 + rows[None, :])
    b = tl.load(B + rows[:, None] * 16 + rows[None, :])
    acc = tl.zeros([16, 16], dtype=tl.float32)
    if MODE == "tl.dot(a, b)":
        acc += tl.dot(a, b)
    else:
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(O + rows[:, None] * 16 + rows[None, :], acc)


@triton.jit
def fused(A, B, C, O):
    r = tl.fma(tl.load(A), tl.load(B), tl.load(C))
    tl.static_print("tl.fma ->", r.dtype)
    tl.store(O, r.to(tl.float32))


@triton.jit
def clamp(A, B, O, CASE: tl.constexpr):
    x = tl.load(A)
    y = tl.load(B)
    if CASE == "tl.clamp(x, y, y)":
        r = tl.clamp(x, y, y)
    elif CASE == "tl.minimum(tl.maximum(x, y), y)":
        r = tl.minimum(tl.maximum(x, y), y)
    elif CASE == "tl.clamp(x, 0.0, 1.0)":
        r = tl.clamp(x, 0.0, 1.0)
    else:
        r = tl.minimum(tl.maximum(x, 0.0), 1.0)
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, r.to(tl.float32))


@triton.jit
def bits(A, B, O, CASE: tl.constexpr):
    x = tl.load(A)
    y = tl.load(B)
    if CASE == "x << 1":
        r = x << 1
    elif CASE == "x >> 1":
        r = x >> 1
    elif CASE == "~x":
        r = ~x
    elif CASE == "x << y":
        r = x << y
    elif CASE == "x << 40":
        r = x << 40
    elif CASE == "x >> 33":
        r = x >> 33
    else:
        r = x >> y
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, r)


@triton.jit
def remainder(A, B, O):
    r = tl.load(A) % tl.load(B)
    tl.static_print("%", "->", r.dtype)
    tl.store(O, r)


@triton.jit
def copy(A, O):
    tl.store(O, tl.load(A))


def named_instructions(ptx, names):
    return [line.split()[0] for line in ptx.splitlines() if re.match(rf"\s+({names})\.", line)]


@triton.jit
def signedness(I, U, CASE: tl.constexpr):
    i = tl.load(I)
    u = tl.load(U)
    if CASE == "i + u":
        r = i + u
    elif CASE == "i - u":
        r = i - u
    elif CASE == "u - u":
        r = u - u
    elif CASE == "tl.maximum(i, u)":
        r = tl.maximum(i, u)
    elif CASE == "i // u":
        r = i // u
    elif CASE == "i % u":
        r = i % u
    elif CASE == "-u":
        r = -u
    else:
        r = tl.where(i < u, i, u)
    tl.static_print(CASE, "->", r.dtype)


@triton.jit
def rounding(A, O, CASE: tl.constexpr):
    x = tl.load(A)
    if CASE == "tl.floor":
        r = tl.floor(x)
    else:
        r = tl.ceil(x)
    tl.store(O, r)


@triton.jit
def root(A, O, CASE: tl.constexpr):
    x = tl.load(A)
    if CASE == "tl.sqrt":
        r = tl.sqrt(x)
    else:
        r = tl.sqrt_rn(x)
    tl.store(O, r)


@triton.jit
def range_index(A, O, N: tl.constexpr):
    x = tl.load(A)
    acc = x
    for j in range(1, N):
        acc = acc + x * (j * 0.1)
    tl.store(O, acc)


@triton.jit
def static_range_index(A, O, N: tl.constexpr):
    x = tl.load(A)
    acc = x
    for j in tl.static_range(1, N):
        acc = acc + x * (j * 0.1)
    tl.store(O, acc)


@triton.jit
def integer_division(A, B, O, CASE: tl.constexpr):
    x = tl.load(A)
    y = tl.load(B)
    if CASE == "x // y":
        r = x // y
    elif CASE == "x % y":
        r = x % y
    elif CASE == "x // 0":
        r = x // 0
    else:
        r = x % 0
    tl.store(O, r)


@triton.jit
def signed_difference(O, N: tl.constexpr):
    pid = tl.program_id(0)
    tl.static_print("1 - pid ->", (1 - pid).dtype)
    tl.static_print("tl.arange(0, 4) - pid ->", (tl.arange(0, 4) - pid).dtype)
    tl.static_print("N - 1 with N = 0 ->", N - 1)
    tl.store(O + pid, 1 - pid)


@triton.jit
def unsigned_arith(U, V, O):
    u = tl.load(U)
    v = tl.load(V)
    tl.store(O, u + v)
    tl.store(O, u - v)
    tl.store(O, u * v)
    tl.store(O, u // v)
    tl.store(O, u % v)
    tl.store(O, u << 3)
    tl.store(O, u >> 3)
    tl.store(O, u - 1)
    tl.store(O, tl.where(u < v, u, v))


@triton.jit
def float_beside_fp64(A, B, O, P):
    x = tl.load(A)
    y = tl.load(B)
    tl.store(O, x * 0.1)
    tl.store(O, tl.where(y > 0, x, 0.1))
    tl.store(O, tl.maximum(x, 0.1))
    tl.store(O, tl.minimum(0.1, x))
    tl.store(P, tl.where(x > 0.1, y, y + 1))


@triton.jit
def static_index_arith(A, O):
    x = tl.load(A)
    for j in tl.static_range(3, 4):
        x = x * (j * 0.1)
        x = x + (j * 0.1)
        x = x / (j * 0.1)
        x = tl.where(x > j * 0.1, x, j * 0.1)
    tl.store(O, x)


@triton.jit
def static_index_large(A, O):
    x = tl.load(A)
    for j in tl.static_range(16777217, 16777218):
        x = x + (j + 0.5)
        x = x * (j / 3)
    tl.store(O, x)


@triton.jit
def static_index_fill(O):
    for j in tl.static_range(3, 4):
        tl.store(O + tl.arange(0, 2), tl.full([2], j * 0.1, dtype=O.dtype.element_ty))


@triton.jit
def static_index_store(O):
    for j in tl.static_range(3, 4):
        tl.store(O, j * 0.1)
        tl.store(O, tl.cast(j * 0.1, O.dtype.element_ty))


@triton.jit
def launch_scalars(A, O, n):
    x = tl.load(A)
    p = tl.program_id(0)
    q = tl.num_programs(0)
    acc = x * (p * 0.1) + x * (q * 0.1)
    for j in range(1, n):
        c = j
        acc = acc + x * (c * 0.1)
    tl.store(O, acc)


@triton.jit
def literal_bf16_midpoint(A, O):
    # 1.00390626 lies just above the bf16 midpoint 1 + 2^-8.
    tl.store(O, tl.load(A) * 1.00390626)


@triton.jit
def literal_bf16_above(A, O):
    tl.store(O, tl.load(A) * 1.0039072036743164)


@triton.jit
def literal_fp16_midpoint(A, O):
    # 1.00048829 lies just above the fp16 midpoint 1 + 2^-11.
    tl.store(O, tl.load(A) * 1.00048829)


@triton.jit
def literal_fp16_above(A, O):
    tl.store(O, tl.load(A) * 1.0004892349243164)


@triton.jit
def literal_arithmetic(A, O, CASE: tl.constexpr):
    x = tl.load(A)
    if CASE == "x * (0.1 + 0.7)":
        r = x * (0.1 + 0.7)
    elif CASE == "x * (1 / 3)":
        r = x * (1 / 3)
    else:
        r = x + 0.1 * 0.3
    tl.static_print(CASE, r.dtype)
    tl.store(O, r)


@triton.jit
def narrow_full(O):
    tl.store(O + tl.arange(0, 4), tl.full([4], 1.00390626, dtype=tl.bfloat16))


@triton.jit
def narrow_comparison(A, B, O, CASE: tl.constexpr):
    y = tl.load(A)
    if CASE == "tl.where(y > 0.3, y, 0.3)":
        r = tl.where(y > 0.3, y, 0.3)
    elif CASE == "tl.where(y > x, y, 0.3)":
        r = tl.where(y > tl.load(B), y, 0.3)
    elif CASE == "tl.where(y > 0, y, 0.3)":
        r = tl.where(y > 0, y, 0.3)
    else:
        r = tl.maximum(y, 0.3)
    tl.static_print(CASE, r.dtype)
    tl.store(O, r)


@triton.jit
def narrow_literal_positions(A, O, CASE: tl.constexpr):
    offsets = tl.arange(0, 4)
    if CASE == "tl.load(..., other=1.00390626)":
        y = tl.load(A + offsets, mask=offsets < 2, other=1.00390626)
    elif CASE == "tl.cast(1.00390626, tl.bfloat16)":
        y = tl.load(A + offsets) + tl.cast(1.00390626, tl.bfloat16)
    else:
        y = 1.00390626
    tl.store(O + offsets, y)


@triton.jit
def big_integer_operand(A, O):
    tl.store(O, tl.load(A) * (9007199254740993 * 1.0))


@triton.jit
def constexpr_beside_bf16(A, O, C: tl.constexpr, CASE: tl.constexpr):
    y = tl.load(A)
    if CASE == "y * C":
        r = y * C
    elif CASE == "C + y":
        r = C + y
    elif CASE == "y / C":
        r = y / C
    elif CASE == "tl.where(y > C, y, C)":
        r = tl.where(y > C, y, C)
    elif CASE == "tl.maximum(y, C)":
        r = tl.maximum(y, C)
    else:
        r = y + tl.cast(C, tl.bfloat16)
    tl.static_print(CASE, r.dtype)
    tl.store(O, r)


@triton.jit
def fp8_constant(A, O, CASE: tl.constexpr):
    offsets = tl.arange(0, 2)
    if CASE == "tl.full([2], 1.5, dtype=tl.float8e5)":
        v = tl.full([2], 1.5, dtype=tl.float8e5)
    elif CASE == "tl.full([2], 1.3, dtype=tl.float8e5)":
        v = tl.full([2], 1.3, dtype=tl.float8e5)
    elif CASE == "tl.full([2], 1.125, dtype=tl.float8e5)":
        v = tl.full([2], 1.125, dtype=tl.float8e5)
    elif CASE == "tl.full([2], 464.0, dtype=tl.float8e5)":
        v = tl.full([2], 464.0, dtype=tl.float8e5)
    elif CASE == "tl.full([2], 57344.0, dtype=tl.float8e5)":
        v = tl.full([2], 57344.0, dtype=tl.float8e5)
    elif CASE == "tl.full([2], 0.0, dtype=tl.float8e5)":
        v = tl.full([2], 0.0, dtype=tl.float8e5)
    elif CASE == "tl.load(..., other=1.5)":
        v = tl.load(A + offsets, mask=offsets < 1, other=1.5)
    elif CASE == "tl.cast(1.5, tl.float8e5)":
        v = tl.cast(1.5, tl.float8e5)
    else:
        v = 1.5
    tl.store(O + offsets, v)


@triton.jit
def integer_literals(U, L, O, CASE: tl.constexpr):
    pid = tl.program_id(0)
    if CASE == "pid + -1":
        r = pid + -1
    elif CASE == "pid * -1":
        r = pid * -1
    elif CASE == "tl.maximum(pid, -1)":
        r = tl.maximum(pid, -1)
    elif CASE == "pid > -1":
        r = pid > -1
    elif CASE == "tl.where(pid > 2, pid, -1)":
        r = tl.where(pid > 2, pid, -1)
    elif CASE == "(pid > 1) * 0.1":
        r = (pid > 1) * 0.1
    elif CASE == "(pid > 1) * 2":
        r = (pid > 1) * 2
    elif CASE == "tl.load(U) + 1":
        r = tl.load(U) + 1
    elif CASE == "tl.load(U) + -1":
        r = tl.load(U) + -1
    elif CASE == "tl.load(U) > -1":
        r = tl.load(U) > -1
    elif CASE == "tl.maximum(tl.load(U), -1)":
        r = tl.maximum(tl.load(U), -1)
    elif CASE == "tl.where(pid > 0, tl.load(U), -1)":
        r = tl.where(pid > 0, tl.load(U), -1)
    elif CASE == "tl.load(L) + 1":
        r = tl.load(L) + 1
    elif CASE == "tl.load(L).to(tl.float32)":
        r = tl.load(L).to(tl.float32)
    elif CASE == "tl.load(U) - tl.load(U + 1)":
        r = tl.load(U) - tl.load(U + 1)
    else:
        r = pid
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, r.to(tl.float32))

@triton.jit
def unsigned_negative_literal(U, O, CASE: tl.constexpr):
    u = tl.load(U)
    if CASE == "u > -1":
        r = u > -1
    elif CASE == "u == -1":
        r = u == -1
    elif CASE == "tl.maximum(u, -1)":
        r = tl.maximum(u, -1)
    elif CASE == "tl.minimum(-2, u)":
        r = tl.minimum(-2, u)
    else:
        r = (u > 1) * 2
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, r.to(tl.uint32))


@triton.jit
def integer_beside_float(I, X, O, CASE: tl.constexpr):
    i = tl.load(I)
    x = tl.load(X)
    pid = tl.program_id(0)
    if CASE == "i < 2.5":
        r = i < 2.5
    elif CASE == "pid < 2.5":
        r = pid < 2.5
    elif CASE == "i == 2.5":
        r = i == 2.5
    elif CASE == "i < x":
        r = i < x
    elif CASE == "tl.clamp(i, 0, 5)":
        r = tl.clamp(i, 0, 5)
    elif CASE == "tl.maximum(i, 2.5)":
        r = tl.maximum(i, 2.5)
    elif CASE == "tl.where(i > 0, i, 0.5)":
        r = tl.where(i > 0, i, 0.5)
    elif CASE == "tl.sqrt(i)":
        r = tl.sqrt(i)
    else:
        r = tl.exp(i)
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, r.to(tl.float32))

@triton.jit
def loop_facts(O, n, CASE: tl.constexpr, S: tl.constexpr):
    if CASE == "index after":
        j = 7
        for j in range(0, 4):
            tl.store(O + j, 1.0)
        tl.store(O + 100, j)
    elif CASE == "step":
        for j in range(0, 4, S):
            tl.store(O + j, 1.0)
    elif CASE == "bound changes":
        for j in range(0, n):
            n = n + 1
            tl.store(O + j, 1.0)
    else:
        for j in range(n, 0, -1):
            tl.store(O + j, 1.0)


@triton.jit
def branch_types(O, H, X, n, CASE: tl.constexpr):
    offs = tl.arange(0, 4)
    if CASE == "one branch only":
        if n > 0:
            a = tl.load(X)
        tl.store(O, a)
    elif CASE == "redefined in branch":
        a = tl.load(X)
        if n > 0:
            a = tl.load(H)
        tl.store(O, a)
    elif CASE == "fp16 and fp32":
        if n > 0:
            a = tl.load(H)
        else:
            a = tl.load(X)
        tl.store(O, a)
    elif CASE == "tensor and scalar":
        if n > 0:
            a = tl.load(X + offs)
        else:
            a = tl.load(X)
        tl.store(O + offs, a)
    else:
        a = tl.load(X)
        if n > 0:
            a = a * 2.0
        tl.store(O, a)


@triton.jit
def loop_carried(O, H, X, n, CASE: tl.constexpr):
    offs = tl.arange(0, 4)
    if CASE == "fp32 into fp16":
        a = tl.load(H)
        for j in range(0, n):
            a = a + tl.load(X)
        tl.store(O, a)
    elif CASE == "tensor into scalar":
        a = tl.load(X)
        for j in range(0, n):
            a = a + tl.load(X + offs)
        tl.store(O + offs, a)
    elif CASE == "float into int literal":
        a = 0
        for j in range(0, n):
            a = a + tl.load(X)
        tl.store(O, a)
    elif CASE == "first assigned in loop":
        for j in range(0, n):
            a = tl.load(X)
        tl.store(O, a)
    elif CASE == "static_range changes type":
        a = 0
        for j in tl.static_range(0, 2):
            a = a + tl.load(X)
        tl.store(O, a)
    else:
        a = tl.load(X)
        for j in range(0, n):
            a = a + tl.load(X)
        tl.store(O, a)


@triton.jit
def scalar_condition(O, X, n, CASE: tl.constexpr):
    if CASE == "float":
        x = tl.load(X)
        if x:
            tl.store(O, 1.0)
    elif CASE == "integer":
        if n:
            tl.store(O, 1.0)
    else:
        v = tl.load(X + tl.arange(0, 4))
        if v:
            tl.store(O, 1.0)


@triton.jit
def unsigned_reduction(O, U, CASE: tl.constexpr):
    u = tl.load(U + tl.arange(0, 4))
    if CASE == "sum":
        r = tl.sum(u, axis=0)
    elif CASE == "max":
        r = tl.max(u, axis=0)
    else:
        r = tl.min(u, axis=0)
    tl.store(O, r + 1)


@triton.jit
def unsigned_widths(O, W, U, I, B, H, CASE: tl.constexpr, N: tl.constexpr):
    w = tl.load(W)
    u = tl.load(U)
    i = tl.load(I)
    b = tl.load(B)
    h = tl.load(H)
    bs = tl.load(B + tl.arange(0, 4))
    ws = tl.load(W + tl.arange(0, 4))
    if CASE == 'w + 1':
        r = w + 1
    elif CASE == 'w + u':
        r = w + u
    elif CASE == 'w + i':
        r = w + i
    elif CASE == 'w > -1':
        r = w > -1
    elif CASE == 'tl.maximum(w, -1)':
        r = tl.maximum(w, -1)
    elif CASE == 'b + 1':
        r = b + 1
    elif CASE == 'b - 1':
        r = b - 1
    elif CASE == 'b * b':
        r = b * b
    elif CASE == '-b':
        r = -b
    elif CASE == '~b':
        r = ~b
    elif CASE == 'b << 1':
        r = b << 1
    elif CASE == 'b << u':
        r = b << u
    elif CASE == 'b + u':
        r = b + u
    elif CASE == 'b + i':
        r = b + i
    elif CASE == 'b + N':
        r = b + N
    elif CASE == 'h + b':
        r = h + b
    elif CASE == 'b > -1':
        r = b > -1
    elif CASE == 'tl.maximum(b, 1)':
        r = tl.maximum(b, 1)
    elif CASE == 'tl.where(u > 1, b, 1)':
        r = tl.where(u > 1, b, 1)
    elif CASE == 'tl.where(u > 1, b, i)':
        r = tl.where(u > 1, b, i)
    elif CASE == 'tl.sum(bs, axis=0)':
        r = tl.sum(bs, axis=0)
    elif CASE == 'tl.max(bs, axis=0)':
        r = tl.max(bs, axis=0)
    elif CASE == 'tl.sum(ws, axis=0)':
        r = tl.sum(ws, axis=0)
    elif CASE == 'tl.max(ws, axis=0)':
        r = tl.max(ws, axis=0)
    elif CASE == 'b + 300':
        r = b + 300
    elif CASE == 'b + -1':
        r = b + -1
    else:
        r = w
    tl.store(O, r)


@triton.jit
def python_integer_range(O, U, I, B, CASE: tl.constexpr):
    u = tl.load(U)
    i = tl.load(I)
    b = tl.load(B)
    c = i.to(tl.int8)
    if CASE == 'b + 255':
        r = b + 255
    elif CASE == 'b + 256':
        r = b + 256
    elif CASE == 'b * 256':
        r = b * 256
    elif CASE == 'b // 300':
        r = b // 300
    elif CASE == 'b & 300':
        r = b & 300
    elif CASE == 'b << 300':
        r = b << 300
    elif CASE == '300 + b':
        r = 300 + b
    elif CASE == 'b + -1':
        r = b + -1
    elif CASE == 'u + -1':
        r = u + -1
    elif CASE == 'u + 4294967295':
        r = u + 4294967295
    elif CASE == 'u + 4294967296':
        r = u + 4294967296
    elif CASE == 'tl.where(u > 1, b, 256)':
        r = tl.where(u > 1, b, 256)
    elif CASE == 'b == 300':
        r = b == 300
    elif CASE == 'tl.maximum(b, 300)':
        r = tl.maximum(b, 300)
    elif CASE == 'u < -1':
        r = u < -1
    elif CASE == 'i + 2147483647':
        r = i + 2147483647
    elif CASE == 'i + 2147483648':
        r = i + 2147483648
    elif CASE == 'c + 200':
        r = c + 200
    elif CASE == 'c + -129':
        r = c + -129
    else:
        r = u
    tl.store(O, r)


@triton.jit
def literal_variable(O, X, I, CASE: tl.constexpr):
    x = tl.load(X); i = tl.load(I); pid = tl.program_id(0)
    if CASE == "int then float in if":
        a = 1
        if pid > 0:
            a = x
    elif CASE == "int then int tensor in if":
        a = 1
        if pid > 0:
            a = i
    elif CASE == "int then int literal in if":
        a = 1
        if pid > 0:
            a = 2
    elif CASE == "int then float literal in if":
        a = 1
        if pid > 0:
            a = 2.5
    elif CASE == "float literal then float tensor in if":
        a = 1.0
        if pid > 0:
            a = x
    elif CASE == "float literal then int tensor in if":
        a = 1.0
        if pid > 0:
            a = i
    elif CASE == "int then float in loop":
        a = 1
        for j in range(pid):
            a = x
    elif CASE == "int then += float in loop":
        a = 0
        for j in range(pid):
            a += x
    elif CASE == "int then += int tensor in loop":
        a = 0
        for j in range(pid):
            a += i
    elif CASE == "int then += 1 in loop":
        a = 0
        for j in range(pid):
            a += 1
    elif CASE == "float lit then += float in loop":
        a = 0.0
        for j in range(pid):
            a += x
    elif CASE == "float lit then += int tensor in loop":
        a = 0.0
        for j in range(pid):
            a += i
    elif CASE == "int then += float static":
        a = 0
        for j in tl.static_range(3):
            a += x
    elif CASE == "int then int in both":
        if pid > 0:
            a = 1
        else:
            a = 2
    elif CASE == "int vs float lit in both":
        if pid > 0:
            a = 1
        else:
            a = 2.5
    elif CASE == "int lit vs float tensor in both":
        if pid > 0:
            a = 1
        else:
            a = x
    else:
        a = x
    tl.store(O, a)


@triton.jit
def static_range_unrolled(O, X, I, CASE: tl.constexpr):
    x = tl.load(X); i = tl.load(I)
    if CASE == "int tensor times float":
        a = i
        for j in tl.static_range(3):
            a = a * x
    elif CASE == "first assigned in body, read after":
        for j in tl.static_range(3):
            a = x + j
    elif CASE == "index read after":
        for j in tl.static_range(3):
            b = x
        a = x + j
    elif CASE == "zero iterations, read after":
        for j in tl.static_range(0):
            a = x
    elif CASE == "shape change":
        a = x
        for j in tl.static_range(2):
            a = a + tl.zeros([4], tl.float32)
        a = tl.sum(a, axis=0)
    elif CASE == "float to int":
        a = x
        for j in tl.static_range(2):
            a = a.to(tl.int32)
    else:
        a = x
    tl.store(O, a)


@triton.jit
def boolean_arithmetic(O, X, I, CASE: tl.constexpr):
    x = tl.load(X)
    i = tl.load(I)
    c = i > 0
    d = i > 1
    if CASE == 'c + d':
        r = c + d
    elif CASE == 'c - d':
        r = c - d
    elif CASE == 'c * d':
        r = c * d
    elif CASE == '-c':
        r = -c
    elif CASE == 'c < d':
        r = c < d
    elif CASE == 'c == d':
        r = c == d
    elif CASE == 'c + 1':
        r = c + 1
    elif CASE == 'c + 1.5':
        r = c + 1.5
    elif CASE == 'c * i':
        r = c * i
    elif CASE == 'c * x':
        r = c * x
    elif CASE == 'c * 2.0':
        r = c * 2.0
    elif CASE == 'c / d':
        r = c / d
    elif CASE == 'i.to(tl.int1)':
        r = i.to(tl.int1)
    elif CASE == 'x.to(tl.int1)':
        r = x.to(tl.int1)
    elif CASE == 'c.to(tl.float32)':
        r = c.to(tl.float32)
    elif CASE == 'c.to(tl.int32)':
        r = c.to(tl.int32)
    else:
        r = x
    tl.store(O, r)


@triton.jit
def while_counter(O, I, N, CASE: tl.constexpr):
    i = tl.load(I).to(tl.int64)
    n = tl.load(N).to(tl.int64)
    acc = i * 0
    if CASE == "while i < n: ...; i += 1":
        while i < n:
            acc += i
            i += 1
    elif CASE == "for i in range(i, n): ...; i += 1":
        for i in range(i, n):
            acc += i
            i += 1
    tl.store(O, acc + i)


@triton.jit
def signed_beside_unsigned(O, S, U, CASE: tl.constexpr):
    s = tl.load(S)
    u = tl.load(U)
    if CASE == 's + u':
        r = s + u
    elif CASE == 'u - s':
        r = u - s
    elif CASE == 's * u':
        r = s * u
    elif CASE == 's // u':
        r = s // u
    elif CASE == 's % u':
        r = s % u
    elif CASE == 's / u':
        r = s / u
    elif CASE == 's < u':
        r = s < u
    elif CASE == 's == u':
        r = s == u
    elif CASE == 's & u':
        r = s & u
    elif CASE == 's >> u':
        r = s >> u
    elif CASE == 'u >> s':
        r = u >> s
    elif CASE == 's << u':
        r = s << u
    elif CASE == 'tl.maximum(s, u)':
        r = tl.maximum(s, u)
    elif CASE == 'tl.where(s > 0, s, u)':
        r = tl.where(s > 0, s, u)
    tl.store(O, r)


@triton.jit
def literal_branch_tensor(O, I, FIRST: tl.constexpr):
    i = tl.load(I)
    if FIRST:
        a = 1
        if tl.program_id(0) > 0:
            a = i
    else:
        a = i
        if tl.program_id(0) > 0:
            a = 1
    tl.store(O, a)


@triton.jit
def literal_after_branch(O, X, I, CASE: tl.constexpr):
    x = tl.load(X)
    i = tl.load(I)
    a = 1
    if tl.program_id(0) > 0:
        a = 2
    if CASE == "a + i":
        r = a + i
    elif CASE == "a / 2":
        r = a / 2
    elif CASE == "a + x":
        r = a + x
    tl.store(O, r)


@triton.jit
def integer_update(O, I, CASE: tl.constexpr):
    a = tl.load(I)
    if CASE == 'a += 1':
        a += 1
    elif CASE == 'a = a + 1':
        a = a + 1
    elif CASE == 'a *= 3':
        a *= 3
    elif CASE == 'a += 1.5':
        a += 1.5
    elif CASE == 'a /= 2':
        a /= 2
    elif CASE == 'a = a / (2)':
        a = a / (2)
    tl.store(O, a)


@triton.jit
def boolean_constants(O, I, U, CASE: tl.constexpr):
    i = tl.load(I)
    u = tl.load(U)
    c = i > 0
    d = i > 1
    cs = tl.load(I + tl.arange(0, 4)) > 0
    if CASE == 'c + u':
        r = c + u
    elif CASE == 'u * c':
        r = u * c
    elif CASE == 'tl.max(cs, axis=0)':
        r = tl.max(cs, axis=0)
    elif CASE == 'i + True':
        r = i + True
    elif CASE == 'u + True':
        r = u + True
    elif CASE == 'c + True':
        r = c + True
    elif CASE == 'c & True':
        r = c & True
    elif CASE == 'i * False':
        r = i * False
    elif CASE == 'tl.where(c, True, False)':
        r = tl.where(c, True, False)
    elif CASE == 'c == True':
        r = c == True
    elif CASE == 'tl.maximum(c, d)':
        r = tl.maximum(c, d)
    elif CASE == 'tl.minimum(c, d)':
        r = tl.minimum(c, d)
    elif CASE == 'c // d':
        r = c // d
    elif CASE == 'c // i':
        r = c // i
    tl.store(O, r)


@triton.jit
def integer_fill(O, CASE: tl.constexpr):
    if CASE == '300 into uint8':
        f = tl.full((), 300, tl.uint8)
    elif CASE == '70000 into uint16':
        f = tl.full((), 70000, tl.uint16)
    elif CASE == '200 into int8':
        f = tl.full((), 200, tl.int8)
    elif CASE == '3000000000 into int32':
        f = tl.full((), 3000000000, tl.int32)
    elif CASE == '-1 into uint8':
        f = tl.full((), -1, tl.uint8)
    elif CASE == '1.5 into uint8':
        f = tl.full((), 1.5, tl.uint8)
    tl.store(O, f)


@triton.jit
def literal_beside_program_id(O, I, n, CASE: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.load(I)
    a = 1
    if CASE == "a = pid":
        if i > 0:
            a = pid
    elif CASE == "a = pid + 1":
        if i > 0:
            a = pid + 1
    elif CASE == "a = n (an int32 argument)":
        if i > 0:
            a = n
    tl.store(O, a + i)


@triton.jit
def store_and_other(X, H, I, U, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    if CASE == 'store fp32 <- int32 load + 1':
        tl.store(X + o, tl.load(I + o) + 1)
    elif CASE == 'store fp32 <- bf16 load * 2.0':
        tl.store(X + o, tl.load(H + o) * 2.0)
    elif CASE == 'store bf16 <- int32 load':
        tl.store(H + o, tl.load(I + o))
    elif CASE == 'other = bf16 load, fp32 storage':
        r = tl.load(X + o, mask=o < 2, other=tl.load(H + o))
    elif CASE == 'other = int32 load, fp32 storage':
        r = tl.load(X + o, mask=o < 2, other=tl.load(I + o))
    elif CASE == 'other = 300, uint8 storage':
        r = tl.load(U + o, mask=o < 2, other=300)
    elif CASE == 'other = -1, uint8 storage':
        r = tl.load(U + o, mask=o < 2, other=-1)
    elif CASE == 'other without mask':
        r = tl.load(X + o, other=1.0)
    elif CASE == 'arange(0, 3)':
        r = tl.arange(0, 3)
    elif CASE == 'arange(0, 6)':
        r = tl.arange(0, 6)
    elif CASE == 'arange(2, 6)':
        r = tl.arange(2, 6)
    elif CASE == 'arange(4, 4)':
        r = tl.arange(4, 4)


@triton.jit
def dot_operands(X, H, I, U, CASE: tl.constexpr):
    wide = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
    small = tl.arange(0, 8)[:, None] * 8 + tl.arange(0, 8)[None, :]
    if CASE == "bf16 x bf16":
        r = tl.dot(tl.load(H + wide), tl.load(H + wide))
    elif CASE == "bf16 x fp32":
        r = tl.dot(tl.load(H + wide), tl.load(X + wide))
    elif CASE == "int32 x int32":
        r = tl.dot(tl.load(I + wide), tl.load(I + wide))
    elif CASE == "fp32 x fp32, inner dimension 8":
        r = tl.dot(tl.load(X + small), tl.load(X + small))
    elif CASE == "int8 x int8, inner dimension 16":
        r = tl.dot(tl.load(U + wide).to(tl.int8), tl.load(U + wide).to(tl.int8))


@triton.jit
def python_forms(X, I, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    i = tl.load(I)
    x = tl.load(X + o)
    if CASE == "tl.minimum(i, 3)":
        r = tl.minimum(i, 3)
    elif CASE == "min(i, 3)":
        r = min(i, 3)
    elif CASE == "tl.maximum(i, 0.5)":
        r = tl.maximum(i, 0.5)
    elif CASE == "x if i > 0 else x * 2":
        r = x if i > 0 else x * 2
    elif CASE == "x if i > 0 else o":
        r = x if i > 0 else o
    elif CASE == "0 < i < 5":
        r = 0 < i < 5
    elif CASE == "return inside a for loop":
        for j in range(4):
            if i > j:
                return
    elif CASE == "return under if":
        if i > 0:
            return


@triton.jit
def after_structural(X, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    x = tl.load(X + o)
    t = x * 2.5
    m = t[:, None] * x[None, :]
    if CASE == "tl.flip(t, 0)":
        r = tl.flip(t, 0)
    elif CASE == "tl.sort(t)":
        r = tl.sort(t)
    elif CASE == "tl.cumsum(t, 0)":
        r = tl.cumsum(t, 0)
    elif CASE == "tl.cumprod(t, 0)":
        r = tl.cumprod(t, 0)
    elif CASE == "tl.join(t, x)":
        r = tl.join(t, x)
    elif CASE == "tl.trans(m)":
        r = tl.trans(m)
    elif CASE == "tl.permute(m, (1, 0))":
        r = tl.permute(m, (1, 0))
    elif CASE == "tl.broadcast_to(t[None, :], (4, 4))":
        r = tl.broadcast_to(t[None, :], (4, 4))
    elif CASE == "tl.ravel(m)":
        r = tl.ravel(m)
    elif CASE == "tl.zeros_like(t)":
        r = tl.zeros_like(t)
    elif CASE == "tl.reshape(m, (16,))":
        r = tl.reshape(m, (16,))
    q = r + 1.0


@triton.jit
def float_literal_variable(X, H, I, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    i = tl.load(I)
    h = tl.load(H + o)
    if CASE == "r = 0.1; r * 2.5":
        r = 0.1
        q = r * 2.5
    elif CASE == "r = 0.1; r * 3":
        r = 0.1
        q = r * 3
    elif CASE == "r = 0.1; i * r":
        r = 0.1
        q = i * r
    elif CASE == "r = 0.1; h * r":
        r = 0.1
        q = h * r
    elif CASE == "h * 0.1":
        q = h * 0.1
    elif CASE == "r = 0.0; loop r = r + 1.5; r + 1.0":
        r = 0.0
        for j in range(4):
            r = r + 1.5
        q = r + 1.0
    elif CASE == "r = 17.0 if i > 0 else 19.0; r * 2.5":
        r = 17.0 if i > 0 else 19.0
        q = r * 2.5
    tl.store(X, tl.sum(q + tl.zeros([4], tl.float32)))


@triton.jit
def integer_literal_variable(X, H, U, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    x = tl.load(X + o)
    h = tl.load(H + o)
    u = tl.load(U + o)
    if CASE == "a = 1; u + a":
        a = 1
        q = u + a
    elif CASE == "u + 1":
        q = u + 1
    elif CASE == "a = 300; u + a":
        a = 300
        q = u + a
    elif CASE == "a = 3; h * a":
        a = 3
        q = h * a
    elif CASE == "h * 3":
        q = h * 3
    elif CASE == "a = 3; a * 2.5":
        a = 3
        q = a * 2.5
    elif CASE == "a = 3; a / 7":
        a = 3
        q = a / 7
    elif CASE == "a = 3; x * a":
        a = 3
        q = x * a
    elif CASE == "a = 4; tl.arange(0, a)":
        a = 4
        q = tl.arange(0, a)


@triton.jit
def narrow_beside_integer(F, V, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    f = tl.load(F + o)
    v = tl.load(V + o)
    if CASE == "f + v":
        q = f + v
    elif CASE == "f * v":
        q = f * v
    elif CASE == "f / v":
        q = f / v
    elif CASE == "f % v":
        q = f % v
    elif CASE == "f < v":
        q = f < v
    elif CASE == "tl.maximum(f, v)":
        q = tl.maximum(f, v)


@triton.jit
def atomic_operand(X, H, I, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    x = tl.load(X + o)
    h = tl.load(H + o)
    i = tl.load(I + o)
    if CASE == "tl.atomic_add(X + o, i)":
        r = tl.atomic_add(X + o, i)
    elif CASE == "tl.atomic_add(X + o, h)":
        r = tl.atomic_add(X + o, h)
    elif CASE == "tl.atomic_add(H + o, x)":
        r = tl.atomic_add(H + o, x)
    elif CASE == "tl.atomic_add(H + o, 1.5)":
        r = tl.atomic_add(H + o, 1.5)
    elif CASE == "tl.atomic_add(I + o, 1)":
        r = tl.atomic_add(I + o, 1)
    elif CASE == "tl.atomic_add(I + o, 1.5)":
        r = tl.atomic_add(I + o, 1.5)
    elif CASE == "tl.atomic_add(I + o, x)":
        r = tl.atomic_add(I + o, x)
    elif CASE == "tl.atomic_xchg(I + o, 1.5)":
        r = tl.atomic_xchg(I + o, 1.5)


@triton.jit
def atomic_element(P, OP: tl.constexpr):
    o = tl.arange(0, 4)
    v = tl.load(P + o)
    if OP == "add":
        r = tl.atomic_add(P + o, v)
    elif OP == "max":
        r = tl.atomic_max(P + o, v)
    elif OP == "min":
        r = tl.atomic_min(P + o, v)
    elif OP == "xor":
        r = tl.atomic_xor(P + o, v)
    elif OP == "xchg":
        r = tl.atomic_xchg(P + o, v)


@triton.jit
def integer_literal_arithmetic(X, H, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    x = tl.load(X + o)
    h = tl.load(H + o)
    if CASE == "q = h * (1 + 2)":
        q = h * (1 + 2)
    elif CASE == "r = 2 * 3; q = h * r":
        r = 2 * 3
        q = h * r
    elif CASE == "r = -7 // 2; q = x + r":
        r = -7 // 2
        q = x + r
    elif CASE == "r = 1e-45; q = x * r":
        r = 1e-45
        q = x * r
    elif CASE == "r = 3e-39; q = x * r":
        r = 3e-39
        q = x * r
    elif CASE == "r = 1e40; q = x * r":
        r = 1e40
        q = x * r
    elif CASE == "r = 2e38; q = x * r":
        r = 2e38
        q = x * r
    elif CASE == "q = x * 1e40":
        q = x * 1e40
    elif CASE == "static_range: r = j * 0.1; q = x * r":
        for j in tl.static_range(1, 2):
            r = j * 0.1
            q = x * r
    elif CASE == "static_range: q = h * (j + 1)":
        for j in tl.static_range(1, 2):
            q = h * (j + 1)


@triton.jit
def broadcast_rank(X, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    x = tl.load(X + o)
    s = tl.load(X)
    z = tl.load(X + o[:, None] * 4 + o[None, :])
    if CASE == "tl.broadcast_to(s, [4, 4])":
        r = tl.broadcast_to(s, [4, 4])
    elif CASE == "tl.broadcast_to(x, [4, 4])":
        r = tl.broadcast_to(x, [4, 4])
    elif CASE == "tl.broadcast_to(x[None, :], [4, 4])":
        r = tl.broadcast_to(x[None, :], [4, 4])
    elif CASE == "tl.broadcast_to(z, [4, 4, 4])":
        r = tl.broadcast_to(z, [4, 4, 4])
    elif CASE == "tl.broadcast_to(1.5, [4, 4])":
        r = tl.broadcast_to(1.5, [4, 4])
    elif CASE == "z + x":
        r = z + x
    tl.static_print("result", r.type)


@triton.jit
def where_fma_operands(X, H, I, U, CASE: tl.constexpr):
    o = tl.arange(0, 4)
    x = tl.load(X + o)
    h = tl.load(H + o)
    i = tl.load(I + o)
    u = tl.load(U + o)
    c = x > 0.0
    d = x > 1.0
    if CASE == "tl.where(x, x, 0.0)":
        r = tl.where(x, x, 0.0)
    elif CASE == "tl.where(h, x, 0.0)":
        r = tl.where(h, x, 0.0)
    elif CASE == "tl.where(c, True, 0)":
        r = tl.where(c, True, 0)
    elif CASE == "tl.where(c, True, False)":
        r = tl.where(c, True, False)
    elif CASE == "tl.where(c, True, 2.5)":
        r = tl.where(c, True, 2.5)
    elif CASE == "tl.where(c, True, x)":
        r = tl.where(c, True, x)
    elif CASE == "tl.where(c, True, i)":
        r = tl.where(c, True, i)
    elif CASE == "tl.where(c, d, 0)":
        r = tl.where(c, d, 0)
    elif CASE == "tl.where(c, d, i)":
        r = tl.where(c, d, i)
    elif CASE == "tl.fma(x, i, x)":
        r = tl.fma(x, i, x)
    elif CASE == "tl.fma(i, x, x)":
        r = tl.fma(i, x, x)
    elif CASE == "tl.fma(x, x, u)":
        r = tl.fma(x, x, u)
    elif CASE == "tl.fma(x, c, x)":
        r = tl.fma(x, c, x)


@triton.jit
def reduction_type(A, O, CASE: tl.constexpr):
    x = tl.load(A + tl.arange(0, 4))
    if CASE == "tl.max(x, axis=0)":
        r = tl.max(x, axis=0)
    elif CASE == "tl.min(x, axis=0)":
        r = tl.min(x, axis=0)
    elif CASE == "tl.sum(x, axis=0)":
        r = tl.sum(x, axis=0)
    elif CASE == "tl.argmax(x, axis=0)":
        r = tl.argmax(x, axis=0)
    else:
        r = tl.max(x, axis=0) * x
    tl.static_print(CASE, "->", r.dtype)
    tl.store(O, tl.sum(r.to(tl.float32) + tl.zeros([4], dtype=tl.float32), axis=0))


def source_ir(fn, constexprs, signature, target):
    """The IR Triton builds from the source, before any backend pass."""
    from triton.compiler.compiler import make_backend
    from triton._C.libtriton import ir
    src = ASTSource(fn=fn, constexprs=constexprs, signature=signature)
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    return str(src.make_ir(target, options, backend.get_codegen_implementation(options),
                           backend.get_module_map(), context))


def float_instructions(ptx):
    return [line.split()[0] for line in ptx.splitlines() if re.match(r"\s+(fma|max|min|cvt)\.", line)]


FUSION_CASES = ("a * b + c", "c - a * b", "t = a * b; t + c", "a * b + c * c", "(a + b) * c", "a / b + c",
                "tl.div_rn(a, b)", "tl.sum(a * b)")


NARROW_CASES = ("tl.maximum(x, 0.0)", "tl.maximum(0.0, x)", "tl.maximum(x, 0)", "tl.minimum(x, 1.0)",
                "tl.clamp(x, 0.0, 1.0)", "tl.maximum(x, y)", "x + 1", "x * 0.1", "x + y", "x * y", "-x",
                "x < y", "x > 0.5", "tl.abs(x)", "x.to(tl.float16) * y.to(tl.float16)", "tl.sum(x)")


def instructions(ptx):
    kept = []
    for line in ptx.splitlines():
        line = line.strip()
        if any(key in line for key in ("div.", "rem.", "cvt.rn.f32")):
            kept.append(re.sub(r"%\w+", "%r", line))
    return kept


def reference_version():
    """The pinned Triton release, read from ../triton-reference.txt."""
    path = pathlib.Path(__file__).resolve().parent.parent / "triton-reference.txt"
    for line in path.read_text().splitlines():
        if line.startswith("triton=="):
            return line.split("==", 1)[1].strip()
    raise SystemExit(f"{path}: no triton== line")


def main():
    if triton.__version__ != reference_version():
        raise SystemExit(f"this evidence is pinned to triton {reference_version()}; "
                         f"installed: {triton.__version__}")
    print(f"triton {triton.__version__}")
    print("\n== `/`, `//` and `%` on integer operands (result type, then PTX)")
    for dtype in ("i32", "u32", "i64", "i8"):
        for case in ("x / y", "x / 2", "arange / 2", "x // y", "x % y"):
            ptx = compile(
                ASTSource(fn=divide, constexprs={"CASE": case},
                          signature={"A": f"*{dtype}", "B": f"*{dtype}", "O": "*fp32", "CASE": "constexpr"}),
                target=GPUTarget("cuda", 90, 32)).asm["ptx"]
            print(f"{dtype} {case}: " + " | ".join(instructions(ptx)))

    print("\n== narrow operands: result type when the kernel compiles")
    for dtype in ("bf16", "fp16", "fp8e5", "fp8e4nv"):
        for case in NARROW_CASES:
            try:
                compile(
                    ASTSource(fn=narrow, constexprs={"CASE": case},
                              signature={"A": f"*{dtype}", "B": f"*{dtype}", "O": "*fp32", "CASE": "constexpr"}),
                    target=GPUTarget("cuda", 90, 32))
                print(f"{dtype} {case}: compiles")
            except Exception as error:
                print(f"{dtype} {case}: fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== operands of two different types (result type printed by the compiler)")
    for left, right in (("bf16", "fp16"), ("fp16", "bf16"), ("i32", "fp32"), ("i32", "fp16"), ("i32", "i32")):
        for case in ("tl.maximum(x, y)", "tl.minimum(x, y)", "x + y", "tl.where(x < x, x, y)", "x * 1.5",
                     "tl.where(x < x, x, 1.5)"):
            try:
                compile(
                    ASTSource(fn=mixed, constexprs={"CASE": case},
                              signature={"A": f"*{left}", "B": f"*{right}", "O": "*fp32", "CASE": "constexpr"}),
                    target=GPUTarget("cuda", 90, 32))
                print(f"{left},{right} {case}: compiles")
            except Exception as error:
                print(f"{left},{right} {case}: fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== tl.store of a value whose type differs from the pointer's element type (PTX)")
    for value, pointer in (("fp32", "bf16"), ("fp32", "fp16"), ("bf16", "fp32"), ("bf16", "fp16"), ("fp32", "i32"),
                           ("i32", "fp32"), ("i32", "bf16"), ("fp32", "fp8e5"), ("fp32", "fp32")):
        ptx = compile(
            ASTSource(fn=store, constexprs={}, signature={"A": f"*{value}", "O": f"*{pointer}"}),
            target=GPUTarget("cuda", 90, 32)).asm["ptx"]
        print(f"{value} into *{pointer}: " + " | ".join(conversions(ptx)))

    print("\n== fp32 arithmetic instructions with and without enable_fp_fusion")
    target = GPUTarget("cuda", 90, 32)
    for enabled in (True, False):
        options = make_backend(target).parse_options({"enable_fp_fusion": enabled}).__dict__
        for case in FUSION_CASES:
            ptx = compile(
                ASTSource(fn=fusion, constexprs={"CASE": case},
                          signature={"A": "*fp32", "B": "*fp32", "C": "*fp32", "O": "*fp32", "CASE": "constexpr"}),
                target=target, options=options).asm["ptx"]
            kept = [line.split()[0] for line in ptx.splitlines()
                    if re.match(r"\s+(fma|mul|add|sub|div)\.\S*f32", line)]
            print(f"enable_fp_fusion={enabled} {case}: " + " ".join(kept))

    print("\n== tl.sum over N fp32 lanes: warp shuffles (butterfly stride) and additions, in order")
    for warps in (1, 4):
        options = make_backend(target).parse_options({"enable_fp_fusion": False, "num_warps": warps}).__dict__
        for lanes in (4, 8, 32, 64, 128, 256):
            llir = compile(
                ASTSource(fn=reduce_sum, constexprs={"N": lanes},
                          signature={"A": "*fp32", "O": "*fp32", "N": "constexpr"}),
                target=target, options=options).asm["llir"]
            print(f"num_warps={warps} N={lanes}: " + " ".join(reduction_steps(llir)))

    print("\n== tl.dot on fp32 operands followed by `acc +=` (TTIR)")
    for mode in ("tl.dot(a, b)", 'tl.dot(a, b, input_precision="ieee")'):
        ttir = compile(
            ASTSource(fn=dot, constexprs={"MODE": mode},
                      signature={"A": "*fp32", "B": "*fp32", "O": "*fp32", "MODE": "constexpr"}),
            target=target).asm["ttir"]
        kept = [re.sub(r"%\w+", "%r", re.sub(r" loc\(.*", "", line.strip()))
                for line in ttir.splitlines() if "tt.dot" in line or "arith.addf" in line]
        print(f"{mode}: " + " | ".join(kept))

    print("\n== tl.fma: result type printed by the compiler, then PTX")
    for a, b, c in (("bf16",) * 3, ("fp16",) * 3, ("fp32",) * 3, ("bf16", "fp16", "bf16"), ("bf16", "bf16", "fp32"),
                    ("fp8e5",) * 3):
        try:
            ptx = compile(
                ASTSource(fn=fused, constexprs={}, signature={"A": f"*{a}", "B": f"*{b}", "C": f"*{c}", "O": "*fp32"}),
                target=target).asm["ptx"]
            print(f"tl.fma({a}, {b}, {c}): " + " ".join(float_instructions(ptx)))
        except Exception as error:
            print(f"tl.fma({a}, {b}, {c}): fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== tl.clamp beside the maximum-then-minimum spelling")
    for dtype in ("fp32", "fp16", "bf16", "i32"):
        for case in ("tl.clamp(x, y, y)", "tl.minimum(tl.maximum(x, y), y)", "tl.clamp(x, 0.0, 1.0)",
                     "tl.minimum(tl.maximum(x, 0.0), 1.0)"):
            try:
                ptx = compile(
                    ASTSource(fn=clamp, constexprs={"CASE": case},
                              signature={"A": f"*{dtype}", "B": f"*{dtype}", "O": "*fp32", "CASE": "constexpr"}),
                    target=target).asm["ptx"]
                print(f"{dtype} {case}: " + " ".join(float_instructions(ptx)))
            except Exception as error:
                print(f"{dtype} {case}: fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== shifts and complement on integers")
    for dtype in ("i32", "u32"):
        for case in ("x << 1", "x >> 1", "~x", "x << y", "x >> y"):
            ptx = compile(
                ASTSource(fn=bits, constexprs={"CASE": case},
                          signature={"A": f"*{dtype}", "B": f"*{dtype}", "O": f"*{dtype}", "CASE": "constexpr"}),
                target=target).asm["ptx"]
            print(f"{dtype} {case}: " + " ".join(named_instructions(ptx, "shl|shr|not")))

    print("\n== shift count: the LLVM instruction")
    print("LLVM defines shl, ashr and lshr only for a count below the bit width; otherwise the result is poison.")
    for dtype in ("i32", "u32"):
        for case in ("x << y", "x >> y", "x << 40", "x >> 33"):
            llir = compile(
                ASTSource(fn=bits, constexprs={"CASE": case},
                          signature={"A": f"*{dtype}", "B": f"*{dtype}", "O": f"*{dtype}", "CASE": "constexpr"}),
                target=target).asm["llir"]
            found = sorted(set(re.findall(r"= ((?:shl|ashr|lshr)[a-z ]* i32) ", llir)))
            stored = sorted(set(re.findall(r"st\.global\.b32[^(]*\(i32 ([a-z]+)", llir)))
            print(f"{dtype} {case}: " + (", ".join(found) if found
                                         else "no shift instruction; the stored value is " + ", ".join(stored)))

    print("\n== an integer stored through a narrow floating pointer")
    for src in ("i8", "i32", "u32", "i64"):
        for dst in ("bf16", "fp16"):
            ptx = compile(ASTSource(fn=copy, constexprs={}, signature={"A": f"*{src}", "O": f"*{dst}"}),
                          target=target).asm["ptx"]
            print(f"{src} -> {dst}: " + " ".join(named_instructions(ptx, "cvt")))

    print("\n== floating `%`: result type, then PTX")
    for a, b in (("fp32", "fp32"), ("bf16", "bf16"), ("fp16", "fp16"), ("bf16", "fp16"), ("bf16", "fp32"),
                 ("i32", "fp32"), ("fp32", "i32"), ("u32", "fp32"), ("i32", "bf16"), ("i32", "i32")):
        ptx = compile(ASTSource(fn=remainder, constexprs={}, signature={"A": f"*{a}", "B": f"*{b}", "O": "*fp32"}),
                      target=target).asm["ptx"]
        print(f"{a} % {b}: " + " ".join(named_instructions(ptx, "div|cvt|neg|fma|mul|sub|testp|selp")))

    print("\n== integer division and remainder: the LLVM instruction")
    print("LLVM defines sdiv, udiv, srem and urem only for a nonzero divisor; division by zero is undefined behaviour.")
    for dtype in ("i32", "u32"):
        for case in ("x // y", "x % y", "x // 0", "x % 0"):
            llir = compile(
                ASTSource(fn=integer_division, constexprs={"CASE": case},
                          signature={"A": f"*{dtype}", "B": f"*{dtype}", "O": f"*{dtype}", "CASE": "constexpr"}),
                target=target).asm["llir"]
            found = sorted(set(re.findall(r"= ((?:sdiv|udiv|srem|urem)[a-z ]* i32) ", llir)))
            stored = sorted(set(re.findall(r"st\.global\.b32[^(]*\(i32 ([a-z]+)", llir)))
            print(f"{dtype} {case}: " + (", ".join(found) if found
                                         else "no division instruction; the stored value is " + ", ".join(stored)))

    print("\n== a difference of nonnegative integers")
    ttir = compile(ASTSource(fn=signed_difference, constexprs={"N": 0}, signature={"O": "*i32", "N": "constexpr"}),
                   target=target).asm["ttir"]
    for line in ttir.splitlines():
        if "arith.subi" in line:
            print("  1 - pid: " + re.sub(r" loc\(.*", "", line.strip()))

    print("\n== uint32 arithmetic")
    ttir = compile(ASTSource(fn=unsigned_arith, constexprs={},
                             signature={"U": "*u32", "V": "*u32", "O": "*u32"}),
                   target=target).asm["ttir"]
    print("u + v, u - v, u * v, u // v, u % v, u << 3, u >> 3, u - 1, tl.where(u < v, u, v):")
    for line in ttir.splitlines():
        if re.search(r"arith\.(addi|subi|muli|divui|divsi|remui|remsi|shli|shrui|shrsi|cmpi|select)", line):
            print("  " + re.sub(r" loc\(.*", "", line.strip()))

    print("\n== Python float beside an fp64 tensor")
    ttir = compile(ASTSource(fn=float_beside_fp64, constexprs={},
                             signature={"A": "*fp64", "B": "*i32", "O": "*fp64", "P": "*i32"}),
                   target=target).asm["ttir"]
    print("x * 0.1, tl.where(c, x, 0.1), tl.maximum(x, 0.1), tl.minimum(0.1, x), x > 0.1:")
    for line in ttir.splitlines():
        if re.search(r"arith\.constant .* : f64|arith\.(mulf|select .* : f64|maxnumf|minnumf|cmpf)", line):
            print("  " + re.sub(r" loc\(.*", "", line.strip()))

    print("\n== a tl.static_range index in Python float arithmetic")
    keep = r"arith\.constant|arith\.(mulf|addf|divf|cmpf|extf|truncf)|tt\.fp_to_fp"
    for t in ("fp32", "bf16", "fp64"):
        ttir = compile(ASTSource(fn=static_index_arith, constexprs={}, signature={"A": f"*{t}", "O": f"*{t}"}),
                       target=target).asm["ttir"]
        print(f"{t} tensor, j = 3, with j * 0.1 as factor, addend, divisor, bound and branch:")
        for line in ttir.splitlines():
            if re.search(keep, line):
                print("  " + re.sub(r" loc\(.*", "", line.strip()))
    ttir = compile(ASTSource(fn=static_index_large, constexprs={}, signature={"A": "*fp32", "O": "*fp32"}),
                   target=target).asm["ttir"]
    print("fp32 tensor, j = 16777217, with j + 0.5 and j / 3:")
    for line in ttir.splitlines():
        if re.search(r"arith\.constant", line):
            print("  " + re.sub(r" loc\(.*", "", line.strip()))
    for label, fn in (("tl.full([2], j * 0.1, dtype=...)", static_index_fill),
                      ("tl.store(O, j * 0.1) and tl.store(O, tl.cast(j * 0.1, ...))", static_index_store)):
        for t in ("fp32", "bf16", "fp64"):
            ttir = compile(ASTSource(fn=fn, constexprs={}, signature={"O": f"*{t}"}), target=target).asm["ttir"]
            print(f"{label} into {t}:")
            for line in ttir.splitlines():
                if re.search(r"arith\.constant .*f(32|64|16)|arith\.(extf|truncf)|tt\.fp_to_fp", line):
                    print("  " + re.sub(r" loc\(.*", "", line.strip()))

    print("\n== loop index beside a Python float")
    for name, fn in (("range", range_index), ("tl.static_range", static_range_index)):
        ttir = compile(ASTSource(fn=fn, constexprs={"N": 3},
                                 signature={"A": "*fp32", "O": "*fp32", "N": "constexpr"}),
                       target=target).asm["ttir"]
        ops = [re.sub(r" loc\(.*", "", line.strip()) for line in ttir.splitlines()
               if re.search(r"scf\.for|sitofp|arith\.constant .* : f32|arith\.mulf", line)]
        print(f"{name}:")
        for op in ops:
            print("  " + op)

    ttir = compile(ASTSource(fn=launch_scalars, constexprs={},
                             signature={"A": "*fp32", "O": "*fp32", "n": "i32"}),
                   target=target).asm["ttir"]
    print("tl.program_id, tl.num_programs and a copy of a range index:")
    for line in ttir.splitlines():
        if re.search(r"sitofp|arith\.constant .* : f32|get_program|num_programs", line):
            print("  " + re.sub(r" loc\(.*", "", line.strip()))

    print("\n== Python float beside a narrow tensor")
    print("a literal just above a midpoint of the narrow type; rounded directly it is the upper")
    print("neighbour, through fp32 it is the midpoint and rounds to even (1.0, folded away)")
    for name, fn, dtype in (("1.00390626 * bf16", literal_bf16_midpoint, "bf16"),
                            ("1.0039072036743164 * bf16", literal_bf16_above, "bf16"),
                            ("1.00048829 * fp16", literal_fp16_midpoint, "fp16"),
                            ("1.0004892349243164 * fp16", literal_fp16_above, "fp16")):
        ttir = compile(ASTSource(fn=fn, constexprs={}, signature={"A": f"*{dtype}", "O": f"*{dtype}"}),
                       target=target).asm["ttir"]
        constants = [re.sub(r" loc\(.*", "", line.strip()) for line in ttir.splitlines() if "arith.constant" in line]
        print(f"{name}: " + ("; ".join(constants) if constants else "no constant and no multiplication (the factor is 1.0)"))

    print("\n== Python arithmetic on literals")
    print("fp32 of the double 0.1 * 0.3 is 0.029999999329447746; the fp32 product of the two")
    print("fp32 constants is 0.030000001192092896")
    for dtype in ("fp32", "bf16"):
        for case in ("x * (0.1 + 0.7)", "x * (1 / 3)", "x + 0.1 * 0.3"):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                ttir = compile(ASTSource(fn=literal_arithmetic, constexprs={"CASE": case},
                                         signature={"A": f"*{dtype}", "O": f"*{dtype}", "CASE": "constexpr"}),
                               target=target).asm["ttir"]
            constants = [re.sub(r" loc\(.*", "", line.strip()).split("= ")[1]
                         for line in ttir.splitlines() if "arith.constant" in line]
            print(f"{dtype}: {buffer.getvalue().strip()}: " + "; ".join(constants))
    ttir = compile(ASTSource(fn=narrow_full, constexprs={}, signature={"O": "*bf16"}), target=target).asm["ttir"]
    print("tl.full([4], 1.00390626, dtype=tl.bfloat16): " +
          "; ".join(re.sub(r" loc\(.*", "", line.strip()).split("= ")[1]
                    for line in ttir.splitlines() if "constant dense" in line))

    print("\n== comparison of a narrow tensor")
    for case in ("tl.where(y > 0.3, y, 0.3)", "tl.where(y > x, y, 0.3)",
                 "tl.where(y > 0, y, 0.3)", "tl.maximum(y, 0.3)"):
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                ttir = compile(ASTSource(fn=narrow_comparison, constexprs={"CASE": case},
                                         signature={"A": "*bf16", "B": "*fp32", "O": "*bf16", "CASE": "constexpr"}),
                               target=target).asm["ttir"]
            ops = [re.sub(r" loc\(.*", "", line.strip()).split("= ")[1] for line in ttir.splitlines()
                   if re.search(r"arith\.constant|arith\.cmpf|maxnumf", line)]
            print(f"bf16 y: {buffer.getvalue().strip()}: " + "; ".join(ops))
        except Exception as error:
            print(f"bf16 y: {case}: fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== Python float converted to bf16 in other positions")
    print("each is an fp32 constant 1.00390625, converted to bf16 afterwards (1.0)")
    for case in ("tl.load(..., other=1.00390626)", "tl.cast(1.00390626, tl.bfloat16)", "tl.store(p, 1.00390626)"):
        ttir = compile(ASTSource(fn=narrow_literal_positions, constexprs={"CASE": case},
                                 signature={"A": "*bf16", "O": "*bf16", "CASE": "constexpr"}),
                       target=target).asm["ttir"]
        ops = [re.sub(r" loc\(.*", "", line.strip()).split("= ")[1] for line in ttir.splitlines()
               if re.search(r"arith\.constant.*(f32|bf16)|tt\.fp_to_fp|arith\.truncf", line)]
        print(f"{case}: " + "; ".join(ops))

    ttir = compile(ASTSource(fn=big_integer_operand, constexprs={}, signature={"A": "*fp64", "O": "*fp64"}),
                   target=target).asm["ttir"]
    print("fp64 x * (9007199254740993 * 1.0): " +
          "; ".join(re.sub(r" loc\(.*", "", line.strip()).split("= ")[1]
                    for line in ttir.splitlines() if "arith.constant" in line) + "  (2^53)")

    print("\n== constants beside a narrow tensor")
    print("C is a constexpr float 0.3, y is bf16")
    for case in ("y * C", "C + y", "y / C", "tl.where(y > C, y, C)", "tl.maximum(y, C)", "y + tl.cast(C, tl.bfloat16)"):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            ttir = compile(ASTSource(fn=constexpr_beside_bf16, constexprs={"C": 0.3, "CASE": case},
                                     signature={"A": "*bf16", "O": "*bf16", "C": "constexpr", "CASE": "constexpr"}),
                           target=target).asm["ttir"]
        ops = [re.sub(r" loc\(.*", "", line.strip()).split("= ")[1] for line in ttir.splitlines()
               if re.search(r"arith\.constant|arith\.(divf|cmpf|truncf|maxnumf)", line)]
        print(f"{buffer.getvalue().strip()}: " + "; ".join(ops))

    print("\n== fp8 constants")
    for case in ("tl.full([2], 1.5, dtype=tl.float8e5)", "tl.full([2], 1.3, dtype=tl.float8e5)",
                 "tl.full([2], 1.125, dtype=tl.float8e5)", "tl.full([2], 464.0, dtype=tl.float8e5)",
                 "tl.full([2], 57344.0, dtype=tl.float8e5)", "tl.full([2], 0.0, dtype=tl.float8e5)",
                 "tl.load(..., other=1.5)", "tl.cast(1.5, tl.float8e5)", "tl.store(p, 1.5)"):
        constexprs = {"CASE": case}
        signature = {"A": "*fp8e5", "O": "*fp8e5", "CASE": "constexpr"}
        ops = [re.sub(r" loc\(.*", "", line.strip()).split("= ")[1]
               for line in source_ir(fp8_constant, constexprs, signature, target).splitlines()
               if re.search(r"arith\.constant .*(f32|f8E5M2)|arith\.truncf|tt\.fp_to_fp", line)]
        saved = os.dup(2)
        sink = os.open(os.devnull, os.O_WRONLY)
        os.dup2(sink, 2)
        try:
            compile(ASTSource(fn=fp8_constant, constexprs=constexprs, signature=signature), target=target)
            outcome = "compiles"
        except Exception:
            outcome = "does not compile"
        finally:
            os.dup2(saved, 2)
            os.close(sink)
            os.close(saved)
        print(f"{case}: {outcome}; source IR: " + "; ".join(ops))

    print("\n== square roots")
    for dtype in ("fp32", "bf16", "fp16"):
        for case in ("tl.sqrt", "tl.sqrt_rn"):
            try:
                ptx = compile(ASTSource(fn=root, constexprs={"CASE": case},
                                        signature={"A": f"*{dtype}", "O": f"*{dtype}", "CASE": "constexpr"}),
                              target=target).asm["ptx"]
                print(f"{case}({dtype}): " + " ".join(named_instructions(ptx, "sqrt")))
            except Exception as error:
                print(f"{case}({dtype}): fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== floor and ceil")
    for dtype in ("fp32", "bf16", "fp16"):
        for case in ("tl.floor", "tl.ceil"):
            try:
                ptx = compile(ASTSource(fn=rounding, constexprs={"CASE": case},
                                        signature={"A": f"*{dtype}", "O": f"*{dtype}", "CASE": "constexpr"}),
                              target=target).asm["ptx"]
                print(f"{case}({dtype}): " + " ".join(named_instructions(ptx, "cvt")))
            except Exception as error:
                print(f"{case}({dtype}): fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== int32 beside uint32")
    for case in ("i + u", "i - u", "u - u", "tl.maximum(i, u)", "tl.where(i < u, i, u)", "-u", "i // u", "i % u"):
        try:
            compile(ASTSource(fn=signedness, constexprs={"CASE": case},
                              signature={"I": "*i32", "U": "*u32", "CASE": "constexpr"}), target=target)
        except Exception as error:
            print(f"{case}: fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== reductions: result type (printed by the compiler)")
    for dtype in ("fp16", "bf16", "fp32", "i32", "i8", "u8"):
        for case in ("tl.max(x, axis=0)", "tl.min(x, axis=0)", "tl.sum(x, axis=0)", "tl.argmax(x, axis=0)",
                     "tl.max(x, axis=0) * x"):
            print(f"{dtype}: ", end="", flush=True)
            try:
                compile(ASTSource(fn=reduction_type, constexprs={"CASE": case},
                                  signature={"A": f"*{dtype}", "O": "*fp32", "CASE": "constexpr"}), target=target)
            except Exception as error:
                print(f"{case}: fails ({str(error).strip().splitlines()[-1][:60]})")

    print("\n== negative literals, Bool products and inline loads: result type")
    for case in ("pid + -1","pid * -1","tl.maximum(pid, -1)","pid > -1","tl.where(pid > 2, pid, -1)","(pid > 1) * 0.1","(pid > 1) * 2","tl.load(U) + 1","tl.load(U) + -1","tl.load(U) > -1","tl.maximum(tl.load(U), -1)","tl.where(pid > 0, tl.load(U), -1)","tl.load(L) + 1","tl.load(L).to(tl.float32)","tl.load(U) - tl.load(U + 1)"):
        try:
            compile(ASTSource(fn=integer_literals, constexprs={"CASE": case},
                              signature={"U": "*u32", "L": "*i64", "O": "*fp32", "CASE": "constexpr"}),
                    target=target)
        except Exception as error:
            print(f"{case}: fails ({str(error).strip().splitlines()[-1][:90]})")

    print("\n== uint32 beside a negative literal: comparison and extremum (source IR)")
    for case in ("u > -1", "u == -1", "tl.maximum(u, -1)", "tl.minimum(-2, u)", "(u > 1) * 2"):
        text = source_ir(unsigned_negative_literal, {"CASE": case}, {"U": "*u32", "O": "*u32", "CASE": "constexpr"},
                         target)
        found = re.findall(r"arith\.constant -?\d+ : i32|arith\.(?:cmpi \w+|maxui|minui|maxsi|minsi)", text)
        print("    " + " | ".join(dict.fromkeys(found)))

    print("\n== an integer beside a float: comparison, extremum, where, math (source IR)")
    for case in ("i < 2.5", "pid < 2.5", "i == 2.5", "i < x", "tl.clamp(i, 0, 5)", "tl.maximum(i, 2.5)",
                 "tl.where(i > 0, i, 0.5)", "tl.sqrt(i)", "tl.exp(i)"):
        try:
            text = source_ir(integer_beside_float, {"CASE": case},
                             {"I": "*i32", "X": "*fp32", "O": "*fp32", "CASE": "constexpr"}, target)
            found = re.findall(r"arith\.constant [-\d.e+]+ : f\d+|arith\.(?:cmp[if] \w+|sitofp|maxnumf|minnumf|select)", text)
            print("    " + " | ".join(dict.fromkeys(found)))
        except Exception as error:
            print(f"{case}: fails ({str(error).strip().splitlines()[-1][:80]})")

    print("\n== range loops: index after the loop, zero step, changed bound, negative step (source IR)")
    for case, step in (("index after", 1), ("step", 0), ("bound changes", 1), ("negative", 1)):
        text = source_ir(loop_facts, {"CASE": case, "S": step},
                         {"O": "*fp32", "n": "i32", "CASE": "constexpr", "S": "constexpr"}, target)
        lines = [re.sub(r" loc\(.*", "", line.strip()) for line in text.splitlines()
                 if re.search(r"ub\.poison|scf\.for|arith\.sitofp|arith\.constant 0 : i32|arith\.subi", line)]
        print(f"  {case}:")
        for line in lines:
            print("    " + line)

    print("\n== a variable assigned under a runtime if: accepted or rejected")
    for case in ("one branch only", "redefined in branch", "fp16 and fp32", "tensor and scalar", "same type"):
        try:
            source_ir(branch_types, {"CASE": case},
                      {"O": "*fp32", "H": "*fp16", "X": "*fp32", "n": "i32", "CASE": "constexpr"}, target)
            print(f"  {case}: accepted")
        except Exception as error:
            last = [line for line in str(error).strip().splitlines() if line.strip()][-1]
            print(f"  {case}: rejected: {last.strip()[:120]}")

    print("\n== a variable carried through a loop: accepted or rejected")
    for case in ("fp32 into fp16", "tensor into scalar", "float into int literal", "first assigned in loop",
                 "static_range changes type", "same type"):
        try:
            source_ir(loop_carried, {"CASE": case},
                      {"O": "*fp32", "H": "*fp16", "X": "*fp32", "n": "i32", "CASE": "constexpr"}, target)
            print(f"  {case}: accepted")
        except Exception as error:
            last = [line for line in str(error).strip().splitlines() if line.strip()][-1]
            print(f"  {case}: rejected: {last.strip()[:130]}")

    print("\n== a numeric scalar as an if condition (source IR)")
    for case in ("float", "integer", "tensor"):
        try:
            text = source_ir(scalar_condition, {"CASE": case},
                             {"O": "*fp32", "X": "*fp32", "n": "i32", "CASE": "constexpr"}, target)
            found = re.findall(r"arith\.cmp[if] \w+", text)
            print(f"  {case}: " + " | ".join(dict.fromkeys(found)))
        except Exception as error:
            last = [line for line in str(error).strip().splitlines() if line.strip()][-1]
            print(f"  {case}: rejected: {last.strip()[:120]}")

    print("\n== uint32 reductions: the combine operation and the extension of the result (source IR)")
    for case in ("sum", "max", "min"):
        text = source_ir(unsigned_reduction, {"CASE": case}, {"O": "*u32", "U": "*u32", "CASE": "constexpr"},
                         target)
        found = re.findall(r"arith\.(?:maxui|minui|maxsi|minsi)|arith\.ext[us]i %r\b|arith\.addi %a, %b : i32", text)
        print(f"  {case}: " + " | ".join(dict.fromkeys(found)))

    print("\n== unsigned widths: the integer instructions and the conversion of the result (source IR)")
    for case in ('w + 1', 'w + u', 'w + i', 'w > -1', 'tl.maximum(w, -1)', 'b + 1', 'b - 1', 'b * b', '-b', '~b', 'b << 1', 'b << u', 'b + u', 'b + i', 'b + N', 'h + b', 'b > -1', 'tl.maximum(b, 1)', 'tl.where(u > 1, b, 1)', 'tl.where(u > 1, b, i)', 'tl.sum(bs, axis=0)', 'tl.max(bs, axis=0)', 'tl.sum(ws, axis=0)', 'tl.max(ws, axis=0)', 'b + 300', 'b + -1'):
        try:
            text = source_ir(unsigned_widths, {"CASE": case, "N": 7},
                             {"O": "*fp32", "W": "*u64", "U": "*u32", "I": "*i32", "B": "*u8", "H": "*u16",
                              "CASE": "constexpr", "N": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:120]}")
            continue
        ops = re.findall(r"arith\.(addi|subi|muli|shli|xori|maxsi|maxui|minsi|minui|select|cmpi \w+|[us]itofp)\b[^\n]*?: (i\d+)", text)
        ops = [f"{name} {width}" for name, width in ops if width not in ("i128",)]
        print(f"  {case}: " + " | ".join(dict.fromkeys(ops)))

    print("\n== a Python integer beside an integer tensor: accepted or rejected")
    for case in ('b + 255', 'b + 256', 'b * 256', 'b // 300', 'b & 300', 'b << 300', '300 + b', 'b + -1', 'u + -1', 'u + 4294967295', 'u + 4294967296', 'tl.where(u > 1, b, 256)', 'b == 300', 'tl.maximum(b, 300)', 'u < -1', 'i + 2147483647', 'i + 2147483648', 'c + 200', 'c + -129'):
        try:
            source_ir(python_integer_range, {"CASE": case},
                      {"O": "*fp32", "U": "*u32", "I": "*i32", "B": "*u8", "CASE": "constexpr"}, target)
            print(f"  {case}: accepted")
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:110]}")

    print("\n== a variable assigned a literal, then assigned under control flow")
    for case in ('int then float in if', 'int then int tensor in if', 'int then int literal in if', 'int then float literal in if', 'float literal then float tensor in if', 'float literal then int tensor in if', 'int then float in loop', 'int then += float in loop', 'int then += int tensor in loop', 'int then += 1 in loop', 'float lit then += float in loop', 'float lit then += int tensor in loop', 'int then += float static', 'int then int in both', 'int vs float lit in both', 'int lit vs float tensor in both'):
        try:
            text = source_ir(literal_variable, {"CASE": case},
                             {"O": "*fp32", "X": "*fp32", "I": "*i32", "CASE": "constexpr"}, target)
            carried = re.findall(r"scf\.(?:if|for)[^\n]*-> \(([^)]*)\)", text)
            print(f"  {case}: accepted, carried type {carried}")
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:110]}")

    print("\n== tl.static_range is unrolled: types may change and names stay defined")
    for case in ('int tensor times float', 'first assigned in body, read after', 'index read after', 'zero iterations, read after', 'shape change', 'float to int'):
        try:
            text = source_ir(static_range_unrolled, {"CASE": case},
                             {"O": "*fp32", "X": "*fp32", "I": "*i32", "CASE": "constexpr"}, target)
            found = re.findall(r"arith\.(mulf|addf|sitofp|fptosi)\b|(scf\.for)", text)
            print(f"  {case}: accepted: " + " ".join(a or b for a, b in found))
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:110]}")

    print("\n== Bool (i1) operands: the instructions after the two comparisons (source IR)")
    for case in ('c + d', 'c - d', 'c * d', '-c', 'c < d', 'c == d', 'c + 1', 'c + 1.5', 'c * i', 'c * x', 'c * 2.0', 'c / d', 'i.to(tl.int1)', 'x.to(tl.int1)', 'c.to(tl.float32)', 'c.to(tl.int32)'):
        try:
            text = source_ir(boolean_arithmetic, {"CASE": case},
                             {"O": "*fp32", "X": "*fp32", "I": "*i32", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:110]}")
            continue
        ops = re.findall(r"arith\.(addi|subi|muli|andi|xori|addf|mulf|divf|extui|uitofp|sitofp|cmpi \w+|cmpf \w+)\b[^\n]*?: (i\d+|f\d+)", text)
        ops = [f"{name} {width}" for name, width in ops if width != "i64"]
        print(f"  {case}: " + " | ".join(ops[2:]))

    print("\n== a counter read after its loop: `while` against a `range` loop of the same shape (source IR)")
    for case in ("while i < n: ...; i += 1", "for i in range(i, n): ...; i += 1"):
        text = source_ir(while_counter, {"CASE": case},
                         {"O": "*i64", "I": "*i32", "N": "*i32", "CASE": "constexpr"}, target)
        loop = "scf.while" if "scf.while" in text else "scf.for"
        print(f"  {case}: {loop}; the value read after the loop is "
              + ("ub.poison" if "ub.poison" in text else "the counter"))

    print("\n== a signed tensor beside an unsigned one: conversions and instructions (source IR)")
    for signed, unsigned in (("i32", "u32"), ("i32", "u64"), ("i8", "u32"), ("i64", "u32"), ("i64", "u64"), ("i32", "u8")):
        print(f"  {signed} beside {unsigned}")
        for case in ('s + u', 'u - s', 's * u', 's // u', 's % u', 's / u', 's < u', 's == u', 's & u', 's >> u', 'u >> s', 's << u', 'tl.maximum(s, u)', 'tl.where(s > 0, s, u)'):
            try:
                text = source_ir(signed_beside_unsigned, {"CASE": case},
                                 {"O": "*i64", "S": "*" + signed, "U": "*" + unsigned, "CASE": "constexpr"}, target)
            except Exception as error:
                lines = [line for line in str(error).strip().splitlines() if line.strip()]
                print(f"    {case}: rejected: {lines[-1][:100]}")
                continue
            found = re.findall(r"= (?:arith|tt)\.(extsi|extui|bitcast|addi|subi|muli|andi|shrsi|shrui|shli|maxui|maxsi|select|cmpi \w+)\b[^\n]*?: ([^\n]*?) loc", text)
            found = [f"{name} {kind.replace('tensor<', '').replace('>', '')[:14]}" for name, kind in found]
            print(f"    {case}: " + " | ".join(found[:5]))

    print("\n== an integer literal variable carried through an `if` (source IR)")
    for first in (True, False):
        order = "a = 1; if c: a = i" if first else "a = i; if c: a = 1"
        for kind in ("i32", "i8", "i64", "u32"):
            try:
                text = source_ir(literal_branch_tensor, {"FIRST": first},
                                 {"O": "*i64", "I": "*" + kind, "FIRST": "constexpr"}, target)
                merged = re.search(r"scf\.if [^\n]*-> \((\w+)\)", text)
                print(f"  {order}, i is {kind}: accepted, the merged value is {merged.group(1) if merged else '?'}")
            except Exception as error:
                lines = [line for line in str(error).strip().splitlines() if line.strip()]
                print(f"  {order}, i is {kind}: rejected: {lines[-1][:110]}")
    for case in ("a + i", "a / 2", "a + x"):
        text = source_ir(literal_after_branch, {"CASE": case},
                         {"O": "*fp32", "X": "*fp32", "I": "*i32", "CASE": "constexpr"}, target)
        ops = re.findall(r"arith\.(addi|addf|divf|sitofp)\b[^\n]*?: (i\d+|f\d+)", text)
        print(f"  a = 1; if c: a = 2; r = {case}: " + " | ".join(f"{name} {kind}" for name, kind in ops if kind != "i64"))

    print("\n== an update of a variable, by its type (source IR, before the store converts)")
    for kind in ("i32", "u8", "u32", "bf16"):
        for case in ('a += 1', 'a = a + 1', 'a *= 3', 'a += 1.5', 'a /= 2', 'a = a / (2)'):
            text = source_ir(integer_update, {"CASE": case},
                             {"O": "*fp64", "I": "*" + kind, "CASE": "constexpr"}, target)
            ops = re.findall(r"arith\.(addi|muli|addf|mulf|divf|sitofp|uitofp|extf)\b[^\n]*?: (i\d+|f\d+|bf16)", text)
            ops = [f"{name} {width}" for name, width in ops if width != "i64"]
            while ops and ops[-1].split()[0] in ("sitofp", "uitofp", "extf"):
                ops.pop()
            print(f"  {kind}: {case}: " + " | ".join(ops))

    print("\n== Bool beside an unsigned value, `True`/`False`, and Bool maximum and reductions (source IR)")
    for case in ('c + u', 'u * c', 'tl.max(cs, axis=0)', 'i + True', 'u + True', 'c + True', 'c & True', 'i * False', 'tl.where(c, True, False)', 'c == True', 'tl.maximum(c, d)', 'tl.minimum(c, d)', 'c // d', 'c // i'):
        try:
            text = source_ir(boolean_constants, {"CASE": case},
                             {"O": "*i64", "I": "*i32", "U": "*u8", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:105]}")
            continue
        ops = re.findall(r"arith\.(addi|muli|andi|xori|ori|maxui|minui|maxsi|select|divui|extui|cmpi \w+)\b[^\n]*?: ([^\n]*?) loc", text)
        ops = [f"{name} {kind.replace('tensor<', '').replace('>', '')[:12]}" for name, kind in ops if "i64" not in kind]
        print(f"  {case}: " + " | ".join(ops[3:]))

    print("\n== `tl.full` with an integer type and a fill value outside its range (source IR)")
    for case in ('300 into uint8', '70000 into uint16', '200 into int8', '3000000000 into int32', '-1 into uint8', '1.5 into uint8'):
        try:
            text = source_ir(integer_fill, {"CASE": case}, {"O": "*i64", "CASE": "constexpr"}, target)
        except Exception as error:
            print(f"  {case}: rejected ({type(error).__name__})")
            continue
        constant = re.search(r"%f = arith\.constant (-?\d+) : (i\d+)", text)
        print(f"  {case}: the constant is {constant.group(1)} : {constant.group(2)}" if constant else f"  {case}: ?")

    print("\n== `a = 1`, then a branch assigns a program index (source IR)")
    for case in ("a = pid", "a = pid + 1", "a = n (an int32 argument)"):
        text = source_ir(literal_beside_program_id, {"CASE": case},
                         {"O": "*i64", "I": "*i32", "n": "i32", "CASE": "constexpr"}, target)
        joined = re.search(r"scf\.if [^\n]*-> \((\w+)\)", text)
        print(f"  {case}: accepted, the joined value is {joined.group(1) if joined else '?'}")

    print("\n== a load inside a stored value or `other`, integer `other`, and `tl.arange` lengths (source IR)")
    for case in ('store fp32 <- int32 load + 1', 'store fp32 <- bf16 load * 2.0', 'store bf16 <- int32 load', 'other = bf16 load, fp32 storage', 'other = int32 load, fp32 storage', 'other = 300, uint8 storage', 'other = -1, uint8 storage', 'other without mask', 'arange(0, 3)', 'arange(0, 6)', 'arange(2, 6)', 'arange(4, 4)'):
        try:
            text = source_ir(store_and_other, {"CASE": case},
                             {"X": "*fp32", "H": "*bf16", "I": "*i32", "U": "*u8", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:80]}")
            continue
        ops = re.findall(r"(?:arith|tt)\.(load|sitofp|uitofp|extf|truncf|trunci|fptosi|addi|mulf|make_range)\b[^\n]*?: ([^\n]*?) loc", text)
        ops = [f"{name} {kind.replace('tensor<', '').replace('>', '').replace('!tt.ptr<', '*')[:22]}" for name, kind in ops]
        print(f"  {case}: " + " | ".join(ops[1:]))

    print("\n== tl.dot operands: types and inner dimension (source IR, CUDA)")
    for case in ("bf16 x bf16", "bf16 x fp32", "int32 x int32", "fp32 x fp32, inner dimension 8",
                 "int8 x int8, inner dimension 16"):
        try:
            text = source_ir(dot_operands, {"CASE": case},
                             {"X": "*fp32", "H": "*bf16", "I": "*i32", "U": "*u8", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:80]}")
            continue
        result = re.search(r"tt\.dot[^\n]*-> (tensor<[^>]*>)", text) or re.search(r"tt\.dot[^\n]*: (tensor<[^>]*>)", text)
        print(f"  {case}: accepted, result {result.group(1) if result else '?'}")

    print("\n== Python-level forms: integer extremum with a literal, conditional expression, `return` (source IR)")
    for case in ("tl.minimum(i, 3)", "min(i, 3)", "tl.maximum(i, 0.5)", "x if i > 0 else x * 2",
                 "x if i > 0 else o", "0 < i < 5", "return inside a for loop", "return under if"):
        try:
            text = source_ir(python_forms, {"CASE": case}, {"X": "*fp32", "I": "*i32", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:90]}")
            continue
        ops = re.findall(r"arith\.(minsi|maxsi|minnumf|maxnumf|mulf|sitofp|select)\b[^\n]*?: ([^\n]*?) loc", text)
        ops = [f"{name} {kind.replace('tensor<', '').replace('>', '')[:14]}" for name, kind in ops]
        print(f"  {case}: accepted: " + " | ".join(ops))

    print("\n== arithmetic after an operation that only moves or accumulates elements (source IR)")
    for case in ("tl.flip(t, 0)", "tl.sort(t)", "tl.cumsum(t, 0)", "tl.cumprod(t, 0)", "tl.join(t, x)",
                 "tl.trans(m)", "tl.permute(m, (1, 0))", "tl.broadcast_to(t[None, :], (4, 4))",
                 "tl.ravel(m)", "tl.zeros_like(t)", "tl.reshape(m, (16,))"):
        for name in ("fp32", "bf16"):
            try:
                text = source_ir(after_structural, {"CASE": case}, {"X": "*" + name, "CASE": "constexpr"}, target)
            except Exception as error:
                lines = [line for line in str(error).strip().splitlines() if line.strip()]
                print(f"  {case} on {name}: rejected: {lines[-1][:90]}")
                continue
            adds = re.findall(r"%q(?:_\d+)? = arith\.(\w+)[^\n]*?: ([^\n]*?) loc", text)
            last = adds[-1] if adds else ("?", "?")
            print(f"  {case} on {name}: q = r + 1.0 is {last[0]} {last[1].replace('tensor<', '').replace('>', '')}")

    print("\n== a variable assigned a Python float (source IR)")
    for case in ("r = 0.1; r * 2.5", "r = 0.1; r * 3", "r = 0.1; i * r", "r = 0.1; h * r", "h * 0.1",
                 "r = 0.0; loop r = r + 1.5; r + 1.0", "r = 17.0 if i > 0 else 19.0; r * 2.5"):
        try:
            text = source_ir(float_literal_variable, {"CASE": case},
                             {"X": "*fp32", "H": "*bf16", "I": "*i32", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:90]}")
            continue
        lines = [re.sub(r" loc\(.*", "", line).strip() for line in text.splitlines()]
        rs = [line.split("=", 1)[1].strip() for line in lines if re.match(r"%r(_\d+)? = arith\.constant", line)]
        qs = [line.split("=", 1)[1].strip() for line in lines
              if re.match(r"%[qr](_\d+)? = arith\.(mulf|addf|sitofp|extf|select)", line)]
        print(f"  {case}: r is {rs[0] if rs else '-'}; then " + " | ".join(qs[:4]))

    print("\n== a variable assigned an integer literal (source IR)")
    for case in ("a = 1; u + a", "u + 1", "a = 300; u + a", "a = 3; h * a", "h * 3", "a = 3; a * 2.5",
                 "a = 3; a / 7", "a = 3; x * a", "a = 4; tl.arange(0, a)"):
        try:
            text = source_ir(integer_literal_variable, {"CASE": case},
                             {"X": "*fp32", "H": "*bf16", "U": "*u8", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:90]}")
            continue
        lines = [re.sub(r" loc\(.*", "", line).strip() for line in text.splitlines()]
        avar = [line.split("=", 1)[1].strip() for line in lines if re.match(r"%a(_\d+)? = arith\.constant", line)]
        ops = [line.split("=", 1)[1].strip().replace("tensor<", "").replace(">", "") for line in lines
               if re.match(r"%q(_\d+)? = arith\.(mulf|addf|divf|sitofp|extf|extui|addi)", line)]
        print(f"  {case}: a is {avar[0] if avar else '-'}; then " + " | ".join(ops[:4]))

    print("\n== a bf16 or fp16 tensor beside an integer tensor (source IR)")
    for case in ("f + v", "f * v", "f / v", "f % v", "f < v", "tl.maximum(f, v)"):
        row = []
        for float_name in ("bf16", "fp16"):
            for int_name in ("i32", "u8"):
                try:
                    text = source_ir(narrow_beside_integer, {"CASE": case},
                                     {"F": "*" + float_name, "V": "*" + int_name, "CASE": "constexpr"}, target)
                except Exception:
                    row.append(f"{float_name} beside {int_name}: rejected")
                    continue
                lines = [re.sub(r" loc\(.*", "", line).strip() for line in text.splitlines()
                         if re.match(r"\s*%q(_\d+)? = ", line)]
                kind = "bf16" if "xbf16" in lines[-1] else "f16" if "xf16" in lines[-1] else "f32"
                row.append(f"{float_name} beside {int_name}: computed in {kind}")
        print(f"  {case}: " + "; ".join(row))

    print("\n== atomics: the operand is converted to the element type (source IR)")
    for case in ("tl.atomic_add(X + o, i)", "tl.atomic_add(X + o, h)", "tl.atomic_add(H + o, x)",
                 "tl.atomic_add(H + o, 1.5)", "tl.atomic_add(I + o, 1)", "tl.atomic_add(I + o, 1.5)",
                 "tl.atomic_add(I + o, x)", "tl.atomic_xchg(I + o, 1.5)"):
        try:
            text = source_ir(atomic_operand, {"CASE": case},
                             {"X": "*fp32", "H": "*bf16", "I": "*i32", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:90]}")
            continue
        casts = re.findall(r"arith\.(sitofp|fptosi|extf|truncf)", text)
        kind = re.search(r"atomic_rmw (\w+)[^\n]*-> (?:tensor<4x)?(\w+)", text)
        print(f"  {case}: " + (" ".join(casts) or "no conversion") + f"; atomic_rmw {kind.group(1)} on {kind.group(2)}")

    print("\n== atomics: element types (source IR)")
    for op in ("add", "max", "min", "xor", "xchg"):
        row = []
        for name in ("fp32", "fp16", "bf16", "fp64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "i1"):
            try:
                text = source_ir(atomic_element, {"OP": op}, {"P": "*" + name, "OP": "constexpr"}, target)
                row.append(f"{name}: {re.search(r'atomic_rmw (\w+)', text).group(1)}")
            except Exception:
                row.append(f"{name}: rejected")
        print(f"  tl.atomic_{op}: " + ", ".join(row))

    print("\n== arithmetic on integer literals, and assigned floats outside the fp32 range (source IR)")
    for case in ("q = h * (1 + 2)", "r = 2 * 3; q = h * r", "r = -7 // 2; q = x + r",
                 "r = 1e-45; q = x * r", "r = 3e-39; q = x * r", "r = 1e40; q = x * r",
                 "r = 2e38; q = x * r", "q = x * 1e40",
                 "static_range: r = j * 0.1; q = x * r", "static_range: q = h * (j + 1)"):
        try:
            text = source_ir(integer_literal_arithmetic, {"CASE": case},
                             {"X": "*fp32", "H": "*bf16", "CASE": "constexpr"}, target)
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:90]}")
            continue
        constants = re.findall(r"arith\.constant (-?[0-9][^ ]*|0x[0-9A-F]+) : (\w+)", text)
        product = re.search(r"arith\.(mulf|addf) [^\n]*: (?:tensor<4x)?(\w+)", text)
        print(f"  {case}: constants " + ", ".join(f"{v} {t}" for v, t in constants if v not in ("0", "4"))
              + f"; {product.group(1)} on {product.group(2)}")

    print("\n== tl.broadcast_to and rank (source IR)")
    for case in ("tl.broadcast_to(s, [4, 4])", "tl.broadcast_to(x, [4, 4])", "tl.broadcast_to(x[None, :], [4, 4])",
                 "tl.broadcast_to(z, [4, 4, 4])", "tl.broadcast_to(1.5, [4, 4])", "z + x"):
        try:
            source_ir(broadcast_rank, {"CASE": case}, {"X": "*fp32", "CASE": "constexpr"}, target)
            print(f"  {case}: accepted")
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:90]}")

    print("\n== tl.where and tl.fma: Bool and integer operands (source IR)")
    print("c = x > 0.0 and d = x > 1.0 are Bool tensors")
    for case in ("tl.where(x, x, 0.0)", "tl.where(h, x, 0.0)", "tl.where(c, True, 0)", "tl.where(c, True, False)", "tl.where(c, True, 2.5)", "tl.where(c, True, x)", "tl.where(c, True, i)", "tl.where(c, d, 0)", "tl.where(c, d, i)", "tl.fma(x, i, x)", "tl.fma(i, x, x)", "tl.fma(x, x, u)", "tl.fma(x, c, x)"):
        try:
            text = source_ir(where_fma_operands, {"CASE": case},
                             {"X": "*fp32", "H": "*bf16", "I": "*i32", "U": "*u8", "CASE": "constexpr"}, target)
            found = [line for line in text.splitlines() if re.search(r"arith\.select|math\.fma", line)]
            result = re.sub(r" loc\(.*", "", found[-1]).split(":")[-1].strip() if found else "?"
            casts = " ".join(dict.fromkeys(re.findall(r"arith\.(sitofp|uitofp|extf|extui|cmpf une|cmpi ne)", text)))
            print(f"  {case}: {result}; conversions: {casts or 'none'}")
        except Exception as error:
            lines = [line for line in str(error).strip().splitlines() if line.strip()]
            print(f"  {case}: rejected: {lines[-1][:90]}")

    print("\n== math function names")
    for name in ("tanh", "tan", "atan", "cosh", "sinh", "exp", "log", "sqrt", "rsqrt", "sin", "cos", "erf"):
        print(f"{name}: tl={hasattr(tl, name)} tl.math={hasattr(tl.math, name)} "
              f"libdevice={hasattr(libdevice, name)}")


if __name__ == "__main__":
    main()
