"""Writes the typing fixture of the Triton DSL from Triton 3.7.1 itself.

Every case is a small kernel. Triton's frontend builds and verifies its IR, and
one representative of every accepted kind of cell is compiled to the end
(nothing runs, so no GPU is needed). The fixture has one table for each
operation: rows and columns are operands, a cell is the type of the result with
the operations Triton emits, or `-` when Triton rejects the kernel.
`tests/lean/TypingRules.lean` compares every cell with
`VeriTile/Triton/DSL/Types.lean`.

    python scripts/dsl/typing_table.py --write     # rewrites the fixture
    python scripts/dsl/typing_table.py --check     # fails if it would change

Run it with a Python that has Triton 3.7.1. The target is CUDA sm90.
"""
import argparse
import contextlib
import importlib.util
import io
import itertools
import math
import multiprocessing
import os
import pathlib
import re
import resource
import string
import struct
import sys
import tempfile
import warnings

warnings.simplefilter("ignore")

VERSION = "3.7.1"
FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "tests/lean/TypingRulesData.lean"

# The element types, as Triton prints them, and the pointer signature of each.
ELEMENTS = {"int1": "u1", "int8": "i8", "int16": "i16", "int32": "i32", "int64": "i64",
            "uint8": "u8", "uint16": "u16", "uint32": "u32", "uint64": "u64",
            "fp8e4nv": "fp8e4nv", "fp8e5": "fp8e5", "fp16": "fp16", "bf16": "bf16",
            "fp32": "fp32", "fp64": "fp64"}
SPELLING = {"fp8e4nv": "tl.float8e4nv", "fp8e5": "tl.float8e5", "fp16": "tl.float16",
            "bf16": "tl.bfloat16", "fp32": "tl.float32", "fp64": "tl.float64"}
TYPES = list(ELEMENTS)
POINTERS = ["*int32", "*fp32"]

# Python numbers: every kind, inside and outside the range of each type.
PYTHON = [True, False, 0, 1, -1, 100, 200, -200, 40000, 70000, 3000000000, -3000000000,
          2**40, 2**63, 2**64, 0.0, 0.5, -0.5, 1e-40, 1e300]
# The ends of every range of `to_tensor`, for the operations with one operand.
BOUNDS = [-0.0, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**63 - 1, 2**64 - 1, -2**31, -2**31 - 1,
          -2**63, -2**63 - 1, 2.0**-126, math.nextafter(2.0**-126, 0), (2 - 2**-23) * 2.0**127,
          math.nextafter((2 - 2**-23) * 2.0**127, math.inf), math.inf, -math.inf, math.nan, 2.0, 5e-324]


def dt(name):
    return SPELLING.get(name, "tl." + name)


def bits(value):
    return struct.pack(">d", value).hex()


def label(operand):
    """The name of an operand, or of a tuple of operands, in the fixture."""
    if isinstance(operand, tuple):
        return ",".join(f"({label(part)})" if isinstance(part, tuple) else label(part) for part in operand)
    if isinstance(operand, bool):
        return f"bool:{int(operand)}"
    if isinstance(operand, int):
        return f"int:{operand}"
    if isinstance(operand, float):
        return "float:" + ("7ff8000000000000" if math.isnan(operand) else bits(operand))
    return "none" if operand is None else operand


class Case:
    """Builds the source of one kernel from the operands that it names."""

    def __init__(self):
        self.signature, self.constants, self.prelude = {}, {}, []

    def pointer(self, element, tag=""):
        name = f"p_{element}{tag}"
        self.signature[name] = "*" + ELEMENTS[element]
        return name

    def use(self, operand, shape=None):
        """An expression for the operand; tensors are loaded before the case."""
        if isinstance(operand, str) and operand.startswith("*"):
            return self.pointer(operand[1:])
        if isinstance(operand, str) and operand.startswith("&"):
            name = f"b{len(self.prelude)}"
            base = self.pointer(operand[1:])
            self.prelude.append(f"{name} = tl.make_block_ptr({base}, [16, 32], [32, 1], [0, 0], [16, 32], [1, 0])")
            return name
        if isinstance(operand, str):
            name = f"x{len(self.prelude)}"
            address = self.pointer(operand)
            if shape:
                size = math.prod(shape)
                address = f"{address} + tl.reshape(tl.arange(0, {size}), {list(shape)})"
            self.prelude.append(f"{name} = tl.load({address})")
            return name
        name = f"k{len(self.constants)}"
        self.constants[name] = operand
        return name

    def source(self, name, lines):
        parameters = list(self.signature) + [f"{k}: tl.constexpr" for k in self.constants]
        body = self.prelude + ["tl.debug_barrier()"] + lines + ["tl.debug_barrier()"]
        return f"@triton.jit\ndef {name}({', '.join(parameters)}):\n" + "".join(
            "    " + line + "\n" for line in body)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

class Table:
    """`build(case, row, column)` returns the lines of one kernel; a line
    `record(e)` marks the value whose type the cell shows. No lines means a
    kernel that is not run, because its Python number has thousands of digits.
    `show` chooses the operations of a cell: `all`, `result` for those that are
    no conversion, `value` for the conversions of the first operand, `type` for
    none."""

    def __init__(self, name, rows, columns, build, show="result", backend=True):
        self.name, self.rows, self.columns, self.build = name, rows, columns, build
        self.show, self.backend = show, backend

    def cell(self, answer):
        if answer.startswith("-"):
            return "-"
        shown, _, emitted = answer.partition(" | ")
        found = emitted.split(";") if emitted else []
        if self.show == "result":
            found = [text for text in found if text.split(" ")[0] not in SHORT_CONVERSIONS]
        if self.show == "type":
            found = []
        if self.show == "value":
            found = list(itertools.takewhile(
                lambda text: text.split(" ")[0] in SHORT_CONVERSIONS - {"bitcast"}, found))
        return f"{shown} | {';'.join(found)}" if found else shown


def value_table(name, rows, columns, expression, **options):
    def build(case, row, column):
        return [f"record({expression(case, row, column)})"]
    return Table(name, rows, columns, build, **options)


OPERANDS = TYPES + POINTERS + ["&fp32"] + PYTHON + [None]
SMALL = ["int1", "int8", "int32", "uint32", "int64", "fp8e5", "fp16", "bf16", "fp32", "fp64", 1, 200, -1, 0.5, 1e-40]
FLOATS = [t for t in TYPES if t[:2] in ("fp", "bf")]
TUPLES = [("int32", "fp32"), ("uint32", "fp32"), ("int64", "fp32")]
NONE = None

BINARY = {"+": "add", "-": "sub", "*": "mul", "/": "truediv", "//": "floordiv", "%": "mod", "&": "and",
          "|": "or", "^": "xor", "<<": "shl", ">>": "shr", "<": "lt", "<=": "le", ">": "gt", ">=": "ge",
          "==": "eq", "!=": "ne"}
CALLS = {"where": "tl.where(c, {}, {})", "minimum": "tl.minimum({}, {})", "maximum": "tl.maximum({}, {})",
         "min": "min({}, {})", "max": "max({}, {})", "fdiv": "tl.fdiv({}, {})", "div_rn": "tl.math.div_rn({}, {})",
         "umulhi": "tl.math.umulhi({}, {})", "cdiv": "tl.cdiv({}, {})", "ifexp": "({} if c else {})",
         "bool_and": "({} and {})", "bool_or": "({} or {})"}
UNARY = {"neg": "-{}", "pos": "+{}", "invert": "~{}", "not": "not {}", "abs": "tl.abs({})",
         "assign": "{}", "to_tensor": "tl.to_tensor({})", "if_condition": None, "while_condition": None,
         "where_condition": "tl.where({}, one, one)", "ifexp_condition": "(1 if {} else 2)"}
MATH = ["exp", "exp2", "log", "log2", "sin", "cos", "sqrt", "rsqrt", "erf", "floor", "ceil", "sqrt_rn"]
LIBDEVICE = ["exp", "log", "expm1", "log1p", "rsqrt", "tanh", "tan", "atan", "cosh", "sinh", "erf",
             "llrint", "finitef", "isfinited"]
REDUCE = {"sum": "tl.sum({}, 0)", "max": "tl.max({}, 0)", "min": "tl.min({}, 0)",
          "max_indices": "tl.max({}, 0, return_indices=True)[0]", "min_indices": "tl.min({}, 0, return_indices=True)[0]",
          "max_index": "tl.max({}, 0, return_indices=True)[1]",
          "argmax": "tl.argmax({}, 0)", "argmin": "tl.argmin({}, 0)", "cumsum": "tl.cumsum({}, 0)",
          "cumprod": "tl.cumprod({}, 0)", "xor_sum": "tl.xor_sum({}, 0)", "reduce_or": "tl.reduce_or({}, 0)",
          "softmax": "tl.softmax({}, 0)", "sort": "tl.sort({})", "topk_all": "tl.topk({}, 16)",
          "topk": "tl.topk({}, 8)", "histogram": "tl.histogram({}, 8)", "gather_index": "tl.gather(y, {}, 0)",
          "flip": "tl.flip({}, 0)", "zeros_like": "tl.zeros_like({})", "trans": "{}[None, :].T"}
ATOMICS = ["add", "max", "min", "and", "or", "xor", "xchg"]


def tables():
    out = []

    def binary(op):
        def build(c, a, b):
            if op == "<<" and not is_tensor(a) and isinstance(b, int) and b > 2**12:
                return None
            return [f"record({c.use(a)} {op} {c.use(b)})"]
        return build
    for op, name in BINARY.items():
        out.append(Table(name, OPERANDS, OPERANDS, binary(op),
                         show="all" if name in ("mul", "truediv", "lt") else "result"))

    def call(form, conditional):
        def expression(c, a, b):
            if conditional:
                c.signature["p_int1"] = "*u1"
                c.prelude.append("c = tl.load(p_int1)")
            return form.format(c.use(a), c.use(b))
        return expression
    for name, form in CALLS.items():
        out.append(value_table(name, OPERANDS, OPERANDS, call(form, name in ("where", "ifexp")),
                               show="all" if name in ("where", "bool_and", "bool_or") else "result"))
    powers = [v for v in PYTHON if v not in (40000, 70000, 3000000000, -3000000000, 2**40, 2**63, 2**64)] + [3, "int32", "fp32"]
    out.append(value_table("pow", powers, powers, lambda c, a, b: f"{c.use(a)} ** {c.use(b)}"))

    # The conversion of a pointer offset is part of the cell.
    forms = {"p+k": "{p} + {k}", "k+p": "{k} + {p}", "p-k": "{p} - {k}", "k-p": "{k} - {p}"}
    out.append(value_table("offset", OPERANDS, list(forms),
                           lambda c, a, f: forms[f].format(k=c.use(a), p=c.use("*fp32")), show="all"))

    ends = SMALL
    pairs = [(a, b) for a in ends for b in ends]
    out.append(value_table("clamp", TYPES + [1, 0.5], pairs,
                           lambda c, x, p: f"tl.clamp({c.use(x)}, {c.use(p[0])}, {c.use(p[1])})"))
    out.append(value_table("fma", TYPES + [1, 0.5], pairs,
                           lambda c, x, p: f"tl.fma({c.use(x)}, {c.use(p[0])}, {c.use(p[1])})"))

    single = OPERANDS + BOUNDS

    def unary(name, form):
        def build(c, a, _):
            if name == "where_condition":
                c.prelude.append("one = 1")
            if name == "assign":
                return [f"v = {c.use(a)}", "record(v)"]
            if name == "if_condition":
                return [f"if {c.use(a)}:", "    v = 1", "else:", "    v = 2.0" if not is_tensor(a) else "    v = 2",
                        "record(v)"]
            if name == "while_condition":
                return [f"while {c.use(a)}:", "    tl.debug_barrier()", "record(1)"]
            return [f"record({form.format(c.use(a))})"]
        return build
    for name, form in UNARY.items():
        out.append(Table(name, single, ["value"], unary(name, form),
                         show="all" if name in ("not", "if_condition", "where_condition", "ifexp_condition", "to_tensor") else "result"))
    out.append(value_table("math", single, MATH, lambda c, a, f: f"tl.math.{f}({c.use(a)})"))
    out.append(value_table("libdevice", OPERANDS, LIBDEVICE, lambda c, a, f: f"libdevice.{f}({c.use(a)})"))
    out.append(value_table("libdevice_pow", OPERANDS, OPERANDS,
                           lambda c, a, b: f"libdevice.pow({c.use(a)}, {c.use(b)})"))
    out.append(value_table("sigmoid", OPERANDS, ["value"], lambda c, a, _: f"tl.sigmoid({c.use(a)})"))

    # Conversions: every step is part of the cell.
    out.append(value_table("cast", single, TYPES, lambda c, a, t: f"tl.cast({c.use(a)}, {dt(t)})", show="all"))
    out.append(value_table("to", OPERANDS, ["fp32"], lambda c, a, t: f"{c.use(a)}.to({dt(t)})", show="all"))
    out.append(value_table("cast_rtz", OPERANDS, TYPES,
                           lambda c, a, t: f'tl.cast({c.use(a)}, {dt(t)}, fp_downcast_rounding="rtz")', show="all"))
    out.append(value_table("cast_rtne", OPERANDS, TYPES,
                           lambda c, a, t: f'tl.cast({c.use(a)}, {dt(t)}, fp_downcast_rounding="rtne")', show="all"))
    out.append(value_table("bitcast", OPERANDS, TYPES,
                           lambda c, a, t: f"tl.cast({c.use(a)}, {dt(t)}, bitcast=True)", show="all"))
    out.append(value_table("full", single, TYPES, lambda c, a, t: f"tl.full([4], {c.use(a)}, {dt(t)})", show="all"))

    # Memory.
    def load_other(c, a, t):
        return [f"record(tl.load({c.pointer(t)}, mask={c.use(True)}, other={c.use(a)}))"]
    out.append(Table("load_other", OPERANDS, TYPES, load_other, show="all"))
    out.append(Table("load_mask", OPERANDS, ["value"],
                     lambda c, a, _: [f"record(tl.load({c.pointer('fp32')}, mask={c.use(a)}, other=0.0))"], show="all"))
    out.append(Table("load", ["*" + t for t in TYPES] + ["&" + t for t in TYPES] + ["int32", 1], ["value"],
                     lambda c, a, _: [f"record(tl.load({c.use(a)}))"], show="all"))
    out.append(Table("store", OPERANDS, TYPES, lambda c, a, t: [f"tl.store({c.pointer(t)}, {c.use(a)})"], show="all"))
    out.append(Table("store_mask", OPERANDS, ["value"],
                     lambda c, a, _: [f"tl.store({c.pointer('fp32')}, 1.0, mask={c.use(a)})"], show="all"))
    out.append(Table("store_block", OPERANDS, TYPES,
                     lambda c, a, t: [f"tl.store({c.use('&' + t)}, {c.use(a, None)})"], show="all"))
    out.append(Table("store_atomic_mask", OPERANDS, ["value"],
                     lambda c, a, _: [f"record(tl.atomic_add({c.pointer('fp32')}, 1.0, mask={c.use(a)}))"], show="all"))
    for op in ATOMICS:
        out.append(Table("atomic_" + op, OPERANDS, TYPES,
                         lambda c, a, t, op=op: [f"record(tl.atomic_{op}({c.pointer(t)}, {c.use(a)}))"], show="value"))
    cas = [(a, b) for a in TYPES + [1, -1, 200, 3000000000, 2**40, True, 0.5] for b in ("same", "int32", "uint32", "fp32", 1, 0.5)]
    out.append(Table("atomic_cas", TYPES, cas,
                     lambda c, t, p: [f"record(tl.atomic_cas({c.pointer(t)}, {c.use(p[0])}, {c.use(p[0] if p[1] == 'same' else p[1])}))"]))

    # Block pointers and tensor descriptors.
    place = {"offset": "record(tl.make_block_ptr({p}, [16, 32], [32, 1], [{k}, 0], [16, 32], [1, 0]))",
             "shape": "record(tl.make_block_ptr({p}, [{k}, 32], [32, 1], [0, 0], [16, 32], [1, 0]))",
             "stride": "record(tl.make_block_ptr({p}, [16, 32], [{k}, 1], [0, 0], [16, 32], [1, 0]))",
             "advance": "record(tl.advance(tl.make_block_ptr({p}, [16, 32], [32, 1], [0, 0], [16, 32], [1, 0]), [{k}, 0]))"}
    out.append(Table("block_index", OPERANDS + BOUNDS, list(place),
                     lambda c, a, f: [place[f].format(k=c.use(a), p=c.pointer("fp32"))], show="all"))
    out.append(Table("block_base", ["*" + t for t in TYPES] + ["&fp32", "int32"], ["value"],
                     lambda c, a, _: [f"record(tl.make_block_ptr({c.use(a)}, [16, 32], [32, 1], [0, 0], [16, 32], [1, 0]))"]))
    make = "tl.make_tensor_descriptor({p}, [{shape}, 32], [{stride}, 1], [16, 32])"
    parts = {"shape": "record(" + make + ".load([0, 0]))", "stride": "record(" + make + ".load([0, 0]))",
             "offset": "record(" + make + ".load([{k}, 0]))"}
    out.append(Table("descriptor_index", OPERANDS + BOUNDS, list(parts), lambda c, a, f: (lambda k: [
        parts[f].format(p=c.pointer("fp32"), k=k, shape=k if f == "shape" else "16",
                        stride=k if f == "stride" else "32")])(c.use(a)), show="all"))
    descriptor = "tl.make_tensor_descriptor({p}, [16, 32], [32, 1], [16, 32])"
    out.append(Table("descriptor_load", TYPES, ["value"],
                     lambda c, t, _: [f"record({descriptor.format(p=c.pointer(t))}.load([0, 0]))"]))
    for method in ("store", "atomic_add"):
        out.append(Table("descriptor_" + method, TYPES, TYPES,
                         lambda c, a, t, m=method: [f"d = {descriptor.format(p=c.pointer(t))}",
                                                    f"d.{m}([0, 0], {c.use(a, (16, 32))})"], show="all"))

    # Reductions, scans and products of blocks.
    def reduction(c, t, f):
        if f == "gather_index":
            c.prelude.append(f"y = tl.load({c.pointer('fp32')} + tl.arange(0, 16))")
        return f"{REDUCE[f].format(c.use(t, (16,)))}"
    out.append(value_table("reduce", TYPES, list(REDUCE), reduction))
    for name in ("sum", "cumsum"):
        out.append(value_table(name + "_dtype", TYPES, TYPES,
                               lambda c, a, t, n=name: f"tl.{n}({c.use(a, (16,))}, 0, dtype={dt(t)})"))
    outs = ["default", "fp16", "bf16", "fp32", "fp64", "int32"]

    def dot(c, a, column):
        b, target, acc = column
        x, y = c.use(a, (32, 32)), c.use(b, (32, 32))
        extra = "" if target == "default" else f", out_dtype={dt(target)}"
        if acc:
            extra += f", acc={c.use(acc, (32, 32))}"
        return f"tl.dot({x}, {y}{extra})"
    out.append(value_table("dot", TYPES, [(b, o, "") for b in TYPES for o in ("default",)] +
                           [("same", o, "") for o in outs[1:]] +
                           [("same", o, a) for o in ("default", "fp16", "fp32", "fp64", "int32") for a in ("fp16", "bf16", "fp32", "fp64", "int32")],
                           lambda c, a, col: dot(c, a, (a if col[0] == "same" else col[0], col[1], col[2]))))
    for name, form in {"cat": "tl.cat({}, {}, can_reorder=True)", "join": "tl.join({}, {})"}.items():
        out.append(value_table(name, TYPES, TYPES,
                               lambda c, a, b, f=form: f.format(c.use(a, (16,)), c.use(b, (16,)))))
    out.append(value_table("arange", [0, 1, -8, 8, 2**31, 2**40, True, 0.0, "int32"], [8, 16, 9, 7, 2**31, 0.5, "int32"],
                           lambda c, a, b: f"tl.arange({c.use(a)}, {c.use(b)})"))

    # `range` gives the index and the type in which the loop counts.
    def loop(form):
        def build(c, a, b):
            return [f"for i in {form.format(a=c.use(a), b=c.use(b))}:", "    record(i)", "    tl.debug_barrier()"]
        return build
    out.append(Table("range", OPERANDS, OPERANDS, loop("range({a}, {b})"), show="all"))
    out.append(Table("range_step", ["int1", "int8", "uint8", "int32", "uint32", "int64", "uint64", "fp32", 0, 3000000000],
                     TYPES + [1, 2, -1, -3000000000, 3000000000, True, 0.5], loop("range({a}, 10, {b})"), show="all"))
    out.append(Table("static_range", ["int32", True, 0, 4, 0.5], ["int32", 0, 3, 0.5], lambda c, a, b: [
        f"for i in tl.static_range({c.use(a)}, {c.use(b)}):", "    pass", "record(1)"]))

    # Names after a run-time `if`, `for` and `while`.
    values = ["unset", "int32", "uint32", "int64", "fp32", "*fp32", "*int32", NONE, "dtype", 5, 7, "constexpr:5", "constexpr:none"] + TUPLES

    def assign(c, value):
        if value == "unset":
            return None
        if value == "dtype":
            return "tl.float32"
        if isinstance(value, tuple):
            return "(" + ", ".join(c.use(v) for v in value) + ")"
        return "None" if value is None else c.use(value)

    def before(c, value):
        if value == "unset":
            return []
        if value in ("constexpr:5", "constexpr:none"):
            c.constants["v"] = 5 if value == "constexpr:5" else None
            return []
        return [f"v = {assign(c, value)}"]
    arms = [v for v in values if not str(v).startswith("constexpr")]

    def branch(c, start, column):
        c.signature["p_int1"] = "*u1"
        c.prelude.append("c = tl.load(p_int1)")
        head = before(c, start)
        one, two = (assign(c, v) for v in column)
        lines = head + ["if c:", f"    v = {one}" if one else "    pass", "else:", f"    v = {two}" if two else "    pass"]
        return lines + ["record(v)"]
    out.append(Table("branch", values, [(a, b) for a in arms for b in arms], branch, backend=False))

    def looped(kind):
        def build(c, start, value):
            c.signature["p_int1"] = "*u1"
            c.prelude.append("c = tl.load(p_int1)")
            head = before(c, start)
            new = assign(c, value)
            return head + ["for i in range(0, 3):" if kind == "for" else "while c:",
                           f"    v = {new}" if new else "    pass", "record(v)"]
        return build
    for kind in ("for", "while"):
        out.append(Table("loop_" + kind, values, arms, looped(kind), show="type", backend=False))
    return out


# --------------------------------------------------------------------------
# Running Triton
# --------------------------------------------------------------------------

RECORDED = []


def is_tensor(operand):
    return isinstance(operand, str)


def describe(value):
    import triton.language as tl
    from triton.language import core
    if isinstance(value, core.constexpr):
        inner = value.value
        if isinstance(inner, core.dtype):
            return f"K dtype:{inner}"
        return "K " + label(inner)
    if isinstance(value, tl.tuple if hasattr(tl, "tuple") else core.tuple):
        return "(" + ", ".join(describe(v) for v in value.values) + ")"
    if isinstance(value, core.tensor):
        scalar = value.type.scalar
        if scalar.is_ptr():
            element = scalar.element_ty
            return ("&" + str(element.element_ty)) if element.is_block() else "*" + str(element)
        return str(scalar)
    if value is None:
        return "none"
    if isinstance(value, core.dtype):
        return f"dtype:{value}"
    raise AssertionError(f"no description for {type(value)}")


def keep(value, semantic):
    """Stores the value, so that no pass removes the case as unused."""
    from triton.language import core
    if not isinstance(value, core.tensor) or value.type.scalar.is_ptr():
        return
    element = value.type.scalar
    address = semantic.cast(semantic.scalar_constant(4096, core.int64), core.pointer_type(element))
    semantic.store(semantic.splat(address, list(value.type.shape)) if value.type.is_block() else address,
                   value, None, (), "", "")


CONVERSIONS = {"arith.extsi", "arith.extui", "arith.trunci", "arith.sitofp", "arith.uitofp", "arith.fptosi", "arith.fptoui",
               "arith.extf", "arith.truncf", "arith.bitcast", "tt.fp_to_fp", "tt.bitcast", "tt.ptr_to_int", "tt.int_to_ptr"}
SHORT_CONVERSIONS = {name.split(".")[1] for name in CONVERSIONS}
IGNORED = {"arith.constant", "tt.splat", "scf.yield", "tt.call", "tt.broadcast", "tt.expand_dims", "tt.reshape",
           "ttg.barrier", "tt.make_tensor_ptr", "tt.advance", "tt.make_tensor_descriptor", "tt.descriptor_load",
           "tt.descriptor_store", "tt.descriptor_reduce", "tt.reduce.return", "tt.scan.return", "tt.return", "ub.poison", "scf.condition", "tt.make_range", "tt.trans"}


def scalar_type(text):
    text = text.strip()
    match = re.fullmatch(r"tensor<(?:\d+x)*(.+?)(?:, #.*)?>", text)
    if match:
        text = match.group(1)
    return re.sub(r"!tt\.ptr<(.*?)(?:, \d+)?>", lambda m: "*" + scalar_type(m.group(1)), text)


def operations(module):
    """The operations between the two barriers, each with its type."""
    lines = [re.sub(r" loc\(.*$", "", line).strip() for line in str(module).split("\n")]
    marks = [n for n, line in enumerate(lines) if line.startswith("ttg.barrier")]
    found = []
    for line in lines[marks[0] + 1:marks[-1]] if len(marks) > 1 else []:
        line = re.sub(r"^%[\w:#, ]+? = ", "", line)
        match = re.match(r'"?([a-z_0-9]+\.[\w.]+)"?', line)
        if not match or match.group(1) in IGNORED:
            continue
        name = match.group(1)
        types = line.rsplit(" : ", 1)[-1].removesuffix(" {") if " : " in line else ""
        if name in ("scf.if", "scf.while", "tt.reduce", "tt.scan"):
            continue
        short = name.split(".", 1)[1]
        choice = re.match(r"[\w.]+ ([a-z]+), ", line)
        if short in ("cmpi", "cmpf", "atomic_rmw") and choice:
            short += "." + choice.group(1)
        if name in CONVERSIONS:
            source, target = (scalar_type(t) for t in re.split(r" to | -> ", types))
            if source == target:
                continue
            rounding = re.search(r"rounding = (\w+)", line)
            short += f" {source} {target}" + (" " + rounding.group(1) if rounding else "")
        elif types:
            operands = types.lstrip("(").split(" -> ")[0]
            short += " " + scalar_type(re.split(r", |\)| \* ", operands)[0])
        found.append(short)
    return found


def frontend(function, case):
    from triton._C.libtriton import ir
    from triton.compiler.compiler import ASTSource
    source = ASTSource(fn=function, signature=case.signature | {k: "constexpr" for k in case.constants},
                       constexprs=dict(case.constants))
    context = ir.context()
    ir.load_dialects(context)
    BACKEND.load_dialects(context)
    options = BACKEND.parse_options({"sanitize_overflow": False})
    RECORDED.clear()
    module = source.make_ir(TARGET, options, BACKEND.get_codegen_implementation(options), BACKEND.get_module_map(), context)
    shown = RECORDED[-1] if RECORDED else "void"
    return f"{shown} | {';'.join(operations(module))}".removesuffix(" | ")


def backend(function, case):
    import triton
    from triton.compiler.compiler import ASTSource
    source = ASTSource(fn=function, signature=case.signature | {k: "constexpr" for k in case.constants},
                       constexprs=dict(case.constants))
    triton.compile(source, target=TARGET)
    return "ok"


def start_triton():
    global TARGET, BACKEND
    # No case needs much memory; a wrong one must not take the machine down.
    resource.setrlimit(resource.RLIMIT_DATA, (8 * 2**30, 8 * 2**30))
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import compiler
    if triton.__version__ != VERSION:
        sys.exit(f"typing_table.py needs Triton {VERSION}, found {triton.__version__}")
    TARGET = GPUTarget("cuda", 90, 32)
    BACKEND = compiler.make_backend(TARGET)


TABLES = {}


def run_chunk(job):
    """Runs cases in a child process, so that a crash inside MLIR is one
    rejected case and not the end of the run."""
    index, whole, cells = job
    start_triton()
    folder = pathlib.Path(tempfile.mkdtemp(prefix="typing_table_"))
    os.environ["TRITON_CACHE_DIR"] = str(folder / "cache")
    text = ["import triton, triton.language as tl", "from triton.language.extra import libdevice", "from triton.language import core",
            "@core.builtin\ndef record(value, _semantic=None):\n    show(value, _semantic)\n"]
    cases = []
    for number, (name, row, column) in enumerate(cells):
        case = Case()
        table = TABLES[name]
        lines = table.build(case, table.rows[row], table.columns[column])
        text.append(case.source(f"case{number}", lines))
        cases.append((case, table))
    path = folder / "cases.py"
    path.write_text("\n".join(text))
    spec = importlib.util.spec_from_file_location(f"typing_cases_{index}", path)
    module = importlib.util.module_from_spec(spec)
    module.show = keep if whole else lambda value, _: RECORDED.append(describe(value))
    spec.loader.exec_module(module)
    results = folder / "results"
    done = 0
    while done < len(cells):
        child = os.fork()
        if child == 0:
            with open(results, "a") as log, open(os.devnull, "w") as null:
                os.dup2(null.fileno(), 1)
                os.dup2(null.fileno(), 2)
                for number in range(done, len(cells)):
                    case, table = cases[number]
                    function = getattr(module, f"case{number}")
                    try:
                        with contextlib.redirect_stderr(io.StringIO()):
                            answer = backend(function, case) if whole else frontend(function, case)
                    except Exception as error:
                        answer = "- " + type(error).__name__ + ": " + " ".join(str(error).split())[-160:]
                    log.write(answer.replace("\n", " ") + "\n")
                    log.flush()
            os._exit(0)
        _, status = os.waitpid(child, 0)
        done = len(results.read_text().splitlines()) if results.exists() else 0
        if status != 0 and done < len(cells):
            with open(results, "a") as log:
                log.write("- crash\n")
            done += 1
    answers = results.read_text().splitlines()
    for file in sorted(folder.rglob("*"), reverse=True):
        file.unlink() if file.is_file() else file.rmdir()
    folder.rmdir()
    return cells, answers


def run(cells, whole, workers):
    size = 40 if whole else 150
    jobs = [(n, whole, cells[i:i + size]) for n, i in enumerate(range(0, len(cells), size))]
    answers = {}
    with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        for done, found in pool.imap_unordered(run_chunk, jobs):
            answers.update(zip(done, found, strict=True))
    return answers


# Tables whose columns are different functions, and tables whose functions emit
# operations that the cell does not show.
BY_COLUMN = {"math", "libdevice", "offset", "block_index", "descriptor_index"}
BY_CELL = {"reduce", "sum_dtype", "cumsum_dtype", "dot", "cdiv", "sigmoid"}


def collect(workers, log):
    """The answer of every cell: what the frontend shows, or a rejection by the
    frontend or by a later pass."""
    cells = [(t.name, r, c) for t in TABLES.values() for r in range(len(t.rows)) for c in range(len(t.columns))
             if t.build(Case(), t.rows[r], t.columns[c]) is not None]
    answers = run(cells, False, workers)
    # What the later passes reject depends on the emitted operations and their
    # types, so one cell of each kind is compiled to the end. For fp8 it also
    # depends on the constants, which may fold the operation away.
    kinds = {}
    for cell in cells:
        name, row, column = cell
        if TABLES[name].backend and not answers[cell].startswith("-"):
            table = TABLES[name]
            alone = name in BY_CELL or "fp8" in f"{table.rows[row]} {table.columns[column]}"
            part = (row, column) if alone else column if name in BY_COLUMN else None
            kinds.setdefault((name, answers[cell], part), []).append(cell)
    compiled = run([members[0] for members in kinds.values()], True, workers)
    for members in kinds.values():
        if compiled[members[0]].startswith("-"):
            for cell in members:
                answers[cell] = compiled[members[0]] + " after " + answers[cell]
    if log:
        with open(log, "w") as file:
            for (name, row, column), answer in answers.items():
                print(name, label(TABLES[name].rows[row]), label(TABLES[name].columns[column]), answer, sep="\t", file=file)
    return answers


CODES = string.ascii_letters + string.digits


def fixture(answers):
    lines = []
    for table in TABLES.values():
        lines += [f"# {table.name}", "| " + " ".join(label(c) for c in table.columns)]
        cells = [[table.cell(answers[key]) if (key := (table.name, r, c)) in answers else "~"
                  for c in range(len(table.columns))] for r in range(len(table.rows))]
        distinct = list(dict.fromkeys(cell for row in cells for cell in row if cell not in "-~"))
        wide = len(distinct) > len(CODES)
        codes = {cell: CODES[n // len(CODES)] + CODES[n % len(CODES)] if wide else CODES[n] for n, cell in enumerate(distinct)}
        codes |= {"-": "--" if wide else "-", "~": "~~" if wide else "~"}
        lines += [f"= {codes[cell]} {cell}" for cell in distinct]
        lines += [f"> {label(table.rows[r])} " + "".join(codes[cell] for cell in row) for r, row in enumerate(cells)]
    return HEADER + "\n".join(lines) + "\n\"\n\nend VeriTile.Tests.TypingRules\n"


HEADER = f"""/-! Written by `scripts/dsl/typing_table.py` from Triton {VERSION}; not edited by hand.

`#` starts the table of one operation, `|` lists its columns, `=` gives the text
of a code, and `>` is a row: an operand and one code for each column. `-` means
that Triton rejects the kernel, `~` that it was not run. -/
namespace VeriTile.Tests.TypingRules

def typingTables : String := "
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="rewrite the fixture")
    mode.add_argument("--check", action="store_true", help="fail if the fixture would change")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--log", help="also write every answer of Triton, with its error, to this file")
    options = parser.parse_args()
    TABLES.update((table.name, table) for table in tables())
    text = fixture(collect(options.workers, options.log))
    if options.write:
        FIXTURE.write_text(text)
    elif FIXTURE.read_text() != text:
        sys.exit(f"{FIXTURE} differs from what Triton {VERSION} gives")


if __name__ == "__main__":
    main()
