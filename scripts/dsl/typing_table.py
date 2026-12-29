"""Writes the typing fixture of the Triton DSL from Triton 3.7.1 itself.

Every case is a small kernel. Triton's frontend builds and verifies its IR, and
one representative of every accepted kind of cell is compiled to the end
(nothing runs, so no GPU is needed). The fixture has one table for each
operation: rows and columns are operands, a cell is the type of the result with
the operations Triton emits, `-` when Triton rejects the kernel, or `!` when it
rejects the kernel but compiles it with the same operation in a place that the
optimizer removes.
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
import typing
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


class Written(typing.NamedTuple):
    """An operand that is written in the kernel, with its name in the fixture."""
    label: str
    text: str
    loads: tuple = ()


STRINGS = [Written("str:", '""'), Written("str:ab", '"ab"'), Written("str:b", '"b"')]
DTYPE = Written("dtype", "tl.float32")
# What Python and Triton hold beside numbers and tensors.
OBJECTS = STRINGS + [DTYPE, Written("dtype:int32", "tl.int32"), (1, 2), (), ("int32", "fp32")]
# The frontend rejects every kernel in which it looks at this operand.
BAD = Written("bad", "tl.math.sqrt(x_bad)", ("uint8",))


def dt(name):
    return SPELLING.get(name, "tl." + name)


def bits(value):
    return struct.pack(">d", value).hex()


def label(operand):
    """The name of an operand, or of a tuple of operands, in the fixture."""
    if isinstance(operand, Written):
        return operand.label
    if isinstance(operand, tuple):
        return "()" if operand == () else ",".join(f"({label(part)})" if type(part) is tuple and part else label(part) for part in operand)
    if isinstance(operand, bool):
        return f"bool:{int(operand)}"
    if isinstance(operand, int):
        # A long number is named by its length and its last 64 bits.
        long = operand.bit_length() > 256
        return f"long:{'-' if operand < 0 else ''}{operand.bit_length()}:{operand % 2**64:x}" if long else f"int:{operand}"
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
        if isinstance(operand, Written):
            for element in operand.loads:
                self.prelude.append(f"x_bad = tl.load({self.pointer(element)})")
            return operand.text
        if isinstance(operand, tuple):
            return "(" + "".join(self.use(part) + ", " for part in operand) + ")"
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

    def source(self, name, lines, removed):
        parameters = list(self.signature) + [f"{k}: tl.constexpr" for k in self.constants]
        if removed:
            lines = ["never = 0", "if never:"] + ["    " + line for line in lines]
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
    none. `trace` shows every recorded value and not only the last. `debug` is
    Triton's option of that name. `python` gives the cells without Triton."""

    def __init__(self, name, rows, columns, build, show="result", backend=True, trace=False, debug=False, python=None):
        self.name, self.rows, self.columns, self.build = name, rows, columns, build
        self.show, self.backend, self.trace, self.debug, self.python = show, backend, trace, debug, python

    def cell(self, answer):
        if self.python:
            return answer
        if answer.startswith("-"):
            return "!" if REMOVABLE in answer else "-"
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


class Name(str):
    """A row or column that is a word and not an element type."""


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
            if op == "<<" and isinstance(a, int) and a and isinstance(b, int) and 2**27 < b < 2**63:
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
    powers = PYTHON + [3, "int32", "fp32"]
    out.append(Table("pow", powers, powers, lambda c, a, b: None
                     if isinstance(a, int) and abs(a) > 1 and isinstance(b, int) and b > 2**20
                     else [f"record({c.use(a)} ** {c.use(b)})"]))
    others = [True, 2, 0.5, None, "int32", "*fp32"]
    pairs = [(a, b) for a in OBJECTS + others for b in OBJECTS + others
             if a in OBJECTS or b in OBJECTS]
    symbols = {name: op for op, name in BINARY.items()} | {"pow": "**"}
    out.append(Table("objects", list(map(Name, symbols)), pairs,
                     lambda c, op, p: [f"record({c.use(p[0])} {symbols[op]} {c.use(p[1])})"]))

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
    out.append(Table("text", [v for v in PYTHON + BOUNDS if not isinstance(v, str)], ["value"], None, python=lambda v, _: repr(v)))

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
        out.append(Table(name, single + OBJECTS, ["value"], unary(name, form),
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
    # The mask of every atomic, at one pointer (`scalar`) and at four or one in a tensor.
    pointers = {"scalar": "{p}", "tensor4": "{p} + tl.arange(0, 4)", "tensor1": "{p} + tl.arange(0, 1)"}
    masks = [(Name("atomic_" + op), t, Name(n)) for op in ATOMICS for t in TYPES for n in pointers]
    out.append(Table("atomic_mask", OPERANDS + OBJECTS, masks, lambda c, a, m: [
        f"record(tl.{m[0]}({pointers[m[2]].format(p=c.pointer(m[1]))}, 1, mask={c.use(a)}))"], show="type"))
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
    return out + visited_tables()


def visited_tables():
    """What Triton looks at: `BAD` is no error where it does not look."""
    out = []
    some = [True, False, 0, 3, 0.0, None, *STRINGS[:2], DTYPE, (1, 2), "int1", "int32", "*fp32", BAD]
    for name, word in (("bool_and3", "and"), ("bool_or3", "or")):
        out.append(value_table(name, [(a, b) for a in some for b in some], some,
                               lambda c, p, x, w=word: f"{c.use(p[0])} {w} {c.use(p[1])} {w} {c.use(x)}", show="all"))
    tests = [True, False, 0, 3, 0.5, None, *STRINGS[:2], DTYPE, (1, 2), "int1", "int32", "fp32", "*fp32", BAD]
    arms = [1, 2.5, None, STRINGS[1], DTYPE, "int32", "fp32", "*fp32", (1, "fp32"), BAD]
    pairs = [(a, b) for a in arms for b in arms]
    out.append(value_table("arms_expression", tests, pairs,
                           lambda c, t, p: f"{c.use(p[0])} if {c.use(t)} else {c.use(p[1])}", show="type"))
    out.append(Table("arms_statement", tests, pairs, lambda c, t, p: [
        f"if {c.use(t)}:", f"    v = {c.use(p[0])}", "else:", f"    v = {c.use(p[1])}", "record(v)"], show="type"))

    bodies = {"unset": "pass", "index": "v = i", "fp32": "v = 2.5", "bad": f"v = {BAD.text}"}
    limits = [(0,), (3,), (True,), (0.5,), ("int32",), (None,), (0, 0), (0, 3), (3, 0), (-1, 2), (2, None),
              (0, 4, 3), (4, 0, -3), (0, 4, -1), (4, 0, 1), (0, 4, 0), (0, 4, 0.5), (0, 4, "int32"), (0, 4, None)]

    def static_loop(c, limit, body):
        c.use(BAD)
        return ["v = 1", f"for i in tl.static_range({', '.join(map(c.use, limit))}):", "    record(i)",
                f"    {bodies[body]}", "record(v)"]
    out.append(Table("static_loop", limits, list(map(Name, bodies)), static_loop, show="type", trace=True))

    ends = {"return": ["return"], "return_in_true": ["if True:", "    return"], "return_in_false": ["if False:", "    return"],
            "nothing": ["pass"]}

    def after_return(c, end, last):
        return ["record(1)"] + ends[end] + [f"w = {c.use(last)}", "record(w)"]
    out.append(Table("after_return", list(map(Name, ends)), ["int32", BAD], after_return, show="type", trace=True, backend=False))

    messages = [Written("unset", ""), STRINGS[1], BAD]

    def checked(function):
        def build(c, test, message):
            tail = f", {c.use(message)}" if message.text else ""
            return [function.format(c.use(test) + tail), "record(1)"]
        return build
    for name, form in {"static_assert": "tl.static_assert({})", "assert": "assert {}"}.items():
        for debug in (False, True):
            out.append(Table(name + "_debug" * debug, tests, messages, checked(form), show="type", debug=debug))
    masks = [None, True, 1, "int1", "int32", BAD]
    for debug in (False, True):
        out.append(Table("device_assert" + "_debug" * debug, tests, masks, lambda c, t, m: [
            f"tl.device_assert({c.use(t)}, mask={c.use(m)})", "record(1)"], show="type", debug=debug))
    out.append(Table("assume", tests, ["value"], lambda c, t, _: [f"tl.assume({c.use(t)})", "record(1)"], show="type"))
    return out


# --------------------------------------------------------------------------
# Running Triton
# --------------------------------------------------------------------------

RECORDED = []


def is_tensor(operand):
    return isinstance(operand, str)


def lasting(value):
    """The operand that stands for a value which Triton knows."""
    if isinstance(value, str):
        return "str:" + value
    return "complex" if isinstance(value, complex) else label(value)


def describe(value):
    import triton.language as tl
    from triton.language import core
    if isinstance(value, core.constexpr):
        inner = value.value
        if isinstance(inner, core.dtype):
            return f"K dtype:{inner}"
        return "K " + lasting(inner)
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
    if isinstance(value, (bool, int, float, str)):
        return "K " + lasting(value)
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


def frontend(function, case, table):
    from triton._C.libtriton import ir
    from triton.compiler.compiler import ASTSource
    source = ASTSource(fn=function, signature=case.signature | {k: "constexpr" for k in case.constants},
                       constexprs=dict(case.constants))
    context = ir.context()
    ir.load_dialects(context)
    BACKEND.load_dialects(context)
    options = BACKEND.parse_options({"sanitize_overflow": False, "debug": table.debug})
    RECORDED.clear()
    module = source.make_ir(TARGET, options, BACKEND.get_codegen_implementation(options), BACKEND.get_module_map(), context)
    shown = ";".join(RECORDED) if table.trace else RECORDED[-1] if RECORDED else "void"
    return f"{shown} | {';'.join(operations(module))}".removesuffix(" | ")


def backend(function, case, table):
    import triton
    from triton.compiler.compiler import ASTSource
    source = ASTSource(fn=function, signature=case.signature | {k: "constexpr" for k in case.constants},
                       constexprs=dict(case.constants))
    triton.compile(source, target=TARGET, options={"debug": table.debug})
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
    rejected case and not the end of the run. `mode` is `frontend`, `whole`, or
    `removed`: to the end, with the case where the optimizer removes it."""
    index, mode, cells = job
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
        text.append(case.source(f"case{number}", lines, mode == "removed"))
        cases.append((case, table))
    path = folder / "cases.py"
    path.write_text("\n".join(text))
    spec = importlib.util.spec_from_file_location(f"typing_cases_{index}", path)
    module = importlib.util.module_from_spec(spec)
    module.show = {"frontend": lambda value, _: RECORDED.append(describe(value)), "whole": keep,
                   "removed": lambda value, _: None}[mode]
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
                            answer = (frontend if mode == "frontend" else backend)(function, case, table)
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


def run(cells, mode, workers):
    size = 150 if mode == "frontend" else 40
    jobs = [(n, mode, cells[i:i + size]) for n, i in enumerate(range(0, len(cells), size))]
    answers = {}
    with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        for done, found in pool.imap_unordered(run_chunk, jobs):
            answers.update(zip(done, found, strict=True))
    return answers


REMOVABLE = " (compiles where it is removed)"
# Tables whose columns are different functions, and tables whose functions emit
# operations that the cell does not show.
BY_COLUMN = {"math", "libdevice", "offset", "block_index", "descriptor_index"}
BY_CELL = {"reduce", "sum_dtype", "cumsum_dtype", "dot", "cdiv", "sigmoid"}


def collect(workers, log):
    """The answer of every cell: what the frontend shows, or a rejection by the
    frontend or by a later pass."""
    fixed = {(t.name, r, c): t.python(t.rows[r], t.columns[c]) for t in TABLES.values() if t.python
             for r in range(len(t.rows)) for c in range(len(t.columns))}
    cells = [(t.name, r, c) for t in TABLES.values() if not t.python for r in range(len(t.rows)) for c in range(len(t.columns))
             if t.build(Case(), t.rows[r], t.columns[c]) is not None]
    answers = run(cells, "frontend", workers)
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
    compiled = run([members[0] for members in kinds.values()], "whole", workers)
    failed = [cell for cell, answer in compiled.items() if answer.startswith("-")]
    removed = run(failed, "removed", workers)
    for members in kinds.values():
        first = members[0]
        if first in removed:
            for cell in members:
                answers[cell] = compiled[first] + ("" if removed[first].startswith("-") else REMOVABLE) + " after " + answers[cell]
    if log:
        with open(log, "w") as file:
            for (name, row, column), answer in answers.items():
                print(name, label(TABLES[name].rows[row]), label(TABLES[name].columns[column]), answer, sep="\t", file=file)
    return answers | fixed


CODES = string.ascii_letters + string.digits


def fixture(answers):
    lines = []
    for table in TABLES.values():
        lines += [f"# {table.name}", "| " + " ".join(label(c) for c in table.columns)]
        cells = [[table.cell(answers[key]) if (key := (table.name, r, c)) in answers else "~"
                  for c in range(len(table.columns))] for r in range(len(table.rows))]
        distinct = list(dict.fromkeys(cell for row in cells for cell in row if cell not in ("-", "!", "~")))
        wide = len(distinct) > len(CODES)
        codes = {cell: CODES[n // len(CODES)] + CODES[n % len(CODES)] if wide else CODES[n] for n, cell in enumerate(distinct)}
        codes |= {"-": "--" if wide else "-", "!": "!!" if wide else "!", "~": "~~" if wide else "~"}
        lines += [f"= {codes[cell]} {cell}" for cell in distinct]
        lines += [f"> {label(table.rows[r])} " + "".join(codes[cell] for cell in row) for r, row in enumerate(cells)]
    return HEADER + "\n".join(lines) + "\n\"\n\nend VeriTile.Tests.TypingRules\n"


HEADER = f"""/-! Written by `scripts/dsl/typing_table.py` from Triton {VERSION}; not edited by hand.

`#` starts the table of one operation, `|` lists its columns, `=` gives the text
of a code, and `>` is a row: an operand and one code for each column. `-` means
that Triton rejects the kernel, `!` that it compiles only where the optimizer
removes the operation, `~` that it was not run because Python would need too
much memory. -/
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
