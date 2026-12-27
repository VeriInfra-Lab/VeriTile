#!/usr/bin/env python3
"""Rewrite kernel bodies that use spellings of Lean into Triton source.

    python3 scripts/convert_source_text.py FILE...            rewrite in place
    python3 scripts/convert_source_text.py --check FILE...    write nothing

Inside `triton { ... }`:

* `$(name)` and `$(12)` become the name and the number, `$(a * b)` becomes
  `(a * b)`, `$((r : ℝ))` becomes `r`;
* `:=` becomes `=`, `tl.if` and `tl.for` become `if` and `for`, and `tl.for i in n` and
  `tl.static_range i in n` become `for i in tl.static_range(n)`;
* a cast of a constexpr number, `$(4.0).to(d)` or `$(n).to(d)`, becomes
  `tl.cast(4.0, d)`, `tl.bitcast(x, d)` becomes `tl.cast(x, d, bitcast=True)`,
  and `tl.toReal(x)` becomes `tl.cast(x, tl.float32)`, the conversion that
  Triton makes;
* `tl.arange(n)` becomes `tl.arange(0, n)`, and `-inf` becomes `-float("inf")`;
* `tl.load(X, dtype=d)` becomes `tl.load(X)` when the header declares `X` with
  the element type `d`;
* `true` and `false` become `True` and `False`;
* braces around a suite become `:` and an indented block;
* `«name»` becomes `name`, a Lean comment becomes a Python one, and
  `([0] : List Nat)` becomes `(0,)`.

A body is not changed, and what stands in the way is printed, when a splice has
no source form (give the term a name outside the block), when it splices a name
that the kernel also assigns or takes as an argument (rename one of the two),
when a `dtype=` of `tl.load` is not known to be the element type of the pointer
(declare the pointer in the header), or when the result is not Python or still
has a spelling that the DSL rejects. In a body that a call gives its helper
functions, `... in triton { ... }`, a call of an unknown function is not
reported. `--keep-internal` renames a body that is not changed to
`lowered_triton { ... }`, the internal form, which is right only for a test or
a proof about the lowered program and for a macro that builds a body. The exit
code is 1 when a body is left or, with `--check`, when one would change.

`$(a * b)` was one number of the kernel; `(a * b)` is a multiplication of the
kernel, so a proof about such a kernel can need a repair.
"""
import ast
import bisect
import builtins
import re
import sys
from pathlib import Path

HEADER = re.compile(r'(?<![\w.`])triton\b\s*(?=[({])')
ASCRIPTION = re.compile(r'\((.*?)\s*:\s*(Int|Nat|ℕ|ℤ|Bool|ℝ|Real)\)', re.S)


# `tl.for i in n {` and `tl.static_range i in n {`, a loop of a fixed count.
COUNTED = re.compile(r'(?<![\w.])tl\.(?:for|static_range)\s+(\w+)\s+in\s+'
                     r'(\$\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)|\d+|[A-Za-z_]\w*)\s*\{')

# What the DSL rejects and this script does not rewrite.
ABSENT = re.compile(r'\btl\.(?:region|param|ports|source_\w+|call_signature|lowered_while|implicit_store_cast|'
                    r'natural_view|asm_word32_operand|async_copy|async_wait|logical_(?:and|or|not)|__\w+)\b|'
                    r'\b(?:tree|storage_dtype)=|:\s*List\b|\$|:=|«')


def primed(text, index):
    """The mark at `index` belongs to a name of Lean such as `n'`."""
    return text[index] == "'" and index > 0 and (text[index - 1].isalnum() or text[index - 1] in "_'")


def without_text(body, comments=True):
    """`body` with the inside of its strings, and its comments, blanked."""
    out, index = [], 0
    while index < len(body):
        end = index + 1
        if body[index] in '"\'' and not primed(body, index):
            end = after_string(body, index)
        elif body[index] == '#' and comments:
            end = line_end(body, index)
        text = body[index:end]
        out.append(text if end == index + 1 else re.sub(r'[^\n]', '_', text) if text[0] != '#' else ' ' * len(text))
        index = end
    return ''.join(out)


# The element types of a header and their names in Triton.
ELEMENTS = {'i1': 'tl.int1', 'i8': 'tl.int8', 'i16': 'tl.int16', 'i32': 'tl.int32', 'i64': 'tl.int64',
            'u8': 'tl.uint8', 'u16': 'tl.uint16', 'u32': 'tl.uint32', 'u64': 'tl.uint64',
            'fp16': 'tl.float16', 'bf16': 'tl.bfloat16', 'fp32': 'tl.float32', 'fp64': 'tl.float64',
            'fp8e4nv': 'tl.float8e4nv', 'fp8e5': 'tl.float8e5'}


def header_arguments(header):
    """The pointers of a header with their element types, and its other arguments."""
    pointers, scalars, depth, item = {}, set(), 0, ''
    for char in header.strip()[1:-1] + ',':
        if char == ',' and depth == 0:
            if match := re.match(r'\s*«?([\w.]+)»?\s*:\s*(\*?)\s*(\w+)', item):
                name, star, kind = match.groups()
                if star:
                    pointers[name] = ELEMENTS.get(kind, kind)
                else:
                    scalars.add(name)
            item = ''
        else:
            depth += (char in '([{') - (char in ')]}')
            item += char
    return pointers, scalars


class Source:
    """A body as Python: its syntax tree, and the place of each node in the text."""

    def __init__(self, body):
        # The body is the suite of an `if`, so that its indentation is free.
        self.prefix = 'if True:\n' + ('' if body[:1].isspace() else ' ')
        self.text = self.prefix + body
        self.plain = without_text(self.text)
        self.starts = [0] + [match.end() for match in re.finditer('\n', self.text)]
        self.tree = ast.parse(self.text)
        self.nodes = [node for statement in self.tree.body[0].body for node in ast.walk(statement)]
        self.stored = {node.id for node in self.nodes
                       if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}

    def index(self, line, column):
        """`ast` counts the columns of a line in bytes."""
        start = self.starts[line - 1]
        text = self.text[start:start + column]
        return start + (column if text.isascii() else
                        len(self.text[start:start + column].encode()[:column].decode()))

    def start(self, node):
        return self.index(node.lineno, node.col_offset)

    def end(self, node):
        return self.index(node.end_lineno, node.end_col_offset)

    def edited(self, edits):
        """The body after `edits`, triples of a start, an end and the new text."""
        out, last = [], len(self.prefix)
        for start, end, new in sorted(edits, key=lambda edit: edit[:2]):
            out += [self.text[last:start], new]
            last = end
        return ''.join(out) + self.text[last:]


def function_name(node):
    """`tl.load` for a call of `tl.load`, and None for a call of another form."""
    parts, func = [], node.func
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    return '.'.join([func.id] + parts[::-1]) if isinstance(func, ast.Name) else None


def is_number(node, constants=()):
    """The expression is a Python number: literals, `float(...)` and the names `constants`."""
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.UnaryOp):
        return not isinstance(node.op, ast.Not) and is_number(node.operand, constants)
    if isinstance(node, ast.BinOp):
        return is_number(node.left, constants) and is_number(node.right, constants)
    if isinstance(node, ast.Call):
        return function_name(node) == 'float'
    return isinstance(node, ast.Name) and node.id in constants


SAME = object()


def element_type(source, node, pointers, visited=()):
    """The element type of a pointer expression, or None when the header does not
    give it. An offset and an advance keep the type of their pointer. The type of
    a name in `visited` is `SAME`: `p = p + n` leaves it to the other assignments."""
    def of(part):
        return element_type(source, part, pointers, visited)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return of(node.left) or of(node.right)
    if isinstance(node, ast.IfExp):
        return of(node.body) if of(node.body) == of(node.orelse) else None
    if isinstance(node, ast.Call) and function_name(node) in ('tl.make_block_ptr', 'tl.advance'):
        base = node.args[:1] + [word.value for word in node.keywords if word.arg == 'base']
        return of(base[0]) if base else None
    if not isinstance(node, ast.Name):
        return None
    if node.id in visited:
        return SAME
    found = {pointers[node.id]} if node.id in pointers else set()
    if node.id in source.stored:
        shown = 0
        for item in source.nodes:
            if isinstance(item, ast.AugAssign):
                shown += isinstance(item.target, ast.Name) and item.target.id == node.id
            elif isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name) and target.id == node.id:
                        shown += 1
                        found.add(element_type(source, item.value, pointers, visited + (node.id,)))
        # A name that is also a loop index or one of several results is no pointer known here.
        if shown != sum(isinstance(item, ast.Name) and item.id == node.id and isinstance(item.ctx, ast.Store)
                        for item in source.nodes):
            return None
    found.discard(SAME)
    return found.pop() if len(found) == 1 else None


def rewrite_calls(body, pointers=(), constants=(), infinity=True):
    """Calls of functions that Triton does not have, or has with other arguments."""
    source = Source(body)
    text, plain, edits = source.text, source.plain, []
    for node in source.nodes:
        if (infinity and isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Name) and node.operand.id == 'inf'):
            edits.append((source.start(node.operand), source.end(node.operand), 'float("inf")'))
        if not isinstance(node, ast.Call):
            continue
        name = function_name(node)
        start, end = source.start(node), source.end(node)
        opened = plain.index('(', source.end(node.func)) + 1
        # The end of the last argument, before a comma or a comment that follows it.
        last = len(plain[:end - 1].rstrip().removesuffix(',').rstrip())
        if name == 'tl.bitcast':
            edits += [(start, source.end(node.func), 'tl.cast'), (last, last, ', bitcast=True')]
        elif name == 'tl.toReal' and len(node.args) == 1 and not node.keywords:
            edits += [(start, source.end(node.func), 'tl.cast'), (last, last, ', tl.float32')]
        elif name == 'tl.arange' and len(node.args) == 1 and not node.keywords and not isinstance(
                node.args[0], ast.Starred):
            edits.append((opened, opened, '0, '))
        elif name == 'tl.load' and node.args:
            for word in node.keywords:
                # Triton loads the element type of the pointer: a `dtype=` that
                # names this type says nothing more, and without it the program
                # is the same.
                if word.arg == 'dtype' and ast.unparse(word.value) == element_type(
                        source, node.args[0], dict(pointers)):
                    close = source.end(word.value)
                    while plain[close] not in ',)' or plain.count('(', source.start(word), close) > plain.count(
                            ')', source.start(word), close):
                        close += 1
                    edits.append((len(plain[:plain.rindex(',', 0, source.start(word))].rstrip()),
                                  len(plain[:close].rstrip()), ''))
        elif (isinstance(node.func, ast.Attribute) and node.func.attr == 'to'
                and is_number(node.func.value, constants)):
            # A Python number has no `.to`; `tl.cast` takes one.
            dot = len(plain[:plain.rindex('.', 0, source.end(node.func))].rstrip())
            while plain[opened] in ' \t':
                opened += 1
            if not node.args and node.keywords and node.keywords[0].arg == 'dtype':
                opened = plain.index('=', opened) + 1
            grouped = one_group(plain[start:dot])
            edits += [(start, start + grouped, 'tl.cast('), (dot - grouped, opened, ', ')]
    return source.edited(edits)


def problems(body, pointers=(), helpers=True):
    """What makes a converted body no Triton source. Without `helpers` no
    function is given to the body from outside."""
    found = [match.group(0) for match in ABSENT.finditer(without_text(body))]
    try:
        source = Source(body)
    except SyntaxError as error:
        line = (error.text or '').strip()
        return found + [f'the result, which is not Python ({error.msg}): {line}']
    untyped = {}
    for node in source.nodes:
        if isinstance(node, ast.Expr) and not re.match(r'[^\W\d]|["\']', source.text[source.start(node):]):
            # Most often the rest of the statement on the line before.
            found.append('a statement starts with a name; continue an expression inside brackets: '
                         + ast.unparse(node))
        elif isinstance(node, ast.Attribute):
            if isinstance(node.ctx, ast.Store):
                found.append(f'an assignment to {ast.unparse(node)}, which is not a name')
            elif is_number(node.value):
                found.append(f'{ast.unparse(node)}: a Python number has no members')
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(
                node.operand, ast.Name) and node.operand.id == 'inf' and 'inf' not in source.stored:
            found.append('-inf beside a Lean name `inf`: write -float("inf"), or rename the Lean one')
        elif isinstance(node, ast.Call):
            found += call_problems(source, node, dict(pointers), helpers, untyped)
    if untyped:
        found.append('tl.load with dtype=, which Triton does not have; the header does not give the element type of '
                     + ', '.join(f'{name} ({" and ".join(sorted(types))})' for name, types in untyped.items()))
    return list(dict.fromkeys(found))


def call_problems(source, node, pointers, helpers, untyped):
    """What is wrong with one call. `untyped` collects the pointers of loads with
    a `dtype=` whose element type is not known."""
    name, count = function_name(node), len(node.args) + len(node.keywords)
    words = [word.arg for word in node.keywords]
    if None in words or any(isinstance(item, ast.Starred) for item in node.args):
        return []
    if name == 'tl.load' and 'dtype' in words and node.args:
        known = element_type(source, node.args[0], pointers)
        dtype = ast.unparse(node.keywords[words.index('dtype')].value)
        if known:
            return [f'tl.load(..., dtype={dtype}): Triton has no such argument, and the pointer is one to {known}']
        address = node.args[0]
        while isinstance(address, ast.BinOp):
            address = address.left
        untyped.setdefault(ast.unparse(address), set()).add(dtype)
        return []
    if name in ('tl.toReal', 'tl.bitcast'):
        return [f'{name}: Triton has no such function']
    if name == 'tl.arange' and count != 2:
        return [f'{ast.unparse(node)}: Triton takes tl.arange(start, end)']
    if name == 'tl.split' and count != 1:
        return ['tl.split with an axis: write left, right = tl.split(x)']
    if name in ('tl.zeros', 'tl.full') and 'dtype' not in words and len(node.args) < (2 if name == 'tl.zeros' else 3):
        return [f'{name} without a dtype']
    if name == 'tl.make_block_ptr' and node.args and 'base' in words:
        return ['tl.make_block_ptr(X, base=b, ...): write tl.make_block_ptr(X + b, ...)']
    if not helpers and name and '.' not in name and name not in source.stored and not hasattr(builtins, name):
        return [f'{name}(...): no function of this name is in scope']
    return []


def assigned_names(body):
    """The names that the statements of a body assign, loop indices included."""
    plain = without_text(body.replace(':=', '='))
    out = set(re.findall(r'\b(?:for|static_range)\s+(\w+)\s+in\b', plain))
    for match in re.finditer(r'(?:^|[\n;{:])\s*([\w«»]+(?:\s*,\s*[\w«»]+)*)\s*(?:[-+*/%&|^]|//|<<|>>)?=(?!=)', plain):
        out.update(name.strip(' «»') for name in match.group(1).split(','))
    return out


def after_string(text, start):
    quote = text[start]
    close = quote * 3 if text.startswith(quote * 3, start) else quote
    index = start + len(close)
    while not text.startswith(close, index):
        if index >= len(text):
            raise ValueError('unterminated string')
        index += 2 if text[index] == '\\' else 1
    return index + len(close)


def line_end(text, start):
    end = text.find('\n', start)
    return len(text) if end < 0 else end


def body_end(text, start):
    """Index of the brace that closes the body that starts at `start`."""
    depth, index = 1, start
    while index < len(text):
        char = text[index]
        if primed(text, index):
            index += 1
        elif char in '"\'':
            index = after_string(text, index)
        elif char == '#' or text.startswith('--', index):
            index = line_end(text, index)
        elif text.startswith('/-', index) and (end := text.find('-/', index)) > 0:
            index = end + 2
        else:
            depth += (char == '{') - (char == '}')
            if depth == 0:
                return index
            index += 1
    raise ValueError('unterminated body')


def body_start(text, start):
    """Index after the brace that opens the body, past the arguments, or None."""
    if text[start] == '(':
        depth = 0
        while start < len(text):
            depth += (text[start] == '(') - (text[start] == ')')
            start += 1
            if depth == 0:
                break
        start += len(text[start:]) - len(text[start:].lstrip())
    return start + 1 if text.startswith('{', start) else None


def one_group(text):
    """The first parenthesis of `text` closes at its end."""
    depth = 0
    for index, char in enumerate(text):
        depth += (char == '(') - (char == ')')
        if depth == 0:
            return char == ')' and index == len(text) - 1
    return False


def splice(term, reals=()):
    """The source form of `$(term)`, or None. `reals` are the names of type `ℝ`."""
    term = term.strip()
    if "'" in term:
        return None
    booleans = {'Bool.true': 'True', 'Bool.false': 'False', 'true': 'True', 'false': 'False'}
    if re.fullmatch(r"[\w'.]+", term):
        return booleans.get(term, term)
    if typed := ASCRIPTION.fullmatch(term):
        value, kind = typed.group(1).strip(), typed.group(2)
        if value in booleans:
            return booleans[value]
        if re.fullmatch(r'-?\d+', value):
            return value + ('.0' if kind in ('ℝ', 'Real') else '')
        real = kind in ('ℝ', 'Real')
        if real and any(name not in reals for name in re.findall(r'[A-Za-z_]\w*', value)):
            return None
        if real and not re.search(r'[A-Za-z_]|\d\.\d', value):
            # Without a real operand the numbers would be integers of Python.
            value = re.sub(r'\d+', r'\g<0>.0', value)
        if re.fullmatch(r"\w+|-?\d+\.\d+", value):
            return value
        if real:
            return f'({value})' if re.fullmatch(r'[\w\s*+()/.-]+', value) else None
        term = value
        signed = kind in ('Int', 'ℤ')
    else:
        signed = False
    if kind_free := re.fullmatch(r"[\w'\s*+()/-]+", term):
        term = re.sub(r'(?<!/)/(?!/)', '//', kind_free.group(0))
        # A difference of `Nat`s is not below zero in Lean.
        if '-' in term and not signed:
            return None
        # Juxtaposition is an application in Lean and an error in Python.
        if re.search(r"[\w')]\s+[\w'(]|[\w']\(", term):
            return None
        return term if one_group(term) else f'({term})'
    return None


def splice_end(text, start):
    """Index after the parenthesis that closes the `$(` at `start`."""
    depth, index = 1, start + 2
    while depth:
        if index >= len(text):
            raise ValueError('unterminated splice')
        depth += (text[index] == '(') - (text[index] == ')')
        index += 1
    return index


def python_comments(body, left):
    """Write the comments of Lean as comments of Python."""
    out, index = [], 0
    while index < len(body):
        end = index + 1
        new = None
        if body[index] in '"\'' and not primed(body, index):
            end = after_string(body, index)
        elif body[index] == '#':
            end = line_end(body, index)
        elif body.startswith('--', index) and (index == 0 or body[index - 1].isspace()):
            end = line_end(body, index)
            new = '#' + body[index + 2:end]
        elif body.startswith('/-', index) and (close := body.find('-/', index + 2)) > 0:
            end = close + 2
            if re.match(r'[ \t]*\n', body[end:]):
                new = re.sub(r'\n([ \t]*)', r'\n\1# ', '#' + body[index + 2:close].rstrip())
            else:
                left.append(body[index:end] + ' before code on its line')
        out.append(body[index:end] if new is None else new)
        index = end
    return ''.join(out)


def rewrite_tokens(body, left, reals=(), arguments=()):
    """The body with the marks of Lean rewritten, and the names that it splices.
    `arguments` are the arguments of the header that are no pointers."""
    body = python_comments(body, left)
    # The bare name would be the variable of the kernel, and `inf` the infinity.
    taken = assigned_names(body) | set(arguments) | {'inf'}
    constants = set()
    plain = without_text(body)
    body = COUNTED.sub(lambda match: f'for {match.group(1)} in tl.static_range({match.group(2)}) {{'
                       if plain.startswith('tl', match.start()) else match.group(0), body)
    out, index = [], 0
    while index < len(body):
        char = body[index]
        end = index + 1
        new = char
        if char in '"\'':
            end = after_string(body, index)
            new = body[index:end]
        elif char == '#':
            end = line_end(body, index)
            new = body[index:end]
        elif body.startswith('$(', index):
            end = splice_end(body, index)
            term = body[index + 2:end - 1]
            new = splice(term, reals)
            names = set(re.findall(r'[^\W\d]\w*', term))
            if new and taken & names:
                new = None
            constants |= names
            # `-3 ** 2` is `-(3 ** 2)`, and `3.to` is no Python.
            if new and (new.startswith('-') and re.match(r'\s*\*\*', body[end:])
                        or re.match(r'[-\d]', new) and re.match(r'\s*\.\s*[A-Za-z_]', body[end:])):
                new = f'({new})'
            before, after = ''.join(out).rstrip()[-1:], body[end:].lstrip()[:1]
            if new and one_group(new) and before in ('(', ',', '[') and after in (')', ',', ']'):
                new = new[1:-1]
            if new is None:
                left.append(body[index:end])
                new = body[index:end]
        elif char == '$':
            left.append(body[index:line_end(body, index)].strip())
        elif body.startswith(':=', index):
            end, new = index + 2, '='
        elif char == '«':
            close = body.index('»', index)
            end, new = close + 1, body[index + 1:close]
        elif match := re.compile(r'\(\[(\d*)\]\s*:\s*List Nat\)').match(body, index):
            end = match.end()
            new = f'({match.group(1)},)' if match.group(1) else '[]'
        elif (match := re.compile(r'tl\.(if|for)\b').match(body, index)) and not (
                index and re.match(r'[\w.]', body[index - 1])):
            end, new = match.end(), match.group(1)
        elif (match := re.compile(r'(true|false)\b').match(body, index)) and not (
                index and re.match(r'[\w.]', body[index - 1])):
            end, new = match.end(), match.group(1).capitalize()
        out.append(new)
        index = end
    return ''.join(out), constants


def indent_suites(body, base):
    """Write braces around suites as `:` and indentation."""
    plain = without_text(body)
    if '{' not in plain:
        return body
    if re.search(r':[ \t]*(?:\n|$)', re.sub(r'\{', ' ', plain)):
        raise ValueError('suites with braces and suites with `:` in one body')
    lines, statement, brackets, depth, index = [], '', 0, 0, 0

    def finish():
        nonlocal statement
        if statement.strip():
            lines.append((depth, statement.strip()))
        statement = ''

    while index < len(body):
        char, end = body[index], index + 1
        if char in '"\'':
            end = after_string(body, index)
            statement += body[index:end]
        elif char == '#':
            end = line_end(body, index)
            statement += body[index:end]
        elif char == '{' and not brackets:
            lines.append((depth, statement.strip() + ':'))
            statement = ''
            depth += 1
        elif char == '}' and not brackets:
            finish()
            depth -= 1
        elif char == '\n' and not brackets:
            finish()
            if lines and body.startswith('\n', end):
                lines.append((depth, ''))
        else:
            brackets += (char in '([') - (char in ')]')
            statement += char
        index = end
    finish()
    return '\n' + ''.join((base + '  ' * (depth + 1) + text if text else '') + '\n'
                          for depth, text in lines) + base


DECLARATION = re.compile(r'^[ \t]*(?:@\[[^\]\n]*\]\s*)*'
                         r'(?:(?:private|protected|noncomputable|unsafe|partial|local|scoped)\s+)*'
                         r'(?:def|theorem|lemma|abbrev|example|instance|opaque|macro|elab|specification|denotation)\b', re.M)


def binders(text, start):
    """The names that the binder groups after `start` declare, each with whether its type is `ℝ`."""
    out, index = {}, start
    while index < len(text):
        if text[index] in '([{⦃':
            depth, opened = 1, index + 1
            index = opened
            while depth and index < len(text):
                depth += (text[index] in '([{⦃') - (text[index] in ')]}⦄')
                index += 1
            names, colon, kind = text[opened:index - 1].partition(':')
            for name in names.split() if colon else ():
                out[name] = kind.split(':=')[0].strip() in ('ℝ', 'Real')
        elif re.match(r"[\s\w.'«»]", text[index]):
            index += 1
        else:
            break
    return out


def real_names(text, declaration, block):
    """The names of type `ℝ` in the declaration at `declaration`, at the block at `block`."""
    kinds = {}
    for match in re.finditer(r'^[ \t]*variable\b', text[:block], re.M):
        for name, real in binders(text, match.end()).items():
            kinds[name] = real and kinds.get(name, True)
    if declaration is not None:
        kinds.update(binders(text, declaration))
        for match in re.finditer(r"\blet\s+(\w+)\s*(?::(?!=)\s*([^:\n]*?)\s*)?:=|\bfun\s+([\w\s]+?)\s*(?:=>|↦)",
                                 text[declaration:block]):
            for name in (match.group(1) or match.group(3)).split():
                kinds[name] = match.group(2) in ('ℝ', 'Real')
    return {name for name, real in kinds.items() if real}


def convert(text, keep_internal=False):
    """The converted text and the splices that were left, with their lines."""
    out, index, left = [], 0, []
    declarations = [match.end() for match in DECLARATION.finditer(text)]
    lean_infinity = re.search(r'\b(?:let|def|abbrev)\s+inf\b|[({][^(){}:]*\binf\b[^(){}:]*:', text)
    while match := HEADER.search(text, index):
        opened = body_start(text, match.end())
        if opened is None:
            out.append(text[index:match.end()])
            index = match.end()
            continue
        line = text.count('\n', 0, match.start()) + 1
        before = text[:match.start()]
        comment = before.rfind('/-') > before.rfind('-/') or '-- ' in before[before.rfind('\n') + 1:]
        try:
            end = body_end(text, opened)
        except ValueError as error:
            if not comment:
                left.append((line, str(error)))
            out.append(text[index:opened])
            index = opened
            continue
        found, body = [], text[opened:end]
        pointers, arguments = header_arguments(text[match.end():opened - 1])
        place = bisect.bisect(declarations, match.start())
        reals = real_names(text, declarations[place - 1] if place else None, match.start())
        # A body after `in`, or one kept as data, gets functions from outside.
        helpers = re.search(r'\b(?:in|source_program)\s+$', before) is not None
        try:
            body, constants = rewrite_tokens(body, found, reals, arguments)
            if not found and without_text(body).strip():
                start = text.rfind('\n', 0, match.start()) + 1
                body = indent_suites(body, re.match(r' *', text[start:]).group(0))
                try:
                    infinity = not lean_infinity and 'inf' not in assigned_names(body) | arguments
                    body = rewrite_calls(body, pointers, constants, infinity)
                except SyntaxError:
                    pass  # `problems` reports it.
                found = problems(body, pointers, helpers)
        except ValueError as error:
            found.append(str(error))
        if not found:
            out += [text[index:opened], body]
        # A pasted body has no internal form.
        elif keep_internal and not comment and not re.search(r'\bin\s+$', text[:match.start()]):
            out += [text[index:match.start()], 'lowered_', text[match.start():end]]
        else:
            out.append(text[index:end])
            left += [] if comment else [(line, item) for item in found]
        index = end
    return ''.join(out) + text[index:], left


def main(arguments):
    check, keep = '--check' in arguments, '--keep-internal' in arguments
    status = 0
    for name in (item for item in arguments if not item.startswith('--')):
        path = Path(name)
        text = path.read_text()
        new, left = convert(text, keep)
        for line, item in left:
            print(f'{name}:{line}: not converted: {item}')
        if left or (check and new != text):
            status = 1
        if new != text:
            print(f'{name}: ' + ('would change' if check else 'converted'))
            if not check:
                path.write_text(new)
    return status


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
