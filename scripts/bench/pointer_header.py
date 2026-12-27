"""Pointer types of a kernel header, in the form the source audits compare.

`triton (X : *fp32) { … }` states the element types outside the body. The
audits read one `tl.region X = tl.float32` line per body and one
`tl.param n : tl.int64` line per scalar argument, so the header is rewritten to
those lines. Text without a header is returned unchanged.
"""
import re

from scripts.bench.lean_import_scan import lean_code_mask

ELEMENTS = {
    'i1': 'tl.int1', 'i8': 'tl.int8', 'i16': 'tl.int16', 'i32': 'tl.int32', 'i64': 'tl.int64',
    'u8': 'tl.uint8', 'u16': 'tl.uint16', 'u32': 'tl.uint32', 'u64': 'tl.uint64',
    'fp16': 'tl.float16', 'bf16': 'tl.bfloat16', 'fp32': 'tl.float32', 'fp64': 'tl.float64',
    'fp8e4nv': 'tl.float8e4nv', 'fp8e5': 'tl.float8e5',
}
_NAME = r"(«[^»]*»|[\w']+)"
_OPENING = re.compile(r"(?<![\w.'])(?:lowered_)?triton\s*\(")


def _items(code: str, start: int) -> tuple[list[tuple[int, int]], int]:
    """The arguments of the header whose text begins at `start`, and the offset
    after its closing parenthesis."""
    items, depth, begin = [], 0, start
    for i in range(start, len(code)):
        if code[i] in '([{⟨':
            depth += 1
        elif code[i] in ')]}⟩':
            if depth == 0:
                return items + [(begin, i)], i + 1
            depth -= 1
        elif code[i] == ',' and depth == 0:
            items.append((begin, i))
            begin = i + 1
    raise ValueError('Unterminated kernel header')


def _declarations(arguments: list[str]) -> str:
    items, scalars = [], []
    for argument in arguments:
        if scalar := re.fullmatch(rf'\s*{_NAME}\s*:\s*(\w+)\s*(?::=.*)?', argument, re.S):
            if scalar[2] not in ELEMENTS:
                raise ValueError(f'Unknown scalar argument type: {scalar[2]}')
            scalars.append(f'  tl.param {scalar[1]} : {ELEMENTS[scalar[2]]}\n')
            continue
        item = re.fullmatch(rf'\s*{_NAME}\s*:\s*\*(\$?\w+)\s*', argument)
        if item is None:
            raise ValueError(f'Unsupported pointer declaration: {argument.strip()}')
        name, element = item.groups()
        if element not in ELEMENTS and not re.fullmatch(r'\$\w+|[A-Z_]+', element):
            raise ValueError(f'Unknown pointer element type: *{element}')
        items.append(f'{name} = {ELEMENTS.get(element, element)}')
    return 'triton {\n' + ('  tl.region ' + ', '.join(items) + '\n' if items else '') + ''.join(scalars)


def expand_pointer_headers(text: str) -> str:
    code = lean_code_mask(text)
    result, end = [], 0
    for match in _OPENING.finditer(code):
        # Inside the header or the body of an earlier kernel.
        if match.start() < end:
            continue
        arguments, stop = _items(code, match.end())
        brace = re.compile(r'\s*\{').match(code, stop)
        # `triton (…)` without a body is prose or a Lean application.
        if brace is None:
            continue
        result += [text[end:match.start()], _declarations([text[a:b] for a, b in arguments])]
        end = brace.end()
    return ''.join(result) + text[end:]
