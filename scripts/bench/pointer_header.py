"""Pointer types of a kernel header, in the form the source audits compare.

`triton (X : *fp32) { … }` states the element types outside the body. The
audits read one `tl.region X = tl.float32` line per body, so the header is
rewritten to that line. Text without a header is returned unchanged.
"""
import re

from scripts.bench.lean_import_scan import lean_code_mask

ELEMENTS = {
    'i1': 'tl.int1', 'i8': 'tl.int8', 'i16': 'tl.int16', 'i32': 'tl.int32', 'i64': 'tl.int64',
    'u8': 'tl.uint8', 'u16': 'tl.uint16', 'u32': 'tl.uint32', 'u64': 'tl.uint64',
    'fp16': 'tl.float16', 'bf16': 'tl.bfloat16', 'fp32': 'tl.float32', 'fp64': 'tl.float64',
    'fp8e4nv': 'tl.float8e4nv', 'fp8e5': 'tl.float8e5',
}
_HEADER = re.compile(r'\btriton\s*\(\s*(\w+\s*:\s*\*[^(){}]*)\)\s*\{')


def expand_pointer_headers(text: str) -> str:
    def declarations(match: re.Match) -> str:
        items = []
        for pointer in text[match.start(1):match.end(1)].split(','):
            item = re.fullmatch(r'\s*(\w+)\s*:\s*\*(\$?\w+)\s*', pointer)
            if item is None:
                raise ValueError(f'Unsupported pointer declaration: {pointer.strip()}')
            name, element = item.groups()
            if element not in ELEMENTS and not re.fullmatch(r'\$\w+|[A-Z_]+', element):
                raise ValueError(f'Unknown pointer element type: *{element}')
            items.append(f'{name} = {ELEMENTS.get(element, element)}')
        return 'triton {\n  tl.region ' + ', '.join(items) + '\n'

    result, end = [], 0
    for match in _HEADER.finditer(lean_code_mask(text)):
        result += [text[end:match.start()], declarations(match)]
        end = match.end()
    return ''.join(result) + text[end:]
