# Support both module invocation and direct script execution.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import re

_BODY = re.compile(r'triton\s*(?=[({])')


def _body_brace(text: str, i: int) -> int:
    """The brace that opens the body of a `triton` form at `i`, or -1.

    `lowered_triton` is Lean text; the body of `triton` is Python text.
    """
    if text[i] != 't' or (i and (text[i - 1].isalnum() or text[i - 1] in "_.'")):
        return -1
    form = _BODY.match(text, i)
    if form is None:
        return -1
    i = form.end()
    if text[i] == '(':
        depth = 0
        while i < len(text):
            depth += (text[i] == '(') - (text[i] == ')')
            i += 1
            if depth == 0:
                break
        i += len(re.match(r'\s*', text[i:]).group(0))
    return i if text.startswith('{', i) else -1


def _python_body(text: str, i: int) -> tuple[int, list[tuple[int, int, bool]]] | None:
    """The end of the Python body whose brace is at `i`, and its strings and
    comments as `(start, end, is_string)`; None for text without an end."""
    depth, spans, n = 0, [], len(text)
    while i < n:
        char = text[i]
        # The DSL rejects a line that starts with `--`; older files have them.
        if char == '#' or (text.startswith('--', i) and not text[text.rfind('\n', 0, i) + 1:i].strip()):
            end = text.find('\n', i)
            end = n if end < 0 else end
            spans.append((i, end, False))
            i = end
        elif char == '"' or (char == "'" and not (text[i - 1].isalnum() or text[i - 1] in "_'")):
            close = char * 3 if text.startswith(char * 3, i) else char
            end = i + len(close)
            while not text.startswith(close, end):
                if end >= n or (len(close) == 1 and text[end] == '\n'):
                    return None
                end += 2 if text[end] == '\\' else 1
            spans.append((i, end + len(close), True))
            i = end + len(close)
        else:
            depth += (char == '{') - (char == '}')
            i += 1
            if depth == 0:
                return i, spans
    return None


def lean_code_mask(text: str, *, strings: bool = True) -> str:
    """Blank comments/strings while preserving offsets and line structure.

    Ordinary escaped strings and Lean raw strings (r"..." or r#"..."#) are
    lexical literals, so their ``triton {`` text and braces are not syntax.
    Macro quotations remain code; only their literal strings are masked. The
    body of `triton { … }` is Python text: `#` starts a comment there, and `--`
    after an expression and `/-` do not.
    """
    out, i, n = list(text), 0, len(text)

    def blank(start, end):
        for index in range(start, end):
            if text[index] != '\n':
                out[index] = ' '

    while i < n:
        brace = _body_brace(text, i)
        body = _python_body(text, brace) if brace >= 0 else None
        if body is not None:
            for start, end, is_string in body[1]:
                if strings or not is_string:
                    blank(start, end)
            i = body[0]
            continue
        if text.startswith('--', i):
            end = text.find('\n', i)
            end = n if end < 0 else end
            blank(i, end)
            i = end
        elif text.startswith('/-', i):
            start, depth = i, 1
            i += 2
            while i < n and depth:
                if text.startswith('/-', i):
                    depth += 1
                    i += 2
                elif text.startswith('-/', i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth:
                raise ValueError('Unterminated Lean block comment')
            blank(start, i)
        else:
            character = re.match(r"'(?:\\(?:u\{[0-9A-Fa-f]+\}|.)|[^'\\\n])'", text[i:]) if (
                text[i] == "'" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "_'"))
            ) else None
            if character:
                if strings:
                    blank(i, i + character.end())
                i += character.end()
                continue
            raw = re.match(r'r(#+)?"', text[i:]) if (
                text[i] == 'r' and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == '_'))
            ) else None
            if raw:
                closing = '"' + (raw[1] or '')
                end = text.find(closing, i + raw.end())
                if end < 0:
                    raise ValueError('Unterminated Lean raw string')
                end += len(closing)
                if strings:
                    blank(i, end)
                i = end
            elif text[i] == '"':
                start = i
                i += 1
                while i < n:
                    if text[i] == "\\":
                        i += 2
                    elif text[i] == '"':
                        i += 1
                        break
                    else:
                        i += 1
                else:
                    raise ValueError('Unterminated Lean string')
                if strings:
                    blank(start, min(i, n))
            else:
                i += 1
    return ''.join(out)
