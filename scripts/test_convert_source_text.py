"""Tests of the converter from the spellings of Lean to Triton source."""
import unittest

from scripts.convert_source_text import convert


class ConvertSourceText(unittest.TestCase):
    def check(self, before, after):
        self.assertEqual(convert(before), (after, []))
        self.assertEqual(convert(after), (after, []))

    def reported(self, text, message):
        new, left = convert(text)
        self.assertEqual(new, text)
        self.assertIn(message, '\n'.join(item for _, item in left))

    def test_splices(self):
        self.check('def k (r : ℝ) := triton { x = $(K) * $(12) + $(a * b) + $((r : ℝ)) + $((0 : ℝ)) + $((-3 : Int)) }',
                   'def k (r : ℝ) := triton { x = K * 12 + (a * b) + r + 0.0 + -3 }')
        self.check('triton { x = $((A / B)) if $((Bool.true : Bool)) else 1 }',
                   'triton { x = (A // B) if True else 1 }')

    def test_spellings(self):
        self.check('triton (X : *fp32) {\n  -- one\n  «partial» := tl.load(X, s, ([0] : List Nat))\n}',
                   'triton (X : *fp32) {\n  # one\n  partial = tl.load(X, s, (0,))\n}')

    def test_suites(self):
        self.check('def k := triton {\n  tl.for i in range(n) {  # c\n    x = max(i,\n      1)\n\n'
                   '    if i > 0 { y = "{" } else { y = 2 }\n  }\n  z = 1\n}\n',
                   'def k := triton {\n  for i in range(n):\n    # c\n    x = max(i,\n      1)\n\n'
                   '    if i > 0:\n      y = "{"\n    else:\n      y = 2\n  z = 1\n}\n')

    def test_counted_loops(self):
        self.check('triton { tl.for i in $(n) { x = i }\n tl.static_range j in 4 { x = j }\n }',
                   'triton {\n  for i in tl.static_range(n):\n    x = i\n'
                   '  for j in tl.static_range(4):\n    x = j\n}')

    def test_casts_of_numbers(self):
        self.check('triton { x = $(4.0).to(tl.float16) + $((5 : ℝ)).to(tl.float64) }',
                   'triton { x = tl.cast(4.0, tl.float16) + tl.cast(5.0, tl.float64) }')

    def test_names_the_dsl_rejects(self):
        self.check('triton { x := tl.sum(y, axis=0, keep_dims=true); z := tl.toReal(tl.bitcast(x, tl.int32)) }',
                   'triton { x = tl.sum(y, axis=0, keep_dims=True); '
                   'z = tl.cast(tl.cast(x, tl.int32, bitcast=True), tl.float32) }')

    def test_a_number_has_no_members(self):
        self.check('triton { x := a / tl.toReal($(256)) + tl.toReal($(n)) + tl.toReal($(n * m), ) }',
                   'triton { x = a / tl.cast(256, tl.float32) + tl.cast(n, tl.float32) + tl.cast(n * m, tl.float32, ) }')
        self.check('triton { x := $(4.0).to(dtype=tl.float32) + $(4).to(dt) + $((-4.0 : ℝ)).to( tl.float16)\n'
                   ' y := ($(n) * $(m)).to(tl.int64) + $(k) .to(tl.int64).to(dt) + float("inf").to(dt) }',
                   'triton { x = tl.cast(4.0, tl.float32) + tl.cast(4, dt) + tl.cast(-4.0, tl.float16)\n'
                   ' y = tl.cast(n * m, tl.int64) + tl.cast(k, tl.int64).to(dt) + tl.cast(float("inf"), dt) }')
        # A tensor keeps its method.
        self.check('triton { x = tl.load(X)\n y := (x * $(n)).to(dt) }', 'triton { x = tl.load(X)\n y = (x * n).to(dt) }')
        self.reported('triton { x := $(4).shape }', ': a Python number has no members')

    def test_ranges_and_infinity(self):
        self.check('triton { x := tl.where(a, -inf, tl.arange($(16)) + tl.arange(tl.toReal(n))) }',
                   'triton { x = tl.where(a, -float("inf"), tl.arange(0, 16) + tl.arange(0, tl.cast(n, tl.float32))) }')
        self.check(*['triton {\n  inf = float("inf")\n  x = -inf\n}'] * 2)
        self.reported('def inf : ℝ := 1\ndef k := triton { x := -inf }', '-inf beside a Lean name')
        self.reported('def k := triton { x := -$(inf) }', '$(inf)')

    def test_the_element_type_of_a_load(self):
        self.check('triton (X : *fp32, B : *i1) {\n  p := X + o\n  p += 1\n  p := p + n\n'
                   '  x := tl.load(p - 2, dtype=tl.float32, mask=tl.load(o + B, dtype=(tl.int1)))\n'
                   '  b = tl.make_block_ptr(base=X, shape=s)\n  b := tl.advance(b, o)\n'
                   '  y = tl.load(b, mask=m,\n    dtype=tl.float32)\n}',
                   'triton (X : *fp32, B : *i1) {\n  p = X + o\n  p += 1\n  p = p + n\n'
                   '  x = tl.load(p - 2, mask=tl.load(o + B))\n'
                   '  b = tl.make_block_ptr(base=X, shape=s)\n  b = tl.advance(b, o)\n  y = tl.load(b, mask=m)\n}')
        self.reported('triton { x := tl.load(X + o, dtype=tl.float32) }', 'does not give the element type of X (tl.float32)')
        self.reported('triton (X : *bf16) { x := tl.load(X, dtype=tl.float32) }', 'the pointer is one to tl.bfloat16')
        self.reported('triton (X : *fp32, Y : *fp16) { p := X\n if a { p := Y }\n x := tl.load(p, dtype=tl.float32) }',
                      'does not give the element type of p (tl.float32)')

    def test_what_the_dsl_rejects_is_reported(self):
        for source, message in (('g := tl.split(tl.trans(x), 0)', 'tl.split with an axis'),
                                ('y := silu(x)', 'silu(...): no function'),
                                ('y := tl.zeros([4])', 'tl.zeros without a dtype'),
                                ('y := tl.full([4], 1.0)', 'tl.full without a dtype'),
                                ('x.y := 1', 'an assignment to x.y'),
                                ('p := tl.make_block_ptr(X, base=b)', 'write tl.make_block_ptr(X + b')):
            self.reported('triton { ' + source + ' }', message)
        # The call can give the function, and Python has some of its own.
        self.check(*['def k := with_triton_call s call_args [] in triton { y = silu(max(x, 1)) }'] * 2)

    def test_parentheses(self):
        self.check('triton { o = tl.arange(0, $(a * b)) + $(a * b) }', 'triton { o = tl.arange(0, a * b) + (a * b) }')
        self.check('triton { x = $((-3 : Int)) ** 2 }', 'triton { x = (-3) ** 2 }')

    def test_real_names(self):
        self.check('def k (r : ℝ) := triton { x = $((1/r : ℝ)) }', 'def k (r : ℝ) := triton { x = (1/r) }')
        self.assertTrue(convert('def k (n : Nat) := triton { x = $((n : ℝ)) }')[1])

    def test_a_real_name_of_another_declaration(self):
        other = 'def other (n : ℝ) : ℝ := (n : ℝ)\n'
        kernel = 'def k (X : RegionName) (n : Nat) := triton (X : *i32) { x := tl.load(X) * $((n : ℝ)) }'
        self.reported(other + kernel, '$((n : ℝ))')
        self.reported('variable (n : ℝ)\n' + kernel, '$((n : ℝ))')
        self.reported('def k (n : Nat) := let c := (n : ℝ); triton { x := $((n : ℝ)) }', '$((n : ℝ))')
        self.reported('def k (r : ℝ) := let r := 2; triton { x := $((r : ℝ)) }', '$((r : ℝ))')
        self.check('variable {r : ℝ}\ndef k (n : Nat) (s : ℝ := 0) := triton { x := $((r + s : ℝ)) }',
                   'variable {r : ℝ}\ndef k (n : Nat) (s : ℝ := 0) := triton { x = (r + s) }')
        self.check('triton { x := a * $((2 * 3 : ℝ)) + $((1.5 : ℝ)) }', 'triton { x = a * (2.0 * 3.0) + 1.5 }')

    def test_a_name_of_the_header(self):
        self.reported('def k (n : Nat) := triton (X : *fp32, n : i64) { x := tl.load(X + $(n)) }', '$(n)')
        self.reported('def k (n : Nat) := triton (X : *fp32, n : i32 := (n : Int)) { x := $(n * 2) }', '$(n * 2)')
        self.check('triton (X : *fp32, m : i32 := (n : Int)) { x := tl.load($(X) + $(n)) }',
                   'triton (X : *fp32, m : i32 := (n : Int)) { x = tl.load(X + n) }')

    def test_a_primed_name_and_a_long_header(self):
        self.assertEqual(convert("triton (n : i32 := (f (g x))) { x := $(n') }")[1], [(1, "$(n')")])
        self.check('triton (n : i32 := (f (g x))) { x := $(k) }', 'triton (n : i32 := (f (g x))) { x = k }')

    def test_what_is_reported(self):
        for body in ('n := 1\n  x := $(n)', 'x := $(a - b)', 'x := $(a) y := $(b)', 'y = x\n    + 1.0',
                     'tl.region X = tl.float32', 'if $(b) { }', 'if a:\n    x = 1\n  for i in range(n) {\n x = 2 }'):
            text = 'triton {\n  ' + body + '\n}'
            new, left = convert(text)
            self.assertEqual(new, text)
            self.assertTrue(left, body)

    def test_a_line_that_continues_without_brackets(self):
        self.reported('triton {\n  for k in range(4) {\n    a := a\n      + tl.load(X + k)\n  }\n}',
                      'a statement starts with a name; continue an expression inside brackets: +tl.load(X + k)')
        self.reported('triton {\n  a := a\n  - b\n}', '-b')
        self.check(*['triton {\n  """text"""\n  a % b\n  tl.store(X, a)\n}'] * 2)

    def test_comments_of_lean(self):
        self.check('triton {\n  x := y -- a "quote\n  /- it\n     isn\'t -/\n  z := $(q)\n}',
                   'triton {\n  x = y # a "quote\n  # it\n     # isn\'t\n  z = q\n}')
        self.reported("triton { x := y -- it is 'n\n n := 1 -- it is 'n\n z := $(n) }", '$(n)')
        self.reported('triton { x := /- one -/ 1 }', '/- one -/')
        self.reported('triton {\n  x := y--1 "a\n}', 'unterminated string')
        self.check('triton {\n  -- nothing\n}', 'triton {\n  # nothing\n}')

    def test_booleans_in_a_splice(self):
        self.check('triton { x := $((true : Bool)); y := $(false) }', 'triton { x = True; y = False }')

    def test_a_brace_in_a_string(self):
        self.check(*['triton {\n  for i in range(n):\n    x = max("""{\n  a; }""", i)\n  z = 1\n}'] * 2)

    def test_a_splice_without_a_source_form_is_left(self):
        text = 'a\ntriton { x = $(f n)\n y := 1 }'
        self.assertEqual(convert(text), (text, [(2, '$(f n)')]))
        self.assertEqual(convert(text, keep_internal=True)[0], text.replace('triton', 'lowered_triton'))

    def test_the_rest_of_the_file_is_kept(self):
        text = 'def a := $(b)\n/-- `triton { … }` -/\nlowered_triton { y := $(z) }\n'
        self.assertEqual(convert(text), (text, []))


if __name__ == '__main__':
    unittest.main()
