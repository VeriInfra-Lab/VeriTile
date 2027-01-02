"""Evaluates a dumped kernel expansion the way `execR (.triton R)` does
(VeriTile/Triton/Float/EvalOpR.lean, StepR.lean): integers are exact
mathematical integers that `natFit`/`intFit` bring back into their type."""
import re, itertools, operator
from fractions import Fraction
class NoValue(Exception): pass          # the model gives the program no value
class Unsupported(Exception): pass      # this evaluator does not cover the operation
ZERO_STEP = 'zero step'                # the GPU must skip this launch
UNDEF = None                            # a lane the model leaves undetermined (masked-off load)

def parse(text):
    toks = re.findall(r'"(?:[^"\\]|\\.)*"|[()]|[^\s()]+', text)
    pos = 0
    def rd():
        nonlocal pos
        t = toks[pos]; pos += 1
        if t == '(':
            out = []
            while toks[pos] != ')': out.append(rd())
            pos += 1
            return out
        return t
    return rd()
def strip(x):
    if isinstance(x, list): return [strip(y) for y in x]
    return x.replace('VeriTile.Triton.', '')
def lst(x):
    out = []
    while isinstance(x, list) and x[0] == 'List.cons': out.append(x[1]); x = x[2]
    return out
def head(x): return x[0] if isinstance(x, list) else x
def num(x, args=None, *, real=False, in_condition=False):
    if isinstance(x, str) and re.fullmatch(r'\d+', x): return int(x)
    h = head(x)
    if h == 'DSL.CallValue.integer32' or (isinstance(x, str) and x.startswith('$')):
        name = (x[1] if h == 'DSL.CallValue.integer32' else x).lstrip('$')
        if args is None or name not in args: raise Unsupported('argument ' + name)
        return args[name]
    # Resolve parameters inside the expression, e.g. Int.toNat (- -↑n).
    def child(i): return num(x[i], args, real=real, in_condition=in_condition)
    # The dump omits the type argument of HDiv.hDiv. An integer cast starts
    # an integer subexpression even when its result is used as a real.
    if h in ('Int.ofNat', 'Nat.cast', 'Int.cast', 'IntCast.intCast', 'NatCast.natCast'): return num(x[1], args, in_condition=in_condition)
    # Launch conditions use numeric 0/1 comparisons to correct Python
    # floor division to a signed tensor quotient truncated toward zero.
    if in_condition and h == 'ite': return child(2 if condition(x[1], args) else 3)
    if h == 'Int.toNat': return max(0, child(1))
    if h == 'Int.negSucc': return -child(1) - 1
    if h in ('Neg.neg', 'Int.neg'): return -child(1)
    if h == 'HPow.hPow': return child(1) ** num(x[2], args)
    if h == 'HMul.hMul': return child(1) * child(2)
    if h == 'HAdd.hAdd': return child(1) + child(2)
    if h == 'HSub.hSub': return child(1) - child(2)
    if h in ('Int.fdiv', 'Int.fmod', 'HMod.hMod'):
        # Lean's total operations inside a proposition. The proposition
        # decides whether the source division can actually be evaluated.
        a, b = child(1), child(2)
        if h == 'Int.fdiv': return a // b if b else 0
        return a % b if b else a
    if h == 'HDiv.hDiv':
        a, b = child(1), child(2)
        if b == 0 and in_condition: return 0
        if b == 0: raise Unsupported('division by zero in a constant')
        return Fraction(a) / b if real else a // b
    if h == 'OfScientific.ofScientific':
        m, neg, e = child(1), x[2] == 'Bool.true', child(3)
        return Fraction(m, 10 ** e) if neg else Fraction(m * 10 ** e)
    raise Unsupported('number ' + str(x)[:60])

# Op.constBool may contain the decision of a proposition about constexpr
# arguments. Keep unknown propositions distinct from a false condition.
COMPARISONS = {'Eq': operator.eq, 'Ne': operator.ne, 'LT.lt': operator.lt,
               'LE.le': operator.le, 'GT.gt': operator.gt, 'GE.ge': operator.ge}

def condition(x, args):
    if x in ('Bool.true', 'True'): return True
    if x in ('Bool.false', 'False'): return False
    if isinstance(x, str) and x.startswith('$') and isinstance(args.get(x[1:]), bool):
        return args[x[1:]]
    h = head(x)
    if h == 'Decidable.decide': return condition(x[1], args)
    if h == 'Not': return not condition(x[1], args)
    if h == 'And': return condition(x[1], args) and condition(x[2], args)
    if h == 'Or': return condition(x[1], args) or condition(x[2], args)
    if h in COMPARISONS:
        def operand(v):
            if v in ('Bool.true', 'Bool.false'): return condition(v, args)
            return num(v, args, in_condition=True)
        return COMPARISONS[h](operand(x[1]), operand(x[2]))
    raise Unsupported('condition ' + str(x)[:60])

class T:
    def __init__(s, shape, data): s.shape, s.data = tuple(shape), list(data)
def size(shape):
    n = 1
    for d in shape: n *= d
    return n
def idxs(shape): return list(itertools.product(*[range(d) for d in shape]))
def flat(shape, ix):
    k = 0
    for d, i in zip(shape, ix): k = k * d + i
    return k
def bshape(a, b):
    out = []
    for x, y in itertools.zip_longest(reversed(a), reversed(b), fillvalue=1):
        if x != y and 1 not in (x, y): raise Unsupported('broadcast %s %s' % (a, b))
        out.append(max(x, y) if 0 not in (x, y) else 0)
    return tuple(reversed(out))
def bget(t, shape, ix):
    ix = ix[len(shape) - len(t.shape):]
    return t.data[flat(t.shape, [0 if d == 1 else i for d, i in zip(t.shape, ix)])]
def lift(f, *ts):
    shape = ()
    for t in ts: shape = bshape(shape, t.shape)
    out = []
    for ix in idxs(shape):
        vs = [bget(t, shape, ix) for t in ts]
        out.append(UNDEF if any(v is UNDEF for v in vs) else f(*vs))
    return T(shape, out)
def ediv(a, b):
    if b == 0: return 0
    q = a // b
    if a - q * b < 0: q += 1
    return q
def emod(a, b): return a if b == 0 else a - b * ediv(a, b)
def wrap(signed, w, v):
    return (v + 2 ** (w - 1)) % 2 ** w - 2 ** (w - 1) if signed else v % 2 ** w
def fit(check, v):
    signed, w, kind = check
    lo, hi = (-2 ** (w - 1), 2 ** (w - 1) - 1) if signed else (0, 2 ** w - 1)
    if kind == 'undefined':
        if w > 0 and lo <= v <= hi: return v
        raise NoValue('undefined result outside its type')
    return wrap(signed, w, v)
def check(x):
    if head(x) != 'IntCheck.mk': raise Unsupported('check ' + str(x)[:40])
    ty = x[1]
    return (ty[1] == 'Bool.true', num(ty[2]), x[2].split('.')[-1])
def axis(x): return num(x[1]) if head(x) == 'Fin.mk' else num(x)
def reduce_axis(t, ax, keep, f):
    shape = t.shape
    out_shape = shape[:ax] + ((1,) if keep else ()) + shape[ax + 1:]
    out = []
    for ix in idxs(shape[:ax] + shape[ax + 1:]):
        vals = [t.data[flat(shape, ix[:ax] + (k,) + ix[ax:])] for k in range(shape[ax])]
        out.append(UNDEF if any(v is UNDEF for v in vals) else f(vals))
    return T(out_shape, out)
def along(t, ax, f):
    shape = t.shape; out = list(t.data)
    for ix in idxs(shape[:ax] + shape[ax + 1:]):
        ks = [flat(shape, ix[:ax] + (k,) + ix[ax:]) for k in range(shape[ax])]
        vals = [t.data[k] for k in ks]
        res = [UNDEF] * len(ks) if any(v is UNDEF for v in vals) else f(vals)
        for k, v in zip(ks, res): out[k] = v
    return T(shape, out)

def nth(xs, k): return xs[k] if k < len(xs) else 0
class BlockPtr:
    """BlockPtr of Core/Types.lean: base, strides and offsets are signed."""
    def __init__(s, region, base, parent, strides, offsets):
        s.region, s.base, s.parent, s.strides, s.offsets = region, base, list(parent), list(strides), list(offsets)
    def advance(s, deltas):
        n = max(len(s.offsets), len(deltas))
        return BlockPtr(s.region, s.base, s.parent, s.strides, [nth(s.offsets, k) + nth(deltas, k) for k in range(n)])
    def address(s, ix):
        return s.base + sum((nth(s.offsets, k) + nth(ix, k)) * nth(s.strides, k) for k in range(len(s.strides)))
    def inside(s, ix, axes):
        return all(0 <= nth(s.offsets, k) + nth(ix, k) < nth(s.parent, k) for k in axes)
OUTSIDE = ('outside',)                  # a lane a boundary check takes out of the access

class Machine:
    def __init__(s, mem, pid, nprog, args):
        s.mem = {k: list(v) for k, v in mem.items()}; s.regs = {'M': T((), [args['M']])}; s.pid, s.nprog, s.args = pid, nprog, args
    def n(s, x): return num(x, s.args)
    def region(s, x):
        if head(x) == 'Region.cast': x = x[1]
        if isinstance(x, str) and x.startswith('$'): return x[1:]
        raise Unsupported('region ' + str(x)[:40])
    def addr(s, mem):
        # one (region, offset) per lane; a pointer value carries a signed offset
        if head(mem) == 'MemAccess.ptr': return s.ev(mem[1])
        if head(mem) == 'MemAccess.blockPtr':
            ptrs = s.ev(mem[1]); axes = [num(k) for k in lst(mem[2])]; out = []
            for k, ix in enumerate(idxs(ptrs.shape)):
                bp = ptrs.data[k]
                out.append((bp.region, bp.address(ix)) if bp.inside(ix, axes) else OUTSIDE)
            return T(ptrs.shape, out)
        if head(mem) != 'MemAccess.region': raise Unsupported(head(mem))
        region = s.region(mem[1]); offs = s.ev(mem[2])
        return T(offs.shape, [UNDEF if o is UNDEF else (region, o) for o in offs.data])
    def cell(s, region, off):
        if off is UNDEF: raise NoValue('undetermined address')
        if off < 0: raise NoValue('access before the tensor')
        if not (0 <= off < len(s.mem[region])): raise Unsupported('address outside the test buffers')
        return off
    def mask(s, m):
        h = head(m)
        if h == 'MaskOpt.none': return None, None
        if h == 'MaskOpt.mask': return s.ev(m[1]), None
        if h == 'MaskOpt.maskOther': return s.ev(m[1]), s.ev(m[2])
        raise Unsupported(h)
    def load(s, mem, mask, padding='PaddingOption.zero'):
        offs = s.addr(mem); mk, other = s.mask(mask); out = []
        for k, at in enumerate(offs.data):
            on = True if mk is None else bget(mk, offs.shape, idxs(offs.shape)[k])
            if at is OUTSIDE:
                if on is not UNDEF and not on and other is not None: out.append(bget(other, offs.shape, idxs(offs.shape)[k]))
                elif padding == 'PaddingOption.zero': out.append(0)
                elif head(padding) in ('PaddingOption.unspecified', 'PaddingOption.unspecifiedInt'): out.append(UNDEF)
                else: raise Unsupported(padding)
            elif on is UNDEF: out.append(UNDEF)
            elif on:
                if at is UNDEF: raise NoValue('undetermined address')
                out.append(s.mem[at[0]][s.cell(*at)])
            elif other is not None: out.append(bget(other, offs.shape, idxs(offs.shape)[k]))
            else: out.append(UNDEF)
        return T(offs.shape, out)
    def ev(s, x):
        h = head(x); a = x[1:] if isinstance(x, list) else []
        if h == 'let':
            saved = getattr(s, 'lets', {})
            s.lets = dict(saved); s.lets[a[0]] = [a[1], None, dict(saved)]
            try: return s.ev(a[2])
            finally: s.lets = saved
        if isinstance(x, str) and x.startswith('$') and x in getattr(s, 'lets', {}):
            slot = s.lets[x]
            if slot[1] is None:
                saved = s.lets; s.lets = slot[2]
                try: slot[1] = s.ev(slot[0])
                finally: s.lets = saved
            return slot[1]
        if not h.startswith('Op.'):
            if h == 'ComputeExpr.alg': return s.ev(a[0])
            if h == 'ComputeExpr.compute': return s.ev(a[0])
            if h == 'ComputeOp.alg': return s.ev(a[-1])
            if h == 'ComputeOp.full':
                v = s.ev(a[1]); sh = tuple(s.n(d) for d in lst(a[0]))
                return T(sh, [v.data[0]] * size(sh))
            if h == 'ComputeOp.load': return s.load(a[1], a[2], *a[3:4])
            if h == 'ComputeExpr.fma': return lift(lambda x, y, z: x * y + z, s.ev(a[3]), s.ev(a[4]), s.ev(a[5]))
            raise Unsupported(h)
        op = h[3:]
        if op == 'const': return T((), [Fraction(num(a[0], s.args, real=True))])
        if op in ('constNat', 'constInt'): return T((), [s.n(a[0])])
        if op == 'ptrBase': return T((), [(s.region(a[0]), 0)])
        if op in ('ptrAdd', 'ptrAddInt', 'ptrSub'):
            ptrs, offs = s.ev(a[1]), s.ev(a[2]); shape = bshape(ptrs.shape, offs.shape); out = []
            for ix in idxs(shape):
                at, o = bget(ptrs, shape, ix), bget(offs, shape, ix)
                if at is UNDEF or o is UNDEF: out.append(UNDEF)
                else: out.append((at[0], at[1] - o if op == 'ptrSub' else at[1] + o))
            return T(shape, out)
        if op in ('makeBlockPtr', 'makeBlockPtrDyn', 'makeBlockPtrDynOffsets', 'makeBlockPtrDynMetadata', 'makeBlockPtrDynShape'):
            one = lambda e: s.ev(e).data[0]
            if op == 'makeBlockPtr': region, base = s.region(a[0]), s.n(a[1])
            else: region, base = s.region(a[0]), one(a[1])
            parent = [one(d) if op == 'makeBlockPtrDynShape' else s.n(d) for d in lst(a[2])]; shape = tuple(s.n(d) for d in lst(a[3]))
            strides = [one(e) if op in ('makeBlockPtrDynMetadata', 'makeBlockPtrDynShape') else s.n(e) for e in lst(a[4])]
            offsets = [s.n(e) if op in ('makeBlockPtr', 'makeBlockPtrDyn') else one(e) for e in lst(a[5])]
            if UNDEF in [base] + parent + strides + offsets: raise NoValue('undetermined block pointer')
            return T(shape, [BlockPtr(region, base, [max(d, 0) for d in parent], strides, offsets)] * size(shape))
        if op in ('advanceBlockPtr', 'advanceBlockPtrDyn'):
            ptrs = s.ev(a[0])
            deltas = [num(d) for d in lst(a[1])] if op == 'advanceBlockPtr' else [s.ev(d).data[0] for d in lst(a[1])]
            if UNDEF in deltas: raise NoValue('undetermined advance')
            return T(ptrs.shape, [bp.advance(deltas) for bp in ptrs.data])
        if op == 'constBool': return T((), [condition(a[0], s.args)])
        if op == 'programId': return T((), [s.pid])
        if op == 'numPrograms': return T((), [s.nprog])
        if op == 'ref':
            name = a[2].strip('"')
            if name not in s.regs: raise NoValue('unbound register ' + name)
            return s.regs[name]
        if op == 'arange': return T((s.n(a[0]),), range(s.n(a[0])))
        if op in ('full', 'broadcast'):
            shape, e = (a[0], a[1]) if op == 'full' else (a[1], a[0])
            v = s.ev(e); sh = tuple(s.n(d) for d in lst(shape))
            return T(sh, [v.data[0]] * size(sh))
        if op == 'withPrecision': return s.ev(a[2])
        if op == 'castFloat': return s.ev(a[2])
        if op == 'castNatToInt': return s.ev(a[0])
        if op == 'castIntToNat': return lift(lambda v: max(v, 0), s.ev(a[0]))
        if op in ('natToReal', 'intToReal'): return lift(Fraction, s.ev(a[0]))
        if op in ('add', 'sub', 'mul', 'div', 'floorDiv', 'mod'):
            ty = a[0].split('.')[-1]; x_, y_ = s.ev(a[2]), s.ev(a[3])
            if op == 'add': f = lambda p, q: p + q
            elif op == 'mul': f = lambda p, q: p * q
            elif op == 'sub': f = (lambda p, q: max(p - q, 0)) if ty == 'nat' else (lambda p, q: p - q)
            elif op == 'mod': f = emod
            elif ty in ('nat', 'int'): f = ediv
            else:
                def f(p, q):
                    # Ext: a finite number over zero is an infinity, zero over zero is NaN
                    if q == 0: return float('nan') if p == 0 else float('inf') if p > 0 else float('-inf')
                    return Fraction(p) / q
            return lift(f, x_, y_)
        if op in ('bitAnd', 'bitOr', 'bitXor', 'shiftLeft', 'shiftRight'):
            f = {'bitAnd': lambda p, q: p & q, 'bitOr': lambda p, q: p | q, 'bitXor': lambda p, q: p ^ q,
                 'shiftLeft': lambda p, q: p << q if q < 4096 else (_ for _ in ()).throw(Unsupported('huge shift')),
                 'shiftRight': lambda p, q: p >> q}[op]
            return lift(f, s.ev(a[1]), s.ev(a[2]))
        if op == 'shiftIn':           # a lane whose count is outside [0, width) is poison
            ty = a[0]; signed, w = ty[1] == 'Bool.true', s.n(ty[2])
            left = a[1] == 'Bool.true'
            def f(p, q):
                if not 0 <= q < w: return UNDEF
                return wrap(signed, w, p << q) if left else p >> q
            return lift(f, s.ev(a[3]), s.ev(a[4]))
        if op in ('lt', 'le', 'eq', 'gt', 'ge', 'ne'):
            f = {'lt': lambda p, q: p < q, 'le': lambda p, q: p <= q, 'eq': lambda p, q: p == q,
                 'gt': lambda p, q: p > q, 'ge': lambda p, q: p >= q, 'ne': lambda p, q: p != q}[op]
            return lift(f, s.ev(a[2]), s.ev(a[3]))
        if op == 'boolAnd': return lift(lambda p, q: p and q, s.ev(a[1]), s.ev(a[2]))
        if op == 'boolOr': return lift(lambda p, q: p or q, s.ev(a[1]), s.ev(a[2]))
        if op == 'boolNot': return lift(lambda p: not p, s.ev(a[0]))
        if op == 'max2': return lift(max, s.ev(a[1]), s.ev(a[2]))
        if op == 'where':
            c, p, q = s.ev(a[0]), s.ev(a[1]), s.ev(a[2])
            shape = bshape(bshape(c.shape, p.shape), q.shape); out = []
            for ix in idxs(shape):
                cv = bget(c, shape, ix)
                out.append(UNDEF if cv is UNDEF else bget(p if cv else q, shape, ix))
            return T(shape, out)
        if op == 'ite':
            c = s.ev(a[0]).data[0]
            if c is UNDEF: raise NoValue('undetermined condition')
            return s.ev(a[1] if c else a[2])
        if op in ('natRequire', 'intRequire'):
            c = s.ev(a[0]); v = s.ev(a[1])
            if any(x is UNDEF for x in c.data): return T(v.shape, [UNDEF] * len(v.data))
            if not all(c.data): raise NoValue('a required condition is false')
            return v
        if op in ('natFit', 'intFit'):
            ck = check(a[0]); v = s.ev(a[1])
            def f(p):
                r = fit(ck, p)
                if op == 'natFit' and r < 0: raise NoValue('negative value in an unsigned register')
                return r
            return lift(f, v)
        if op in ('reduceSumInt', 'reduceMaxInt', 'reduceMaxNat'):
            t = s.ev(a[2]); ax = axis(a[0])
            if t.shape[ax] == 0 and op != 'reduceSumInt': raise NoValue('maximum of nothing')
            return reduce_axis(t, ax, a[1] == 'Bool.true', sum if op == 'reduceSumInt' else max)
        if op == 'reduceBitNat':
            kind = a[0].split('.')[-1]; t = s.ev(a[3])
            import functools
            g = {'xor': lambda p, q: p ^ q, 'and': lambda p, q: p & q, 'or': lambda p, q: p | q}.get(kind)
            if g is None: raise Unsupported('bit fold ' + kind)
            return reduce_axis(t, axis(a[1]), a[2] == 'Bool.true', lambda vs: functools.reduce(g, vs))
        if op in ('scanInt', 'scan'):
            kind = a[0].split('.')[-1]
            if a[2] != 'ScanDirection.forward': raise Unsupported('scan direction')
            def f(vs):
                out, acc = [], None
                for v in vs:
                    acc = v if acc is None else (acc + v if kind == 'sum' else acc * v)
                    out.append(acc)
                return out
            if kind not in ('sum', 'prod'): raise Unsupported('scan ' + kind)
            return along(s.ev(a[3]), axis(a[1]), f)
        if op == 'divRN':
            # the quotient rounded to the float type; exact here, compared up to rounding
            def f(p, q):
                if q == 0: return float('nan') if p == 0 else float('inf') if p > 0 else float('-inf')
                return Fraction(p) / q
            return lift(f, s.ev(a[1]), s.ev(a[2]))
        if op == 'indexedMaxValue': return reduce_axis(s.ev(a[2]), axis(a[1]), False, max)
        if op == 'remap':
            f = a[1]
            if head(f) == 'TileShape.flipPairIndex':
                n = s.n(f[1])
                if n < 2 or n & (n - 1): raise NoValue('invalid vector length for tl.flip')
                return T((n // 2, 2), reversed(s.ev(a[2]).data))
            if head(f) != 'fun' or head(f[2]) != 'TileShape.flipIndex': raise Unsupported('remap ' + str(head(f[2]) if head(f) == 'fun' else f)[:40])
            return along(s.ev(a[2]), axis(f[2][2]), lambda vs: vs[::-1])
        if op == 'gather':
            # one axis: the index map takes lane i and index k to element k when 0 <= k < n
            x, index = s.ev(a[2]), s.ev(a[3]); f = a[1]
            if len(x.shape) != 1 or len(index.shape) != 1 or head(f) != 'fun' or head(f[2]) != 'dite': raise Unsupported('gather form')
            out = []
            for k in index.data:
                if k is UNDEF: out.append(UNDEF)
                elif not 0 <= k < x.shape[0]: raise NoValue('gather index outside the tensor')
                else: out.append(x.data[k])
            return T(index.shape, out)
        if op == 'philox4x32':
            cfg, plan, seed = a[0], a[1], s.ev(a[3]).data[0]; cs = [s.ev(c) for c in a[4:8]]
            rng = {'i32': (-2 ** 31, 2 ** 31), 'u32': (0, 2 ** 32), 'i64': (-2 ** 63, 2 ** 63), 'u64': (0, 2 ** 64)}
            types = [t.split('.')[-1] for t in cfg[1:6]]
            vals = [seed] + [v for c in cs for v in c.data]
            if any(v is UNDEF for v in vals): raise NoValue('undetermined random input')
            for ty, vs in zip(types, [[seed]] + [c.data for c in cs]):
                if ty not in rng: raise Unsupported('random type ' + ty)
                if not all(rng[ty][0] <= v < rng[ty][1] for v in vs): raise NoValue('random input outside its type')
            rounds = 0
            while head(plan) == 'Random.Direct.Plan.step': rounds += 1; plan = plan[3]
            if head(plan) != 'Random.Direct.Plan.done': raise Unsupported('random plan')
            shape = ()
            for c in cs: shape = bshape(shape, c.shape)
            field = {'Random.Direct.Field.c0': 0, 'Random.Direct.Field.c1': 1, 'Random.Direct.Field.c2': 2, 'Random.Direct.Field.c3': 3}[a[2]]
            W = 2 ** 32; key64 = seed % 2 ** 64; out = []
            for ix in idxs(shape):
                c = [bget(t, shape, ix) % W for t in cs]; k0, k1 = key64 % W, key64 // W
                for _ in range(rounds):
                    c = [((0xcd9e8d57 * c[2]) >> 32) ^ c[1] ^ k0, (0xcd9e8d57 * c[2]) % W,
                         ((0xd2511f53 * c[0]) >> 32) ^ c[3] ^ k1, (0xd2511f53 * c[0]) % W]
                    k0, k1 = (k0 + 0x9e3779b9) % W, (k1 + 0xbb67ae85) % W
                out.append(c[field])
            return T(shape, out)
        if op == 'sortInt': return along(s.ev(a[1]), axis(a[0]), sorted)
        if op in ('argMin', 'argMaxTyped', 'argMax'):
            t = s.ev(a[1] if op != 'argMaxTyped' else a[2]); ax = axis(a[0] if op != 'argMaxTyped' else a[1])
            pick = (lambda vs: vs.index(min(vs))) if op == 'argMin' else (lambda vs: vs.index(max(vs)))
            return reduce_axis(t, ax, False, pick)
        if op == 'expandDim':
            t = s.ev(a[1]); ax = axis(a[0])
            return T(t.shape[:ax] + (1,) + t.shape[ax:], t.data)
        if op == 'reshape':
            t = s.ev(a[1]); return T(tuple(s.n(d) for d in lst(a[0])), t.data)
        if op in ('floatToInt', 'floatToNat'):
            w = s.n(a[2]); signed = op == 'floatToInt'
            lo, hi = (-2 ** (w - 1), 2 ** (w - 1) - 1) if signed else (0, 2 ** w - 1)
            def f(p):                 # toward zero; a lane outside the type is poison
                if isinstance(p, float) and (p != p or p in (float('inf'), float('-inf'))): return UNDEF
                r = int(p)
                return r if lo <= r <= hi else UNDEF
            return lift(f, s.ev(a[3]))
        if op == 'load': return s.load(a[1], a[2])
        if op == 'negFloat': return lift(lambda p: -p, s.ev(a[1]))
        if op == 'absFloat': return lift(abs, s.ev(a[1]))
        if op == 'maximumFloat': return lift(max, s.ev(a[2]), s.ev(a[3]))
        if op == 'minimumFloat': return lift(min, s.ev(a[2]), s.ev(a[3]))
        if op in ('reduceSum', 'reduceMax'):
            return reduce_axis(s.ev(a[2]), axis(a[0]), a[1] == 'Bool.true', sum if op == 'reduceSum' else max)
        if op == 'argMaxInt': return reduce_axis(s.ev(a[1]), axis(a[0]), False, lambda vs: vs.index(max(vs)))
        raise Unsupported(op)
    def write(s, region, off, v):
        if v is UNDEF: raise Unsupported('store of an undetermined lane')
        s.mem[region][s.cell(region, off)] = v
    def lanes(s, mem, mask, shape):
        offs = s.addr(mem); mk, _ = s.mask(mask)
        for ix in idxs(shape):
            on = True if mk is None else bget(mk, shape, ix)
            if on is UNDEF: raise NoValue('undetermined mask')
            if on:
                at = bget(offs, shape, ix)
                if at is OUTSIDE: continue
                if at is UNDEF: raise NoValue('undetermined address')
                yield ix, at[0], at[1]
    def run(s, stmts):
        for st in stmts: s.step(st)
    def loop_ends(s, start, stop, step):
        if start < stop:
            if step == 0: raise NoValue(ZERO_STEP)
            last = start + ((stop - 1 - start) // step) * step
            if last + step > 2 ** 31 - 1: raise NoValue('loop index leaves int32')
    def step(s, st):
        h = head(st); a = st[1:]
        if h == 'ComputeStmt.assign':
            s.regs[a[2].strip('"')] = s.ev(a[3])
        elif h == 'ComputeStmt.store':
            shape = tuple(s.n(d) for d in lst(a[1])); v = s.ev(a[3])
            for ix, region, off in list(s.lanes(a[2], a[4], shape)): s.write(region, off, bget(v, shape, ix))
        elif h == 'ComputeStmt.atomicAdd':
            shape = tuple(s.n(d) for d in lst(a[1])); v = s.ev(a[3])
            width = check(a[5][1]) if head(a[5]) == 'Option.some' else None
            for ix, region, off in list(s.lanes(a[2], a[4], shape)):
                new = s.mem[region][s.cell(region, off)] + bget(v, shape, ix)
                if width is not None: new = wrap(width[0], width[1], new)
                s.write(region, off, new)
        elif h == 'ComputeStmt.atomicRMW':
            kind = a[0].split('.')[-1]; shape = tuple(s.n(d) for d in lst(a[2])); dtype = a[1].split('.')[-1]
            v = s.ev(a[4]); extra = s.ev(a[5][1]) if head(a[5]) == 'Option.some' else None
            dest = a[7][1].strip('"') if head(a[7]) == 'Option.some' else None
            seen = [UNDEF] * size(shape)
            for ix, region, off in list(s.lanes(a[3], a[6], shape)):
                old = s.mem[region][s.cell(region, off)]; x = bget(v, shape, ix); seen[flat(shape, ix)] = old
                if kind == 'xchg': new = x
                elif kind == 'cas': new = bget(extra, shape, ix) if old == x else old
                elif kind == 'max': new = max(old, x)
                elif kind == 'min': new = min(old, x)
                elif kind in ('and', 'or', 'xor'):
                    g = {'and': lambda p, q: p & q, 'or': lambda p, q: p | q, 'xor': lambda p, q: p ^ q}[kind]
                    if dtype == 'int': new = wrap(True, 64, g(old % 2 ** 64, x % 2 ** 64))
                    else: new = g(old, x)
                else: raise Unsupported('atomic ' + kind)
                s.write(region, off, new)
            if dest: s.regs[dest] = T(shape, seen)
        elif h == 'ComputeStmt.forLoop':
            for k in range(s.n(a[1])):
                s.regs[a[0].strip('"')] = T((), [k]); s.run(lst(a[2]))
        elif h in ('ComputeStmt.forRange', 'ComputeStmt.forRangeDyn', 'ComputeStmt.forRangeInt'):
            bound = s.n if h == 'ComputeStmt.forRange' else lambda x: s.ev(x).data[0]
            start, stop, stepv = map(bound, a[1:4])
            if UNDEF in (start, stop, stepv): raise NoValue('undetermined loop bound')
            s.loop_ends(start, stop, stepv); cur = start; guard = 0
            while cur < stop:
                s.regs[a[0].strip('"')] = T((), [cur]); s.run(lst(a[4])); cur += stepv; guard += 1
                if guard > 100000: raise Unsupported('loop too long to run')
        elif h == 'ComputeStmt.ifThen':
            c = s.ev(a[0]).data[0]
            if c is UNDEF: raise NoValue('undetermined condition')
            if c: s.run(lst(a[1]))
        elif h == 'ComputeStmt.ifThenElse':
            c = s.ev(a[0]).data[0]
            if c is UNDEF: raise NoValue('undetermined condition')
            s.run(lst(a[1] if c else a[2]))
        else: raise Unsupported(h)

def body_of(dump_text):
    tree = strip(parse(dump_text))
    if head(tree) != 'ComputeKernel.mk': raise Unsupported(head(tree))
    return lst(tree[3])
def execute(dump_text, mem, pid, nprog, args):
    m = Machine(mem, pid, nprog, args); m.run(body_of(dump_text)); return m.mem
