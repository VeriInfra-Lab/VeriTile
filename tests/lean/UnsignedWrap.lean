import VeriTile.Triton.DSL

/-! uint32 arithmetic in Triton 3.7.1. `+`, `-` and `*` are checked uint32
results: with `debug=True` the result must lie in [0, 2^32), otherwise the
program stops (`binary_op_sanitize_overflow_impl` computes both operands in
int64 and asserts the range); without it they wrap. A difference is taken on
the integers. `<<` is not checked and keeps the low 32 bits. `//` and
`%` (whose divisor must be nonzero), `>>`, the bitwise operations and
`tl.where` stay within 32 bits by themselves. The uint32 record follows the
value through arithmetic, updates, `tl.where` and pointer variables. -/
namespace VeriTile.Tests.UnsignedWrap
open VeriTile.Triton

/-- Reduction modulo 2^32, which `<<` keeps. -/
abbrev wrap (e : Op .nat []) : Op .nat [] := .mod .nat .nil e (.constNat 4294967296)

/-- The checked uint32 result. -/
abbrev fit (e : Op .nat []) : Op .nat [] := .natFit IntType.u32 e

/-- A checked uint32 difference, taken on the integers. -/
abbrev diff (x y : Op .nat []) : Op .nat [] :=
  .castIntToNat (.intFit IntType.u32 (.sub .int .nil (.castNatToInt x) (.castNatToInt y)))

abbrev u : Op .nat [] := .ref .nat [] "u"
abbrev v : Op .nat [] := .ref .nat [] "v"

def arithmetic (U V : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, V = tl.uint32
  u = tl.load(U)
  v = tl.load(V)
  a = u - v
  b = u * v
  c = u + 1
  d = u // v
  f = u << 3
  g = u >> 3
  n = 1 - u
  o = u & v
}

example (U V : RegionName) :
    ((arithmetic U V).surfaceBody.drop 2).map (fun
      | .assign .nat [] _ (.alg e) => some e
      | _ => none) =
      [some (diff u v),
       some (fit (.mul .nat .nil u v)),
       some (fit (.add .nat .nil u (.constNat 1))),
       some (Op.tritonDiv .nat .nil u (.natRequire (.ne .nat .nil v (.constNat 0)) v)),
       some (wrap (.shiftLeft .nil u (.constNat 3))),
       some (.shiftRight .nil u (.constNat 3)),
       some (diff (.constNat 1) u),
       some (.bitAnd .nil u v)] := rfl

/-- The record follows a result, an update, a `tl.where` and a conversion. -/
def followed (U V : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, V = tl.uint32
  u = tl.load(U)
  v = tl.load(V)
  a = u - v
  h = a - 1
  i = tl.where(u < v, u, v)
  j = i + i
  a += u
  a -= 1
  a *= u
  a = a + u
  m = (u + v).to(tl.float32)
}

abbrev a : Op .nat [] := .ref .nat [] "a"
abbrev i : Op .nat [] := .ref .nat [] "i"

example (U V : RegionName) :
    ((followed U V).surfaceBody.drop 3).map (fun
      | .assign .nat [] _ (.alg e) => some e
      | _ => none) =
      [some (diff a (.constNat 1)),
       some (.where (.lt .nat .nil u v) u v),
       some (fit (.add .nat .nil i i)),
       some (fit (.add .nat .nil a u)),
       some (diff a (.constNat 1)),
       some (fit (.mul .nat .nil a u)),
       some (fit (.add .nat .nil a u)),
       none] := rfl

example (U V : RegionName) :
    (followed U V).surfaceBody[10]? = some (.assign .real [] "m" (.compute (.alg .fp32
      (.natToReal (fit (.add .nat .nil u v)))))) := rfl

/-- A value loaded through a pointer variable into uint32 storage is uint32. -/
def throughPointer (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  q = U + 1
  d = tl.load(q)
  e = d * d
}

example (U : RegionName) :
    (throughPointer U).surfaceBody[2]? = some (.assign .nat [] "e" (.alg
      (fit (.mul .nat .nil (.ref .nat [] "d") (.ref .nat [] "d"))))) := rfl

/-- A broadcast result is checked elementwise. -/
def broadcast (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U)
  w = tl.arange(0, 4) + u
}

example (U : RegionName) :
    (broadcast U).surfaceBody[1]? = some (.assign .nat [4] "w" (.alg
      (.natFit IntType.u32 (.add .nat .scalarR (.arange 4) u)))) := rfl

end VeriTile.Tests.UnsignedWrap
