import VeriTile.Triton.DSL

/-! uint32 arithmetic wraps modulo 2^32. Triton 3.7.1 emits the 32-bit
instructions `addi`, `subi`, `muli` and `shli` for `+`, `-`, `*` and `<<` on
uint32 values ("uint32 arithmetic" in
`experiments/floating_point/triton_source_facts/report.txt`). The DSL keeps
unsigned values on the natural numbers, so it reduces these results modulo
2^32 and computes `u - v` as `(u + 2^32 - v) mod 2^32`. `//` and `%` (whose
divisor must be nonzero), `>>`, the
bitwise operations and `tl.where` stay within 32 bits by themselves. The
uint32 record follows the value through arithmetic, updates, `tl.where` and
pointer variables. -/
namespace VeriTile.Tests.UnsignedWrap
open VeriTile.Triton

/-- Reduction modulo 2^32. -/
abbrev wrap (e : Op .nat []) : Op .nat [] := .mod .nat .nil e (.constNat 4294967296)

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
      [some (wrap (.sub .nat .nil (.add .nat .nil u (.constNat 4294967296)) v)),
       some (wrap (.mul .nat .nil u v)),
       some (wrap (.add .nat .nil u (.constNat 1))),
       some (Op.tritonDiv .nat .nil u (.natRequire (.ne .nat .nil v (.constNat 0)) v)),
       some (wrap (.shiftLeft .nil u (.constNat 3))),
       some (.shiftRight .nil u (.constNat 3)),
       some (wrap (.sub .nat .nil (.add .nat .nil (.constNat 1) (.constNat 4294967296)) u)),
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
      [some (wrap (.sub .nat .nil (.add .nat .nil a (.constNat 4294967296)) (.constNat 1))),
       some (.where (.lt .nat .nil u v) u v),
       some (wrap (.add .nat .nil i i)),
       some (wrap (.add .nat .nil a u)),
       some (wrap (.sub .nat .nil (.add .nat .nil a (.constNat 4294967296)) (.constNat 1))),
       some (wrap (.mul .nat .nil a u)),
       some (wrap (.add .nat .nil a u)),
       none] := rfl

example (U V : RegionName) :
    (followed U V).surfaceBody[10]? = some (.assign .real [] "m" (.compute (.alg .fp32
      (.natToReal (wrap (.add .nat .nil u v)))))) := rfl

/-- A value loaded through a pointer variable into uint32 storage is uint32. -/
def throughPointer (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  q = U + 1
  d = tl.load(q)
  e = d * d
}

example (U : RegionName) :
    (throughPointer U).surfaceBody[2]? = some (.assign .nat [] "e" (.alg
      (wrap (.mul .nat .nil (.ref .nat [] "d") (.ref .nat [] "d"))))) := rfl

/-- A broadcast result wraps elementwise. -/
def broadcast (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  u = tl.load(U)
  w = tl.arange(0, 4) + u
}

example (U : RegionName) :
    (broadcast U).surfaceBody[1]? = some (.assign .nat [4] "w" (.alg
      (.mod .nat .scalarR (.add .nat .scalarR (.arange 4) u) (.constNat 4294967296)))) := rfl

end VeriTile.Tests.UnsignedWrap
