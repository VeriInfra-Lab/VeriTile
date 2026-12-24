import VeriTile.Triton

/-!
A variable that holds a tuple is one variable for each component:
`t = tl.swizzle2d(…)`, `t = a, b`, `t = (a, b)` and
`t = tl.max(x, axis, return_indices=True)` bind them, `t[k]` reads one and
`a, b = t` unpacks them.
-/

namespace VeriTile.Tests.TupleVariables

open VeriTile.Triton

def held (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  x = tl.load(X + o)
  pid = tl.program_id(0)
  pj = tl.program_id(1)
  t = tl.swizzle2d(pid, pj, 4, 4, 2)
  tl.store(I + t[0], t[1])
  u = i, x, o
  w = u
  a, b, c = w
  tl.store(X + c, b + w[-2])
  m = tl.max(x, axis=0, return_indices=True)
  tl.store(X + m[1], m[0])
}

def written (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  x = tl.load(X + o)
  pid = tl.program_id(0)
  pj = tl.program_id(1)
  __tuple_t_0, __tuple_t_1 = tl.swizzle2d(pid, pj, 4, 4, 2)
  tl.store(I + __tuple_t_0, __tuple_t_1)
  __tuple_u_0, __tuple_u_1, __tuple_u_2 = i, x, o
  __tuple_w_0, __tuple_w_1, __tuple_w_2 = __tuple_u_0, __tuple_u_1, __tuple_u_2
  a, b, c = __tuple_w_0, __tuple_w_1, __tuple_w_2
  tl.store(X + c, b + __tuple_w_1)
  __tuple_m_0, __tuple_m_1 = tl.max(x, axis=0, return_indices=True)
  tl.store(X + __tuple_m_1, __tuple_m_0)
}

example (X I : RegionName) : (held X I).surfaceBody = (written X I).surfaceBody := rfl

/-- A name bound again to a tensor is a tensor. -/
def rebound (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  t = x
  tl.store(X + o, t)
}

/-- The third name of a parallel assignment has its integer type. -/
def threeNames (X I : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32, I = tl.int32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  x = tl.load(X + o)
  a, b, c = i, x, o
  tl.store(X + c, b)
}

/-- A named constant chooses a component when its value is known. -/
def second : Nat := 1

def byConstant (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = o, x
  tl.store(X + o, t[second])
}

def byConstantWritten (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = o, x
  tl.store(X + o, t[1])
}

example (X : RegionName) :
    (byConstant X).surfaceBody = (byConstantWritten X).surfaceBody := rfl

/-- error: the index `J` has no value known when the kernel is read: the type of `t[J]` would depend on it -/
#guard_msgs (error) in
def byParameter (X : RegionName) (J : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = o, x
  tl.store(X + o, t[J])
}

/-- error: the tuple `t` used as a value: read a component with `t[0]` or unpack it -/
#guard_msgs (error) in
def asValue (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  tl.store(X + o, t)
}

/-- error: 3 names for a tuple of 2 values: Python rejects this -/
#guard_msgs (error) in
def wrongCount (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  a, b, c = t
}

/-- error: index out of range for the tuple `t` of 2 values -/
#guard_msgs (error) in
def outOfRange (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  t = x, o
  r = t[2]
}

/-- error: `x` is not a tuple: Triton rejects unpacking a tensor -/
#guard_msgs (error) in
def notATuple (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  a, b = x
}

end VeriTile.Tests.TupleVariables
