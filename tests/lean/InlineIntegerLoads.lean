import VeriTile.Triton

/-!
A `tl.load` used as an operand reads its region's declared integer type, and a
negative Python integer beside a nonnegative integer is a signed integer.
Triton 3.7.1 types `tl.load(U) + 1` by the pointer's element type; the DSL
must not read integer storage through the floating channel.
-/

namespace VeriTile.Tests.InlineIntegerLoads

open VeriTile.Triton

def source (U L : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32, L = tl.int64
  pid = tl.program_id(0)
  a = tl.load(U) + 1
  b = tl.load(U) - tl.load(U + 1)
  c = tl.load(L) + 1
  d = tl.load(L).to(tl.float32)
  e = pid + -1
  f = tl.where(pid > 2, pid, -1)
}

/-- uint32 storage: a natural load, and the sum is checked against uint32. -/
example (U L : RegionName) :
    (source U L).surfaceBody[1]? = some (.assign .nat [] "a" (.alg
      (.natFit IntType.u32
        (.add .nat .nil (.load .nat (.region (Region.cast U) (.constNat 0)) .none) (.constNat 1))))) := rfl

/-- A uint32 difference below zero stops the program. -/
example (U L : RegionName) :
    (source U L).surfaceBody[2]? = some (.assign .nat [] "b" (.alg
      (.natRequire
        (.ge .nat .nil (.load .nat (.region (Region.cast U) (.constNat 0)) .none)
          (.load .nat (.region (Region.cast U) (.constNat 1)) .none))
        (.sub .nat .nil (.load .nat (.region (Region.cast U) (.constNat 0)) .none)
          (.load .nat (.region (Region.cast U) (.constNat 1)) .none))))) := rfl

/-- int64 storage: a signed load and signed arithmetic, which wraps modulo
2^64 and is not checked. -/
example (U L : RegionName) :
    (source U L).surfaceBody[3]? = some (.assign .int [] "c" (.alg
      (.intFit IntType.i64 (.add .int .nil (.load .int (.region (Region.cast L) (.constNat 0)) .none)
        (.constInt 1))))) := rfl

/-- `.to(tl.float32)` converts the integer read; it does not retype the storage. -/
example (U L : RegionName) :
    (source U L).surfaceBody[4]? = some (.assign .real [] "d" (.compute
      (.alg .fp32 (.intToReal (.load .int (.region (Region.cast L) (.constNat 0)) .none))))) := rfl

/-- `pid + -1` is checked int32 arithmetic, not real arithmetic. -/
example (U L : RegionName) :
    (source U L).surfaceBody[5]? = some (.assign .int [] "e" (.alg
      (.intFit IntType.i32 (.add .int .nil (.castNatToInt (.ref .nat [] "pid")) (.constInt (-1)))))) := rfl

example (U L : RegionName) :
    (source U L).surfaceBody[6]? = some (.assign .int [] "f" (.alg
      (.where (.gt .nat .nil (.ref .nat [] "pid") (.constNat 2))
        (.castNatToInt (.ref .nat [] "pid")) (.constInt (-1))))) := rfl

def signedCompare : ComputeKernel := triton {
  pid = tl.program_id(0)
  g = tl.maximum(pid, -1)
  h = pid > -1
}

/-- A comparison or extremum with a negative literal is signed, not real. -/
example : signedCompare.surfaceBody[1]? = some (.assign .int [] "g" (.alg
    (.where (.gt .int .nil (.castNatToInt (.ref .nat [] "pid")) (.constInt (-1)))
      (.castNatToInt (.ref .nat [] "pid")) (.constInt (-1))))) := rfl

example : signedCompare.surfaceBody[2]? = some (.assign .bool [] "h" (.alg
    (.gt .int .nil (.castNatToInt (.ref .nat [] "pid")) (.constInt (-1))))) := rfl

/-! Beside a uint32 value Triton rejects a negative literal in arithmetic and
`tl.where`; so does the DSL. -/

/-- error: a negative Python integer beside a uint32 tensor: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
example (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  a = tl.load(U) + -1
}

def unsignedCompare (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  g = tl.load(U) > -1
  h = tl.maximum(tl.load(U), -1)
}

/-- In a comparison or extremum Triton reads `-1` as the uint32 `2^32 - 1`
and compares unsigned. -/
example (U : RegionName) : (unsignedCompare U).surfaceBody[0]? = some (.assign .bool [] "g" (.alg
    (.gt .nat .nil (.load .nat (.region (Region.cast U) (.constNat 0)) .none)
      (.constNat 4294967295)))) := rfl

example (U : RegionName) : (unsignedCompare U).surfaceBody[1]? = some (.assign .nat [] "h" (.alg
    (.where
      (.gt .nat .nil (.load .nat (.region (Region.cast U) (.constNat 0)) .none) (.constNat 4294967295))
      (.load .nat (.region (Region.cast U) (.constNat 0)) .none) (.constNat 4294967295)))) := rfl

/-- error: a negative Python integer beside a uint32 tensor: Triton rejects this. Convert one of them explicitly -/
#guard_msgs (error) in
example (U : RegionName) : ComputeKernel := triton {
  tl.region U = tl.uint32
  pid = tl.program_id(0)
  a = tl.where(pid > 0, tl.load(U), -1)
}

end VeriTile.Tests.InlineIntegerLoads
