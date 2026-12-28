import VeriTile.Triton
import VeriTile.Triton.DSL.ProcedureJitFunctions
import VeriTile.Triton.DSL.RecursiveJitFunctions
import VeriTile.Triton.DSL.GuardedJitFunctions
import VeriTile.Triton.DSL.LoopJitFunctions
import VeriTile.Triton.DSL.IntegerJitControl

/-!
A call that gives a number for a parameter of a helper function. The parameter
is a constexpr in Triton 3.7.1 until the function assigns it.
-/

namespace VeriTile.Tests.HelperNumberArguments

open VeriTile.Triton
set_option linter.unusedVariables false

def signature : CallSignature where
  pointers := [("I", .i32), ("L", .i64)]
  constexpr := ["n", "k", "b"]
  readPorts := ["I"]
  writePorts := ["L"]

def scaled : StatementJitFunction := triton_function (a, y) constexpr_args [] {
  return a * (y + 1)
}

/-- The condition of the argument is a Bool constexpr. -/
def conditional (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [f := scaled] in triton {
    x = tl.load(I)
    z = f(x, n if b else 2)
    tl.store(L, z)
  }

/-- The parameter is the index of a loop of the function. -/
def indexed : StatementJitFunction := triton_function (a, y) constexpr_args [] {
  for y in range(y):
    a += y
  return a
}

def index (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [f := indexed] in triton {
    x = tl.load(I)
    z = f(x, 3)
    w = f(x, n)
    tl.store(L, z + w)
  }

/-- The parameter is assigned where a compile-time condition holds. -/
def chosen : StatementJitFunction := triton_function (a, y) constexpr_args [] {
  if y == 3:
    y = a
  elif y > 3:
    y = a + 1
  else:
    a = a + y
  return y + a
}

def compileTime (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [f := chosen] in triton {
    x = tl.load(I)
    z = f(x, 3)
    w = f(x, n)
    tl.store(L, z + w)
  }

/-- An annotated constant of the kernel is a number too. -/
def filled : StatementJitFunction := triton_function (a, y) constexpr_args [] {
  return a + tl.sum(tl.arange(0, y + 1))
}

def annotated (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [f := filled] in triton {
    s: tl.constexpr = 3
    x = tl.load(I)
    z = f(x, s)
    tl.store(L, z)
  }

/-- Triton rejects an assignment to it under a runtime condition. -/
def assigned : StatementJitFunction := triton_function (a, y) constexpr_args [] {
  if a > 1:
    y = a
  return y
}

/--
error: the call gives a number for a parameter of this helper function
-/
#guard_msgs (error, substring := true) in
def runTime (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [f := assigned] in triton {
    s: tl.constexpr = 3
    x = tl.load(I)
    z = f(x, s)
    tl.store(L, z)
  }

/-- A local variable of the function that one path of a runtime `if` gives the
number. -/
def path : StatementJitFunction := triton_function (a, y) constexpr_args [] {
  if a > 1:
    z = 4
  else:
    z = y
  return a + z
}

def local' (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] jit_functions [f := path] in triton {
    x = tl.load(I)
    z = f(x, n)
    tl.store(L, z)
  }

/-! ### A number has no members

The reader of a kernel with helper functions rejects the same members as the
reader without them. -/

/-- error: `k` is a Python number in Triton, which has no members; write tl.cast(k, dtype) -/
#guard_msgs (error) in
def signatureConstant (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    tl.store(L, k.to(tl.int64))
  }

/-- error: `j` is a Python number in Triton, which has no members; write tl.cast(j, dtype) -/
#guard_msgs (error) in
def staticIndex (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    for j in tl.static_range(3):
        tl.store(L + j, j.to(tl.int64))
  }

/-- error: `s` is a Python number in Triton, which has no members; write tl.cast(s, dtype) -/
#guard_msgs (error) in
def annotatedConstant (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    s: tl.constexpr = 3
    tl.store(L, s.to(tl.int64))
  }

/-- error: `n & 7` is a Python number in Triton, which has no members; write tl.cast(n & 7, dtype) -/
#guard_msgs (error) in
def bitwise (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    tl.store(L, (n & 7).to(tl.int64))
  }

end VeriTile.Tests.HelperNumberArguments
