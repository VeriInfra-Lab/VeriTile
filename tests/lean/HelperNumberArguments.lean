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

/-- error: Triton rejects `.to` on the Python integer `k`: a Python number has no methods; use tl.cast -/
#guard_msgs (error) in
def signatureConstant (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    tl.store(L, k.to(tl.int64))
  }

/-- error: Triton rejects `.to` on the Python integer 0: a Python number has no methods; use tl.cast -/
#guard_msgs (error) in
def staticIndex (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    for j in tl.static_range(3):
        tl.store(L + j, j.to(tl.int64))
  }

/-- error: Triton rejects `.to` on the Python integer 3: a Python number has no methods; use tl.cast -/
#guard_msgs (error) in
def annotatedConstant (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    s: tl.constexpr = 3
    tl.store(L, s.to(tl.int64))
  }

/-- error: Triton rejects `.to` on the Python integer `n & 7`: a Python number has no methods; use tl.cast -/
#guard_msgs (error) in
def bitwise (I L : RegionName) (n : Nat) (k : Int) (b : Bool) : ComputeKernel :=
  with_triton_call signature call_args [] in triton {
    tl.store(L, (n & 7).to(tl.int64))
  }

def product : StatementJitFunction := triton_function (a, y) constexpr_args [] {
  return a * y
}

def floats : CallSignature where
  pointers := [("G", .fp64)]
  constexpr := ["b"]
  readPorts := ["G"]
  writePorts := ["G"]

def choice (G : RegionName) (b : Bool) : ComputeKernel :=
  with_triton_call floats call_args [] jit_functions [f := product] in triton {
    x = tl.load(G)
    z = f(x, x if b else 0.7)
    tl.store(G, z)
  }

/-- A number for one value of a constexpr and a tensor for the other: `0.7` is a double
beside the fp64 tensor, as in the call `f(x, 0.7)`. -/
example (G : RegionName) (b : Bool) : (choice G b).surfaceBody[2]? = some
    (.assign .real [] "__veritile_statement_jit_2" (.compute (.alg .fp64
      (.mul .real .nil (.ref .real [] "__veritile_statement_jit_0")
        (.ite (.constBool b) (.castFloat .real .real (.ref .real [] "x")) (.full [] (.const 0.7))))))) := rfl

/-- A sign or arithmetic around the choice leaves the number a Python number. -/
def around (G : RegionName) (b : Bool) : ComputeKernel :=
  with_triton_call floats call_args [] jit_functions [f := product] in triton {
    x = tl.load(G)
    z = f(x, -(x if b else 0.7))
    w = f(x, 0.1 * (x if b else 3))
    tl.store(G, z + w)
  }

/-- For `b` false the factors are the doubles -0.7 and 0.1 * 3. -/
example (G : RegionName) (b : Bool) : [(around G b).surfaceBody[2]?, (around G b).surfaceBody[5]?] = [
    some (.assign .real [] "__veritile_statement_jit_2" (.compute (.alg .fp64
      (.mul .real .nil (.ref .real [] "__veritile_statement_jit_0")
        (.ite (.constBool b) (.castFloat .real .real (.negFloat .real (.ref .real [] "x"))) (.full [] (.const (-0.7)))))))),
    some (.assign .real [] "__veritile_statement_jit_5" (.compute (.alg .fp64
      (.mul .real .nil (.ref .real [] "__veritile_statement_jit_3")
        (.ite (.constBool b) (.castFloat .real .real (.mul .real .nil (.const 0.1) (.ref .real [] "x")))
          (.full [] (.const 0.3000000000000000444089209850062616169452667236328125)))))))] := rfl

/-- A tensor that reads memory is read before the call: the function may write there. -/
def loaded (G : RegionName) (b : Bool) : ComputeKernel :=
  with_triton_call floats call_args [] jit_functions [f := product] in triton {
    x = tl.load(G)
    z = f(x, tl.load(G + 1) if b else 0.7)
    tl.store(G, z)
  }

example (G : RegionName) (b : Bool) : (loaded G b).surfaceBody[3]? = some (.ifThenElse (.constBool b)
    [.assign .real [] "__veritile_statement_jit_2" (.compute (.alg .fp64 (.mul .real .nil
      (.ref .real [] "__veritile_statement_jit_0") (.ref .real [] "__veritile_statement_jit_1_held"))))]
    [.assign .real [] "__veritile_statement_jit_2" (.compute (.alg .fp64 (.mul .real .nil
      (.ref .real [] "__veritile_statement_jit_0") (.const 0.7))))]) := rfl

/-- Beside an int8 tensor the number leaves the product an int8 one. -/
def bytes : CallSignature where
  pointers := [("C", .i8), ("I", .i32)]
  constexpr := ["b"]
  readPorts := ["C", "I"]
  writePorts := ["I"]

example (C I : RegionName) (b : Bool) :
    (with_triton_call bytes call_args [] jit_functions [f := product] in triton {
      c = tl.load(C)
      z = f(c, -(tl.load(I) if b else 2))
      tl.store(I, z)
    }).surfaceBody[3]? = some (.ifThenElse (.constBool b)
      [.assign .int [] "__veritile_statement_jit_2" (.alg (.intFit { ty := .i32 } (.mul .int .nil
        (.ref .int [] "__veritile_statement_jit_0") (.ref .int [] "__veritile_statement_jit_1_held"))))]
      [.assign .int [] "__veritile_statement_jit_2" (.alg (.intFit { ty := .i8 } (.mul .int .nil
        (.ref .int [] "__veritile_statement_jit_0") (.constInt (-2)))))]) := rfl

end VeriTile.Tests.HelperNumberArguments
