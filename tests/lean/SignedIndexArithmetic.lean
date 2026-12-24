import VeriTile.Triton

/-!
int32 index arithmetic is signed. `tl.program_id`, `tl.arange` and a natural
`range` index are read as natural numbers; a value computed from them is a
signed int32 register, a pointer offset included, and a variable that is
natural on one path and computed on another is one signed register after
the join.
-/

namespace VeriTile.Tests.SignedIndexArithmetic

open VeriTile.Triton

abbrev ref (d : TileDType) (n : String) : Op d [] := .ref d [] n

/-- A sum of indices is a signed register, and the address takes it through
`Op.accessOffset`. -/
def offset (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  pid = tl.program_id(0)
  a = pid + 2147483647
  tl.store(X + a, 1.0)
}

example (X : RegionName) : (offset X).surfaceBody[1]? = some (.assign .int [] "a"
    (.alg (.intFit IntType.i32 (.add .int .nil (.castNatToInt (ref .nat "pid"))
      (.castNatToInt (.constNat 2147483647)))))) := rfl

example (X : RegionName) : ∃ v m, (offset X).surfaceBody[2]? = some (.store .real []
    (.region X (Op.accessOffset (ref .int "a"))) v m) := ⟨_, _, rfl⟩

abbrev R := RoundingModel.triv

/-- For program 1 the sum leaves int32: Triton wraps it to -2^31. -/
example (s : BlockState) : evalOpR (triton R)
    (Op.intFit IntType.i32 (.add .int .nil (.castNatToInt (.constNat 1))
      (.castNatToInt (.constNat 2147483647)))) s = some ⟨fun _ => -2147483648⟩ := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.add, Tile.bop, IntType.wrap_def]

/-- `debug=True` stops the program there. -/
example (s : BlockState) : evalOpR (MachineModel.tritonDebug R)
    (Op.intFit IntType.i32 (.add .int .nil (.castNatToInt (.constNat 1))
      (.castNatToInt (.constNat 2147483647)))) s = none := by
  simp [evalOpR, IntCheck.fitAll, IntCheck.fit, NumericDType.add, Tile.bop]

/-- A computed loop bound is signed: the loop runs no iteration when the
bound is not above zero. -/
def computedBound (X : RegionName) (k : Nat) : ComputeKernel := triton {
  tl.region X = tl.float32
  pid = tl.program_id(0)
  for i in range(pid - $(k)) {
    tl.store(X + i, 1.0)
  }
}

example (X : RegionName) (k : Nat) : ∃ body, (computedBound X k).surfaceBody[1]? =
    some (.forRangeInt "i" (.constInt 0)
      (.intFit IntType.i32 (.sub .int .nil (.castNatToInt (ref .nat "pid"))
        (.intFit ⟨IntType.i32, FitKind.undefined⟩ (.constInt (Int.ofNat k)))))
      (.constNat 1) body) := ⟨_, rfl⟩

/-- One path of an `if` computes the variable and the other keeps its
natural value: the natural value is converted before the `if`. -/
def oneBranch (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  pid = tl.program_id(0)
  x = pid
  if pid > 1 {
    x = pid - 1
  }
  tl.store(X + x, 1.0)
}

def oneBranchWritten (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  pid = tl.program_id(0)
  x = pid
  x = tl.cast(x, tl.int32)
  if pid > 1 {
    x = pid - 1
  }
  tl.store(X + x, 1.0)
}

example (X : RegionName) : (oneBranch X).surfaceBody = (oneBranchWritten X).surfaceBody := rfl

/-- Both paths assign it, one a natural value and one a computed one. -/
def twoBranches (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  pid = tl.program_id(0)
  if pid > 1 {
    x = pid - 1
  } else {
    x = pid
  }
  tl.store(X + x, 1.0)
}

def twoBranchesWritten (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  pid = tl.program_id(0)
  if pid > 1 {
    x = pid - 1
  } else {
    x = tl.cast(pid, tl.int32)
  }
  tl.store(X + x, 1.0)
}

example (X : RegionName) : (twoBranches X).surfaceBody = (twoBranchesWritten X).surfaceBody := rfl

/-- A loop computes a variable that is natural before it. -/
def carried (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  pid = tl.program_id(0)
  x = pid
  for i in range(1, 3) {
    x = x + 3
  }
  tl.store(X + x, 1.0)
}

def carriedWritten (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  pid = tl.program_id(0)
  x = pid
  x = tl.cast(x, tl.int32)
  for i in range(1, 3) {
    x = x + 3
  }
  tl.store(X + x, 1.0)
}

example (X : RegionName) : (carried X).surfaceBody = (carriedWritten X).surfaceBody := rfl

end VeriTile.Tests.SignedIndexArithmetic
