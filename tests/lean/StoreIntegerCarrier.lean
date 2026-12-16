import VeriTile.Triton
import VeriTile.Triton.Float.SignedCast

/-!
A store writes the carrier of its destination. Signed storage holds signed
cells and a load of it reads a signed cell, so a nonnegative value (a program
id, a `tl.arange` index) stored to `tl.int32` storage must be written as a
signed cell: a natural cell would be read back as 0.
-/

namespace VeriTile.Tests.StoreIntegerCarrier

open VeriTile.Triton

def source (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  pid = tl.program_id(0)
  tl.store(I, pid)
  tl.store(U, pid)
  back = tl.load(I)
}

example (I U : RegionName) :
    (source I U).surfaceBody[1]? = some (.store .int []
      (.region (Region.cast I) (.constNat 0)) (.alg (.castNatToInt (.ref .nat [] "pid"))) .none) := rfl

example (I U : RegionName) :
    (source I U).surfaceBody[2]? = some (.store .nat []
      (.region (Region.cast U) (.constNat 0)) (.alg (.ref .nat [] "pid")) .none) := rfl

/-- The value read back is the program id, not the default of a cell of
another type. -/
example (I U : RegionName) (hIU : I ≠ U) (s : BlockState) :
    ∃ t, exec (source I U).toAlgKernel s = some t ∧
      t.regs .int [] "back" = some (Tile.scalar (s.pids 0 : Int)) := by
  simp [source, ComputeKernel.toAlgKernel, exec, stepStmts, stepStmt, evalOp, BlockState.setReg,
    BlockState.writeMemTyped, BlockState.readMemValue, BlockState.readMemTyped, MemCell.of,
    Tile.scalar, hIU, -Tile.scalar_eta]
  simp [MemCell.readAs]

/-- A signed value stored to uint32 storage is converted as Triton converts
it: reduced modulo 2^32, so -1 is stored as 4294967295. -/
def signedToUnsigned (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  i = tl.load(I)
  tl.store(U, i)
}

example (I U : RegionName) :
    (signedToUnsigned I U).surfaceBody[1]? = some (.store .nat []
      (.region (Region.cast U) (.constNat 0)) (.alg (.intToUnsigned 32 (.ref .int [] "i"))) .none) := rfl

/-!
An integer stored to narrower storage keeps its low bits, as Triton's
conversion to the element type does: an int32 value stored to int8 storage
is read as a signed 8-bit number, so 300 becomes 44, and stored to uint8
storage it is reduced modulo 2^8, so -1 becomes 255. A literal outside the
range is folded the same way.
-/

def narrow (A B U V : RegionName) : ComputeKernel := triton {
  tl.region A = tl.int8, B = tl.int32, U = tl.uint8, V = tl.uint16
  o = tl.arange(0, 4)
  x = tl.load(B + o)
  tl.store(A + o, x)
  tl.store(U + o, x)
  tl.store(U + o, o)
  tl.store(A + o, 300)
  tl.store(U + o, -1)
  u = tl.load(U + o)
  tl.store(V + o, u)
  y = tl.load(A + o)
  tl.store(B + o, y)
  tl.store(B + o, o)
}

example (A B U V : RegionName) : (narrow A B U V).surfaceBody[2]? = some (.store .int [4]
    (.region (Region.cast A) (.ref .nat [4] "o")) (.alg (.intToSigned 8 (.ref .int [4] "x"))) .none) := rfl

example (A B U V : RegionName) : (narrow A B U V).surfaceBody[3]? = some (.store .nat [4]
    (.region (Region.cast U) (.ref .nat [4] "o")) (.alg (.intToUnsigned 8 (.ref .int [4] "x"))) .none) := rfl

example (A B U V : RegionName) : (narrow A B U V).surfaceBody[4]? = some (.store .nat [4]
    (.region (Region.cast U) (.ref .nat [4] "o")) (.alg (.natToUnsigned 8 (.ref .nat [4] "o"))) .none) := rfl

/-- 300 stored to int8 storage is 44. -/
example (A B U V : RegionName) : (narrow A B U V).surfaceBody[5]? = some (.store .int [4]
    (.region (Region.cast A) (.ref .nat [4] "o"))
    (.alg ((Op.floatToInt none FloatDType.real 8 (.const 44)).broadcast [4])) .none) := rfl

/-- -1 stored to uint8 storage is 255. -/
example (A B U V : RegionName) : (narrow A B U V).surfaceBody[6]? = some (.store .nat [4]
    (.region (Region.cast U) (.ref .nat [4] "o"))
    (.alg ((Op.floatToNat none FloatDType.real 8 (.const 255)).broadcast [4])) .none) := rfl

/-- A uint8 value fits uint16 storage and is stored as it is. -/
example (A B U V : RegionName) : (narrow A B U V).surfaceBody[8]? = some (.store .nat [4]
    (.region (Region.cast V) (.ref .nat [4] "o")) (.alg (.ref .nat [4] "u")) .none) := rfl

/-- An int8 value fits int32 storage and is stored as it is. -/
example (A B U V : RegionName) : (narrow A B U V).surfaceBody[10]? = some (.store .int [4]
    (.region (Region.cast B) (.ref .nat [4] "o")) (.alg (.ref .int [4] "y")) .none) := rfl

/-- An index is an int32 in Triton and is stored to int32 storage unchanged. -/
example (A B U V : RegionName) : (narrow A B U V).surfaceBody[11]? = some (.store .int [4]
    (.region (Region.cast B) (.ref .nat [4] "o")) (.alg (.castNatToInt (.ref .nat [4] "o"))) .none) := rfl

/-- int16 storage records its width: an int32 value keeps its low 16 bits,
40000 is stored as -25536, and int64 storage keeps the value. -/
def narrow16 (H B L : RegionName) : ComputeKernel := triton {
  tl.region H = tl.int16, B = tl.int32, L = tl.int64
  x = tl.load(B)
  tl.store(H, x)
  tl.store(H, 40000)
  tl.store(L, x)
}

example (H B L : RegionName) : (narrow16 H B L).surfaceBody[1]? = some (.store .int []
    (.region (Region.cast H) (.constNat 0)) (.alg (.intToSigned 16 (.ref .int [] "x"))) .none) := rfl

example (H B L : RegionName) : (narrow16 H B L).surfaceBody[2]? = some (.store .int []
    (.region (Region.cast H) (.constNat 0))
    (.alg (Op.floatToInt none FloatDType.real 16 (.const (-25536)))) .none) := rfl

example (H B L : RegionName) : (narrow16 H B L).surfaceBody[3]? = some (.store .int []
    (.region (Region.cast L) (.constNat 0)) (.alg (.ref .int [] "x")) .none) := rfl

/-- The value stored from an int32 300 to int8 storage is 44. -/
example (s : BlockState) :
    evalOp (Op.intToSigned 8 (Op.constInt 300 : Op .int [])) s = some (Tile.scalar 44) := by
  rw [eval_intToSigned]
  simp only [evalOp, bind, pure, Option.bind_some]
  congr 1

/-- Triton converts a stored value to the element type: an int32 or fp16
value stored to fp64 storage is widened, and a uint64 value stored to int64
storage is reinterpreted. -/
def wide (I H U D L : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, H = tl.float16, U = tl.uint64, D = tl.float64, L = tl.int64
  i = tl.load(I)
  h = tl.load(H)
  u = tl.load(U)
  tl.store(D, i)
  tl.store(D, h)
  tl.store(L, u)
}

example (I H U D L : RegionName) :
    (wide I H U D L).surfaceBody[3]? = some (.store .real []
      (.region D (.constNat 0))
      (.compute (.alg .fp64 (.intToReal (.ref .int [] "i")))) .none) := rfl

example (I H U D L : RegionName) :
    (wide I H U D L).surfaceBody[5]? = some (.store .int []
      (.region (.cast L) (.constNat 0))
      (.alg (.intToSigned 64 (.castNatToInt (.ref .nat [] "u")))) .none) := rfl

end VeriTile.Tests.StoreIntegerCarrier
