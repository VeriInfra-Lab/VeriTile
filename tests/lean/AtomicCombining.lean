import VeriTile.Triton

/-!
`tl.atomic_max`, `tl.atomic_min`, `tl.atomic_and`, `tl.atomic_or` and
`tl.atomic_xor` update the cell and return the value it held, as
`tl.atomic_xchg` does.
-/

namespace VeriTile.Tests.AtomicCombining

open VeriTile.Triton

/-- The statement forms and the forms that read the returned value. -/
def integerAtomics (I U : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, U = tl.uint32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  u = tl.load(U + o)
  tl.atomic_max(I + o, i)
  tl.atomic_min(I + o, 5, mask=o < 2)
  tl.atomic_and(U + o, u)
  tl.atomic_or(U + o, u)
  tl.atomic_xor(I + o, i)
  a = tl.atomic_max(I + o, i)
  b = tl.atomic_xor(I + o, 5) + 1
}

/-- An atomic is the returning statement of the core language, not a marker. -/
example (I U : RegionName) : (integerAtomics I U).surfaceBody[3]? = some
    (.atomicRMW .max .int [4] (.region (Region.cast I) (.ref .nat [4] "o"))
      (.alg (.ref .int [4] "i")) none .none none) := rfl

/-- On a float pointer the operand may be a variable or a computed value. -/
def floatAtomics (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  x = tl.load(X + o)
  tl.atomic_max(X + o, x)
  r = tl.atomic_min(X + o, x * 2.0)
  s = tl.atomic_xchg(X + o, x)
}

/-- error: tl.atomic_and: a floating element type: Triton combines the bit patterns of the floats, which the DSL does not model -/
#guard_msgs (error) in
def floatBitwise (X : RegionName) : ComputeKernel := triton {
  tl.region X = tl.float32
  o = tl.arange(0, 4)
  tl.atomic_and(X + o, tl.load(X + o))
}

/-- An operand computed from a variable is assigned first, converted to the
element type, so it is evaluated at the integer width and float precision of
the model; the atomic reads the variable. -/
def computedOperand (I X : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, X = tl.float32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  tl.atomic_max(I + o, i + 1)
  r = tl.atomic_xchg(X + o, i)
}

def computedOperandWritten (I X : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, X = tl.float32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  __atomic_operand_0 = i + 1
  tl.atomic_max(I + o, __atomic_operand_0)
  __atomic_operand_1 = i.to(tl.float32)
  r = tl.atomic_xchg(X + o, __atomic_operand_1)
}

example (I X : RegionName) :
    (computedOperand I X).surfaceBody = (computedOperandWritten I X).surfaceBody := rfl

/-- The value `tl.atomic_add` returns is the cell's value before the sum: the
cell is read, then the sum is written, with the wrap and rounding of the
statement `tl.atomic_add`. -/
def addReturned (I X : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, X = tl.float32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  r = tl.atomic_add(I + o, i)
  t = tl.atomic_add(X + o, 1.0, mask=o < 2) + 2.0
  tl.store(I + o, tl.atomic_add(I + o, 1))
}

def addReturnedWritten (I X : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32, X = tl.float32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  __atomic_held_0 = tl.load(I + o)
  tl.atomic_add(I + o, i)
  r = __atomic_held_0
  __atomic_held_1 = tl.load(X + o, mask=o < 2)
  tl.atomic_add(X + o, 1.0, mask=o < 2)
  __atomic_value_0 = __atomic_held_1
  t = __atomic_value_0 + 2.0
  __atomic_held_2 = tl.load(I + o)
  tl.atomic_add(I + o, 1)
  __atomic_argument_0 = __atomic_held_2
  tl.store(I + o, __atomic_argument_0)
}

example (I X : RegionName) :
    (addReturned I X).surfaceBody = (addReturnedWritten I X).surfaceBody := rfl

/-- A computed address is assigned to a pointer variable first, so its offset
is evaluated at the integer width of the model. -/
def computedAddress (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  tl.atomic_max(I + o * 2, i)
}

def computedAddressWritten (I : RegionName) : ComputeKernel := triton {
  tl.region I = tl.int32
  o = tl.arange(0, 4)
  i = tl.load(I + o)
  __atomic_pointer_0 = I + o * 2
  tl.atomic_max(__atomic_pointer_0, i)
}

example (I : RegionName) :
    (computedAddress I).surfaceBody = (computedAddressWritten I).surfaceBody := rfl

/-! The cell update. -/

example : RMWOp.update .max (MemCell.of .int 3) (MemCell.of .int 5) = some (MemCell.of .int 5) := by
  simp [RMWOp.update, RMWOp.combine, MemCell.readAs, MemCell.of]

example : RMWOp.update .min (MemCell.of .nat 3) (MemCell.of .nat 5) = some (MemCell.of .nat 3) := by
  simp [RMWOp.update, RMWOp.combine, MemCell.readAs, MemCell.of]

/-- A NaN is placed by its sign bit in Triton, which the model does not have:
the update has no value. -/
example (x : ℝ) : RMWOp.update .max (MemCell.of .fp32 (Ext.fin x)) (MemCell.of .fp32 Ext.nan)
    = none := by
  simp [RMWOp.update, RMWOp.combine, RMWOp.combineFloat, MemCell.readAs, MemCell.of]

example : RMWOp.update .max (MemCell.of .fp32 (Ext.fin 1)) (MemCell.of .fp32 (Ext.fin 2))
    = some (MemCell.of .fp32 (Ext.fin 2)) := by
  simp [RMWOp.update, RMWOp.combine, RMWOp.combineFloat, MemCell.readAs, MemCell.of,
    Ext.max_eq_maxNum, Ext.maxNum]

/-- A cell of another type has no update. -/
example : RMWOp.update .max (MemCell.of .nat 3) (MemCell.of .int 5) = none := by
  simp [RMWOp.update, MemCell.readAs, MemCell.of]

/-- Signed bitwise updates are those of the two's complement form. -/
example : RMWOp.bitwiseInt (· &&& ·) (-1) 5 = 5 := by decide
example : RMWOp.bitwiseInt (· ||| ·) (-8) 5 = -3 := by decide
example : RMWOp.bitwiseInt (· ^^^ ·) (-1) 5 = -6 := by decide
example : RMWOp.bitwiseInt (· &&& ·) (-2147483648) (-1) = -2147483648 := by decide

end VeriTile.Tests.AtomicCombining
