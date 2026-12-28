import VeriTile.Triton.Core.Ast

/-! Python's integer division on scalar registers.

Triton 3.7.1 evaluates arithmetic on compile-time integers in Python, where `//`
rounds toward minus infinity and `%` has the sign of the divisor. The index of a
`tl.static_range` loop that stays a loop is a register, so this arithmetic is
written with core operations. `Op.floorDiv .int` and `Op.mod .int` are Euclidean:
they agree with Python for a positive divisor, and both signs are changed for a
negative one. -/
namespace VeriTile.Triton

/-- Python's `a // b`. -/
abbrev Op.pythonDiv (a b : Op .int []) : Op .int [] :=
  .ite (.lt .int .nil b (.constInt 0))
    (.floorDiv .int .nil (.sub .int .nil (.constInt 0) a) (.sub .int .nil (.constInt 0) b))
    (.floorDiv .int .nil a b)

/-- Python's `a % b`. -/
abbrev Op.pythonMod (a b : Op .int []) : Op .int [] :=
  .sub .int .nil a (.mul .int .nil b (Op.pythonDiv a b))

end VeriTile.Triton
