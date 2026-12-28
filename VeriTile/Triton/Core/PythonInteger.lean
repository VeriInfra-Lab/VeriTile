import VeriTile.Triton.Core.Ast

/-! Python's integer division on scalar registers.

Triton 3.7.1 evaluates arithmetic on compile-time integers in Python, where `//`
rounds toward minus infinity and `%` has the sign of the divisor. The index of a
`tl.static_range` loop that stays a loop is a register, so this arithmetic is
written with core operations. `Op.floorDiv .int` and `Op.mod .int` are Euclidean:
they agree with Python for a positive divisor, and both signs are changed for a
negative one. Python's bitwise operators read a negative integer in two's
complement with sign bits without end. -/
namespace VeriTile.Triton

/-- Python's `a & b`. -/
def pythonAnd : Int → Int → Int
  | .ofNat m, .ofNat n => .ofNat (m &&& n)
  | .ofNat m, .negSucc n => .ofNat (m - (m &&& n))
  | .negSucc m, .ofNat n => .ofNat (n - (n &&& m))
  | .negSucc m, .negSucc n => .negSucc (m ||| n)

/-- Python's `a | b`: `~(~a & ~b)`. -/
def pythonOr (a b : Int) : Int := -1 - pythonAnd (-1 - a) (-1 - b)

/-- Python's `a ^ b`. -/
def pythonXor (a b : Int) : Int := pythonOr a b - pythonAnd a b

/-- Python's `a // b`. -/
abbrev Op.pythonDiv (a b : Op .int []) : Op .int [] :=
  .ite (.lt .int .nil b (.constInt 0))
    (.floorDiv .int .nil (.sub .int .nil (.constInt 0) a) (.sub .int .nil (.constInt 0) b))
    (.floorDiv .int .nil a b)

/-- Python's `a % b`. -/
abbrev Op.pythonMod (a b : Op .int []) : Op .int [] :=
  .sub .int .nil a (.mul .int .nil b (Op.pythonDiv a b))

end VeriTile.Triton
