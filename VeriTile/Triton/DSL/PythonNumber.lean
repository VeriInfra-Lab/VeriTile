import VeriTile.Triton.DSL.NamedConstant

/-
Python numbers of a kernel: literals, constexpr parameters and what Triton
computes from them while it compiles.

Triton 3.7.1 keeps such a number in a `constexpr` and applies the Python
operator to it (`language/core.py`, class `constexpr`), so integers have no
width and a float is a double. The value is known for a literal. A number
computed from a named constant is an expression (`PyExpr`), and where its value
decides whether Python raises an error, the result has a case for each answer.
-/

namespace VeriTile.Triton.DSL

/-- What is known of a Python integer. -/
abbrev PyInt := PyValue Int

/-- A Python number, with its value if that is known. -/
inductive PyNum where
  | bool (value : PyValue Bool)
  | int (value : PyInt)
  | float (value : PyValue Float)
  deriving Repr

/-- Why there is no result. -/
inductive PyError where
  /-- Python raises an error, and with it Triton. -/
  | raises (reason : String)
  /-- Python may have a result, but the DSL does not compute it. -/
  | unsupported (reason : String)
  deriving DecidableEq, Repr

/-- What Python computes, for each case of the named constants. -/
abbrev Python := Cases PyError

private def raises {α} (reason : String) : Python α := .error (.raises reason)

/-- Python's `bool` of a known value, or a question. -/
def PyValue.isTrue {ε} (role : Role) : PyValue Bool → Cases ε Bool
  | .known b => .ok b
  | .unknown e => Cases.truth e role

def PyValue.not : PyValue Bool → PyValue Bool
  | .known b => .known (!b)
  | .unknown e => .unknown (.not e)

namespace PyInt

def expr : PyInt → PyExpr
  | .known n => .int n
  | .unknown e => e

/-- The integer lies in the range. A missing end is no bound. -/
def within (n : PyInt) (low high : Option Int) (role : Role := .expect true) {ε : Type} : Cases ε Bool :=
  match n with
  | .known n => .ok ((low.all (· ≤ n)) && (high.all (n ≤ ·)))
  | .unknown e => Cases.between e low high role

private def isZero (n : PyInt) (role : Role := .expect false) : Python Bool :=
  n.within (some 0) (some 0) role

/-- `& | ^` on integers of any size, in two's complement. -/
private def bitwise (f : Nat → Nat → Nat) (a b : Int) : Int :=
  let modulus : Int := 2 ^ (a.natAbs.log2 + b.natAbs.log2 + 3)
  let bits := (f (a % modulus).toNat (b % modulus).toNat : Int)
  if 2 * bits ≥ modulus then bits - modulus else bits

/-- Python's integers grow until the memory is full. The DSL stops at 16 MB. -/
def largestBits : Nat := 2 ^ 27

private def tooLarge {α} : Except PyError α :=
  .error (.unsupported s!"the result has more than {largestBits} bits")

/-- `x << n` for `n ≥ 0`. -/
private def shiftLeft (x n : Int) : Except PyError Int :=
  if x == 0 then .ok 0
  else if n ≥ 2 ^ 63 then .error (.raises "the shift count is too large")
  else if x.natAbs.log2 + n > largestBits then tooLarge
  else .ok (x * 2 ^ n.toNat)

/-- `x ** n` for `n ≥ 0`. -/
def power (x n : Int) : Except PyError Int :=
  if n == 0 then .ok 1
  else if x.natAbs ≤ 1 then .ok (if n % 2 == 0 then x.natAbs else x)
  else if x.natAbs.log2 * n > largestBits then tooLarge
  else .ok (x ^ n.toNat)

/-- The operators on two known integers whose result is an integer. -/
private def compute (op : BinaryOp) (x y : Int) : Except PyError Int :=
  match op with
  | .add => .ok (x + y)
  | .sub => .ok (x - y)
  | .mul => if x.natAbs.log2 + y.natAbs.log2 > largestBits then tooLarge else .ok (x * y)
  | .and => .ok (bitwise (· &&& ·) x y)
  | .or => .ok (bitwise (· ||| ·) x y)
  | .xor => .ok (bitwise (· ^^^ ·) x y)
  | .floordiv => .ok (x.fdiv y)
  | .mod => .ok (x.fmod y)
  | .shl => shiftLeft x y
  | .shr => .ok (x.fdiv (2 ^ min y.toNat (x.natAbs.log2 + 1)))
  | .truediv | .pow => .error (.unsupported "the result need not be an integer")

/-- The operators whose result is an integer. -/
def arith (op : BinaryOp) (a b : PyInt) : Python PyInt := do
  match op with
  -- A zero divisor must survive family selection even when the result has
  -- the same type at every nonzero divisor.
  | .floordiv | .mod => if ← b.isZero .both then raises "division by zero"
  | .shl | .shr => unless ← b.within (some 0) none do raises "negative shift count"
  | _ => pure ()
  if op == .shl then
    unless ← b.within none (some (2 ^ 63 - 1)) do
      unless ← a.isZero do raises "the shift count is too large"
  match a, b with
  | .known x, .known y => return .known (← compute op x y)
  | _, _ => return .unknown (.binary op a.expr b.expr)

/-- The number, or its size if it is too long to read. -/
def describe : PyInt → String
  | .known n =>
      if n.natAbs.log2 < 256 then s!"the Python integer {n}"
      else s!"a {if n < 0 then "negative " else ""}Python integer of {n.natAbs.log2 + 1} bits"
  | .unknown e => s!"the Python integer `{e}`"

end PyInt

namespace PyNum

def expr : PyNum → PyExpr
  | .bool (.known b) => .bool b
  | .int (.known n) => .int n
  | .float (.known x) => .float x.toBits
  | .bool (.unknown e) | .int (.unknown e) | .float (.unknown e) => e

/-- `True` and `False` are the integers 1 and 0 for every operator. -/
def toInt? : PyNum → Option PyInt
  | .bool (.known b) => some (.known (if b then 1 else 0))
  | .bool (.unknown e) => some (.unknown e)
  | .int v => some v
  | .float _ => none

/-- The smallest integer that is too large for a double. -/
private def beyondFloat : Int := 2 ^ 1024 - 2 ^ 970

/-- `float(x)`. An integer beyond the largest double is an error. -/
def toFloat (x : PyNum) : Python (PyValue Float) :=
  match x with
  | .float v => return v
  | .bool (.known b) => return .known (if b then 1.0 else 0.0)
  | .bool (.unknown e) => return .unknown (.toFloat e)
  | .int n => do
      unless ← n.within (some (1 - beyondFloat)) (some (beyondFloat - 1)) do
        raises "the integer is too large for a float"
      match n with
      | .known n => return .known (PyFloat.ofRatio n 1)
      | .unknown e => return .unknown (.toFloat e)

/-- `bool(x)`. -/
def truth : PyNum → PyValue Bool
  | .bool v => v
  | .int (.known n) => .known (n != 0)
  | .float (.known x) => .known (x != 0)
  | .int (.unknown e) => .unknown (.compare .ne e (.int 0))
  | .float (.unknown e) => .unknown (.compare .ne e (.float 0))

private def floatPow (x y : Float) : Except PyError Float :=
  if x == 0 && y < 0 && !y.isInf then .error (.raises "zero cannot be raised to a negative power")
  else if x < 0 && !x.isInf && !y.isInf && !y.isNaN && y.floor != y then
    .error (.unsupported "the result is a complex number")
  else
    let z := x.pow y
    if z.isInf && !x.isInf && !y.isInf then .error (.raises "the result is too large") else .ok z

/-- The operators on two known floats. A divisor is not zero. -/
private def floatCompute (op : BinaryOp) (x y : Float) : Except PyError Float :=
  match op with
  | .add => .ok (x + y)
  | .sub => .ok (x - y)
  | .mul => .ok (x * y)
  | .truediv => .ok (x / y)
  | .floordiv => .ok (PyFloat.divMod x y).1
  | .mod => .ok (PyFloat.divMod x y).2
  | .pow => floatPow x y
  | _ => .error (.raises "the operator is not defined on a float")

/-- An operator that computes in floats. -/
private def floatArith (op : BinaryOp) (a b : PyNum) : Python PyNum := do
  if op matches .and | .or | .xor | .shl | .shr then raises "the operator is not defined on a float"
  if op matches .truediv | .floordiv | .mod then
    unless ← b.truth.isTrue .both do raises "division by zero"
  match ← a.toFloat, ← b.toFloat with
  | .known x, .known y => return .float (.known (← floatCompute op x y))
  | x, y =>
      let result := PyExpr.binary op (PyNum.float x).expr (PyNum.float y).expr
      if op == .pow then
        unless ← Cases.ask (.computes result) (.expect true) .ok do
          throwPower
      return .float (.unknown result)
where
  throwPower : Python Unit :=
    .error (.unsupported "zero to a negative power, a complex number or a number that is too large")

/-- `x / y` for integers, rounded once. -/
private def quotient (x y : PyInt) : Python PyNum := do
  if ← y.isZero .both then raises "division by zero"
  match x, y with
  | .known x, .known y =>
      -- Python gives `0 / -1 = -0.0`.
      let quotient := if x == 0 && y < 0 then -0.0 else PyFloat.ofRatio (if y < 0 then -x else x) y.natAbs
      if quotient.isInf then tooLarge
      return .float (.known quotient)
  | _, _ =>
      let result := PyExpr.binary .truediv x.expr y.expr
      let fits : Python Bool := match x, y with
        | _, .known y => x.within (some (1 - beyondFloat * y.natAbs)) (some (beyondFloat * y.natAbs - 1))
        | .known x, _ => if x.natAbs < beyondFloat then return true else computes result
        | _, _ => computes result
      unless ← fits do tooLarge
      return .float (.unknown result)
where
  tooLarge : Python Unit := raises "the quotient is too large for a float"
  computes (e : PyExpr) : Python Bool := .ask (.computes e) (.expect true) .ok

/-- `op` as Python computes it. Two known values give a known value. -/
def arith (op : BinaryOp) (a b : PyNum) : Python PyNum := do
  match a.toInt?, b.toInt? with
  | some x, some y =>
      match op, a, b with
      | .and, .bool _, .bool _ | .or, .bool _, .bool _ | .xor, .bool _, .bool _ =>
          match ← PyInt.arith op x y with
          | .known n => return .bool (.known (n != 0))
          | .unknown _ => return .bool (.unknown (.binary op a.expr b.expr))
      | .truediv, _, _ => quotient x y
      | .pow, _, _ =>
          -- The sign of the exponent decides whether the result is an integer.
          if ← y.within (some 0) none then
            match x, y with
            | .known x, .known y => return .int (.known (← PyInt.power x y))
            | _, _ => return .int (.unknown (.binary .pow x.expr y.expr))
          if ← x.isZero then raises "zero cannot be raised to a negative power"
          match ← a.toFloat, ← b.toFloat with
          | .known x, .known y => return .float (.known (← floatPow x y))
          | x, y => return .float (.unknown (.binary .pow (PyNum.float x).expr (PyNum.float y).expr))
      | _, _, _ => return .int (← PyInt.arith op x y)
  | _, _ => floatArith op a b

/-- The order of two known numbers, `none` for a nan. -/
private def order (a b : PyNum) : PyValue (Option Ordering) :=
  match a, b, a.toInt?, b.toInt? with
  | _, _, some (.known m), some (.known n) => .known (some (Ord.compare m n))
  | .float (.known x), .float (.known y), _, _ => .known (PyFloat.compare x y)
  | .float (.known x), _, _, some (.known n) => .known ((PyFloat.compareInt n x).map Ordering.swap)
  | _, .float (.known y), some (.known m), _ => .known (PyFloat.compareInt m y)
  | _, _, _, _ => .unknown (.compare .eq a.expr b.expr)

/-- A comparison of two numbers. -/
def compare (op : CompareOp) (a b : PyNum) : PyValue Bool :=
  match order a b with
  | .known found => .known (op.holds found)
  | .unknown _ => .unknown (.compare op a.expr b.expr)

def neg : PyNum → PyNum
  | .float (.known x) => .float (.known (-x))
  | .float (.unknown e) => .float (.unknown (.neg e))
  | .int (.known n) => .int (.known (-n))
  | .bool (.known b) => .int (.known (if b then -1 else 0))
  | .int (.unknown e) | .bool (.unknown e) => .int (.unknown (.neg e))

/-- `+x`: an integer for a bool. -/
def pos (x : PyNum) : PyNum := match x.toInt? with
  | some n => .int n
  | none => x

/-- `~x`, also `~True = -2`. -/
def invert (x : PyNum) : Python PyNum := match x.toInt? with
  | some (.known n) => return .int (.known (-n - 1))
  | some (.unknown e) => return .int (.unknown (.invert e))
  | none => raises "the operator is not defined on a float"

/-- Python's `min` and `max`, as Triton uses them (`language/core.py` 3482-3527):
nan and `-0.0` are errors, and of two equal numbers the first is taken. -/
def extremum (largest : Bool) (a b : PyNum) : Python PyNum := do
  unless (← ordered a) && (← ordered b) do raises "neither number may be nan or -0.0"
  let found := PyExpr.extremum largest a.expr b.expr
  match compare (if largest then .lt else .gt) a b, a, b with
  | .known second, _, _ => return if second then b else a
  | .unknown _, .bool _, .bool _ => return .bool (.unknown found)
  | .unknown _, .int _, .int _ => return .int (.unknown found)
  | .unknown _, .float _, .float _ => return .float (.unknown found)
  -- The values decide the kind of the result.
  | .unknown second, _, _ => return if ← Cases.truth second .both then b else a
where
  ordered : PyNum → Python Bool
    | .float (.known x) => return !(x.isNaN || (x == 0 && PyFloat.negative x))
    | .float (.unknown e) => .ask (.ordered e) (.expect true) .ok
    | _ => return true

/-- The number as an error message shows it. -/
def describe : PyNum → String
  | .bool (.known true) => "True"
  | .bool (.known false) => "False"
  | .bool (.unknown e) => s!"the Python bool `{e}`"
  | .int n => n.describe
  | .float (.known x) => s!"the Python float {PyFloat.repr x}"
  | .float (.unknown e) => s!"the Python float `{e}`"

end PyNum

end VeriTile.Triton.DSL
