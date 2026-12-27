/-
Python numbers of a kernel: literals, constexpr parameters and what Triton
computes from them while it compiles.

Triton 3.7.1 keeps such a number in a `constexpr` and applies the Python
operator to it (`language/core.py`, class `constexpr`), so integers have no
width and a float is a double. The value is known for a literal. For a Lean
constant of the kernel only the kind is known, and for a `Nat` its sign.
-/

namespace VeriTile.Triton.DSL

/-- What is known of a Python integer. -/
inductive PyInt where
  | known (value : Int)
  /-- Some integer that is not negative. -/
  | natural
  | integer
  deriving DecidableEq, Repr

/-- A Python number, with its value if that is known. -/
inductive PyNum where
  | bool (value : Option Bool)
  | int (value : PyInt)
  | float (value : Option Float)
  deriving Repr

namespace PyFloat

/-- The double nearest to `num / den`, ties to even, as Python reads a decimal
literal and divides two integers. Too large a value gives an infinity. -/
def ofRatio (num : Int) (den : Nat) : Float :=
  let n := num.natAbs
  let sign : UInt64 := if num < 0 then 0x8000000000000000 else 0
  if n == 0 || den == 0 then 0.0 else
  let scaled (e : Int) : Nat × Nat := if e ≥ 0 then (n, den * 2 ^ e.toNat) else (n * 2 ^ (-e).toNat, den)
  let first := max ((n.log2 : Int) - den.log2 - 52) (-1074)
  -- The quotient at the first exponent has 52 to 54 bits; it needs at most 53.
  let e := if first > -1074 && (scaled first).1 / (scaled first).2 < 2 ^ 52 then first - 1 else first
  let (a, b) := scaled e
  let q := a / b
  let r := a % b
  let q := if 2 * r > b || (2 * r == b && q % 2 == 1) then q + 1 else q
  let (q, e) := if q == 2 ^ 53 then (2 ^ 52, e + 1) else (q, e)
  if q < 2 ^ 52 then Float.ofBits (sign ||| q.toUInt64) else
  let biased := (e + 1075).toNat
  if biased ≥ 2047 then Float.ofBits (sign ||| 0x7FF0000000000000)
  else Float.ofBits (sign ||| (biased.toUInt64 <<< 52) ||| (q - 2 ^ 52).toUInt64)

/-- A decimal literal: `digits * 10 ^ exponent`. -/
def ofDecimal (digits : Nat) (exponent : Int) : Float :=
  if exponent ≥ 0 then ofRatio (digits * 10 ^ exponent.toNat) 1 else ofRatio digits (10 ^ (-exponent).toNat)

def negative (x : Float) : Bool := x.toBits >>> 63 == 1

/-- A finite double as `(m, e)`, which stands for `m * 2 ^ e`. -/
def parts (x : Float) : Int × Int :=
  let field := ((x.toBits >>> 52) &&& 0x7FF).toNat
  let low := (x.toBits &&& 0xFFFFFFFFFFFFF).toNat
  let (m, e) := if field == 0 then (low, (-1074 : Int)) else (low + 2 ^ 52, (field : Int) - 1075)
  (if negative x then -(m : Int) else m, e)

def ofParts (m e : Int) : Float :=
  if e ≥ 0 then ofRatio (m * 2 ^ e.toNat) 1 else ofRatio m (2 ^ (-e).toNat)

private def zeroLike (x : Float) : Float := if negative x then -0.0 else 0.0

/-- C's `fmod`: the exact remainder, with the sign of `x`. -/
private def remainder (x y : Float) : Float :=
  if x.isNaN || y.isNaN || x.isInf then 0.0 / 0.0
  else if y.isInf then x
  else
    let ((mx, ex), (my, ey)) := (parts x, parts y)
    let e := min ex ey
    ofParts ((mx * 2 ^ (ex - e).toNat).tmod (my * 2 ^ (ey - e).toNat)) e

/-- Python's `x // y` and `x % y` for a nonzero `y` (`_float_div_mod` of CPython). -/
def divMod (x y : Float) : Float × Float :=
  let mod := remainder x y
  let quotient := (x - mod) / y
  let (quotient, mod) :=
    if mod == 0 then (quotient, zeroLike y)
    else if negative y != negative mod then (quotient - 1.0, mod + y) else (quotient, mod)
  let floor := quotient.floor
  let floor := if quotient == 0 then zeroLike (x / y) else if quotient - floor > 0.5 then floor + 1.0 else floor
  (floor, mod)

/-- Python compares an integer with a double by value, without rounding. -/
def compareInt (n : Int) (x : Float) : Option Ordering :=
  if x.isNaN then none
  else if x.isInf then some (if negative x then .gt else .lt)
  else
    let (m, e) := parts x
    some (if e ≥ 0 then compare n (m * 2 ^ e.toNat) else compare (n * 2 ^ (-e).toNat) m)

def compare (x y : Float) : Option Ordering :=
  if x < y then some .lt else if x > y then some .gt else if x == y then some .eq else none

end PyFloat

/-- The binary operators that give a number, without the comparisons. -/
inductive BinaryOp where
  | add | sub | mul | truediv | floordiv | mod | pow | and | or | xor | shl | shr
  deriving DecidableEq, Repr

inductive CompareOp where
  | lt | le | gt | ge | eq | ne
  deriving DecidableEq, Repr

def BinaryOp.symbol : BinaryOp → String
  | .add => "+" | .sub => "-" | .mul => "*" | .truediv => "/" | .floordiv => "//" | .mod => "%"
  | .pow => "**" | .and => "&" | .or => "|" | .xor => "^" | .shl => "<<" | .shr => ">>"

def CompareOp.symbol : CompareOp → String
  | .lt => "<" | .le => "<=" | .gt => ">" | .ge => ">=" | .eq => "==" | .ne => "!="

namespace PyInt

def value? : PyInt → Option Int
  | .known v => some v
  | _ => none

def nonneg : PyInt → Bool
  | .known v => v ≥ 0
  | .natural => true
  | .integer => false

/-- The integer of a result whose value is not known. -/
def unknown (nonneg : Bool) : PyInt := if nonneg then .natural else .integer

/-- `& | ^` on integers of any size, in two's complement. -/
private def bitwise (f : Nat → Nat → Nat) (a b : Int) : Int :=
  let modulus : Int := 2 ^ (a.natAbs.log2 + b.natAbs.log2 + 3)
  let bits := (f (a % modulus).toNat (b % modulus).toNat : Int)
  if 2 * bits ≥ modulus then bits - modulus else bits

/-- Python makes `1 << n` for any `n`; the DSL stops where no register or
buffer length can follow. -/
private def largestShift : Nat := 2 ^ 16

private def intResult (n : Int) : Except String PyInt := .ok (.known n)

/-- The operators whose result is an integer. The error is Python's. -/
def arith (op : BinaryOp) (a b : PyInt) : Except String PyInt :=
  let zeroDivision := b.value? == some 0
  match op, a, b with
  | .floordiv, _, _ | .mod, _, _ =>
      if zeroDivision then .error "division by zero" else
      match a, b with
      | .known x, .known y => intResult (if op matches .floordiv then x.fdiv y else x.fmod y)
      | _, _ => .ok (unknown (b.nonneg && (a.nonneg || op matches .mod)))
  | .shl, _, _ | .shr, _, _ =>
      match a, b with
      | .known x, .known n =>
          if n < 0 then .error "negative shift count"
          else if op matches .shr then intResult (x.fdiv (2 ^ min n.toNat (x.natAbs.log2 + 1)))
          else if x == 0 then intResult 0
          else if n > largestShift then .error "the shift count is too large"
          else intResult (x * 2 ^ n.toNat)
      | _, .known n => if n < 0 then .error "negative shift count" else .ok (unknown a.nonneg)
      | _, _ => .ok (unknown a.nonneg)
  | _, .known x, .known y =>
      match op with
      | .add => intResult (x + y)
      | .sub => intResult (x - y)
      | .mul => intResult (x * y)
      | .and => intResult (bitwise (· &&& ·) x y)
      | .or => intResult (bitwise (· ||| ·) x y)
      | _ => intResult (bitwise (· ^^^ ·) x y)
  | _, _, _ => .ok <| unknown <| match op with
      | .sub => false
      | .and => a.nonneg || b.nonneg
      | _ => a.nonneg && b.nonneg

end PyInt

namespace PyNum

/-- `True` and `False` are the integers 1 and 0 for every operator. -/
def toInt? : PyNum → Option PyInt
  | .bool (some b) => some (.known (if b then 1 else 0))
  | .bool none => some .natural
  | .int v => some v
  | .float _ => none

/-- `float(x)`. An integer beyond the largest double is an error. -/
def toFloat : PyNum → Except String (Option Float)
  | .float v => .ok v
  | .int (.known n) => integer n
  | .bool (some b) => .ok (some (if b then 1.0 else 0.0))
  | _ => .ok none
where
  integer (n : Int) : Except String (Option Float) :=
    let x := PyFloat.ofRatio n 1
    if x.isInf then .error "the integer is too large for a float" else .ok (some x)

private def isZero (x : Float) : Bool := x == 0

private def floatPow (x y : Float) : Except String Float :=
  if x == 0 && y < 0 && !y.isInf then .error "zero cannot be raised to a negative power"
  else if x < 0 && !x.isInf && !y.isInf && !y.isNaN && y.floor != y then .error "the result is a complex number"
  else
    let z := x.pow y
    if z.isInf && !x.isInf && !y.isInf then .error "the result is too large" else .ok z

private def floatArith (op : BinaryOp) (x y : Float) : Except String Float :=
  match op with
  | .add => .ok (x + y)
  | .sub => .ok (x - y)
  | .mul => .ok (x * y)
  | .truediv => if isZero y then .error "division by zero" else .ok (x / y)
  | .floordiv => if isZero y then .error "division by zero" else .ok (PyFloat.divMod x y).1
  | .mod => if isZero y then .error "division by zero" else .ok (PyFloat.divMod x y).2
  | .pow => floatPow x y
  | _ => .error "the operator is not defined on a float"

/-- `op` as Python computes it. Two known values give a known value. -/
def arith (op : BinaryOp) (a b : PyNum) : Except String PyNum := do
  match a.toInt?, b.toInt? with
  | some x, some y =>
      match op, a, b, x, y with
      | .and, .bool _, .bool _, _, _ | .or, .bool _, .bool _, _, _ | .xor, .bool _, .bool _, _, _ =>
          return .bool ((← PyInt.arith op x y).value?.map (· != 0))
      | .truediv, _, _, _, _ =>
          match x, y with
          | _, .known 0 => .error "division by zero"
          | .known x, .known y =>
              -- Python gives `0 / -1 = -0.0`.
              let quotient := if x == 0 && y < 0 then -0.0 else PyFloat.ofRatio (if y < 0 then -x else x) y.natAbs
              if quotient.isInf then .error "the quotient is too large for a float"
              return .float (some quotient)
          | _, _ => return .float none
      | .pow, _, _, .known x, .known y =>
          if y < 0 then return .float (← powFloat a b)
          if x.natAbs > 1 && y > 2 ^ 16 then .error "the exponent is too large"
          return .int (.known (x ^ y.toNat))
      | .pow, _, _, _, _ =>
          if y.nonneg then return .int (.unknown x.nonneg)
          if y.value?.isSome then return .float none
          .error "the sign of the exponent must be known: it decides whether the result is an integer"
      | _, _, _, _, _ => return .int (← PyInt.arith op x y)
  | _, _ => return .float (← powFloat a b)
where
  powFloat (a b : PyNum) : Except String (Option Float) := do
    match ← a.toFloat, ← b.toFloat with
    | some x, some y => some <$> floatArith op x y
    | _, y => do
        -- The operator must exist on floats, and the divisor may be a known zero.
        discard <| floatArith (if op matches .pow then .add else op) 1.0 (y.getD 1.0)
        return none

private def order (a b : PyNum) : Option (Option Ordering) := do
  match a, b with
  | .float x, .float y => return PyFloat.compare (← x) (← y)
  | .float x, _ => return (PyFloat.compareInt (← (← b.toInt?).value?) (← x)).map Ordering.swap
  | _, .float y => return PyFloat.compareInt (← (← a.toInt?).value?) (← y)
  | _, _ => return some (Ord.compare (← (← a.toInt?).value?) (← (← b.toInt?).value?))

/-- A comparison of two numbers, if their values are known. -/
def compare (op : CompareOp) (a b : PyNum) : Option Bool :=
  (order a b).map fun found => match op, found with
    | .ne, none => true
    | _, none => false
    | .lt, some o => o == .lt
    | .le, some o => o != .gt
    | .gt, some o => o == .gt
    | .ge, some o => o != .lt
    | .eq, some o => o == .eq
    | .ne, some o => o != .eq

/-- `bool(x)`, if it is known. -/
def truth : PyNum → Option Bool
  | .bool v => v
  | .int v => v.value?.map (· != 0)
  | .float v => v.map (· != 0)

def neg : PyNum → PyNum
  | .float v => .float (v.map (- ·))
  | x => match x.toInt? with
    | some (.known n) => .int (.known (-n))
    | _ => .int .integer

/-- `+x`: an integer for a bool. -/
def pos (x : PyNum) : PyNum := match x.toInt? with
  | some n => .int n
  | none => x

/-- `~x`, also `~True = -2`. -/
def invert (x : PyNum) : Except String PyNum := match x.toInt? with
  | some (.known n) => .ok (.int (.known (-n - 1)))
  | some _ => .ok (.int .integer)
  | none => .error "the operator is not defined on a float"

/-- Python's `min` and `max`, as Triton uses them (`language/core.py` 3482-3527):
nan and `-0.0` are errors, and of two equal numbers the first is taken. -/
def extremum (largest : Bool) (a b : PyNum) : Except String PyNum :=
  if unordered a || unordered b then .error "neither number may be nan or -0.0" else
  match compare (if largest then .gt else .lt) b a, a, b with
  | some second, _, _ => .ok (if second then b else a)
  | none, .bool _, .bool _ => .ok (.bool none)
  | none, .int x, .int y => .ok (.int (.unknown (if largest then x.nonneg || y.nonneg else x.nonneg && y.nonneg)))
  | none, .float _, .float _ => .ok (.float none)
  | none, _, _ => .error "both values must be known, because their kinds differ"
where
  unordered : PyNum → Bool
    | .float (some x) => x.isNaN || (x == 0 && PyFloat.negative x)
    | _ => false

/-- The number as an error message shows it. -/
def describe : PyNum → String
  | .bool (some true) => "True"
  | .bool (some false) => "False"
  | .bool none => "a Python bool"
  | .int (.known n) => s!"the Python integer {n}"
  | .int _ => "a Python integer"
  | .float (some x) => s!"the Python float {x}"
  | .float none => "a Python float"

end PyNum

end VeriTile.Triton.DSL
