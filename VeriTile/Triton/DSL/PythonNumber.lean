import Lean.Data.Name

/-
Python numbers of a kernel: literals, constexpr parameters and what Triton
computes from them while it compiles.

Triton 3.7.1 keeps such a number in a `constexpr` and applies the Python
operator to it (`language/core.py`, class `constexpr`), so integers have no
width and a float is a double. The value is known for a literal. For a named
constant of the kernel only the kind is known, and for a `Nat` its sign; a number
computed from it carries its name.
-/

namespace VeriTile.Triton.DSL

/-- The named constants on which an unknown value depends: at least one. -/
structure Unknowns where
  first : Lean.Name
  more : List Lean.Name := []
  deriving DecidableEq, Repr

namespace Unknowns

def all (u : Unknowns) : List Lean.Name := u.first :: u.more

def union (u v : Unknowns) : Unknowns := { u with more := u.more ++ v.all.filter (!u.all.contains ·) }

/-- "`n`", "`n` and `r`". -/
def describe (u : Unknowns) : String := " and ".intercalate (u.all.map (s!"`{·}`"))

/-- The reason why an answer is missing. -/
def missing (u : Unknowns) : String :=
  if u.more.isEmpty then s!"the value of {u.describe} is not known" else s!"the values of {u.describe} are not known"

end Unknowns

/-- A value that Triton knows while it compiles. The DSL knows it as well, unless
it depends on a named constant. -/
inductive PyValue (α : Type) where
  | known (value : α)
  | unknown (names : Unknowns)
  deriving DecidableEq, Repr

namespace PyValue

def map {α β} (f : α → β) : PyValue α → PyValue β
  | .known a => .known (f a)
  | .unknown u => .unknown u

def map₂ {α β γ} (f : α → β → γ) : PyValue α → PyValue β → PyValue γ
  | .known a, .known b => .known (f a b)
  | .known _, .unknown u | .unknown u, .known _ => .unknown u
  | .unknown u, .unknown v => .unknown (u.union v)

def value? {α} : PyValue α → Option α
  | .known a => some a
  | .unknown _ => none

end PyValue

/-- What is known of a Python integer. -/
inductive PyInt where
  | known (value : Int)
  /-- `nonneg`: it is certainly not negative. -/
  | unknown (nonneg : Bool) (names : Unknowns)
  deriving DecidableEq, Repr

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

/-- The digits and the exponent of the shortest decimal number `0.d₁d₂… * 10 ^ e`
that is read back as `x`, and of those the nearest to `x`. For a finite `x > 0`. -/
private def shortest (x : Float) : Nat × Int :=
  let (m, e) := parts x
  let (num, den) : Nat × Nat := if e ≥ 0 then (m.toNat * 2 ^ e.toNat, 1) else (m.toNat, 2 ^ (-e).toNat)
  let below (p : Int) : Bool := if p ≥ 0 then 10 ^ p.toNat ≤ num / den else den ≤ num * 10 ^ (-p).toNat
  -- `10 ^ (point - 1) ≤ x < 10 ^ point`
  let guess : Int := ((num.log2 : Int) - den.log2) * 30103 / 100000
  let point := [guess + 2, guess + 1, guess, guess - 1].find? (fun p => below (p - 1)) |>.getD (guess - 1)
  let attempt (count : Nat) : Option (Nat × Int) :=
    let last := point - count
    let (a, b) := if last ≥ 0 then (num, den * 10 ^ last.toNat) else (num * 10 ^ (-last).toNat, den)
    let low := a / b
    let near := if 2 * (a % b) > b || (2 * (a % b) == b && low % 2 == 1) then [low + 1, low] else [low, low + 1]
    (near.find? fun digits => ofDecimal digits last == x).map (·, last)
  -- 17 digits are enough for every double.
  ((List.range 17).findSome? fun n => attempt (n + 1)).getD (m.toNat, e)

/-- Python's `repr`, which differs for any two different numbers. -/
def repr (x : Float) : String :=
  if x.isNaN then "nan" else
  let sign := if negative x then "-" else ""
  if x.isInf then sign ++ "inf" else if x == 0 then sign ++ "0.0" else
  let (digits, last) := shortest x.abs
  let text := (toString digits).toList
  let point := last + text.length
  -- A rounding up to a power of ten leaves zeros.
  let text := (text.reverse.dropWhile (· == '0')).reverse
  let zeros (n : Int) := List.replicate n.toNat '0'
  let body :=
    if -4 < point && point ≤ 16 then
      if point ≤ 0 then ['0', '.'] ++ zeros (-point) ++ text
      else
        let whole := text.take point.toNat ++ zeros (point - text.length)
        whole ++ ['.'] ++ (if text.length ≤ point.toNat then ['0'] else text.drop point.toNat)
    else
      let exponent := point - 1
      let size := toString exponent.natAbs
      text.take 1 ++ (if text.length > 1 then '.' :: text.drop 1 else []) ++
        ['e', if exponent < 0 then '-' else '+'] ++ (if size.length < 2 then ['0'] else []) ++ size.toList
  sign ++ String.ofList body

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

def value : PyInt → PyValue Int
  | .known v => .known v
  | .unknown _ names => .unknown names

def value? (n : PyInt) : Option Int := n.value.value?

def nonneg : PyInt → Bool
  | .known v => v ≥ 0
  | .unknown nonneg _ => nonneg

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
def arith (op : BinaryOp) (a b : PyInt) : Except PyError PyInt := do
  match op, b with
  | .floordiv, .known y | .mod, .known y => if y == 0 then throw (.raises "division by zero")
  | .shl, .known y | .shr, .known y => if y < 0 then throw (.raises "negative shift count")
  | _, _ => pure ()
  match a, b, a.value.map₂ (·, ·) b.value with
  | _, _, .known (x, y) => return .known (← compute op x y)
  | _, _, .unknown names =>
      let nonneg := match op with
        | .sub => false
        | .and => a.nonneg || b.nonneg
        | .shl | .shr => a.nonneg
        | .mod => b.nonneg
        | _ => a.nonneg && b.nonneg
      return .unknown nonneg names

/-- The number, or its size if it is too long to read. -/
def describe : PyInt → String
  | .known n =>
      if n.natAbs.log2 < 256 then s!"the Python integer {n}"
      else s!"a {if n < 0 then "negative " else ""}Python integer of {n.natAbs.log2 + 1} bits"
  | .unknown _ names => s!"a Python integer that depends on {names.describe}"

end PyInt

namespace PyNum

/-- `True` and `False` are the integers 1 and 0 for every operator. -/
def toInt? : PyNum → Option PyInt
  | .bool (.known b) => some (.known (if b then 1 else 0))
  | .bool (.unknown names) => some (.unknown true names)
  | .int v => some v
  | .float _ => none

/-- `float(x)`. An integer beyond the largest double is an error. -/
def toFloat (x : PyNum) : Except PyError (PyValue Float) :=
  match x, x.toInt? with
  | .float v, _ => .ok v
  | _, some (.known n) =>
      let x := PyFloat.ofRatio n 1
      if x.isInf then .error (.raises "the integer is too large for a float") else .ok (.known x)
  | _, some (.unknown _ names) => .ok (.unknown names)
  | .bool v, none => .ok (v.map fun b => if b then 1.0 else 0.0)
  | .int v, none => .ok (v.value.map fun n => PyFloat.ofRatio n 1)

private def isZero (x : Float) : Bool := x == 0

private def floatPow (x y : Float) : Except PyError Float :=
  if x == 0 && y < 0 && !y.isInf then .error (.raises "zero cannot be raised to a negative power")
  else if x < 0 && !x.isInf && !y.isInf && !y.isNaN && y.floor != y then
    .error (.unsupported "the result is a complex number")
  else
    let z := x.pow y
    if z.isInf && !x.isInf && !y.isInf then .error (.raises "the result is too large") else .ok z

private def floatArith (op : BinaryOp) (x y : Float) : Except PyError Float :=
  match op with
  | .add => .ok (x + y)
  | .sub => .ok (x - y)
  | .mul => .ok (x * y)
  | .truediv => if isZero y then .error (.raises "division by zero") else .ok (x / y)
  | .floordiv => if isZero y then .error (.raises "division by zero") else .ok (PyFloat.divMod x y).1
  | .mod => if isZero y then .error (.raises "division by zero") else .ok (PyFloat.divMod x y).2
  | .pow => floatPow x y
  | _ => .error (.raises "the operator is not defined on a float")

/-- `op` as Python computes it. Two known values give a known value. -/
def arith (op : BinaryOp) (a b : PyNum) : Except PyError PyNum := do
  match a.toInt?, b.toInt? with
  | some x, some y =>
      match op, a, b with
      | .and, .bool _, .bool _ | .or, .bool _, .bool _ | .xor, .bool _, .bool _ =>
          return .bool ((← PyInt.arith op x y).value.map (· != 0))
      | .truediv, _, _ =>
          if y.value? == some 0 then throw (.raises "division by zero")
          match x.value.map₂ (·, ·) y.value with
          | .unknown names => return .float (.unknown names)
          | .known (x, y) =>
              -- Python gives `0 / -1 = -0.0`.
              let quotient := if x == 0 && y < 0 then -0.0 else PyFloat.ofRatio (if y < 0 then -x else x) y.natAbs
              if quotient.isInf then throw (.raises "the quotient is too large for a float")
              return .float (.known quotient)
      | .pow, _, _ =>
          match y, x.value.map₂ (·, ·) y.value with
          | _, .known (x, y) =>
              if y < 0 then return .float (← powFloat a b)
              return .int (.known (← PyInt.power x y))
          | .known y, .unknown names =>
              if y < 0 then return .float (.unknown names)
              return .int (.unknown (x.nonneg || y % 2 == 0) names)
          | .unknown nonneg own, .unknown names =>
              if nonneg then return .int (.unknown x.nonneg names)
              throw <| .unsupported
                s!"the sign of the exponent decides whether the result is an integer, and {own.missing}"
      | _, _, _ => return .int (← PyInt.arith op x y)
  | _, _ => return .float (← powFloat a b)
where
  powFloat (a b : PyNum) : Except PyError (PyValue Float) := do
    let (x, y) := (← a.toFloat, ← b.toFloat)
    match x.map₂ (·, ·) y with
    | .known (x, y) => .known <$> floatArith op x y
    | .unknown names =>
        -- The operator must exist on floats, and the divisor may be a known zero.
        discard <| floatArith (if op matches .pow then .add else op) 1.0 (y.value?.getD 1.0)
        return .unknown names

private def order (a b : PyNum) : PyValue (Option Ordering) :=
  match a, b with
  | .float x, .float y => x.map₂ PyFloat.compare y
  | .float x, .int n => x.map₂ (fun x n => (PyFloat.compareInt n x).map Ordering.swap) n.value
  | .float x, .bool b => x.map₂ (fun x b => (PyFloat.compareInt (ofBool b) x).map Ordering.swap) b
  | .int n, .float y => n.value.map₂ PyFloat.compareInt y
  | .bool b, .float y => b.map₂ (fun b y => PyFloat.compareInt (ofBool b) y) y
  | .int m, .int n => m.value.map₂ ints n.value
  | .int m, .bool b => m.value.map₂ (fun m b => ints m (ofBool b)) b
  | .bool b, .int n => b.map₂ (fun b n => ints (ofBool b) n) n.value
  | .bool a, .bool b => a.map₂ (fun a b => ints (ofBool a) (ofBool b)) b
where
  ofBool (b : Bool) : Int := if b then 1 else 0
  ints (m n : Int) : Option Ordering := some (Ord.compare m n)

/-- What the operator says of two values in this order, `none` for a nan. -/
def _root_.VeriTile.Triton.DSL.CompareOp.holds (op : CompareOp) (found : Option Ordering) : Bool :=
  match op, found with
  | .ne, none => true
  | _, none => false
  | .lt, some o => o == .lt
  | .le, some o => o != .gt
  | .gt, some o => o == .gt
  | .ge, some o => o != .lt
  | .eq, some o => o == .eq
  | .ne, some o => o != .eq

/-- A comparison of two numbers. -/
def compare (op : CompareOp) (a b : PyNum) : PyValue Bool := (order a b).map op.holds

/-- `bool(x)`. -/
def truth : PyNum → PyValue Bool
  | .bool v => v
  | .int v => v.value.map (· != 0)
  | .float v => v.map (· != 0)

def neg : PyNum → PyNum
  | .float v => .float (v.map (- ·))
  | .int (.known n) => .int (.known (-n))
  | .bool (.known b) => .int (.known (if b then -1 else 0))
  | .int (.unknown _ names) | .bool (.unknown names) => .int (.unknown false names)

/-- `+x`: an integer for a bool. -/
def pos (x : PyNum) : PyNum := match x.toInt? with
  | some n => .int n
  | none => x

/-- `~x`, also `~True = -2`. -/
def invert (x : PyNum) : Except PyError PyNum := match x.toInt? with
  | some (.known n) => .ok (.int (.known (-n - 1)))
  | some (.unknown _ names) => .ok (.int (.unknown false names))
  | none => .error (.raises "the operator is not defined on a float")

/-- Python's `min` and `max`, as Triton uses them (`language/core.py` 3482-3527):
nan and `-0.0` are errors, and of two equal numbers the first is taken. -/
def extremum (largest : Bool) (a b : PyNum) : Except PyError PyNum :=
  if unordered a || unordered b then .error (.raises "neither number may be nan or -0.0") else
  match compare (if largest then .lt else .gt) a b, a, b with
  | .known second, _, _ => .ok (if second then b else a)
  | .unknown names, .bool _, .bool _ => .ok (.bool (.unknown names))
  | .unknown names, .int x, .int y =>
      .ok (.int (.unknown (if largest then x.nonneg || y.nonneg else x.nonneg && y.nonneg) names))
  | .unknown names, .float _, .float _ => .ok (.float (.unknown names))
  | .unknown names, _, _ =>
      .error <| .unsupported
        s!"the kinds of the numbers differ, so the values decide the kind of the result, and {names.missing}"
where
  unordered : PyNum → Bool
    | .float (.known x) => x.isNaN || (x == 0 && PyFloat.negative x)
    | _ => false

/-- The number as an error message shows it. -/
def describe : PyNum → String
  | .bool (.known true) => "True"
  | .bool (.known false) => "False"
  | .bool (.unknown names) => s!"a Python bool that depends on {names.describe}"
  | .int n => n.describe
  | .float (.known x) => s!"the Python float {PyFloat.repr x}"
  | .float (.unknown names) => s!"a Python float that depends on {names.describe}"

end PyNum

end VeriTile.Triton.DSL
