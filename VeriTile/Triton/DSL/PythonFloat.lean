/-
The arithmetic of Python's float, a double, where Lean's `Float` does not have it.
-/

namespace VeriTile.Triton.DSL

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

end VeriTile.Triton.DSL
