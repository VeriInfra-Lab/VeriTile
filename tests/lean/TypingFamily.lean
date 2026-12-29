import VeriTile.Triton.DSL.Typing.State

/-!
# Types that depend on named constants

A family has the result of its rule for every value of the constants, asks no
question twice, and stays small where many constants meet. The states of a kernel
are joined after each `if`, so twenty independent conditions cost twenty visits.
-/

open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Triton.DSL.Types

namespace VeriTile.Tests.TypingFamily

def flag (n : Nat) : Condition := .truth (.name (.num `c n) .bool)
def between (low high : Int) : Condition := .between (.name `k .integer) (some low) (some high)

/-! ## Families -/

/-- `Nat` results without an error. -/
def ofCases (rule : Cases Unit Nat) : Family (Except Unit Nat) := (rule.family (fun _ e => e) []).restrict []

/-- No path asks a question whose answer the questions above it decide. -/
def onlyOpen {α} (facts : Facts) : Family α → Bool
  | .one _ => true
  | .ask c a b => (facts.answer c).isNone && onlyOpen (facts ++ [.condition c true]) a && onlyOpen (facts ++ [.condition c false]) b
  | .askDType p a b c d e f => (facts.dtype p).isNone && onlyOpen (facts ++ [.dtype p .real]) a &&
      onlyOpen (facts ++ [.dtype p .fp32]) b && onlyOpen (facts ++ [.dtype p .fp16]) c && onlyOpen (facts ++ [.dtype p .bf16]) d &&
      onlyOpen (facts ++ [.dtype p .f8e4]) e && onlyOpen (facts ++ [.dtype p .f8e5]) f

/-- A rule that asks five conditions and a dtype in an order that `seed` decides. -/
def scrambled (seed : Nat) : Nat → Nat → Cases Unit Nat
  | 0, sum => .ok (sum % 3)
  | fuel + 1, sum =>
      let n := (seed / 7 ^ fuel + sum * 5) % 7
      if n == 6 then .askDType `E fun d => scrambled seed fuel (sum + (if d == .fp16 then 1 else 0))
      else if n == 5 then .ask (between 0 (sum % 2)) .both fun b => scrambled seed fuel (sum + b.toNat)
      else .ask (flag n) .both fun b => scrambled seed fuel (2 * sum + b.toNat)

/-- Values of the constants, by their number. -/
def holds (values : Nat) : Condition → Bool
  | .truth (.name (.num _ n) _) => (values / 2 ^ n) % 2 == 1
  | .between _ (some low) (some high) => let k : Int := (values / 32 % 3 : Nat); low ≤ k && k ≤ high
  | _ => false

#guard (List.range 200).all fun seed =>
  let rule := scrambled (seed * 7919 + 13) 6 1
  let family := ofCases rule
  onlyOpen [] family && (List.range 96).all fun values => [FloatDType.fp16, .real].all fun d =>
    family.resolve (holds values) (fun _ => d) == rule.resolve (holds values) (fun _ => d)

-- A question whose answers lead to one result is left out.
#guard ofCases (.ask (flag 0) .both fun _ => .ok 1) == .one (.ok 1)
-- An usual answer is not asked, unless only the other one has a result.
#guard ofCases (.ask (flag 0) (.expect true) fun b => if b then .ok 1 else .error ()) == .one (.ok 1)
#guard (ofCases (.ask (flag 0) (.expect true) fun b => if b then .error () else .ok 1)).size == 2

/-- int32 or int64, as the condition says. -/
def someInteger (n : Nat) : Family TTy := .ask (flag n) (.one (.tensor .int32)) (.one (.tensor .int64))

def binaryOf (op : BinaryOp) (a b : Family TTy) (facts : Facts := []) : Result TTy :=
  Typing.run (facts := facts) (place := .missing) do
    let get (x : Family TTy) : Typing TTy := Typing.of (x.map .ok)
    return (← binary op (← get a) (← get b)).type

def valueOr {α} [BEq α] (other : α) (x : Result α) : Family α := x.map fun | .ok a => a | .error _ => other

/-- The sum of so many names. -/
def sum (n : Nat) : Family TTy :=
  (List.range n).foldl (init := .one (.tensor .int8)) fun all n => valueOr .none (binaryOf .add all (someInteger n))

-- One result more for each name, not twice as many.
#guard (sum 12).size == 13
#guard (sum 40).size == 41
#guard (sum 5).resolve (fun _ => true) (fun _ => .fp32) == .tensor .int32
#guard (List.range 5).all fun n => (sum 5).resolve (· != flag n) (fun _ => .fp32) == .tensor .int64
-- The same name twice asks once.
#guard (valueOr .none (binaryOf .mul (someInteger 0) (someInteger 0))).size == 2
#guard binaryOf .add (someInteger 0) (someInteger 1) [.condition (flag 0) false] == .one (.ok (.tensor .int64))

/-! ## States -/

def held (t : TTy) : Result Held := .one (.ok { type := t })
def test (n : Nat) : Result TTy := .one (.ok (.py (.bool (.unknown (.name (.num `c n) .bool)))))
def atRuntime : Result TTy := .one (.ok (.tensor .int1))
def failing (reason : String) : Result Held :=
  .one (.error { error := { kind := .tritonRejects, subject := "the test", reason }, place := .missing })

def assign (name : Lean.Name) (t : TTy) (facts : Facts) (s : TypeState) : TypeState := s.assign facts name (held t)
def bad (reason : String) (facts : Facts) (s : TypeState) : TypeState := s.check facts (failing reason)

/-- `if test: yes else: no`. -/
def when_ (test : Result TTy) (yes : Facts → TypeState → TypeState) (no : Facts → TypeState → TypeState := fun _ s => s)
    (facts : Facts := []) (s : TypeState := {}) : TypeState :=
  s.visitIf facts .missing test fun truth => if truth then yes else no

def show_ (s : TypeState) (name : Lean.Name) : List String := (s.slot name).leaves.map fun (_, slot) => match slot with
  | .unbound => "-"
  | .held h => h.type.describe
  | .finishedIndex e => s!"index {e}"

def rejected (s : TypeState) : Option String := s.rejection?.map (·.error.message)

-- Twenty independent conditions, each of which changes `x` and a name of its own.
def twenty : TypeState := (List.range 20).foldl (init := {}) fun s n =>
  let s := when_ (test n) (assign (.num `y n) (.tensor .fp16)) (assign (.num `y n) (.tensor .fp32)) [] s
  let s := when_ (test n) (assign `x (.tensor (if n % 2 == 0 then .int32 else .int64))) (s := s)
  if n % 3 == 0 then when_ (test n) (bad s!"error {n}") (s := s) else s
#guard (twenty.slot `x).size == 21
#guard twenty.failure.size == 8
#guard (List.range 20).all fun n => (twenty.slot (.num `y n)).size == 2
#guard (rejected twenty).isNone

-- A later `if` on the same condition finds the name bound.
#guard show_ (when_ (test 0) (fun facts s => s.assign facts `y ((s.slot `x).map fun
    | .held h => .ok h
    | _ => .error { error := { kind := .tritonRejects, subject := "", reason := "" }, place := .missing }))
  (s := when_ (test 0) (assign `x (.tensor .fp32)))) `y == ["fp32", "-"]

-- Conditions that exclude each other. No case is left for the inner arm.
#guard show_ (when_ (test 0) (fun facts s => when_ (test 0) (assign `x (.tensor .fp32)) (assign `x (.tensor .int8)) facts s)) `x ==
  ["fp32", "-"]

-- Two arms that are both in the kernel.
#guard show_ (when_ atRuntime (assign `x (.tensor .fp32)) (assign `x (.tensor .fp32))) `x == ["fp32"]
#guard show_ (when_ atRuntime (assign `x (.tensor .fp32))) `x == ["-"]
#guard rejected (when_ atRuntime (assign `x (.tensor .fp32)) (assign `x (.tensor .int32))) ==
  some "Triton rejects the values of `x` after this `if`: it is fp32 in one arm and int32 in the other"
#guard rejected (when_ atRuntime (assign `x (.tensor .fp32)) (s := assign `x (.tensor .int32) [] {})) ==
  some "Triton rejects the values of `x` after this `if`: it was int32 before and becomes fp32"

-- An error in one case only, and an error in every case.
#guard (rejected (when_ (test 0) (bad "a"))).isNone
#guard rejected (when_ (test 0) (bad "a") (bad "b")) ==
  some "Triton rejects the test: a. This is so if `c.0` is true; Triton rejects the kernel in every other case too"
#guard rejected (when_ (test 0) (bad "a") (bad "a")) == some "Triton rejects the test: a"
-- The first error of a case counts.
#guard rejected (bad "second" [] (bad "first" [] {})) == some "Triton rejects the test: first"
-- The condition decides which arm is an error at run time.
#guard rejected (when_ atRuntime (fun facts s => when_ (test 0) (bad "a") (facts := facts) (s := s))
    (fun facts s => when_ (test 0) (fun _ s => s) (bad "b") facts s)) ==
  some "Triton rejects the test: a. This is so if `c.0` is true; Triton rejects the kernel in every other case too"
#guard rejected (when_ (.one (.ok (.py (.float (.known 1.0))))) (bad "a")) ==
  some "Triton rejects the Python float 1.0 as a condition: a Python float cannot decide a branch"

/-! ## Loops in the kernel -/

def for_ (body : TypeState → TypeState) (s : TypeState) (index : Result Elem := .one (.ok .int32)) : TypeState :=
  s.visitLoop [] .missing (some (`i, index)) body

#guard show_ (for_ (assign `x (.tensor .fp32) []) {}) `x == ["-"]
#guard show_ (for_ id {}) `i == ["index int32"]
#guard show_ (for_ (assign `x (.tensor .fp32) []) (assign `x (.tensor .fp32) [] {})) `x == ["fp32"]
#guard rejected (for_ (assign `x (.tensor .fp32) []) (assign `x (.tensor .fp16) [] {})) ==
  some "Triton rejects the change of `x` in this loop: it is fp16 before the loop and becomes fp32"
-- The index is a tensor for the rules, also after its loop.
#guard rejected (for_ (for_ (index := .one (.ok .int64)) id) {} (.one (.ok .int32))) == none
#guard rejected (TypeState.visitLoop (for_ id {}) [] .missing (some (`j, .one (.ok .int32))) (for_ (index := .one (.ok .int64)) id)) ==
  some "Triton rejects the change of `i` in this loop: it is int32 before the loop and becomes int64"
-- The type before the loop depends on a constant, and only one case agrees.
#guard (rejected (for_ (assign `x (.tensor .fp32) [])
  (when_ (test 0) (assign `x (.tensor .fp32)) (assign `x (.tensor .fp16))))).isNone

/-! ## Loops over `tl.static_range` -/

def natural (name : Lean.Name) : TTy := .py (.int (.unknown (.name name .natural)))
def number (n : Int) : TTy := .py (.int (.known n))

def static (stop : TTy) (body : Facts → TypeState → TypeState) (s : TypeState) : TypeState :=
  s.visitStatic [] .missing `i 0 (Typing.run (staticRange stop : Rule StaticRange) [] .missing) body

/-- Types of an expression in the index. -/
def index (f : TTy → Rule TTy) (facts : Facts) (s : TypeState) : Result TTy := Typing.run (facts := facts) (place := .missing) do
  match ← Typing.of ((s.slot `i).map .ok) with
  | .held h => f h.type
  | _ => return .none

def isIndex (n : Int) : Facts → TypeState → Result TTy :=
  index fun i => do return (← Types.compare .eq i (number n)).type

-- The index of a loop with known ends is known in every visit, and after the loop.
#guard show_ (static (number 3) (fun _ s => s) {}) `i == ["the Python integer 2"]
#guard show_ (static (number 0) (fun _ s => s) {}) `i == ["-"]
#guard show_ (static (number 1000000) (fun _ s => s) {}) `i == ["the Python integer 999999"]
#guard rejected (static (number 3) (fun facts s => when_ (isIndex 2 facts s) (bad "a") (facts := facts) (s := s)) {}) == some "Triton rejects the test: a"
#guard (rejected (static (number 2) (fun facts s => when_ (isIndex 2 facts s) (bad "a") (facts := facts) (s := s)) {})).isNone
-- A named count: the first visit may not happen.
#guard show_ (static (natural `n) (assign `x (.tensor .fp32)) {}) `x == ["fp32", "-"]
#guard show_ (static (natural `n) (assign `x (.tensor .fp32)) (assign `x (.tensor .fp32) [] {})) `x == ["fp32"]
#guard (rejected (static (natural `n) (bad "a") {})).isNone
-- `if i == 0: x = 1.0 else: x = x` binds `x` in the first visit.
#guard show_ (static (natural `n) (fun facts s => when_ (isIndex 0 facts s) (assign `x (.tensor .fp32)) (facts := facts) (s := s)) {}) `x == ["fp32", "-"]
-- The type after a loop may be that of any visit.
def alternating (s : TypeState) : TypeState := static (natural `n) (fun facts s =>
  when_ (index (fun i => do return (← Types.compare .eq (← binary .mod i (number 2)).type (number 0)).type) facts s)
    (assign `x (.tensor .fp32)) (assign `x (.tensor .fp16)) facts s) s
#guard (show_ (alternating {}) `x).eraseDups == ["fp16", "fp32", "-"]
#guard (rejected (alternating {})).isNone
-- An error at every index is an error if the loop has one.
#guard rejected (static (natural `n) (bad "a") {} |> bad "b" []) ==
  some "Triton rejects the test: a. This is so if `n` is at least 1; Triton rejects the kernel in every other case too"
-- A type that grows with every visit.
#guard ((static (natural `n) (fun facts s => s.assign facts `x ((s.slot `x).map fun
    | .held h => .ok { type := .tuple [h.type] }
    | _ => .ok { type := .none })) {}).failure.any (·.any (·.error.kind == .unsupported)))
-- A number computed from the index of the visit before is not the index of this one.
#guard (rejected (static (number 9) (fun facts s =>
    let s := if s.slot `j == s.slot `i then bad "the same" facts s else s
    s.set `j (s.slot `i)) {})).isNone
#guard (static (natural `n) (fun facts s =>
    let s := if s.slot `j == s.slot `i then bad "the same" facts s else s
    s.set `j (s.slot `i)) {}).failure == .one none

end VeriTile.Tests.TypingFamily
