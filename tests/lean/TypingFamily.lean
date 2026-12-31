import VeriTile.Triton.DSL.Typing.State

/-!
# Types that depend on named constants

A family has the result of its rule for every value of the constants, asks no
question twice, and stays small where many constants meet. The states of a kernel
are joined after each `if`, so forty independent conditions cost forty visits.
-/

open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Triton.DSL.Types

namespace VeriTile.Tests.TypingFamily

def flag (n : Nat) : Condition := .truth (.name (.num `c n) .bool)
def between (low high : Int) : Condition := .between (.name `k .integer) (some low) (some high)

/-! ## Families -/

/-- `Nat` results without an error. -/
def ofCases (rule : Cases Unit Nat) : Family (Except Unit Nat) := (rule.family (fun _ e => e) []).restrict []

/-- Every part of a question is possible, two parts next to each other differ, and all
paths ask in the one order. -/
def onlyOpen {α} (x : Family α) : Bool := x.nodes.all fun n =>
  let below := n.next.toList.filterMap fun | .node i => x.nodes[i]?.map (·.question) | .result _ => none
  below.all (fun q => n.question.compare q == .lt) && n.next.size > 1 && match n.question with
    | .integer _ => n.cuts.size + 1 == n.next.size && (n.cuts.toList.zip (n.cuts.toList.drop 1)).all (fun (a, b) => a < b) &&
        (n.next.toList.zip (n.next.toList.drop 1)).all fun (a, b) => a != b
    | _ => n.next.toList.eraseDups.length > 1

/-- No two nodes of the table are equal, and no result stands there twice. -/
def shared {α} [BEq α] (x : Family α) : Bool :=
  x.nodes.toList.eraseDups.length == x.nodes.size && x.results.toList.eraseDups.length == x.results.size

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
  | .between _ low high => let k : Int := (values / 32 % 3 : Nat); low.all (· ≤ k) && high.all (k ≤ ·)
  | _ => false

#guard (List.range 200).all fun seed =>
  let rule := scrambled (seed * 7919 + 13) 6 1
  let family := ofCases rule
  onlyOpen family && shared family && (List.range 96).all fun values => [FloatDType.fp16, .real].all fun d =>
    family.resolve (holds values) (fun _ => d) == some (rule.resolve (holds values) (fun _ => d))

-- A question whose answers lead to one result is left out.
#guard ofCases (.ask (flag 0) .both fun _ => .ok 1) |>.sameTable (.one (.ok 1))
-- An usual answer is not asked, unless only the other one has a result.
#guard ofCases (.ask (flag 0) (.expect true) fun b => if b then .ok 1 else .error ()) |>.sameTable (.one (.ok 1))
#guard (ofCases (.ask (flag 0) (.expect true) fun b => if b then .error () else .ok 1)).size == 3
-- What the question decides about a remainder: an odd number is not zero.
def odd : Condition := .between (.binary .mod (.name `n .natural) (.int 2)) (some 1) (some 1)
#guard (ofCases (.ask (.between (.name `n .natural) (some 1) none) .both fun b =>
  if b then .ask odd .both fun b => .ok b.toNat else .ok 0)).size == 3

/-! ### Many conditions on one integer -/

def remainder (period : Int) : PyExpr := .binary .mod (.name `k .integer) (.int period)

/-- A rule that asks where `k` and its remainders lie, in an order that `seed` decides. -/
def ranges (seed : Nat) : Nat → Nat → Cases Unit Nat
  | 0, sum => .ok (sum % 3)
  | fuel + 1, sum =>
      let n := (seed / 11 ^ fuel + sum * 7) % 11
      let low : Int := (n * 5 + sum * 3) % 13 - 6
      let condition : Condition := match n with
        | 0 | 1 => .between (.name `k .integer) none (some low)
        | 2 | 3 => .between (.name `k .integer) (some low) none
        | 4 | 5 | 6 => .between (.name `k .integer) (some low) (some low)
        | 7 | 8 => .between (.name `k .integer) (some low) (some (low + n - 5))
        | 9 => .between (remainder 2) (some 1) (some 1)
        | _ => .between (remainder 3) (some 0) (some 1)
      .ask condition .both fun b => ranges seed fuel (2 * sum + b.toNat)

/-- Where `k` has this value. -/
def at_k (k : Int) : Condition → Bool
  | .between e low high =>
      let value := match e with
        | .binary .mod _ (.int period) => k.fmod period
        | _ => k
      low.all (· ≤ value) && high.all (value ≤ ·)
  | _ => false

#guard (List.range 300).all fun seed =>
  let rule := ranges (seed * 104729 + 57) 7 1
  let family := ofCases rule
  onlyOpen family && shared family && (List.range 40).all fun k =>
    family.resolve (at_k (k - 20)) (fun _ => .fp32) == some (rule.resolve (at_k (k - 20)) (fun _ => .fp32)) &&
    -- What a result says of the constants is true wherever it is the result.
    family.common.all fun (facts, a) => family.resolve (at_k (k - 20)) (fun _ => .fp32) != some a ||
      facts.all fun | .condition c b => at_k (k - 20) c == b | _ => true

/-- `if k == 0: … elif k == 1: …`, with a result for each arm. -/
def arms (n : Nat) (result : Nat → Nat) : Family Nat :=
  (List.range n).foldr (init := .one (result n)) fun (i : Nat) rest => .ofCondition (between i i) (.one (result i)) rest
-- One question, however many numbers it is about.
#guard (arms 200 id).nodes.size == 1
#guard (arms 200 id).size == 402
#guard (Family.map₂ (· + ·) (arms 200 (· % 2)) (arms 200 (· / 100))).nodes.size == 1
-- The facts of a result do not repeat what each question said.
#guard ((arms 200 id).common.find? (·.2 == 200)).map (·.1) == some [.condition (between 0 199) false]
#guard ((arms 9 (· / 8)).common.find? (·.2 == 0)).map (·.1) ==
  some [.condition (between 0 7) true]
#guard ((arms 9 (· / 8)).common.find? (·.2 == 1)).map (·.1) == some [.condition (between 0 7) false]
#guard Facts.and [.condition (between 0 9) true] [.condition (between 5 20) true, .condition (between 7 7) false] ==
  [.condition (between 5 9) true, .condition (between 7 7) false]
#guard Facts.and [.condition (between 0 9) true, .condition (flag 0) true] [.condition (between 0 9) false] ==
  [.condition (between 0 9) true, .condition (flag 0) true, .condition (between 0 9) false]

/-! ### Types -/

/-- int32 or int64, as the condition says. -/
def someInteger (n : Nat) : Family TTy := .ofCondition (flag n) (.one (.tensor .int32)) (.one (.tensor .int64))

def binaryOf (op : BinaryOp) (a b : Family TTy) (facts : Facts := []) : Result TTy :=
  Typing.run (facts := facts) (place := .missing) do
    let get (x : Family TTy) : Typing TTy := Typing.family x
    return (← binary op (← get a) (← get b)).type

def valueOr {α} [BEq α] (other : α) (x : Result α) : Family α := x.map fun | .ok a => a | .error _ => other

/-- The sum of so many names. -/
def sum (n : Nat) : Family TTy :=
  (List.range n).foldl (init := .one (.tensor .int8)) fun all n => valueOr .none (binaryOf .add all (someInteger n))

-- Two results, and a question for each name.
#guard (sum 12).size == 14
#guard (sum 40).size == 42
#guard (sum 5).resolve (fun _ => true) (fun _ => .fp32) == some (.tensor .int32)
#guard (List.range 5).all fun n => (sum 5).resolve (· != flag n) (fun _ => .fp32) == some (.tensor .int64)
-- The same name twice asks once.
#guard (valueOr .none (binaryOf .mul (someInteger 0) (someInteger 0))).size == 3
#guard binaryOf .add (someInteger 0) (someInteger 1) [.condition (flag 0) false] |>.sameTable (.one (.ok (.tensor .int64)))

/-- A tensor of the dtype parameter with this number. -/
def ofParameter (n : Nat) : Family TTy := valueOr .none (Typing.run (facts := []) (place := .missing) do
  return .tensor (← dtypeParameter (.num `E n)))
-- The sum of values of twelve dtype parameters: a few types, not `6 ^ 12` cases.
def parameters (n : Nat) : Family TTy :=
  (List.range n).foldl (init := ofParameter 0) fun all n => valueOr .none (binaryOf .add all (ofParameter n))
#guard (parameters 12).results.size ≤ 7
#guard (parameters 12).size ≤ 2 * (parameters 6).size

/-! ## States -/

def held (t : TTy) : Result Slot := .one (.ok (.held { type := t }))
def test (n : Nat) : Result Typed := .one (.ok { type := .py (.bool (.unknown (.name (.num `c n) .bool))) })
def atRuntime : Result Typed := .one (.ok { type := .tensor .int1 })
def failing (reason : String) : Result Slot :=
  .one (.error { error := { kind := .tritonRejects, subject := "the test", reason }, place := .missing })

/-- A place in the kernel. Assignments of different types stand at different places. -/
def at_ (n : Nat) : Lean.Syntax := .atom (.synthetic ⟨n⟩ ⟨n + 1⟩) ""
def assign (name : Lean.Name) (t : TTy) (facts : Facts) (s : TypeState) : TypeState :=
  s.assign facts (at_ (100 + (hash t.describe).toNat % 1000)) name (held t)
def bad (reason : String) (facts : Facts) (s : TypeState) : TypeState := s.check facts (failing reason)

/-- `if test: yes else: no`. -/
def when_ (test : Result Typed) (yes : Facts → TypeState → TypeState) (no : Facts → TypeState → TypeState := fun _ s => s)
    (facts : Facts := []) (s : TypeState := {}) : TypeState :=
  s.visitIf facts .missing test fun _ truth => if truth then yes else no

def show_ (s : TypeState) (name : Lean.Name) : List String := (s.slot name).leaves.map fun (_, slot) => match slot with
  | .unbound => "-"
  | .held h _ => h.type.describe
  | .finishedIndex e => s!"index {e}"

def rejected (s : TypeState) : Option String := s.rejection?.map (·.error.message)

/-- The tables of errors that say something. -/
def errors (s : TypeState) : List Failures := s.failures

-- Twenty independent conditions, each of which changes `x` and a name of its own.
def twenty : TypeState := (List.range 20).foldl (init := {}) fun s n =>
  let s := when_ (test n) (assign (.num `y n) (.tensor .fp16)) (assign (.num `y n) (.tensor .fp32)) [] s
  let s := when_ (test n) (assign `x (.tensor (if n % 2 == 0 then .int32 else .int64))) (s := s)
  if n % 3 == 0 then when_ (test n) (bad s!"error {n}") (s := s) else s
-- `x` has the type of the last arm that was visited: two types after each question.
#guard (twenty.slot `x).size == 42
-- Each error has a table of its own.
#guard (errors twenty).length == 7
#guard (errors twenty).all (·.size == 3)
#guard (List.range 20).all fun n => (twenty.slot (.num `y n)).size == 3
#guard (rejected twenty).isNone

-- A later `if` on the same condition finds the name bound.
#guard show_ (when_ (test 0) (fun facts s => s.assign facts .missing `y ((s.slot `x).map fun
    | .held h trace => .ok (.held h trace)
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
  some "Triton rejects the test: a. This is so if `c` is true; Triton rejects the kernel in every other case too"
#guard rejected (when_ (test 0) (bad "a") (bad "a")) == some "Triton rejects the test: a"
-- The first error of a case counts.
#guard rejected (bad "second" [] (bad "first" [] {})) == some "Triton rejects the test: first"
-- The condition decides which arm is an error at run time.
#guard rejected (when_ atRuntime (fun facts s => when_ (test 0) (bad "a") (facts := facts) (s := s))
    (fun facts s => when_ (test 0) (fun _ s => s) (bad "b") facts s)) ==
  some "Triton rejects the test: a. This is so if `c` is true; Triton rejects the kernel in every other case too"
#guard rejected (when_ (.one (.ok { type := .py (.float (.known 1.0)) })) (bad "a")) ==
  some "Triton rejects the Python float 1.0 as a condition: a Python float cannot decide a branch"

/-! ## Loops in the kernel -/

def for_ (body : TypeState → TypeState) (s : TypeState) (index : Elem := .int32) : TypeState :=
  s.visitLoop [] .missing (.inl (`i, .one (.ok (index, none)))) body

#guard show_ (for_ (assign `x (.tensor .fp32) []) {}) `x == ["-"]
#guard show_ (for_ id {}) `i == ["index int32"]
#guard show_ (for_ (assign `x (.tensor .fp32) []) (assign `x (.tensor .fp32) [] {})) `x == ["fp32"]
#guard rejected (for_ (assign `x (.tensor .fp32) []) (assign `x (.tensor .fp16) [] {})) ==
  some "Triton rejects the change of `x` in this loop: it is fp16 before the loop and becomes fp32"
-- The index is a tensor for the rules, also after its loop.
#guard rejected (for_ (for_ (index := .int64) id) {}) == none
#guard rejected (TypeState.visitLoop (for_ id {}) [] .missing (.inl (`j, .one (.ok (.int32, none)))) (for_ (index := .int64) id)) ==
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
def index (f : TTy → Rule TTy) (facts : Facts) (s : TypeState) : Result Typed := Typing.value (facts := facts) (place := .missing) do
  match ← Typing.family (s.slot `i) with
  | .held h _ => f h.type
  | _ => return .none

def isIndex (n : Int) : Facts → TypeState → Result Typed :=
  index fun i => do return (← Types.compare .eq i (number n)).type

-- The index of a loop with known ends is known in every visit, and after the loop.
#guard show_ (static (number 3) (fun _ s => s) {}) `i == ["the Python integer 2"]
#guard show_ (static (number 0) (fun _ s => s) {}) `i == ["-"]
#guard show_ (static (number 1000000) (fun _ s => s) {}) `i == ["the Python integer 999999"]
#guard rejected (static (number 3) (fun facts s => when_ (isIndex 2 facts s) (bad "a") (facts := facts) (s := s)) {}) == some "Triton rejects the test: a"
#guard (rejected (static (number 2) (fun facts s => when_ (isIndex 2 facts s) (bad "a") (facts := facts) (s := s)) {})).isNone
-- A named count: the first visit may not happen.
#guard show_ (static (natural `n) (assign `x (.tensor .fp32)) {}) `x == ["-", "fp32"]
#guard show_ (static (natural `n) (assign `x (.tensor .fp32)) (assign `x (.tensor .fp32) [] {})) `x == ["fp32"]
#guard (rejected (static (natural `n) (bad "a") {})).isNone
-- `if i == 0: x = 1.0 else: x = x` binds `x` in the first visit.
#guard show_ (static (natural `n) (fun facts s => when_ (isIndex 0 facts s) (assign `x (.tensor .fp32)) (facts := facts) (s := s)) {}) `x == ["-", "fp32"]
-- The type after a loop may be that of any visit.
def alternating (s : TypeState) : TypeState := static (natural `n) (fun facts s =>
  when_ (index (fun i => do return (← Types.compare .eq (← binary .mod i (number 2)).type (number 0)).type) facts s)
    (assign `x (.tensor .fp32)) (assign `x (.tensor .fp16)) facts s) s
#guard (show_ (alternating {}) `x).eraseDups == ["-", "fp32", "fp16"]
#guard (rejected (alternating {})).isNone
-- An error at every index is an error if the loop has one. An error in every case needs no other.
#guard rejected (static (natural `n) (bad "a") {} |> bad "b" []) == some "Triton rejects the test: b"
#guard rejected (static (natural `n) (bad "a") {} |> fun s => static (natural `n) (fun _ s => s) s |> fun s =>
    when_ (Typing.value (facts := []) (place := .missing) do return (← Types.compare .eq (natural `n) (number 0)).type) (bad "b") (s := s)) ==
  some "Triton rejects the test: a. This is so if `n` is at least 1; Triton rejects the kernel in every other case too"
-- A type that grows with every visit.
#guard (static (natural `n) (fun facts s => s.assign facts .missing `x ((s.slot `x).map fun
    | .held h _ => .ok (.held { type := .tuple [h.type] })
    | _ => .ok (.held { type := .none }))) {}).failures.any (·.any (·.any (·.error.kind == .unsupported)))

/-- `x, y = y, x` -/
def swap (facts : Facts) (s : TypeState) : TypeState :=
  let (x, y) := (s.slot `x, s.slot `y)
  (s.set `x (y.restrict facts)).set `y (x.restrict facts)
def unlike : TypeState := assign `y (.tensor .fp16) [] (assign `x (.tensor .fp32) [] {})
-- The types go round in a circle: an even and an odd number of visits.
#guard show_ (static (natural `n) swap unlike) `x == ["fp32", "fp16"]
#guard show_ (static (number 7) swap unlike) `x == ["fp16"]
#guard show_ (static (number (10 ^ 9)) swap unlike) `x == ["fp32"]
-- Loops around each other. The table asks only whether each number is odd.
def nested (counts : List Lean.Name) : Facts → TypeState → TypeState :=
  counts.foldl (init := swap) fun body count facts s =>
    s.visitStatic facts .missing (.str count "i") 0 (Typing.run (staticRange (natural count) : Rule StaticRange) facts .missing) body
#guard (nested [`n, `m] [] unlike |>.slot `x).size == 4
#guard (nested [`n, `m, `k, `l] [] unlike |>.slot `x).size == 6
-- A number computed from the index of the visit before is not the index of this one.
#guard (rejected (static (number 9) (fun facts s =>
    let s := if (s.slot `j).same (s.slot `i) then bad "the same" facts s else s
    s.set `j (s.slot `i)) {})).isNone
#guard (static (natural `n) (fun facts s =>
    let s := if (s.slot `j).same (s.slot `i) then bad "the same" facts s else s
    s.set `j (s.slot `i)) {}).failures.isEmpty

/-! ## Operations without a backend

Triton removes an operation that nothing uses. So a value carries its limit, and the
statement that uses it has the error. -/

def limit : Failure :=
  { error := { kind := .rejectedUnlessRemoved, subject := "the sum", reason := "no backend" }, place := .missing }
def limited (t : TTy) (facts : Facts) (s : TypeState) : TypeState :=
  s.assign facts .missing `x (.one (.ok (.held { type := t } (.one none (some limit)))))
/-- `tl.store(p, name)` -/
def stores (name : Lean.Name) (facts : Facts) (s : TypeState) : TypeState := s.perform facts .missing do
  Typing.needs ((← Typing.family (s.slot name)).trace.limit?)

#guard (rejected (limited (.tensor .fp32) [] {})).isNone
#guard (rejected (stores `y [] (limited (.tensor .fp32) [] unlike))).isNone
#guard rejected (stores `x [] (limited (.tensor .fp32) [] {})) == some (limit.error.message)
-- One arm that is stored is enough; an arm that no constant chooses is not.
#guard rejected (stores `x [] (when_ atRuntime (limited (.tensor .fp32)) (s := unlike))) == some (limit.error.message)
#guard (rejected (stores `x [] (when_ (test 0) (limited (.tensor .fp32)) (s := unlike)))).isNone
-- A store in an arm that a value with a limit chooses.
def badTest : Result Typed := .one (.ok { type := .tensor .int1, trace := .one none (some limit) })
#guard rejected (when_ badTest (stores `y) (s := unlike)) == some (limit.error.message)
#guard (rejected (when_ badTest (assign `x (.tensor .fp32)) (s := unlike))).isNone
-- A value that a later visit of a loop stores.
#guard rejected (for_ (fun s => limited (.tensor .fp32) [] (stores `x [] s)) unlike) == some (limit.error.message)

end VeriTile.Tests.TypingFamily
