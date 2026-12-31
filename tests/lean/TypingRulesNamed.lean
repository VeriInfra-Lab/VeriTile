import Lean.Elab.Command
import tests.lean.TypingRules
import VeriTile.Triton.DSL.Typing.State

/-!
# The typing rules on named constants

`TypingRules` compares the rules with Triton on operands whose values are known.
This file compares a rule on a named constant with the same rule on values of the
constant: the case that the value selects must have the same result.
-/

open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Triton.DSL.Types VeriTile.Tests.TypingRules

namespace VeriTile.Tests.TypingRulesNamed

def natural : TTy := .py (.int (.unknown (.name `n .natural)))
def integer : TTy := .py (.int (.unknown (.name `k .integer)))
def real : TTy := .py (.float (.unknown (.name `r .float)))
def boolean : TTy := .py (.bool (.unknown (.name `flag .bool)))

def float (x : Float) : TTy := .py (.float (.known x))
def constexpr (b : Bool) : TTy := .py (.bool (.known b))

/-! ## The meaning of a condition -/

/-- The values of the named constants, and of the indices in an expression. -/
abbrev Values := List (PyExpr × TTy)

/-- The value of an expression, computed by the rules on known numbers. -/
def eval (values : Values) : PyExpr → Except Reject TTy
  | e@(.name ..) | e@(.index ..) => match values.lookup e with
      | some t => .ok t
      | none => .error { kind := .unsupported, subject := toString e, reason := "no value" }
  | .bool b => .ok (constexpr b)
  | .int n => .ok (fixed n)
  | .float bits => .ok (float (Float.ofBits bits))
  | .string s => .ok (.string (.known s))
  | .binary op a b => do ((binary op (← eval values a) (← eval values b)).map (·.type)).answer
  | .compare op a b => do ((Types.compare op (← eval values a) (← eval values b)).map (·.type)).answer
  | .neg a => do (neg (← eval values a)).answer
  | .invert a => do (invert (← eval values a)).answer
  | .not a => do ((not_ (← eval values a)).map (·.type)).answer
  | .toFloat a => do ((binary .truediv (← eval values a) (float 1.0)).map (·.type)).answer
  | .extremum largest a b => do ((pythonExtremum largest (← eval values a) (← eval values b)).map (·.type)).answer

/-- `none`: the value cannot be computed here. -/
def holds (values : Values) (c : Condition) : Option Bool :=
  let value := (eval values c.expr).toOption
  let integer : Option Int := match value with
    | some (.py n) => n.toInt?.bind (·.value?)
    | _ => none
  match c with
  | .between _ low high => integer.map fun n => low.all (· ≤ n) && high.all (n ≤ ·)
  | .truth _ => value.bind fun t => (pythonTruth t).bind (·.value?)
  | .normalFloat32 _ => match value with
      | some (.py n) => some ((toTensor n).answer.toOption == some .fp32)
      | _ => none
  | .ordered _ => value.map fun t => ((pythonExtremum true t t).answer matches .ok _)
  | .inFp8 e5 _ => value.map fun t => ((full t (if e5 then .fp8e5 else .fp8e4nv)).answer matches .ok _)
  | .powerOfTwo _ => integer.map fun n => n > 0 && 2 ^ n.toNat.log2 == n.toNat
  | .computes _ => some value.isSome

/-- The indices in an expression, the outer ones first. -/
def indices : PyExpr → List PyExpr
  | e@(.index _ start stop step) => indices start ++ indices stop ++ indices step ++ [e]
  | .binary _ a b | .compare _ a b | .extremum _ a b => indices a ++ indices b
  | .neg a | .invert a | .not a | .toFloat a => indices a
  | _ => []

/-- The truth of a condition at every index. -/
inductive Truth where
  | always (holds : Bool)
  | mixed
  /-- The value has too many bits for the DSL. -/
  | notComputed
  deriving DecidableEq

def everywhere (values : Values) (c : Condition) : Truth :=
  let all := (indices c.expr).eraseDups.foldl (init := [values]) fun all e => all.flatMap fun values =>
    let part (e : PyExpr) : Int := match eval values e with
      | .ok (.py (.int (.known n))) => n
      | _ => 1
    match e with
    | .index _ start stop step =>
        let r : StaticRange := ⟨.known (part start), .known (part stop), .known (part step)⟩
        (List.range ((r.count.value?.getD 0).toNat)).map fun (i : Nat) => values ++ [(e, fixed (part start + i * part step))]
    | _ => [values]
  let found := all.map (holds · c)
  if found.contains none then .notComputed
  else if !found.contains (some false) then .always true
  else if !found.contains (some true) then .always false
  else .mixed

/-- The result of the case that the values select, or why there is none. -/
def select {α} (values : Values) : Cases Reject α → Except Truth (Except Reject α)
  | .ok x => .ok (.ok x)
  | .error r => .ok (.error r)
  | .ask c _ next => match everywhere values c with
      | .always b => select values (next b)
      | other => .error other
  | .askDType _ next => select values (next .fp32)

/-- A type with the values put in. -/
partial def put (values : Values) : TTy → TTy
  | .py n => match eval values n.expr, n with
      | .ok (.py (.bool (.known b))), .int _ => fixed (if b then 1 else 0)
      | .ok t, _ => t
      | .error _, _ => .py n
  | .string (.unknown e) => match eval values e with
      | .ok t => t
      | .error _ => .string (.unknown e)
  | .tuple parts => .tuple (parts.map (put values))
  | t => t

/-! ## The rules -/

/-- What a rule says: types, and the rest as text. -/
abbrev Said := List TTy × String

def ofPlan : Plan → Said
  | .constant n => ([.py n], "")
  | .value t | .pointers t => ([t], "")
  | .elementwise e => ([], reprStr e)
  | .offset o => ([], reprStr o)

def said {α} [Repr α] (x : α) : Said := ([], reprStr x)

def held (h : Option Held) : Said := (h.toList.map (·.type), "")

/-- Every rule that takes a Python number, as a question about two operands. -/
def rules : List (String × (TTy → TTy → Rule Said)) :=
  (binaryOps.map fun (name, op) => (name, fun a b => (binary op a b).map ofPlan)) ++
  (compareOps.map fun (name, op) => (name, fun a b => (Types.compare op a b).map ofPlan)) ++
  [("maximum", fun a b => (extremum true a b).map said), ("max", fun a b => (pythonExtremum true a b).map ofPlan),
   ("min", fun a b => (pythonExtremum false a b).map ofPlan),
   ("where", fun a b => (where_ (.tensor .int1) a b).map (ofPlan ·.2)),
   ("where condition", fun a b => (where_ a b b).map (said ·.1)),
   ("fdiv", fun a b => (fdiv a b).map said), ("div_rn", fun a b => (divRn a b).map said),
   ("umulhi", fun a b => (umulhi a b).map said), ("arms", fun a b => (conditionalArms a b).map said),
   ("cdiv", fun a b => (cdiv a b).map fun c =>
      let (less, sum, quotient) := (ofPlan c.less, ofPlan c.sum, ofPlan c.quotient)
      (less.1 ++ sum.1 ++ quotient.1, less.2 ++ sum.2 ++ quotient.2)),
   ("clamp", fun a b => (clamp a b (fixed 3)).map said), ("fma", fun a b => (fma a b (.tensor .fp16)).map said),
   ("load other", fun a b => (load a (.tensor .int1) b).map said), ("store", fun a b => (store a b).map said),
   ("atomic", fun a b => (atomic .add true a b).map said), ("atomic_cas", fun a b => (atomicCas a b b).map said),
   ("atomic mask", fun a b => (atomic .max true (.ptr .fp32) a b).map said),
   ("range", fun a b => (range a b).map said), ("range step", fun a b => (range (fixed 0) a b).map said),
   ("static_range", fun a b => (staticRange a (some b)).map fun r => ([.py (.int r.count)], "")),
   ("static_range step", fun a b => (staticRange (fixed 0) (some a) (some b)).map fun r => ([.py (.int r.count)], "")),
   ("arange", fun a b => (arange a b).map fun n => ([.py (.int n)], "")),
   ("libdevice.pow", fun a b => (libdevicePow a b).map said),
   ("name after if", fun a b => do
      return held (← joinBranches "v" (some { type := ← assigned a }) (some (← assigned b)) none)),
   ("name after loop", fun a b => do return held (← loopCarried "v" (some { type := ← assigned a }) (some (← assigned b)))),
   ("tuples", fun a b => (Types.compare .eq (.tuple [a, fixed 1]) (.tuple [b, fixed 1])).map ofPlan),
   ("and", fun a b => (boolOp (m := Rule) id true (.ok a) [.ok b]).map fun
      | .operand t => ([t], "operand") | .combine ts => (ts, "combine")),
   ("conditional", fun a b => (conditional (m := Rule) id (.ok a) (.ok b) bad).map fun
      | .one _ t => ([t], "one") | .both use _ => said use)]
where bad : Rule TTy := (math .sqrt (.tensor (.int false .w8))).map .tensor

def castTargets : List Elem := [.int1, .int8, .int64, .uint64, .fp64, .fp32, .fp16, .fp8e5, .fp8e4nv]

/-- The rules that take one operand. -/
def rules₁ : List (String × (TTy → Rule Said)) :=
  let type (r : TTy → Rule TTy) (x : TTy) : Rule Said := (r x).map fun t => ([t], "")
  [("assigned", type assigned), ("to_tensor", type toTensorCall), ("neg", type neg), ("pos", type pos),
   ("invert", type invert), ("not", fun x => (not_ x).map ofPlan), ("abs", fun x => (Types.abs x).map said),
   ("exp", fun x => (math .exp x).map said), ("sqrt_rn", fun x => (math .sqrtRn x).map said),
   ("libdevice.exp", fun x => (libdevice "exp" x).map said), ("sigmoid", fun x => (sigmoid x).map said),
   ("offset", fun x => (blockOffset x).map said), ("extent", fun x => (blockExtent x).map said),
   ("descriptor", fun x => (descriptorExtent false x).map said),
   ("static_assert", fun x => (staticAssert x).map said), ("assert", fun x => (deviceAssert true x).map said),
   ("assume", fun x => (assume x).map said), ("string", fun x => (binary .mul (.string (.known "ab")) x).map ofPlan)] ++
  castTargets.flatMap fun e =>
    [(s!"cast to {e}", fun x => (cast x e).map said), (s!"cast to {e} toward zero", fun x => (cast x e (some .towardZero)).map said),
     (s!"bitcast to {e}", fun x => (bitcast x e).map said), (s!"full of {e}", fun x => (full x e).map said)]

/-! ## The comparison -/

def integers : List Int :=
  [0, 1, 2, 3, 8, -1, -7, 127, 128, 200, 255, 256, -128, -129, 70000, 2 ^ 20, 2 ^ 21, 2 ^ 31 - 1, 2 ^ 31, 2 ^ 32 - 1,
   2 ^ 32, 2 ^ 40, -2 ^ 31, -2 ^ 31 - 1, 2 ^ 63 - 1, 2 ^ 63, 2 ^ 64 - 1, 2 ^ 64, -2 ^ 63, -2 ^ 63 - 1]
def floats : List Float := [0.0, -0.0, 0.5, 1.0, 2.0, -0.5, 3.0, 0.1, 1e-40, 1e300, 1.0 / 0.0, 0.0 / 0.0]

/-- The named constants, each with values. -/
def named : List (TTy × List TTy) :=
  [(natural, (integers.filter (· ≥ 0)).map fixed), (integer, integers.map fixed), (real, floats.map float),
   (boolean, [constexpr true, constexpr false])]

def others : List TTy :=
  elements.map .tensor ++ [.ptr .int32, .ptr .int64, .ptr .fp64, .blockPtr .int64, .blockPtr .fp64] ++
  [0, 1, -1, 200, 2 ^ 31, 2 ^ 40].map fixed ++ [0.0, 0.5, 1e-40, 1e300].map float ++
  [constexpr true, .none, .dtype .fp32, .string (.known "a"), .tuple [fixed 1, .tensor .int32]]

def exprOf : TTy → Option PyExpr
  | .py n => some n.expr
  | _ => none

def showSaid (values : Values) (s : Said) : String :=
  s!"{s.1.map (showType ∘ put values)} {s.2}"

/-- What is wrong in one comparison. `none`: nothing. -/
def disagree (values : Values) (found : Except Reject Said) (wanted : Except Reject Said) : Option String :=
  match found, wanted with
  | .ok x, .ok y =>
      let (x, y) := (showSaid values x, showSaid [] y)
      if x == y then none else some s!"{x}, and with the value {y}"
  -- A tuple has a type for each part, so its length must be known.
  | .error { kind := .unsupported, subject, .. }, .ok ([.tuple _], _) =>
      if (subject.splitOn "`*` between (").length > 1 then none else some subject
  -- Without a value, such as a very long integer, there is nothing to compare with.
  | _, .error { kind := .unsupported, .. } => none
  | .error { kind := .unsupported, .. }, .error _ => none
  | .error r, .error s => if r.kind == s.kind then none else some s!"{r.message}, and with the value {s.message}"
  | .ok x, .error s => some s!"{showSaid values x}, and with the value {s.message}"
  | .error r, .ok y => some s!"{r.message}, and with the value {showSaid [] y}"

def factsHold (values : Values) (facts : Facts) : Bool :=
  facts.all fun
    | .condition c b => everywhere values c == .always b
    | .mixed c => everywhere values c == .mixed
    | .dtype .. | .allAnswers => true

structure Report where
  count : Nat := 0
  /-- Values for which the indices of a loop differ in a condition. -/
  mixed : Nat := 0
  wrong : Array String := #[]

/-- Compares one rule on constants with the rule on their values: the case that
the values select, the list of cases, and the claim that Triton never compiles it. -/
def compareAt (name : String) (rule : Rule Said) (samples : List (Values × Rule Said)) (report : Report) : Report :=
  Id.run do
  let mut { count, mixed, wrong } := report
  let cases := rule.cases
  for (values, known) in samples do
    count := count + 1
    let place := s!"{name} at {", ".intercalate (values.map fun (_, t) => t.describe)}"
    let wanted := known.answer
    match select values rule.used with
    | .ok found => if let some e := disagree values found wanted then wrong := wrong.push s!"{place}: {e}"
    | .error .mixed => mixed := mixed + 1
    | .error _ => pure ()
    match cases with
    | .error r => match r.kind, wanted with
        | .tritonRejects, .error { kind := .tritonRejects, .. } | .unsupported, _ => pure ()
        | .rejectedUnlessRemoved, .error _ => pure ()
        | _, .error { kind := .unsupported, .. } => pure ()
        | _, _ => wrong := wrong.push s!"{place}: every case fails: {r.message}"
    | .ok cases =>
        for c in cases do
          if factsHold values c.facts && !(c.facts.any (· matches .mixed _)) then
            if let some e := disagree values c.result wanted then wrong := wrong.push s!"{place}, listed: {e}"
  return { count, mixed, wrong }

def samplesOf (u : TTy) (values : List TTy) (rule : TTy → Rule Said) : List (Values × Rule Said) :=
  match exprOf u with
  | some e => values.map fun v => ([(e, v)], rule v)
  | none => []

def finish (least : Nat) (report : Report) (mixed : Bool := false) : Lean.Elab.Command.CommandElabM Unit := do
  unless report.wrong.isEmpty do
    throwError "{report.wrong.size} of {report.count} differ:\n{"\n".intercalate (report.wrong.toList.take 40)}"
  unless (report.mixed > 0) == mixed do throwError "{report.mixed} loops have indices that differ"
  if report.count < least then throwError "only {report.count} comparisons"

run_cmd do
  let mut report : Report := {}
  for (name, rule) in rules₁ do
    for (u, values) in named do
      report := compareAt s!"{name} of {u}" (rule u) (samplesOf u values rule) report
  finish 1000 report

run_cmd do
  let mut report : Report := {}
  for (name, rule) in rules do
    for (u, values) in named do
      report := compareAt s!"{name} of {u} twice" (rule u u) (samplesOf u values fun v => rule v v) report
      for other in others do
        report := compareAt s!"{name} of {u} and {other}" (rule u other) (samplesOf u values (rule · other)) report
        report := compareAt s!"{name} of {other} and {u}" (rule other u) (samplesOf u values (rule other ·)) report
  finish 200000 report

/-! ## Numbers computed from constants, and two constants -/

/-- What a kernel may compute from a constant. -/
def computed : List (String × (TTy → Rule TTy)) :=
  let op (o : BinaryOp) (a b : TTy) : Rule TTy := (binary o a b).map (·.type)
  [("2 * u + 1", fun u => do op .add (← op .mul (fixed 2) u) (fixed 1)), ("u - 1", fun u => op .sub u (fixed 1)),
   ("-u", neg), ("~u", invert), ("u // 3", fun u => op .floordiv u (fixed 3)), ("8 // u", op .floordiv (fixed 8)),
   ("u % 7", fun u => op .mod u (fixed 7)), ("2.5 % u", op .mod (float 2.5)), ("u // u", fun u => op .floordiv u u),
   ("2 ** u", op .pow (fixed 2)), ("0 ** u", op .pow (fixed 0)), ("0.0 ** u", op .pow (float 0.0)),
   ("u ** 2", fun u => op .pow u (fixed 2)), ("u ** -1", fun u => op .pow u (fixed (-1))),
   ("u ** 0.5", fun u => op .pow u (float 0.5)), ("u << 3", fun u => op .shl u (fixed 3)), ("1 << u", op .shl (fixed 1)),
   ("0 << u", op .shl (fixed 0)), ("u >> 1", fun u => op .shr u (fixed 1)), ("300 >> u", op .shr (fixed 300)),
   ("u / 2", fun u => op .truediv u (fixed 2)), ("1 / u", op .truediv (fixed 1)), ("u * 0.5", fun u => op .mul u (float 0.5)),
   ("u & 255", fun u => op .and u (fixed 255)), ("u | True", fun u => op .or u (constexpr true)),
   ("u > 0", fun u => (Types.compare .gt u (fixed 0)).map (·.type)),
   ("3 >= u", fun u => (Types.compare .ge (fixed 3) u).map (·.type)),
   ("not u", fun u => (not_ u).map (·.type)), ("not (u == 1)", fun u => do
      return (← not_ (← Types.compare .eq u (fixed 1)).type).type),
   ("max(u, 3)", fun u => (pythonExtremum true u (fixed 3)).map (·.type)),
   ("min(u, 0.5)", fun u => (pythonExtremum false u (float 0.5)).map (·.type)),
   ("max(True, u)", fun u => (pythonExtremum true (constexpr true) u).map (·.type))]

/-- Rules in which the size, the kind or the truth of a number matters. -/
def readers : List (String × (TTy → Rule Said)) :=
  rules₁ ++ [Elem.int1, .int8, .uint32, .int64, .fp64, .fp16, .fp8e5].flatMap (fun e =>
    ["add", "truediv", "lt", "arms", "maximum"].filterMap fun name =>
      (rules.lookup name).map fun rule => (s!"{name} with {e}", rule (.tensor e))) ++
  ["max", "static_range", "arange", "range step", "and", "conditional", "cdiv"].filterMap fun name =>
    (rules.lookup name).map fun rule => (s!"{name} with 0", rule (fixed 0))

run_cmd do
  let mut report : Report := {}
  for (text, compute) in computed do
    for (name, rule) in readers do
      for (u, values) in named do
        let whole (x : TTy) : Rule Said := do rule (← compute x)
        report := compareAt s!"{name} of {text} for {u}" (whole u) (samplesOf u values whole) report
  finish 100000 report

/-- Two constants, with some values of each. -/
def pairs : List ((TTy × TTy) × List (TTy × TTy)) :=
  let some' : List (TTy × List TTy) :=
    [(natural, [0, 1, 3, 2 ^ 31, 2 ^ 40].map fixed), (integer, [0, 1, -1, 2 ^ 31, -2 ^ 40].map fixed),
     (real, [0.0, -0.0, 0.5, 1e-40, 1e300].map float), (boolean, [constexpr true, constexpr false])]
  some'.flatMap fun (u, us) => some'.filterMap fun (v, vs) =>
    if exprOf u == exprOf v then none else some ((u, v), us.flatMap fun x => vs.map (x, ·))

run_cmd do
  let mut report : Report := {}
  for (name, rule) in rules do
    for ((u, v), values) in pairs do
      let some (a, b) := (do return (← exprOf u, ← exprOf v)) | continue
      report := compareAt s!"{name} of {u} and {v}" (rule u v)
        (values.map fun (x, y) => ([(a, x), (b, y)], rule x y)) report
  finish 8000 report

/-! ## What Triton visits -/

def bad : Rule TTy := (math .sqrt (.tensor (.int false .w8))).map .tensor
def test1 : Rule TTy := .ok (.tensor .int1)
def flag : Rule TTy := .ok boolean

/-- Expressions, with a record of those that a rule visits. -/
abbrev Visits := ReaderT (Condition → Bool) (ExceptT Reject (StateM (List String)))

/-- The result for given values of the constants. -/
instance : MonadLift Rule Visits := ⟨fun rule => do liftExcept (rule.resolve (← read) fun _ => .fp32)⟩
where liftExcept {α} : Except Reject α → Visits α
  | .ok a => pure a
  | .error r => throw r

def visitNamed (e : String × Rule TTy) : Visits TTy := do
  modifyThe (List String) (· ++ [e.1])
  liftM e.2

def visited {α} (action : Visits α) (flag : Bool := true) : List String := ((action.run fun _ => flag).run.run []).2

#guard visited (boolOp visitNamed true ("a", test1) [("b", .ok (constexpr false)), ("c", bad)]) == ["a", "b"]
#guard visited (boolOp visitNamed false ("a", test1) [("b", .ok (constexpr false)), ("c", bad)]) == ["a", "b", "c"]
#guard visited (conditional visitNamed ("c", .ok (constexpr true)) ("a", test1) ("b", bad)) == ["c", "a"]
#guard visited (staticFor `i { stop := .known 0 } (fun _ _ => visitNamed ("body", bad)) (fun _ _ => true) (constexpr true)) == []
#guard visited (statements (·.1 == "return") (fun _ e => visitNamed e) (constexpr true)
  [("a", test1), ("return", test1), ("b", bad)]) == ["a", "return"]

-- A named constant decides: each case visits its own part.
#guard visited (conditional visitNamed ("c", flag) ("a", test1) ("b", bad)) true == ["c", "a"]
#guard visited (conditional visitNamed ("c", flag) ("a", test1) ("b", bad)) false == ["c", "b"]

/-- The cases, each with its facts and whether it has a result. -/
def listed {α} (rule : Rule α) : Except String (List (Facts × Option RejectKind)) :=
  match rule.cases with
  | .ok cases => .ok (cases.map fun c => (c.facts, match c.result with | .ok _ => none | .error r => some r.kind))
  | .error r => .error r.message

def fits (e : PyExpr) (low high : Int) (holds : Bool := true) : Fact := .condition (.between e (some low) (some high)) holds

#guard listed (boolOp (m := Rule) id true flag [bad]) matches
  .ok [([.condition _ true], some .tritonRejects), ([.condition _ false], none)]
#guard listed (conditional (m := Rule) id flag bad test1) matches
  .ok [([.condition _ true], some .tritonRejects), ([.condition _ false], none)]

/-- An `if` on the constant `flag` with an assignment in each arm, from the state `before`. -/
def assignsInArms {τ} [HasType τ] (test : Rule τ) : Rule (Arms (List String) (List String × List String)) :=
  branch (m := Rule) test (fun truth seen => return seen ++ [toString truth]) (fun a b => return (a, b)) ["before"]

-- Each arm starts from the state before the `if`.
#guard match (assignsInArms flag).cases with
  | .ok [⟨_, .ok (.one true a)⟩, ⟨_, .ok (.one false b)⟩] => a == ["before", "true"] && b == ["before", "false"]
  | _ => false
#guard match (assignsInArms test1).answer with
  | .ok (.both _ (a, b)) => a == ["before", "true"] && b == ["before", "false"]
  | _ => false

/-! ## Loops over `tl.static_range` -/

/-- Loop bodies: what they leave in a name that holds `x`, for the index `i`. -/
def bodies : List (String × (TTy → TTy → Rule TTy)) :=
  [("x = i", fun i _ => assigned i), ("x = 2.5", fun _ _ => assigned (float 2.5)), ("pass", fun _ x => .ok x),
   ("bad", fun _ _ => bad),
   ("y = sqrt(x); x = uint8", fun _ x => do
      discard <| math .sqrt x
      return .tensor (.int false .w8)),
   ("x = x + i", fun i x => do assigned (← binary .add x i).type),
   ("x = 1 << i", fun i _ => do assigned (← binary .shl (fixed 1) i).type),
   ("if i >= 0: x = i", fun i x => do
      match ← branch (m := Rule) (do return (← Types.compare .ge i (fixed 0)).type)
          (fun truth () => if truth then assigned i else .ok x) (fun a _ => .ok a) () with
      | .one _ t | .both _ t => return t),
   ("for j in static_range(i + 1): x = j", fun i x => do
      staticFor (m := Rule) `j (← staticRange (← binary .add i (fixed 1)).type) (fun j _ => assigned (.py (.int j)))
        (fun a b => a.describe == b.describe) x)]

def loop (start stop step : TTy) (body : TTy → TTy → Rule TTy) (before : TTy) : Rule Said := do
  let after ← staticFor (m := Rule) `i (← staticRange start stop step) (fun i => body (.py (.int i)))
    (fun a b => a.describe == b.describe) before
  return ([after], "")

run_cmd do
  for (text, body) in bodies do
    let mut report : Report := {}
    for x in [Elem.int32, .fp32, .int64] do
      let before := TTy.tensor x
      let compare (what : String) (e : PyExpr) (rule : TTy → Rule Said) (values : List Int) (report : Report) :=
        compareAt s!"{text} from {before}, {what}" (rule (.py (.int (.unknown e))))
          (values.map fun v => ([(e, fixed v)], rule (fixed v))) report
      report := compare "range(n)" (.name `n .natural) (loop (fixed 0) · (fixed 1) body before) [0, 1, 2, 3, 7, 32] report
      report := compare "range(k)" (.name `k .integer) (loop (fixed 0) · (fixed 1) body before) [-2, 0, 1, 2, 3] report
      report := compare "range(k, 5)" (.name `k .integer) (loop · (fixed 5) (fixed 2) body before) [6, 5, 4, 3, 2, 1, 0] report
      report := compare "range(9, k, -3)" (.name `k .integer) (loop (fixed 9) · (fixed (-3)) body before) [9, 8, 6, 5, 2, 0] report
      report := compare "range(0, 6, k)" (.name `k .integer) (loop (fixed 0) (fixed 6) · body before) [0, 1, 2, 5, 6, 7, -1] report
    -- The number of indices of the inner loop, and whether `1 << i` fits, differ with `i`.
    finish 90 report (text ∈ ["x = 1 << i", "for j in static_range(i + 1): x = j"])

/-! ## What a kernel needs of its constants -/

/-- The facts of the cases that have a result, in words. -/
def needs {α} (rule : Rule α) : List String :=
  match rule.cases with
  | .ok cases => cases.filterMap fun c =>
      if c.result matches .ok _ then some (" and ".intercalate (c.facts.map Fact.describe)) else none
  | .error r => [r.message]

/-- How a rule fails if no case has a result. -/
def failure {α} (rule : Rule α) : Option (RejectKind × String) :=
  match rule.cases with
  | .ok _ => none
  | .error r => some (r.kind, r.message)

-- A named integer beside a tensor must fit the type that Triton gives it, and nothing else is asked.
#guard needs (binary .add (.tensor .int8) integer) == ["`k` lies between -128 and 127"]
#guard needs (binary .add (.tensor .uint32) integer) == ["`k` lies between 0 and 4294967295"]
#guard needs (binary .mul (.tensor .fp16) integer) == ["`k` lies between -9223372036854775808 and 18446744073709551615"]
#guard needs (binary .add (.ptr .fp32) natural) == ["`n` lies between 0 and 2147483647"]
#guard needs (cdiv natural (fixed 4)) == [""]
#guard needs (binary .add (.tensor .bf16) real) == [""]
#guard needs (binary .mul (.tensor .int32) real) == ["`r` is zero, infinite, nan or a normal number of fp32"]
#guard needs (assigned natural) == ["`n` lies between 0 and 2147483647"]
#guard needs (binary .floordiv natural (fixed 4)) == [""]
#guard needs (binary .floordiv (fixed 4) integer) == ["`k` is not 0"]
#guard needs (staticAssert boolean) == ["`flag` is true"]
#guard needs (full real .int32) == ["`r != 0.0` is false"]
#guard needs (full real .fp8e5) == ["`r` is exactly a number of fp8e5"]

-- The usual size fails, and another size compiles.
def outside : String := "`k` does not lie between -2147483648 and 2147483647 and `k` does not lie between 2147483648 and \
4294967295 and `k` lies between -9223372036854775808 and 9223372036854775807"
#guard needs (conditionalArms (.tensor .int64) integer) == [outside]
#guard needs (store (.blockPtr .int64) integer) == [outside]
#guard needs (atomicCas (.ptr .int64) integer integer) == [outside]
#guard needs (bitcast integer .int64) == [outside]
#guard needs (do joinBranches "x" (some { type := .tensor .int64 }) (some (← assigned integer)) none) == [outside]
#guard needs (do loopCarried "x" (some { type := .tensor .int64 }) (some (← assigned integer))) == [outside]
#guard needs (fdiv (.tensor .fp64) real) == ["`r` is not zero, infinite, nan or a normal number of fp32"]
#guard needs (conditionalArms (.tensor .fp64) real) == ["`r` is not zero, infinite, nan or a normal number of fp32"]

-- A name keeps the condition of its type.
#guard needs (do bitcast (← assigned integer) .int64) == [outside]
#guard needs (do bitcast (← assigned integer) .int32) == ["`k` lies between -2147483648 and 2147483647"]

/-! ## Errors -/

def writesReal : Rule TTy := (full (.py (.float (.unknown (.name `l .float)))) .int32).map fun _ => .tensor .int32
def addsFp8 : Rule TTy := (binary .add (.tensor .fp8e5) (.tensor .fp8e5)).map (·.type)
def choose (a b : Rule TTy) : Rule (Arms TTy ((TTy × Use) × (TTy × Use) × TTy)) := conditional (m := Rule) id flag a b

-- Two arms with errors: the kind says only what is true of both.
#guard needs (choose bad writesReal) == ["`flag` is false and `l != 0.0` is false"]
#guard (failure (choose bad bad)).map (·.1) == some .tritonRejects
#guard failure (choose bad addsFp8) == some (.rejectedUnlessRemoved,
  "Triton rejects tl.math.sqrt on uint8: it needs fp32 or fp64. This is so if `flag` is true; no other case is supported either")
#guard (failure (choose bad (binary .mod (.string (.known "%d")) (fixed 1) |>.map (·.type)))) == some (.unsupported,
  "Triton rejects tl.math.sqrt on uint8: it needs fp32 or fp64. This is so if `flag` is true; \
the DSL supports no other case either, but Triton may compile one")
#guard failure (conditionalArms (.tensor .fp16) real) == some (.tritonRejects,
  "Triton rejects `... if ... else ...` between fp16 and the Python float `r`: the arms are fp16 and fp32; cast one of them. \
This is so if `r` is zero, infinite, nan or a normal number of fp32; Triton rejects the kernel in every other case too")
-- The same error in every case names no case.
#guard failure (math .exp integer) == some (.tritonRejects,
  "Triton rejects tl.math.exp on the Python integer `k`: it needs fp32 or fp64")

/-- `for i in tl.static_range(n): y = sqrt(x); x = <uint8>`, with an fp32 `x` before it. -/
def secondVisitFails : Rule Said :=
  loop (fixed 0) natural (fixed 1) (fun _ x => do discard <| math .sqrt x; return .tensor (.int false .w8)) (.tensor .fp32)
#guard needs secondVisitFails == ["`n` is at least 1 and `n` is less than 2", "`n` is less than 1"]
-- Types that change with every visit.
#guard match (loop (fixed 0) natural (fixed 1) (fun _ x => .ok (.tuple [x])) (.tensor .fp32)).cases with
  | .ok cases => cases.any fun c => (c.result matches .error { kind := .unsupported, .. })
  | .error _ => false

/-! ## dtype parameters -/

def parameter (name : Lean.Name) : Rule TTy := (dtypeParameter name).map .tensor

/-- The types of a rule for the six dtypes of `E`, or its error. -/
def forDTypes (rule : Rule TTy) : Except String (List String) :=
  match rule.cases with
  | .ok cases => .ok (cases.map fun c => match c.result with | .ok t => showType t | .error r => r.message)
  | .error r => .error r.message

#guard forDTypes (do return (← binary .mul (← parameter `E) (float 1.0)).type) matches
  .ok ["fp64", "fp32", "fp16", "bf16", "fp8e4nv", "fp8e5"]
#guard forDTypes (do return (← binary .add (← parameter `E) (← parameter `E)).type) matches
  .error "`+` between fp8e4nv and fp8e4nv is not supported: \
the backend has no arithmetic on fp8e4nv; cast to a wider type. \
Triton compiles this only where its optimizer removes the operation. This is so if `E` is fp8e4nv"
-- One parameter has one value, and two may differ.
def storesParameter (p q : Lean.Name) : Rule Store := do
  let .tensor e ← parameter p | bad.map fun _ => ⟨.int1, {}⟩
  store (.blockPtr e) (← parameter q)
#guard (failure (storesParameter `E `E)).isNone
#guard (failure (storesParameter `E `F)).isSome
-- `1 if E == tl.float32 else bad`: Triton visits the second arm for every dtype but fp32.
def armByDType : Rule (Arms TTy ((TTy × Use) × (TTy × Use) × TTy)) :=
  conditional (m := Rule) id (do return (← Types.compare .eq (.dtype (← dtypeParameter `E)) (.dtype .fp32)).type)
    (.ok (fixed 1)) bad
#guard armByDType.resolve (fun _ => true) (fun _ => .fp32) matches .ok (.one true _)
#guard armByDType.resolve (fun _ => true) (fun _ => .fp16) matches .error _
#guard (failure armByDType).isSome

/-- A kernel in which every one of many constants fails. The DSL stops and says so. -/
def manyConstants : Rule Unit := do
  for i in [0:40] do discard <| assigned (.py (.int (.unknown (.name (.num `c i) .integer))))
  discard bad
#guard (failure manyConstants).map (·.1) == some .unsupported

/-! ## No default type

A default type would hide a place that has none. So no type of these modules may
have a default value, not even one that exists without being named. -/

open Lean Meta Elab Command in
run_cmd liftTermElabM do
  let env ← getEnv
  let mut checked := #[]
  for module in [`VeriTile.Triton.DSL.NamedConstant, `VeriTile.Triton.DSL.PythonNumber, `VeriTile.Triton.DSL.Types,
      `VeriTile.Triton.DSL.Typing.Family, `VeriTile.Triton.DSL.Typing.State] do
    let some index := env.getModuleIdx? module | throwError "{module} is not imported"
    for name in env.header.moduleData[index]!.constNames do
      let some (.inductInfo info) := env.find? name | continue
      if isClass env name then continue
      checked := checked.push name
      forallTelescopeReducing info.type fun parameters _ => do
        let type := mkAppN (mkConst name (info.levelParams.map mkLevelParam)) parameters
        for wanted in [``Inhabited, ``Nonempty] do
          if let some found ← synthInstance? (← mkAppM wanted #[type]) then
            throwError "{wanted} {type} has the instance {found}"
  for name in [``TTy, ``Elem, ``PyNum, ``PyValue, ``PyExpr, ``Cases, ``Use, ``Plan, ``Reject, ``Family, ``Slot, ``TypeState] do
    unless checked.contains name do throwError "{name} was not checked"

end VeriTile.Tests.TypingRulesNamed
