import VeriTile.Triton.DSL.NamedConstant

/-
Values that depend on the named constants of a kernel.

A `Cases` is a program: whoever reads it answers one question after the other, and
what follows a question exists once for each answer. A `Family` is the table of
its results: a question whose answers lead to the same result is left out, and so
is one that the questions above it decide. So the type of a sum of twelve names,
each int32 or int64, is a table with thirteen results and not with 2^12, and a
part of a kernel that comes after an `if` is visited once, with tables for the
types of its names.

The question that was asked last stands on top. So a name that twenty statements
`if c: x = ...` change, each with its own `c`, has a table with 21 results: the last
`c` that is true decides, whatever the others are.
-/

namespace VeriTile.Triton.DSL

/-! ## Indices -/

namespace PyExpr

/-- The expression reads the index `index` of a loop. -/
def readsIndex (index : Lean.Name) : PyExpr → Bool
  | .index loop start stop step =>
      index.isPrefixOf loop || start.readsIndex index || stop.readsIndex index || step.readsIndex index
  | .name .. | .bool _ | .int _ | .float _ | .string _ => false
  | .neg a | .invert a | .not a | .toFloat a => a.readsIndex index
  | .binary _ a b | .compare _ a b | .extremum _ a b => a.readsIndex index || b.readsIndex index

/-- The expression with `value` for the index `index`. -/
def replaceIndex (e : PyExpr) (index : Lean.Name) (value : PyExpr) : PyExpr := match e with
  | .index loop start stop step =>
      if loop == index then value
      else .index loop (start.replaceIndex index value) (stop.replaceIndex index value) (step.replaceIndex index value)
  | .neg a => .neg (a.replaceIndex index value)
  | .invert a => .invert (a.replaceIndex index value)
  | .not a => .not (a.replaceIndex index value)
  | .toFloat a => .toFloat (a.replaceIndex index value)
  | .binary op a b => .binary op (a.replaceIndex index value) (b.replaceIndex index value)
  | .compare op a b => .compare op (a.replaceIndex index value) (b.replaceIndex index value)
  | .extremum op a b => .extremum op (a.replaceIndex index value) (b.replaceIndex index value)
  | e => e

end PyExpr

/-! ## Families -/

/-- A value for each case of the named constants and dtype parameters. -/
inductive Family (α : Type) where
  | one (value : α)
  | ask (condition : Condition) (yes no : Family α)
  /-- One result for each of the six dtypes. -/
  | askDType (parameter : Lean.Name) (fp64 fp32 fp16 bf16 fp8e4nv fp8e5 : Family α)
  deriving DecidableEq, BEq, Repr

namespace Family
variable {α β γ : Type}

/-- The value where every condition and dtype parameter has the given value. -/
def resolve (holds : Condition → Bool) (dtype : Lean.Name → FloatDType) : Family α → α
  | .one a => a
  | .ask c yes no => bif holds c then yes.resolve holds dtype else no.resolve holds dtype
  | .askDType p a b c d e f => match dtype p with
      | .real => a.resolve holds dtype | .fp32 => b.resolve holds dtype | .fp16 => c.resolve holds dtype
      | .bf16 => d.resolve holds dtype | .f8e4 => e.resolve holds dtype | .f8e5 => f.resolve holds dtype

/-- The number of results, equal ones counted again. -/
def size : Family α → Nat
  | .one _ => 1
  | .ask _ yes no => yes.size + no.size
  | .askDType _ a b c d e f => a.size + b.size + c.size + d.size + e.size + f.size

/-- The two are the same table. -/
def sameTable (same : α → α → Bool) : Family α → Family α → Bool
  | .one a, .one b => same a b
  | .ask c y n, .ask d y' n' => c == d && sameTable same y y' && sameTable same n n'
  | .askDType p a b c d e f, .askDType q a' b' c' d' e' f' =>
      p == q && sameTable same a a' && sameTable same b b' && sameTable same c c' && sameTable same d d' &&
        sameTable same e e' && sameTable same f f'
  | _, _ => false

/-- The family that asks the condition, unless its answer does not matter. -/
private def askWith (same : α → α → Bool) (c : Condition) (yes no : Family α) : Family α :=
  if sameTable same yes no then yes else .ask c yes no

private def askDTypeWith (same : α → α → Bool) (p : Lean.Name) (a b c d e f : Family α) : Family α :=
  if [b, c, d, e, f].all (sameTable same a) then a else .askDType p a b c d e f

/-- `f` of every result, with what holds there. A question that the facts decide is
not asked again. `same` says which results are equal; without it they are not
compared. -/
def bindWith (same : β → β → Bool) (facts : Facts) (x : Family α) (f : Facts → α → Family β) : Family β :=
  match x with
  | .one a => f facts a
  | .ask c yes no =>
      let yes' (facts : Facts) := bindWith same facts yes f
      let no' (facts : Facts) := bindWith same facts no f
      match facts.answer c with
      | some true => yes' facts
      | some false => no' facts
      | none => askWith same c (yes' (facts ++ [.condition c true])) (no' (facts ++ [.condition c false]))
  | .askDType p a b c d e g =>
      match facts.dtype p with
      | some .real => bindWith same facts a f
      | some .fp32 => bindWith same facts b f
      | some .fp16 => bindWith same facts c f
      | some .bf16 => bindWith same facts d f
      | some .f8e4 => bindWith same facts e f
      | some .f8e5 => bindWith same facts g f
      | none =>
          let under (value : FloatDType) := facts ++ [.dtype p value]
          askDTypeWith same p (bindWith same (under .real) a f) (bindWith same (under .fp32) b f)
            (bindWith same (under .fp16) c f) (bindWith same (under .bf16) d f)
            (bindWith same (under .f8e4) e f) (bindWith same (under .f8e5) g f)

/-- `bindWith` for results that can be compared. -/
def bind [BEq β] (x : Family α) (f : Facts → α → Family β) (facts : Facts := []) : Family β :=
  bindWith (· == ·) facts x f

def map [BEq β] (f : α → β) (x : Family α) (facts : Facts := []) : Family β :=
  x.bind (fun _ a => .one (f a)) facts

/-- Only what the facts leave open, with equal results merged. -/
def restrict [BEq α] (facts : Facts) (x : Family α) : Family α := x.map id facts

def map₂ [BEq γ] (f : α → β → γ) (x : Family α) (y : Family β) (facts : Facts := []) : Family γ :=
  x.bind (fun facts a => y.map (f a) facts) facts

/-- The results, each with what holds there. -/
def leaves (x : Family α) (facts : Facts := []) : List (Facts × α) :=
  match x with
  | .one a => [(facts, a)]
  | .ask c yes no => match facts.answer c with
      | some true => yes.leaves facts
      | some false => no.leaves facts
      | none => yes.leaves (facts ++ [.condition c true]) ++ no.leaves (facts ++ [.condition c false])
  | .askDType p a b c d e f =>
      let under (value : FloatDType) := facts ++ [.dtype p value]
      match facts.dtype p with
      | some .real => a.leaves facts | some .fp32 => b.leaves facts | some .fp16 => c.leaves facts
      | some .bf16 => d.leaves facts | some .f8e4 => e.leaves facts | some .f8e5 => f.leaves facts
      | none => a.leaves (under .real) ++ b.leaves (under .fp32) ++ c.leaves (under .fp16) ++
          d.leaves (under .bf16) ++ e.leaves (under .f8e4) ++ f.leaves (under .f8e5)

def any (test : α → Bool) (x : Family α) : Bool := x.leaves.any (test ·.2)
def all (test : α → Bool) (x : Family α) : Bool := x.leaves.all (test ·.2)

/-- The two have the same result in every case. -/
def same [BEq α] (x y : Family α) (facts : Facts := []) : Bool :=
  (x.leaves facts).all fun (facts, a) => (y.leaves facts).all fun (_, b) => a == b

/-- What holds in every case in which `region` does. -/
def common (region : Family Bool) : Facts :=
  match (region.leaves.filter (·.2)).map (·.1) with
  | [] => []
  | first :: rest => first.filter fun fact => rest.all (·.contains fact)

/-! ## The indices of a loop -/

/-- A question of the family reads the index of the loop `index`. -/
def readsIndex (index : Lean.Name) : Family α → Bool
  | .one _ => false
  | .ask c yes no => c.expr.readsIndex index || yes.readsIndex index || no.readsIndex index
  | .askDType _ a b c d e f => a.readsIndex index || b.readsIndex index || c.readsIndex index ||
      d.readsIndex index || e.readsIndex index || f.readsIndex index

/-- The values that the family may have if the index of the loop is any of its
indices, without repetition. -/
def possible [BEq α] (index : Lean.Name) (x : Family α) : Family (List α) :=
  match x with
  | .one a => .one [a]
  | .ask c yes no =>
      if c.expr.readsIndex index then map₂ union (possible index yes) (possible index no)
      else askWith (· == ·) c (possible index yes) (possible index no)
  | .askDType p a b c d e f => askDTypeWith (· == ·) p (possible index a) (possible index b)
      (possible index c) (possible index d) (possible index e) (possible index f)
where
  union (l m : List α) : List α := l ++ m.filter (!l.contains ·)

/-- The value that a visit of a loop body left, for the visit after it and for the
statements after the loop. There the index has another value, or none.

`after` is what the visit left and `before` what it started from. If no question
of `after` reads the index, it stays. Else its value is one of those that it may
have for some index, or that `before` may have. Which one is a question about
`index.owner.k`, which stands for an index that the DSL does not name. The values
of `before` come first, so repeated visits add values at the end and come to rest. -/
def forgetIndex [BEq α] (index owner : Lean.Name) (before after : Family α) : Family α :=
  if !after.readsIndex index then after else
  (possible index before).bind fun facts l => ((possible index after).restrict facts).bind (facts := facts) fun _ m =>
    chain 0 (possible.union l m)
where
  chain (k : Nat) : List α → Family α
    | [] => after
    | [a] => .one a
    | a :: rest => .ask (.truth (.index (.num (index ++ owner) k) (.int 0) (.int 0) (.int 1))) (.one a) (chain (k + 1) rest)

end Family

/-! ## From rules to families -/

instance {ε α : Type} [BEq ε] [BEq α] : BEq (Except ε α) where
  beq
    | .ok a, .ok b => a == b
    | .error a, .error b => a == b
    | _, _ => false

/-- The result of a rule for every case that `facts` leaves open.

A question with `Role.both` stays a question. One with `Role.expect` has its usual
answer, which the caller of the kernel has to ensure (`Kernel.ConstantsFit`). The
other answer counts only if the usual one gives no result. `note` adds the usual
answers that were taken to an error.

Equal results are not merged here, because a rule may have results that cannot be
compared; `Family.restrict` does it. -/
def Cases.family {ε α : Type} (note : Facts → ε → ε) (facts : Facts) (rule : Cases ε α) : Family (Except ε α) :=
  go facts [] rule
where
  go (facts taken : Facts) : Cases ε α → Family (Except ε α)
    | .ok a => .one (.ok a)
    | .error e => .one (.error (note taken e))
    | .ask c role next => match facts.answer c with
        | some b => go facts taken (next b)
        | none =>
            let both (_ : Unit) := .ask c (go (facts ++ [.condition c true]) taken (next true))
              (go (facts ++ [.condition c false]) taken (next false))
            match role with
            | .both => both ()
            | .expect b =>
                let usual := go (facts ++ [.condition c b]) (taken ++ [.condition c b]) (next b)
                if usual.any (· matches .ok _) then usual else both ()
    | .askDType p next => match facts.dtype p with
        | some d => go facts taken (next d)
        | none =>
            let under (d : FloatDType) := facts ++ [.dtype p d]
            .askDType p (go (under .real) taken (next .real)) (go (under .fp32) taken (next .fp32))
              (go (under .fp16) taken (next .fp16)) (go (under .bf16) taken (next .bf16))
              (go (under .f8e4) taken (next .f8e4)) (go (under .f8e5) taken (next .f8e5))

end VeriTile.Triton.DSL
