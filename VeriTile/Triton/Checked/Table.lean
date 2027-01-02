import VeriTile.Triton.Checked.Program

/-
The programs of `Program.lean` for all constants together.

A name holds a table here: the tree of the questions on which its value depends, without a
question that the facts of the place answer. So names that depend on different constants do
not multiply. `runTables` gives what the constants have to satisfy (`Need`), and
`Sound.lean` proves that it is exactly that Triton compiles the kernel. Nothing here is trusted.

Lean's kernel evaluates these functions in a proof.
-/

namespace VeriTile.Triton.DSL.Checked
open Types

/-! ## Equality that Lean's kernel evaluates -/

/-- Two known floats are never the same here: Lean's kernel does not compute with them. -/
def sameFloat : PyValue Float → PyValue Float → Bool
  | .unknown a, .unknown b => a = b
  | _, _ => false

def sameNum : PyNum → PyNum → Bool
  | .bool a, .bool b => a = b
  | .int a, .int b => a = b
  | .float a, .float b => sameFloat a b
  | _, _ => false

theorem sameNum_eq (a b : PyNum) (h : sameNum a b = true) : a = b := by
  cases a <;> cases b <;> simp only [sameNum, decide_eq_true_eq, Bool.false_eq_true] at h
  · rw [h]
  · rw [h]
  · rename_i a b; cases a <;> cases b <;> simp_all [sameFloat]

mutual
def sameType : TTy → TTy → Bool
  | .tensor a, .tensor b | .ptr a, .ptr b | .blockPtr a, .blockPtr b | .descriptor a, .descriptor b | .dtype a, .dtype b => a = b
  | .py a, .py b => sameNum a b
  | .none, .none => true
  | .string a, .string b => a = b
  | .tuple a, .tuple b => sameTypes a b
  | _, _ => false
def sameTypes : List TTy → List TTy → Bool
  | [], [] => true
  | a :: as, b :: bs => sameType a b && sameTypes as bs
  | _, _ => false
end

def sameBool : Bool → Bool → Bool
  | true, b => b
  | false, true => false
  | false, false => true

def Slot.same : Slot → Slot → Bool
  | .unbound, .unbound => true
  | .held t c w l n, .held t' c' w' l' n' =>
      sameType t t' && sameBool c c' && sameBool w w' && sameBool l l' && decide (n = n')
  | _, _ => false

/-- A test that is certain where it is true. -/
class Same (α : Type) where
  same : α → α → Bool
  eq : ∀ a b, same a b = true → a = b

@[reducible] def Same.ofDecidableEq {α} [DecidableEq α] : Same α := ⟨fun a b => a = b, fun _ _ h => of_decide_eq_true h⟩

instance : Same Unit := .ofDecidableEq
instance : Same Test := .ofDecidableEq
instance : Same StaticRange := .ofDecidableEq

mutual
theorem sameType_eq : ∀ a b : TTy, sameType a b = true → a = b
  | .tuple a, .tuple b, h => congrArg _ (sameTypes_eq a b h)
  | .tensor _, b, h | .ptr _, b, h | .blockPtr _, b, h | .descriptor _, b, h | .dtype _, b, h | .none, b, h | .string _, b, h => by
      cases b <;> simp_all [sameType]
  | .py a, b, h => by
      cases b with
      | py b => rw [sameNum_eq a b h]
      | _ => simp [sameType] at h
  | .tuple _, .tensor _, h | .tuple _, .ptr _, h | .tuple _, .blockPtr _, h | .tuple _, .descriptor _, h | .tuple _, .dtype _, h
  | .tuple _, .none, h | .tuple _, .string _, h | .tuple _, .py _, h => by simp [sameType] at h
theorem sameTypes_eq : ∀ a b : List TTy, sameTypes a b = true → a = b
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
      simp only [sameTypes, Bool.and_eq_true] at h
      rw [sameType_eq a b h.1, sameTypes_eq as bs h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [sameTypes] at h
end

instance : Same Slot where
  same := Slot.same
  eq a b h := by
    have bool (a b : Bool) (h : sameBool a b = true) : a = b := by revert h; cases a <;> cases b <;> decide
    cases a <;> cases b <;> simp only [Slot.same, Bool.and_eq_true, Bool.false_eq_true] at h ⊢
    rw [sameType_eq _ _ h.1.1.1.1, bool _ _ h.1.1.1.2, bool _ _ h.1.1.2, bool _ _ h.1.2,
      of_decide_eq_true h.2]

/-! ## Facts -/

structure Known where
  /-- The answers to some questions, the latest first. -/
  answers : List (Condition × Bool) := []
  dtypes : List (Lean.Name × FloatDType) := []

namespace Known

/-- What the facts say of the range of `e`: a lower and an upper bound. -/
def bounds (e : PyExpr) : List (Condition × Bool) → Option Int × Option Int
  | [] => (none, none)
  | (.between e' low high, holds) :: rest =>
      let (a, b) := bounds e rest
      if e' ≠ e then (a, b)
      else if holds then
        (match low, a with | some x, some y => some (max x y) | some x, none | none, some x => some x | none, none => none,
          match high, b with | some x, some y => some (min x y) | some x, none | none, some x => some x | none, none => none)
      else
        -- A range is excluded that begins at or below the lower bound, or ends at or above the upper one.
        let below : Bool := match low, a with | none, _ => true | some x, some y => x ≤ y | _, _ => false
        let above : Bool := match high, b with | none, _ => true | some x, some y => y ≤ x | _, _ => false
        match below, high, above, low with
        | true, some h, _, _ => (some (h + 1), b)
        | _, _, true, some l => (a, some (l - 1))
        | _, _, _, _ => (a, b)
  | _ :: rest => bounds e rest

def answer (known : Known) (c : Condition) : Option Bool :=
  match known.answers.lookup c with
  | some b => some b
  | none => match c with
      | .between e low high =>
          let (a, b) := bounds e known.answers
          let inside : Bool := (match low, a with | none, _ => true | some x, some y => x ≤ y | _, _ => false) &&
            (match high, b with | none, _ => true | some x, some y => y ≤ x | _, _ => false)
          let outside : Bool := (match low, b with | some x, some y => y < x | _, _ => false) ||
            (match high, a with | some x, some y => x < y | _, _ => false)
          if inside then some true else if outside then some false else none
      | c => literalAnswer c

def add (known : Known) (c : Condition) (b : Bool) : Known := { known with answers := (c, b) :: known.answers }
def addDType (known : Known) (p : Lean.Name) (d : FloatDType) : Known := { known with dtypes := (p, d) :: known.dtypes }

/-- The facts that do not speak of the index `i`. -/
def without (known : Known) (i : Lean.Name) : Known :=
  { known with answers := known.answers.filter fun p => free i p.1.expr }

end Known

/-! ## Trees -/

/-- The next step for the dtype `d`. -/
def pick {α} (a b c d e f : α) : FloatDType → α
  | .real => a | .fp32 => b | .fp16 => c | .bf16 => d | .f8e4 => e | .f8e5 => f

section
variable {α : Type}

/-- The same result for all constants, or an error in both. -/
def sameTree [Same α] : Cases Reject α → Cases Reject α → Bool
  | .ok a, .ok b => Same.same a b
  | .error a, .error b => (a.kind matches .unsupported) == (b.kind matches .unsupported)
  | .ask c _ f, .ask d _ g => c = d && sameTree (f true) (g true) && sameTree (f false) (g false)
  | .askDType p f, .askDType q g => p = q && sameTree (f .real) (g .real) && sameTree (f .fp32) (g .fp32) &&
      sameTree (f .fp16) (g .fp16) && sameTree (f .bf16) (g .bf16) && sameTree (f .f8e4) (g .f8e4) && sameTree (f .f8e5) (g .f8e5)
  | _, _ => false

/-- Without the questions that the facts answer, and those that decide nothing. -/
def clean [Same α] (known : Known) : Cases Reject α → Cases Reject α
  | .ok a => .ok a
  | .error r => .error r
  | .ask c r n => match known.answer c with
      | some b => clean known (n b)
      | none =>
          let yes := clean (known.add c true) (n true)
          let no := clean (known.add c false) (n false)
          if sameTree yes no then yes else .ask c r fun b => if b then yes else no
  | .askDType p n => match known.dtypes.lookup p with
      | some d => clean known (n d)
      | none =>
          let at_ (d : FloatDType) := clean (known.addDType p d) (n d)
          let (a, b, c, d, e, f) := (at_ .real, at_ .fp32, at_ .fp16, at_ .bf16, at_ .f8e4, at_ .f8e5)
          if sameTree a b && sameTree b c && sameTree c d && sameTree d e && sameTree e f then a
          else .askDType p (pick a b c d e f)

/-- One tree for both, if they have the same result wherever none of them has an error. -/
def merge [Same α] : Cases Reject α → Cases Reject α → Option (Cases Reject α)
  | .error _, t => some t
  | t, .error _ => some t
  | .ok a, .ok b => if Same.same a b then some (.ok a) else none
  | .ask c r f, .ask d _ g => if c = d then
      match merge (f true) (g true), merge (f false) (g false) with
      | some yes, some no => some (.ask c r fun b => if b then yes else no)
      | _, _ => none
    else none
  | .askDType p f, .askDType q g => if p = q then
      match merge (f .real) (g .real), merge (f .fp32) (g .fp32), merge (f .fp16) (g .fp16), merge (f .bf16) (g .bf16),
        merge (f .f8e4) (g .f8e4), merge (f .f8e5) (g .f8e5) with
      | some a, some b, some c, some d, some e, some f => some (.askDType p (pick a b c d e f))
      | _, _, _, _, _, _ => none
    else none
  | _, _ => none

/-- The tree for a kernel that has passed this place: a case with an error is none. So a dtype that decides only where
an error is does not stay in the table. -/
def prune [Same α] : Cases Reject α → Cases Reject α
  | .ok a => .ok a
  | .error r => .error r
  | .ask c r n =>
      let (yes, no) := (prune (n true), prune (n false))
      (merge yes no).getD (.ask c r fun b => if b then yes else no)
  | .askDType p n =>
      let (a, b, c, d, e, f) := (prune (n .real), prune (n .fp32), prune (n .fp16), prune (n .bf16), prune (n .f8e4), prune (n .f8e5))
      let all := ((((merge a b).bind (merge · c)).bind (merge · d)).bind (merge · e)).bind (merge · f)
      all.getD (.askDType p (pick a b c d e f))

/-- The number of results. -/
def leaves : Cases Reject α → Nat
  | .ok _ | .error _ => 1
  | .ask _ _ n => leaves (n true) + leaves (n false)
  | .askDType _ n => leaves (n .real) + leaves (n .fp32) + leaves (n .fp16) + leaves (n .bf16) + leaves (n .f8e4) + leaves (n .f8e5)

def void (t : Cases Reject α) : Cases Reject Unit := t.bind fun _ => .ok ()

def ofExcept : Except Reject α → Cases Reject α
  | .ok a => .ok a
  | .error r => .error r

/-- `f` on the results, and `e` for the index `i` in the questions. -/
def replaceTree (i : Lean.Name) (e : PyExpr) (f : α → α) : Cases Reject α → Cases Reject α
  | .ok a => .ok (f a)
  | .error r => .error r
  | .ask c r n => .ask (match c with
      | .between a low high => .between (replace i e a) low high
      | .truth a => .truth (replace i e a)
      | .normalFloat32 a => .normalFloat32 (replace i e a)
      | .ordered a => .ordered (replace i e a)
      | .inFp8 b a => .inFp8 b (replace i e a)
      | .powerOfTwo a => .powerOfTwo (replace i e a)
      | .computes a => .computes (replace i e a)) r fun b => replaceTree i e f (n b)
  | .askDType p n => .askDType p fun d => replaceTree i e f (n d)

def freeTree (i : Lean.Name) (f : α → Bool) : Cases Reject α → Bool
  | .ok a => f a
  | .error _ => true
  | .ask c _ n => free i c.expr && freeTree i f (n true) && freeTree i f (n false)
  | .askDType _ n => freeTree i f (n .real) && freeTree i f (n .fp32) && freeTree i f (n .fp16) &&
      freeTree i f (n .bf16) && freeTree i f (n .f8e4) && freeTree i f (n .f8e5)

/-- The facts of each path to a result of `wanted`. -/
def paths (wanted : α → Bool) : Cases Reject α → List Known
  | .ok a => if wanted a then [{}] else []
  | .error _ => []
  | .ask c _ n => (paths wanted (n true)).map (·.add c true) ++ (paths wanted (n false)).map (·.add c false)
  | .askDType p n => [FloatDType.real, .fp32, .fp16, .bf16, .f8e4, .f8e5].flatMap fun d => (paths wanted (n d)).map (·.addDType p d)

end

/-! ## Tables -/

abbrev Tables := List (Var × Cases Reject Slot)

-- `Nat.beq` is one step for Lean's kernel, `x = y` is many.
def Tables.get : Tables → Var → Cases Reject Slot
  | [], _ => .ok .unbound
  | (y, t) :: s, x => match Nat.beq x y with
      | true => t
      | false => Tables.get s x

def Tables.without : Tables → Var → Tables
  | [], _ => []
  | (y, t) :: s, x => match Nat.beq x y with
      | true => Tables.without s x
      | false => (y, t) :: Tables.without s x

def Tables.set (S : Tables) (x : Var) (t : Cases Reject Slot) : Tables := (x, t) :: S.without x

def Tables.mapSlots (S : Tables) (f : Slot → Slot) : Tables := S.map fun p => (p.1, p.2.bind fun a => .ok (f a))

def Tables.replace (S : Tables) (i : Lean.Name) (e : PyExpr) : Tables := S.map fun p => (p.1, replaceTree i e (Slot.replace i e) p.2)

def Tables.free (S : Tables) (i : Lean.Name) : Bool := (keys S).all fun x => freeTree i (Slot.free i) (S.get x)

/-- A value can depend on more and more constants, as in a chain of casts to dtype parameters. A formula would be
longer than `check` then. The bound is the number of cases of three dtypes. -/
def Tables.small (S : Tables) : Bool := S.all fun p => leaves p.2 ≤ 216

/-- The reads of an expression, from the tables. -/
def W.on {α} (S : Tables) : W α → Cases Reject α
  | .ok a => .ok a
  | .error r => .error r
  | .ask c n => .ask c .both fun b => (n b).on S
  | .askDType p n => .askDType p fun d => (n d).on S
  | .read x n => (S.get x).bind fun a => (n a).on S

/-! ## What the constants have to satisfy -/

inductive Need where
  | tree (t : Cases Reject Unit)
  | cond (test : Cases Reject Test) (yes no : List Need)
  /-- For the iterations from `first` on, or for that one only if `single`. -/
  | all (r : StaticRange) (j : Nat) (first : Nat) (single : Bool) (needs : List Need)

def needTree (t : Cases Reject Unit) (needs : List Need) : List Need := match t with
  | .ok _ => needs
  | t => .tree t :: needs

def needAll (r : StaticRange) (j first : Nat) (single : Bool) (needs : List Need) : List Need := match needs with
  | [] => []
  | needs => [.all r j first single needs]

/-- `yes` where the test is true, `no` where it is false, and both where it is at run time. -/
def needTest (t : Cases Reject Test) (yes no : List Need) : List Need := match yes, no with
  | [], [] => needTree (void t) []
  | _, _ => [.cond t yes no]

/-- A table for each name, and what has to hold so that none of them has an error. -/
def joinTables (known : Known) (join : Var → Cases Reject Slot) : List Var → List Need × Tables
  | [] => ([], [])
  | x :: xs =>
      let t := clean known (join x)
      let (needs, rest) := joinTables known join xs
      (needTree (void t) needs, (x, prune t) :: rest)

/-- The name `y` after an `if` with the test `t`, where the arms leave the tables `A` and `B`. -/
def joinArms (t : Cases Reject Test) (S A B : Tables) (repeated : Option Nat) (y : Var) : Cases Reject Slot := t.bind fun
  | .known true => (S.get y).bind fun s => (A.get y).bind fun a => .ok (s.restore a)
  | .known false => (S.get y).bind fun s => (B.get y).bind fun b => .ok (s.restore b)
  | .runtime => (S.get y).bind fun s => (A.get y).bind fun a => (B.get y).bind fun b => ofExcept (joinIf s a b repeated)

/-- What is known of the index in the iteration `k`, or in all from `k` on. -/
def indexFacts (r : StaticRange) (j k : Nat) (single : Bool) : List (Condition × Bool) :=
  let i := indexExpr r (indexName (2 * j))
  match r.start, r.step with
  | .known a, .known d =>
      let here := a + k * d
      if single then [(.between i (some here) (some here), true)]
      else if d > 0 then
        [(.between i (some here) (match r.count with | .known n => some (a + (n - 1) * d) | _ => none), true)]
      else [(.between i (match r.count with | .known n => some (a + (n - 1) * d) | _ => none) (some here), true)]
  | _, _ => []

/-- The tables after the loop: `more` if it has an iteration after `k` ones, else `less`. -/
def after (known : Known) (r : StaticRange) (k : Nat) (more less : Tables) : Tables :=
  (names (keys more ++ keys less)).map fun y =>
    (y, clean known (.ask (.between r.count.expr (some (k + 1)) none) .both fun b => if b then more.get y else less.get y))

/-- What the index `x` holds at the start of a visit. -/
def indexed (r : StaticRange) (j : Nat) (x : Var) (S : Tables) : Cases Reject Slot := (S.get x).bind fun s => .ok (indexSlot r j s)

/-- The tables after the last iteration, where the names speak of its index. -/
def Tables.last (S : Tables) (r : StaticRange) (j : Nat) : Tables := S.replace (indexName (2 * j + 1)) (lastIndex r)

/-- The visit `found` for the iteration `k` stands for all later ones too, if it leaves the tables `S` as they were. -/
def steady (known : Known) (r : StaticRange) (j : Nat) (x : Var) (k : Nat) (S : Tables) :
    Option (List Need × Tables) → Option (List Need × Tables)
  | some (needs, A) =>
      if sameTree (indexed r j x A) (indexed r j x S) &&
        (names (keys A ++ keys S)).all fun y => Nat.beq y x || sameTree (A.get y) (S.get y) then
        some (needAll r j k false needs, after known r k (A.last r j) (S.last r j))
      else none
  | none => none

/-- The visit `found` for the iteration `k`, and `rest` for the later ones. -/
def alone (known : Known) (r : StaticRange) (j k : Nat) (S : Tables) (rest : Tables → Option (List Need × Tables)) :
    Option (List Need × Tables) → Option (List Need × Tables)
  | some (needs, A) => match rest A with
      | some (needs', S') => some (needAll r j k true needs ++ needs', after known r k S' (S.last r j))
      | none => none
  | none => none

/-- The visits of `tl.static_range` from the iteration `k` on, where `S` has the tables before it.
`visit` takes what is known of the index. The tables of the result are those after the loop,
if it has `k` iterations. -/
def settle (known : Known) (r : StaticRange) (j : Nat) (x : Var)
    (visit : List (Condition × Bool) → Tables → Option (List Need × Tables)) : Nat → Nat → Tables → Option (List Need × Tables)
  | 0, k, S => steady known r j x k S (visit (indexFacts r j k false) S)
  | fuel + 1, k, S => match steady known r j x k S (visit (indexFacts r j k false) S) with
      | some found => some found
      | none => match alone known r j k S (settle known r j x visit fuel (k + 1)) (visit (indexFacts r j k false) S) with
          | some found => some found
          | none => alone known r j k S (settle known r j x visit fuel (k + 1)) (visit (indexFacts r j k true) S)

mutual
/-- `none` if the loops of the program do not come to rest, or if a table gets too large. -/
def P.tables (known : Known) : P → Tables → Option (List Need × Tables)
  | .set x w, S =>
      let t := clean known (w.on S)
      some (needTree (void t) [], S.set x (prune t))
  | .check w, S => some (needTree (clean known (w.on S)) [], S)
  | .branch t yes no repeated, S =>
      let t := clean known (t.on S)
      -- An arm that Triton never visits has no tables.
      let facts (known' : Known) : Known := { answers := known'.answers ++ known.answers, dtypes := known'.dtypes ++ known.dtypes }
      let visit (truth : Bool) (arm : Known → Tables → Option (List Need × Tables)) : Option (List Need × Tables) :=
        match paths (fun o => o = .runtime || o = .known truth) t with
        | [] => some ([], [])
        | [path] => arm (facts path) (S.mapSlots (.enterArm repeated truth))
        | _ => arm known (S.mapSlots (.enterArm repeated truth))
      match visit true (fun known S => runTables known yes S), visit false (fun known S => runTables known no S) with
      | some (f, A), some (g, B) =>
          let (needs, S') := joinTables known (joinArms t S A B repeated) (names (keys S ++ keys A ++ keys B))
          some (needTest t f g ++ needs, S')
      | _, _ => none
  | .staticFor x j r body, S =>
      let t := clean known (r.on S)
      let (i, i') := (indexName (2 * j), indexName (2 * j + 1))
      match prune t with
      | .ok r =>
          if !S.free i || !S.free i' || (lastIndex r).kind = .float || (lastIndex r).kind = .string then none else
          let known' := (known.without i).without i'
          let visit (facts : List (Condition × Bool)) (S : Tables) : Option (List Need × Tables) :=
            match runTables { known' with answers := facts ++ known'.answers } body
                (S.set x (indexed r j x S)) with
            | some (needs, A) => if A.free i' then some (needs, A.replace i (indexExpr r i')) else none
            | none => none
          match settle known r j x visit 3 0 S with
          | some (needs, S') => some (needTree (void t) needs, S')
          | none => none
      | _ => none
  | .loop index body, S =>
      let (start, S0, last) : List Need × Tables × (Tables → Tables) := match index with
        | none => ([], S, id)
        | some (i, w) =>
            let t := clean known (w.on S)
            (needTree (void t) [], S.set i (prune t), fun S' => S'.set i (prune t))
      match runTables known body (S0.mapSlots .clear) with
      | some (f, A) =>
          let isIndex (y : Var) : Bool := match index with | some (i, _) => y = i | none => false
          let join (y : Var) : Cases Reject Slot := if isIndex y then .ok .unbound else
            (S.get y).bind fun s => (A.get y).bind fun a => ofExcept (joinLoop s a)
          let (needs, S') := joinTables known join (names (keys S ++ keys A))
          some (start ++ f ++ needs, last S')
      | none => none
def runTables (known : Known) : List P → Tables → Option (List Need × Tables)
  | [], S => some ([], S)
  | p :: ps, S => match p.tables known S with
      | some (f, S) => if !S.small then none else match runTables known ps S with
          | some (g, S) => some (f ++ g, S)
          | none => none
      | none => none
end

end VeriTile.Triton.DSL.Checked
