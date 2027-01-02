import VeriTile.Triton.Checked.Attr
import VeriTile.Triton.Checked.Short
import VeriTile.Triton.Checked.Quote
import VeriTile.Triton.Checked.Read
import VeriTile.Triton.DSL.Typing.Accepted
import Mathlib.Data.Nat.Cast.Order.Ring
import Mathlib.Data.Int.Cast.Lemmas
import Mathlib.Algebra.Order.Archimedean.Basic

/-
The condition of a kernel that Triton rejects for some values of its constexprs only.

`check` (`Checked/Kernel.lean`) is a function that follows the typing rules of Triton for given
constants. The condition of a kernel is `check k constants = ok`. `conditionOf` writes it as a
statement about the constants, such as `n ≤ 5`, together with a proof that this is the same.

- `check` becomes a formula (`Checked/Form.lean`), which Lean's kernel checks once.
- `statement` writes the formula with the operations of Lean. Both unfold to the same, so
  the proof is `Iff.rfl`.
- The rewrites `condition_simps` make the statement shorter.

If the loops of a kernel do not come to rest, or a value depends on too many cases, there is no
formula, and the condition is `check` itself. Where `check` has no answer, which is mostly about a float that Python rounds, the kernel
keeps the condition of `Typing/Required.lean`, which has no proof. `conditionNotFromCheck` marks it.

The condition is about types. Shapes are not checked.
-/

open Lean Meta

namespace VeriTile.Triton.DSL.Checked
open Types View Walk

/-! ## Questions without an answer -/

private def allDTypes : List FloatDType := [.real, .fp32, .fp16, .bf16, .f8e4, .f8e5]

/-- Why `check` has no answer for some constants. -/
private def unansweredIn {α} : Cases Reject α → Option String
  | .ok _ => none
  | .error r => if r.kind matches .unsupported then some r.reason else none
  | .ask _ _ n => (unansweredIn (n Bool.true)).or (unansweredIn (n Bool.false))
  | .askDType _ n => allDTypes.findSome? fun d => unansweredIn (n d)

mutual
private def Need.unanswered : Need → Option String
  | .tree t => unansweredIn t
  | .cond t yes no => (unansweredIn t).or ((unanswered yes).or (unanswered no))
  | .all _ _ _ _ needs => unanswered needs
private def unanswered : List Need → Option String
  | [] => none
  | n :: rest => n.unanswered.or (unanswered rest)
end

/-! ### Without tables

Where the tables do not settle, the condition of the kernel is `check` itself, and that is right only if no run of
`check` ends without an answer. `runsWithoutAnswer` goes through the program with all slots that a name may have in any
run, whatever the constants are. It finds each reason that a run may meet, and maybe one that none meets. -/

/-- All slots that a name may have. -/
private abbrev Slots := List (Var × List Slot)

private def Slots.get (S : Slots) (x : Var) : List Slot := (List.lookup x S).getD [.unbound]
private def Slots.set (S : Slots) (x : Var) (a : List Slot) : Slots := (x, a) :: S.filter (·.1 != x)

private def distinct {α} [Same α] (xs : List α) : List α :=
  (xs.foldl (fun all x => if all.any (Same.same x) then all else x :: all) []).reverse

private def Slots.mapSlots (S : Slots) (f : Slot → Slot) : Slots := List.map (fun (x, a) => (x, distinct (a.map f))) S

/-- A search that ends with the reason. The state is the number of results that it may still look at. -/
private abbrev Search := StateT Nat (Except String)

private def Search.spend : Search Unit := do
  match ← get with
  | 0 => throw "the types of a name have too many cases"
  | n + 1 => set n

/-- The result, or none where Triton rejects the kernel. -/
private def outcome {α} : Except Reject α → Search (List α)
  | .ok a => do Search.spend; return [a]
  | .error r => do
      Search.spend
      if r.kind matches .unsupported then throw r.reason else return []

private def outcomes {α} (S : Slots) : W α → Search (List α)
  | .ok a => outcome (.ok a)
  | .error r => outcome (.error r)
  | .ask _ n => return (← outcomes S (n Bool.true)) ++ (← outcomes S (n Bool.false))
  | .askDType _ n => return (← allDTypes.mapM fun d => outcomes S (n d)).flatten
  | .read x n => return (← (S.get x).mapM fun a => outcomes S (n a)).flatten

private def joined (names : List Var) (join : Var → Search (List Slot)) : Search Slots :=
  names.mapM fun x => return (x, distinct (← join x))

private def union (S T : Slots) : Slots := (names (keys S ++ keys T)).map fun x => (x, distinct (S.get x ++ T.get x))

/-- So many rounds of a loop are looked at. Each round adds a slot to a name. -/
private def largestRounds : Nat := 32

mutual
/-- The slots after this part, or none if no run comes to its end. -/
private partial def P.slots : P → Slots → Search (Option Slots)
  | .set x w, S => do match distinct (← outcomes S w) with
      | [] => return none
      | a => return some (S.set x a)
  | .check w, S => return if (← outcomes S w).isEmpty then none else some S
  | .branch t yes no repeated, S => do
      let tests := distinct (← outcomes S t)
      let arm (truth : Bool) (body : List P) : Search (Option Slots) :=
        if tests.any fun t => t = .runtime || t = .known truth then slotsAfter body (S.mapSlots (.enterArm repeated truth)) else pure none
      let (A?, B?) := (← arm Bool.true yes, ← arm Bool.false no)
      let mut ends : List Slots := []
      for t in tests do
        match t, A?, B? with
        | .known Bool.true, some A, _ | .known Bool.false, _, some A =>
            ends := (← joined (keys A) fun x => return (S.get x).flatMap fun s => (A.get x).map s.restore) :: ends
        | .runtime, some A, some B =>
            ends := (← joined (names (keys S ++ keys A ++ keys B)) fun x => do
              let mut found := []
              for s in S.get x do for a in A.get x do for b in B.get x do found := (← outcome (joinIf s a b repeated)) ++ found
              return found) :: ends
        | _, _, _ => pure ()
      return match ends with
        | [] => none
        | first :: rest => some (rest.foldl union first)
  | .staticFor x j r body, S => do
      let mut ends : Option Slots := none
      for r in distinct (← outcomes S r) do
        let (i, i') := (indexName (2 * j), indexName (2 * j + 1))
        let mut all := S
        let mut rounds := largestRounds
        repeat
          let some A ← slotsAfter body (all.set x (distinct ((all.get x).map (indexSlot r j)))) | break
          unless A.all (·.2.all (·.free i')) do throw "a value of an earlier iteration of tl.static_range"
          let more := union all (A.mapSlots (.replace i (indexExpr r i')))
          if (more.map (·.2.length)).sum = (all.map (·.2.length)).sum then break
          if rounds = 0 then throw "the types of a loop do not come to rest"
          all := more
          rounds := rounds - 1
        let last := all.mapSlots (.replace i' (lastIndex r))
        ends := some (match ends with | some S => union S last | none => last)
      return ends
  | .loop index body, S => do
      let some (S0, last) ← (match index with
        | none => return some (S, id)
        | some (i, w) => do match distinct (← outcomes S w) with
            | [] => return none
            | a => return some (S.set i a, fun S' : Slots => S'.set i a) : Search (Option (Slots × (Slots → Slots)))) | return none
      let some A ← slotsAfter body (S0.mapSlots .clear) | return none
      let isIndex (y : Var) : Bool := index.any (·.1 == y)
      let after ← joined (names (keys S ++ keys A)) fun y => do
        if isIndex y then return [.unbound]
        let mut found := []
        for s in S.get y do for a in A.get y do found := (← outcome (joinLoop s a)) ++ found
        return found
      return if after.any (·.2.isEmpty) then none else some (last after)
private partial def slotsAfter : List P → Slots → Search (Option Slots)
  | [], S => return some S
  | p :: ps, S => do match ← P.slots p S with
      | some S => slotsAfter ps S
      | none => return none
end

/-- Why some run of `check` may end without an answer, if one may. -/
private def runsWithoutAnswer (k : Kernel) : Option String :=
  let run : Search Unit := do
    let start ← k.start.mapM fun p => return (p.1, distinct (← outcomes [] (ofTree p.2.cases)))
    for m in [Mode.triton, Mode.lowered] do discard <| slotsAfter (KStmt.programs m k.body) start
  match run.run 100000 with
  | .ok _ => none
  | .error reason => some reason
where
  ofTree : Cases Reject Slot → W Slot
    | .ok a => .ok a
    | .error r => .error r
    | .ask c _ n => .ask c fun b => ofTree (n b)
    | .askDType p n => .askDType p fun d => ofTree (n d)

/-! ## A formula in the operations of Lean -/

/-- The terms for the constants of a formula. -/
private structure Terms where
  /-- `ℚ`, or `ℝ` if a constant is a real number. -/
  numbers : Expr
  constants : Array (ConstantKind × Expr)
  dtypes : Array Expr
  /-- The indices of loops, by the numbers of `indexName`. -/
  indices : List (Nat × Expr) := []

private def intType : Expr := mkConst ``Int
private def one? (p : Expr) : MetaM Expr := mkAppOptM ``ite #[intType, p, none, toExpr (1 : Int), toExpr (0 : Int)]
private def natCast (type e : Expr) : MetaM Expr := mkAppOptM ``Nat.cast #[type, none, e]

variable (t : Terms)

private def intCast (e : Expr) : MetaM Expr := mkAppOptM ``Int.cast #[t.numbers, none, e]
private def zero : MetaM Expr := mkNumeral t.numbers 0

/-- `Eval.holds`. -/
private def holdsTerm (op : CompareOp) (x y : Expr) : MetaM Expr := match op with
  | .lt => mkAppM ``LT.lt #[x, y] | .le => mkAppM ``LE.le #[x, y] | .gt => mkAppM ``LT.lt #[y, x]
  | .ge => mkAppM ``LE.le #[y, x] | .eq => mkEq x y | .ne => mkAppM ``Ne #[x, y]

private def constInt : ConstantKind × Expr → MetaM Expr
  | (.natural, e) => natCast intType e
  | (.integer, e) => return e
  | (.bool, e) => do one? (← mkEq e (mkConst ``Bool.true))
  | _ => return toExpr (0 : Int)

private def stringTerm : PyExpr → MetaM Expr
  | .name (.num .anonymous i) .string => return (t.constants.getD i (.string, toExpr "")).2
  | .string s => return toExpr s
  | _ => return toExpr ""

mutual
/-- `Eval.int`. -/
private partial def intTerm (e : PyExpr) : MetaM Expr := do
  match e with
  | .name _ .string => return toExpr (0 : Int)
  | .name (.num .anonymous i) _ => match t.constants[i]? with
      | some c => constInt c
      | none => return toExpr (0 : Int)
  | .name (.num _ i) _ => return (t.indices.lookup i).getD (toExpr (0 : Int))
  | .int n => return toExpr n
  | .bool b => return toExpr (if b then 1 else 0 : Int)
  | .neg a => mkAppM ``Neg.neg #[← intTerm a]
  | .invert a => mkAppM ``HSub.hSub #[← mkAppM ``Neg.neg #[← intTerm a], toExpr (1 : Int)]
  | .not a => one? (← isZero a)
  | .extremum largest a b => mkAppM (if largest then ``Max.max else ``Min.min) #[← intTerm a, ← intTerm b]
  | .compare op a b => one? (← comparison op a b)
  | .binary op a b => do
      let (x, y) := (← intTerm a, ← intTerm b)
      let power (y : Expr) : MetaM Expr := do mkAppM ``HPow.hPow #[toExpr (2 : Int), ← mkAppM ``Int.toNat #[y]]
      match op with
      | .add => mkAppM ``HAdd.hAdd #[x, y]
      | .sub => mkAppM ``HSub.hSub #[x, y]
      | .mul => mkAppM ``HMul.hMul #[x, y]
      | .floordiv => mkAppM ``Int.fdiv #[x, y]
      | .mod => mkAppM ``Int.fmod #[x, y]
      | .and => mkAppM ``pythonAnd #[x, y]
      | .or => mkAppM ``pythonOr #[x, y]
      | .xor => mkAppM ``pythonXor #[x, y]
      | .shl => mkAppM ``HMul.hMul #[x, ← power y]
      | .shr => mkAppM ``Int.fdiv #[x, ← power y]
      | .pow => mkAppM ``HPow.hPow #[x, ← mkAppM ``Int.toNat #[y]]
      | .truediv => return toExpr (0 : Int)
  | .toFloat a => intTerm a
  | .float _ | .string _ | .index .. | .name .. => return toExpr (0 : Int)
/-- `Eval.real`. -/
private partial def realTerm (e : PyExpr) : MetaM Expr := do
  match e with
  | .name (.num .anonymous i) .float => match t.constants[i]? with
      | some (.float, r) => return r
      | some c => intCast t (← constInt c)
      | none => intCast t (toExpr (0 : Int))
  | .name _ .string | .string _ | .index .. => zero t
  | .float bits =>
      let (a, b) := fraction bits
      mkAppM ``HDiv.hDiv #[← intCast t (toExpr a), ← natCast t.numbers (toExpr b)]
  | .neg a => if a.kind == .float then mkAppM ``Neg.neg #[← realTerm a] else intCast t (← intTerm e)
  | .extremum largest a b =>
      if a.kind == .float then mkAppM (if largest then ``Max.max else ``Min.min) #[← realTerm a, ← realTerm b]
      else intCast t (← intTerm e)
  | .binary op a b =>
      if op == .truediv || a.kind == .float || b.kind == .float then
        let (x, y) := (← realTerm a, ← realTerm b)
        match op with
        | .add => mkAppM ``HAdd.hAdd #[x, y]
        | .sub => mkAppM ``HSub.hSub #[x, y]
        | .mul => mkAppM ``HMul.hMul #[x, y]
        | .truediv => mkAppM ``HDiv.hDiv #[x, y]
        | _ => zero t
      else intCast t (← intTerm e)
  | e => intCast t (← intTerm e)
/-- `not a`, as a statement. -/
private partial def isZero (a : PyExpr) : MetaM Expr := do
  if a.kind == .float then mkEq (← realTerm a) (← zero t)
  else if a.kind == .string then mkEq (← stringTerm t a) (toExpr "")
  else mkEq (← intTerm a) (toExpr (0 : Int))
private partial def comparison (op : CompareOp) (a b : PyExpr) : MetaM Expr := do
  if a.kind == .string then holdsTerm op (← stringTerm t a) (← stringTerm t b)
  else if a.kind == .float || b.kind == .float then holdsTerm op (← realTerm a) (← realTerm b)
  else holdsTerm op (← intTerm a) (← intTerm b)
end

/-- `Condition.Is`. -/
private def conditionTerm (c : Condition) : MetaM Expr := do
  let true_ := mkConst ``True
  match c with
  | .between e low high =>
      let x ← intTerm t e
      let low ← match low with | some n => mkAppM ``LE.le #[toExpr n, x] | none => pure true_
      let high ← match high with | some n => mkAppM ``LE.le #[x, toExpr n] | none => pure true_
      return mkAnd low high
  | .truth e =>
      if e.kind == .float then mkAppM ``Ne #[← realTerm t e, ← zero t]
      else if e.kind == .string then mkAppM ``Ne #[← stringTerm t e, toExpr ""]
      else mkAppM ``Ne #[← intTerm t e, toExpr (0 : Int)]
  | .normalFloat32 e =>
      let x ← realTerm t e
      let minus ← mkAppM ``Neg.neg #[x]
      let largest ← natCast t.numbers (toExpr (2 ^ 128 - 2 ^ 104 + 2 ^ 74 : Nat))
      let scaled ← mkAppM ``HMul.hMul #[← natCast t.numbers (toExpr (2 ^ 126 : Nat)), x]
      let one ← mkNumeral t.numbers 1
      let small := mkOr (← mkAppM ``LE.le #[one, scaled]) (← mkAppM ``LE.le #[one, ← mkAppM ``Neg.neg #[scaled]])
      return mkOr (← mkEq (toExpr (isInfinite e)) (mkConst ``Bool.true)) <| mkOr (← mkEq x (← zero t)) <|
        mkAnd (← mkAppM ``LE.le #[x, largest]) (mkAnd (← mkAppM ``LE.le #[minus, largest]) small)
  | .ordered (.float bits) => mkAppM ``Ne #[toExpr bits.toNat, toExpr (2 ^ 63 : Nat)]
  | .ordered _ => return true_
  | .inFp8 e5 e =>
      let x ← realTerm t e
      let infinite ← natCast t.numbers (toExpr (2 ^ 128 - 2 ^ 103 - 2 ^ 74 : Nat))
      let exact ← withLocalDeclD `q (mkConst ``Rat) fun q => do
        let number ← mkAppM ``HDiv.hDiv #[← intCast t (← mkAppM ``Rat.num #[q]), ← natCast t.numbers (← mkAppM ``Rat.den #[q])]
        let isIn ← mkAppM ``Membership.mem #[mkApp (mkConst ``fp8Numbers) (toExpr e5), q]
        mkAppM ``Exists #[← mkLambdaFVars #[q] (mkAnd isIn (← mkEq x number))]
      return mkOr exact <| mkAnd (← mkEq (toExpr e5) (mkConst ``Bool.true)) <|
        mkOr (← mkAppM ``LE.le #[infinite, x]) (← mkAppM ``LE.le #[infinite, ← mkAppM ``Neg.neg #[x]])
  | .powerOfTwo e =>
      let x ← intTerm t e
      let exponent ← mkAppM ``Nat.log2 #[← mkAppM ``Int.toNat #[x]]
      mkEq x (← natCast intType (← mkAppM ``HPow.hPow #[toExpr (2 : Nat), exponent]))
  | .computes _ => throwError "`check` does not ask this"

private def dtypeTerm : Name → Expr
  | .num .anonymous i => t.dtypes.getD i (toExpr FloatDType.fp32)
  | _ => toExpr FloatDType.fp32

/-- `Form.Holds`. -/
private partial def statement (t : Terms) (φ : Form) : MetaM Expr := do
  match φ with
  | .true => return mkConst ``True
  | .false => return mkConst ``False
  | .is c holds => do
      let p ← conditionTerm t c
      return if holds then p else mkNot p
  | .dtypeIn p ds => mkAppM ``Membership.mem #[toExpr ds, dtypeTerm t p]
  | .dtypes p a b c d e f => do
      let parts ← (allDTypes.zip [a, b, c, d, e, f]).mapM fun (value, φ) => do
        mkArrow (← mkEq (dtypeTerm t p) (toExpr value)) (← statement t φ)
      return mkAndN parts
  | .and p q => return mkAnd (← statement t p) (← statement t q)
  | .or p q => return mkOr (← statement t p) (← statement t q)
  | .all r count j first single p =>
      withLocalDeclD `k (mkConst ``Nat) fun k => do
        let number ← natCast intType k
        let (start, step) := (← intTerm t r.start.expr, ← intTerm t r.step.expr)
        let index (k : Expr) : MetaM Expr := do mkAppM ``HAdd.hAdd #[start, ← mkAppM ``HMul.hMul #[k, step]]
        let before ← mkAppM ``HSub.hSub #[number, toExpr (1 : Int)]
        let below ← statement { t with indices := (2 * j + 1, ← index before) :: (2 * j, ← index number) :: t.indices } p
        let once ← mkArrow (← mkEq (toExpr single) (mkConst ``Bool.true)) (← mkEq k (toExpr first))
        mkForallFVars #[k] <| ← mkArrow (← mkAppM ``LE.le #[toExpr first, k]) <| ← mkArrow once <|
          ← mkArrow (← mkAppM ``LT.lt #[number, ← intTerm t count]) below

/-! ## A shorter statement -/

namespace Simps

theorem truth (p : Prop) [Decidable p] : ((if p then (1 : Int) else 0) ≠ 0) ↔ p := by split <;> simp_all
theorem falsity (p : Prop) [Decidable p] : ((if p then (1 : Int) else 0) = 0) ↔ ¬ p := by split <;> simp_all
theorem isOne (p : Prop) [Decidable p] : ((if p then (1 : Int) else 0) = 1) ↔ p := by split <;> simp_all
theorem same (a x : Int) : (a ≤ x ∧ x ≤ a) ↔ x = a := by omega
theorem same_nat (a x : Nat) : (a ≤ x ∧ x ≤ a) ↔ x = a := by omega
theorem below_one (n : Nat) : n < 1 ↔ n = 0 := by omega
theorem lt_sub (k n m : Nat) : (k : Int) < (n : Int) - m ↔ k < n - m := by omega
theorem sub_lt_one (n m : Nat) : (n : Int) - m < 1 ↔ n ≤ m := by omega
theorem neg_one_lt_sub (n m : Nat) : -1 < (n : Int) - m ↔ m ≤ n := by omega
theorem add_mul_neg_one (a b : Int) : a + b * -1 = a - b := by omega
theorem one_le (n : Nat) : 1 ≤ n ↔ 0 < n := by omega

/-! Numbers of a formula have the instances of core Lean. -/
section
variable (m a : Nat)
theorem lit : (OfNat.ofNat m : Int) = ((OfNat.ofNat m : Nat) : Int) := rfl
theorem fdiv (x : Int) : x.fdiv (no_index (OfNat.ofNat m)) = x / OfNat.ofNat m := Int.fdiv_eq_ediv_of_nonneg _ (Int.natCast_nonneg m)
theorem fmod (x : Int) : x.fmod (no_index (OfNat.ofNat m)) = x % OfNat.ofNat m := Int.fmod_eq_emod_of_nonneg _ (Int.natCast_nonneg m)
theorem ofNat_mul : (no_index (OfNat.ofNat m) : Int) * (a : Int) = ((OfNat.ofNat m * a : Nat) : Int) := by rw [lit]; rfl
theorem mul_ofNat : (a : Int) * (no_index (OfNat.ofNat m) : Int) = ((a * OfNat.ofNat m : Nat) : Int) := by rw [lit]; rfl
theorem ofNat_add : (no_index (OfNat.ofNat m) : Int) + (a : Int) = ((OfNat.ofNat m + a : Nat) : Int) := by rw [lit]; rfl
theorem add_ofNat : (a : Int) + (no_index (OfNat.ofNat m) : Int) = ((a + OfNat.ofNat m : Nat) : Int) := by rw [lit]; rfl
theorem div_ofNat : (a : Int) / (no_index (OfNat.ofNat m) : Int) = ((a / OfNat.ofNat m : Nat) : Int) := by rw [lit]; rfl
theorem mod_ofNat : (a : Int) % (no_index (OfNat.ofNat m) : Int) = ((a % OfNat.ofNat m : Nat) : Int) := by rw [lit]; rfl
theorem ofNat_pow : (no_index (OfNat.ofNat m) : Int) ^ a = ((OfNat.ofNat m ^ a : Nat) : Int) := by rw [lit]; push_cast; rfl
theorem eq_ofNat : (a : Int) = (no_index (OfNat.ofNat m)) ↔ a = OfNat.ofNat m := by rw [lit]; exact Nat.cast_inj
theorem ofNat_eq : (no_index (OfNat.ofNat m) : Int) = a ↔ OfNat.ofNat m = a := by rw [lit]; exact Nat.cast_inj
theorem le_ofNat : (a : Int) ≤ (no_index (OfNat.ofNat m)) ↔ a ≤ OfNat.ofNat m := by rw [lit]; exact Nat.cast_le
theorem ofNat_le : (no_index (OfNat.ofNat m) : Int) ≤ a ↔ OfNat.ofNat m ≤ a := by rw [lit]; exact Nat.cast_le
theorem lt_ofNat : (a : Int) < (no_index (OfNat.ofNat m)) ↔ a < OfNat.ofNat m := by rw [lit]; exact Nat.cast_lt
theorem ofNat_lt : (no_index (OfNat.ofNat m) : Int) < a ↔ OfNat.ofNat m < a := by rw [lit]; exact Nat.cast_lt
theorem neg_le : -(no_index (OfNat.ofNat m) : Int) ≤ a ↔ True :=
  iff_true_intro ((Int.neg_nonpos_of_nonneg (Int.natCast_nonneg m)).trans (Int.natCast_nonneg a))
end
theorem one_add (a : Nat) : (1 : Int) + (a : Int) = ((1 + a : Nat) : Int) := by push_cast; rfl
theorem add_one (a : Nat) : (a : Int) + 1 = ((a + 1 : Nat) : Int) := by push_cast; rfl
theorem add (a b : Nat) : (a : Int) + (b : Int) = ((a + b : Nat) : Int) := by push_cast; rfl
theorem mul (a b : Nat) : (a : Int) * (b : Int) = ((a * b : Nat) : Int) := by push_cast; rfl

theorem fdiv_cast (a b : Nat) : (a : Int).fdiv b = ((a / b : Nat) : Int) := by rw [Int.fdiv_eq_ediv_of_nonneg _ (Int.natCast_nonneg b)]; rfl
theorem fmod_cast (a b : Nat) : (a : Int).fmod b = ((a % b : Nat) : Int) := by rw [Int.fmod_eq_emod_of_nonneg _ (Int.natCast_nonneg b)]; rfl

/-- The block sizes that Triton takes. The other rules bring the statement of `Condition.Is` to this form. -/
theorem powerOfTwo (n : Nat) : n = 2 ^ n.log2 ↔ n.isPowerOfTwo := by
  constructor
  · intro h; exact ⟨n.log2, h⟩
  · rintro ⟨k, rfl⟩; rw [Nat.log2_two_pow]
theorem pos_powerOfTwo (n : Nat) : 0 < n ∧ n.isPowerOfTwo ↔ n.isPowerOfTwo := and_iff_right_of_imp Nat.pos_of_isPowerOfTwo
theorem pos_powerOfTwo_and (n : Nat) (p : Prop) : 0 < n ∧ n.isPowerOfTwo ∧ p ↔ n.isPowerOfTwo ∧ p :=
  and_iff_right_of_imp fun h => Nat.pos_of_isPowerOfTwo h.1

/-- A loop for one iteration, for all of them, and for a statement that does not depend on it. -/
theorem all_once {first : Nat} {n : Int} {p : Nat → Prop} :
    (∀ k : Nat, first ≤ k → (Bool.true = Bool.true → k = first) → (k : Int) < n → p k) ↔ ((first : Int) < n → p first) :=
  ⟨fun h hn => h first (le_refl _) (fun _ => rfl) hn, fun h k _ hk hn => by rw [hk rfl] at hn ⊢; exact h hn⟩
theorem all_from {first : Nat} {n : Int} {p : Nat → Prop} :
    (∀ k : Nat, first ≤ k → (Bool.false = Bool.true → k = first) → (k : Int) < n → p k) ↔ ∀ k : Nat, (k : Int) < n → first ≤ k → p k :=
  ⟨fun h k h2 h1 => h k h1 (by simp) h2, fun h k h1 _ h2 => h k h2 h1⟩
theorem all_same {n : Nat} {p : Prop} : (∀ k : Nat, k < n → p) ↔ (0 < n → p) := ⟨fun h hn => h 0 hn, fun h k hk => h (by omega)⟩

end Simps

attribute [condition_simps ↓] Simps.all_once Simps.all_from
attribute [condition_simps ↓] Simps.truth Simps.falsity

attribute [condition_simps] Simps.powerOfTwo Simps.pos_powerOfTwo Simps.pos_powerOfTwo_and Simps.isOne Simps.same Simps.same_nat Simps.below_one Simps.one_le Simps.fdiv Simps.fmod Simps.fdiv_cast Simps.fmod_cast Simps.ofNat_mul Simps.mul_ofNat
  Simps.ofNat_add Simps.add_ofNat Simps.div_ofNat Simps.mod_ofNat Simps.ofNat_pow
  Simps.eq_ofNat Simps.ofNat_eq Simps.le_ofNat Simps.ofNat_le Simps.lt_ofNat Simps.ofNat_lt Simps.neg_le Simps.one_add Simps.add_one Simps.add Simps.mul Simps.all_same Simps.lt_sub Simps.sub_lt_one Simps.neg_one_lt_sub Simps.add_mul_neg_one

/-! The other rules are lemmas of Lean and Mathlib. They have names of their own here: Lean notes in each file that uses
a lemma which attributes the lemma got elsewhere, and so files without a condition would change. -/
namespace Rule
-- Statements.
alias true_and := _root_.true_and
alias and_true := _root_.and_true
alias false_and := _root_.false_and
alias and_false := _root_.and_false
alias true_or := _root_.true_or
alias or_true := _root_.or_true
alias false_or := _root_.false_or
alias or_false := _root_.or_false
alias and_self := _root_.and_self
alias or_self := _root_.or_self
alias not_true_eq_false := _root_.not_true_eq_false
alias not_false_eq_true := _root_.not_false_eq_true
alias Classical.not_not := _root_.Classical.not_not
alias not_and_or := _root_.not_and_or
alias not_or := _root_.not_or
alias ne_eq := _root_.ne_eq
alias eq_self := _root_.eq_self
alias if_true := _root_.if_true
alias if_false := _root_.if_false
alias ite_true := _root_.ite_true
alias ite_false := _root_.ite_false
alias imp_self := _root_.imp_self
alias implies_true := _root_.implies_true
alias true_imp_iff := _root_.true_imp_iff
alias false_imp_iff := _root_.false_imp_iff
alias forall_const := _root_.forall_const
alias Bool.false_eq_true := _root_.Bool.false_eq_true
alias List.mem_singleton := _root_.List.mem_singleton
alias Bool.not_eq_true := _root_.Bool.not_eq_true
-- Integers.
alias not_le := _root_.not_le
alias not_lt := _root_.not_lt
alias neg_zero := _root_.neg_zero
alias zero_add := _root_.zero_add
alias add_zero := _root_.add_zero
alias mul_one := _root_.mul_one
alias one_mul := _root_.one_mul
alias mul_zero := MulZeroClass.mul_zero
alias zero_mul := MulZeroClass.zero_mul
alias sub_zero := _root_.sub_zero
alias neg_neg := _root_.neg_neg
alias Int.sub_eq_zero := _root_.Int.sub_eq_zero
alias Int.toNat_natCast := _root_.Int.toNat_natCast
alias Int.toNat_one := _root_.Int.toNat_one
alias Int.toNat_zero := _root_.Int.toNat_zero
alias Int.natCast_nonneg := _root_.Int.natCast_nonneg
alias Nat.zero_le := _root_.Nat.zero_le
alias Int.max_def := _root_.Int.max_def
alias Int.min_def := _root_.Int.min_def
-- Integers that are not negative.
alias Nat.cast_le := _root_.Nat.cast_le
alias Nat.cast_lt := _root_.Nat.cast_lt
alias Nat.cast_inj := _root_.Nat.cast_inj
alias Nat.cast_le_ofNat := _root_.Nat.cast_le_ofNat
alias Nat.ofNat_le_cast := _root_.Nat.ofNat_le_cast
alias Nat.cast_lt_ofNat := _root_.Nat.cast_lt_ofNat
alias Nat.ofNat_lt_cast := _root_.Nat.ofNat_lt_cast
alias Nat.cast_le_one := _root_.Nat.cast_le_one
alias Nat.one_le_cast := _root_.Nat.one_le_cast
alias Nat.cast_lt_one := _root_.Nat.cast_lt_one
alias Nat.one_lt_cast := _root_.Nat.one_lt_cast
alias Nat.cast_pos := _root_.Nat.cast_pos
alias Nat.cast_eq_one := _root_.Nat.cast_eq_one
alias Nat.cast_eq_zero := _root_.Nat.cast_eq_zero
alias Nat.cast_nonpos := _root_.Nat.cast_nonpos
alias Nat.cast_ofNat := _root_.Nat.cast_ofNat
alias Nat.cast_one := _root_.Nat.cast_one
alias Nat.cast_zero := _root_.Nat.cast_zero
alias Nat.pos_of_neZero := _root_.Nat.pos_of_neZero
alias Nat.le_zero_eq := _root_.Nat.le_zero_eq
-- Floats.
alias Int.cast_ofNat := _root_.Int.cast_ofNat
alias Int.cast_one := _root_.Int.cast_one
alias Int.cast_zero := _root_.Int.cast_zero
alias Int.cast_neg := _root_.Int.cast_neg
alias Int.cast_natCast := _root_.Int.cast_natCast
alias div_one := _root_.div_one
alias zero_div := _root_.zero_div
end Rule

section
open Simps
-- Statements.
attribute [condition_simps] Rule.true_and Rule.and_true Rule.false_and Rule.and_false Rule.true_or Rule.or_true Rule.false_or
  Rule.or_false Rule.and_self Rule.or_self Rule.not_true_eq_false Rule.not_false_eq_true Rule.Classical.not_not
  Rule.not_and_or Rule.not_or Rule.ne_eq Rule.eq_self Rule.if_true Rule.if_false Rule.ite_true Rule.ite_false Rule.imp_self
  Rule.implies_true Rule.true_imp_iff Rule.false_imp_iff Rule.forall_const Rule.Bool.false_eq_true Rule.List.mem_singleton
  Rule.Bool.not_eq_true
-- Integers.
attribute [condition_simps] Rule.not_le Rule.not_lt Rule.neg_zero Rule.zero_add Rule.add_zero Rule.mul_one Rule.one_mul
  Rule.mul_zero Rule.zero_mul Rule.sub_zero Rule.neg_neg Rule.Int.sub_eq_zero Rule.Int.toNat_natCast Rule.Int.toNat_one
  Rule.Int.toNat_zero Rule.Int.natCast_nonneg Rule.Nat.zero_le Rule.Int.max_def Rule.Int.min_def
-- Integers that are not negative.
attribute [condition_simps] Rule.Nat.cast_le Rule.Nat.cast_lt Rule.Nat.cast_inj Rule.Nat.cast_le_ofNat
  Rule.Nat.ofNat_le_cast Rule.Nat.cast_lt_ofNat Rule.Nat.ofNat_lt_cast Rule.Nat.cast_le_one Rule.Nat.one_le_cast
  Rule.Nat.cast_lt_one Rule.Nat.one_lt_cast Rule.Nat.cast_pos Rule.Nat.cast_eq_one Rule.Nat.cast_eq_zero Rule.Nat.cast_nonpos
  Rule.Nat.cast_ofNat Rule.Nat.cast_one Rule.Nat.cast_zero Rule.Nat.pos_of_neZero Rule.Nat.le_zero_eq
-- Floats.
attribute [condition_simps] Rule.Int.cast_ofNat Rule.Int.cast_one Rule.Int.cast_zero Rule.Int.cast_neg Rule.Int.cast_natCast
  Rule.div_one Rule.zero_div
end

/-- The rules that compute with numbers. -/
private def numberRules : List Name := [
  ``Nat.reduceAdd, ``Nat.reduceMul, ``Nat.reduceSub, ``Nat.reduceDiv, ``Nat.reduceMod, ``Nat.reducePow, ``Nat.reduceLT, ``Nat.reduceLeDiff,
  ``Nat.reduceEqDiff, ``Nat.reduceGT, ``Nat.reduceSubDiff,
  ``Int.reduceAdd, ``Int.reduceMul, ``Int.reduceSub, ``Int.reduceNeg, ``Int.reduceNegSucc, ``Int.reduceOfNat, ``Int.reduceDiv, ``Int.reduceMod,
  ``Int.reduceFDiv, ``Int.reduceFMod, ``Int.reducePow, ``Int.reduceLT, ``Int.reduceLE, ``Int.reduceEq, ``Int.reduceNe, ``Int.reduceToNat,
  ``reduceCtorEq, ``String.reduceEq, ``String.reduceNe]

private def shorten (p : Expr) : MetaM Simp.Result := do
  let rules ← ((← getSimpExtension? `condition_simps).map (·.getTheorems)).getD (pure {})
  let mut numbers : Simprocs := {}
  for rule in numberRules do numbers ← numbers.add rule Bool.false
  let context ← Simp.mkContext { maxSteps := 1000000 } (simpTheorems := #[rules]) (congrTheorems := ← getSimpCongrTheorems)
  return (← simp p context (simprocs := #[numbers])).1

/-! ## Whether a formula can be decided -/

section
variable {R : Type} [Field R] [LinearOrder R]

/-- A formula is decided by its questions. -/
def Form.decide : ∀ (φ : Form) (v : Env R), Decidable (φ.Holds v)
  | .true, _ => isTrue trivial
  | .false, _ => isFalse id
  | .is c Bool.true, v => inferInstanceAs (Decidable (c.Is v))
  | .is c Bool.false, v => inferInstanceAs (Decidable (¬ c.Is v))
  | .dtypeIn p ds, v => inferInstanceAs (Decidable (v.dtype p ∈ ds))
  | .dtypes p a b c d e f, v =>
      have := Form.decide a v; have := Form.decide b v; have := Form.decide c v
      have := Form.decide d v; have := Form.decide e v; have := Form.decide f v
      inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _ ∧ _ ∧ _))
  | .and p q, v => have := Form.decide p v; have := Form.decide q v; inferInstanceAs (Decidable (_ ∧ _))
  | .or p q, v => have := Form.decide p v; have := Form.decide q v; inferInstanceAs (Decidable (_ ∨ _))
  | .all r count j first single p, v =>
      have (k : Nat) := Form.decide p (v.iteration r j k)
      decidable_of_iff (∀ k < (Eval.int v count).toNat, first ≤ k → (single = Bool.true → k = first) → p.Holds (v.iteration r j k))
        ⟨fun h k a b c => h k (by omega) a b, fun h k c a b => h k a b (by omega)⟩

end

/-- `whole` is the formula in the operations of Lean, so both unfold to the same. -/
theorem iff_of_unfolded (holds whole short : Prop) (same : holds ↔ whole) (h : whole = short) : holds ↔ short := same.trans (iff_of_eq h)

theorem condition_iff {R : Type} [Field R] [LinearOrder R] [IsStrictOrderedRing R] (k : Kernel) (φ : Form) (cs : List (Const R)) (ds : List FloatDType) (P : Prop)
    (h : condition k = some φ) (hk : AllFit k.constants cs) (hP : φ.Holds (Env.of cs ds) ↔ P) :
    Accepts k (Env.of cs ds) ∧ Lowers k (Env.of cs ds) ↔ P := (condition_ok h (fits_of hk)).trans hP

/-! ## The condition of a kernel -/

initialize registerTraceClass `triton.condition

/-- The test of a kernel, a `Bool` that begins with `typesAccepted`. -/
structure KernelTest where
  /-- The theorem that the test uses, and its proof. They have no variables. -/
  theorem? : Option (Expr × Expr) := none
  /-- The test, as a function of the theorem. -/
  test : Expr
  deriving Inhabited

/-- The last theorem that Lean's kernel accepted, and its name. -/
private initialize lastTheorem : IO.Ref (Option (Expr × Name)) ← IO.mkRef none

/-- Lean's kernel checks the theorem, but not again in each try of the elaborators for one kernel. A try that fails takes
the theorem away. -/
def KernelTest.check (t : KernelTest) : MetaM Unit := do
  let some (statement, proof) := t.theorem? | return
  if (← lastTheorem.get).any (·.1 == statement) then return
  let name ← withOptions (Elab.async.set · Bool.false) (mkAuxLemma [] statement proof)
  lastTheorem.set (some (statement, name))

/-- The test as a term. If a try took the theorem away, its proof stands in the term, and Lean checks it once with
the declaration. -/
def KernelTest.term (t : KernelTest) : MetaM Expr := do
  let some (statement, proof) := t.theorem? | return t.test
  t.check
  let environment ← getEnv
  let there := (← lastTheorem.get).filter fun (_, name) => (environment.find? name).any (·.type == statement)
  return t.test.beta #[(there.map (mkConst ·.2)).getD proof]

inductive KernelCondition where
  /-- The types are accepted for all constants. -/
  | always
  /-- They are accepted for none. `byTriton` says that Triton rejects the kernel, and not only its lowered form. -/
  | never (byTriton : Bool)
  | on (test : KernelTest)
  /-- `check` does not say it. -/
  | uncovered (reason : String)

/-- The types of `k` are accepted, and those of the lowered kernel. -/
private def acceptedTerm (numbers kernel env : Expr) : MetaM Expr := do
  let part (name : Name) : MetaM Expr := mkAppOptM name #[numbers, none, none, kernel, env]
  return mkAnd (← part ``Accepts) (← part ``Lowers)

/-- `typesAccepted accepted P h`, for `h : accepted ↔ P`. -/
private def testTerm (accepted p decidable proof : Expr) : Expr := mkApp4 (mkConst ``typesAccepted) accepted p decidable proof

/-- `decide p = true` for a closed statement that Lean's kernel evaluates. -/
private def evaluated (p : Expr) : MetaM Expr := do
  let test ← mkDecide p
  let true_ := mkConst ``Bool.true
  return mkApp3 (mkConst ``of_decide_eq_true) p test.appArg!
    (← mkExpectedTypeHint (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) true_) (← mkEq test true_))

/-- The proof of `AllFit`. -/
private def allFit (numbers : Expr) : List (ConstantKind × Expr) → MetaM Expr
  | [] => return mkConst ``True.intro
  | (kind, x) :: rest => do
      let below ← allFit numbers rest
      if kind == .natural then mkAppM ``And.intro #[← mkAppM ``Int.natCast_nonneg #[x], below] else return below

/-- The test for the formula `φ`, and the statement that it asks: `True` if the types are accepted for all constants,
`False` if for none. The constants are variables here, so their values do not matter. -/
private def proved (k : Kernel) (φ : Form) (values : Values) : MetaM (Expr × KernelTest) := do
  let numbers := values.numbers
  let types ← (values.constants.map (·.2) ++ values.dtypes).mapM (inferType ·)
  withLocalDeclsD (types.toArray.zipIdx.map fun (type, i) => (Name.mkSimple s!"c{i}", fun _ => pure type)) fun xs => do
    let count := values.constants.length
    let own : Values := { constants := (values.constants.map (·.1)).zip (xs.toList.take count), dtypes := xs.toList.drop count }
    let env ← own.env
    let kernel := k.toExpr
    -- A natural number may stand where the kernel takes any integer.
    let constants ← own.constants.mapM fun (kind, x) => do
      let isNat := (← whnfR (← inferType x)).isConstOf ``Nat
      return if kind == .integer && isNat then (.natural, x) else (kind, x)
    let whole ← statement { numbers, constants := constants.toArray, dtypes := own.dtypes.toArray } φ
    let result ← shorten whole
    let accepted ← acceptedTerm numbers kernel env
    let hasFormula ← evaluated (← mkEq (mkApp (mkConst ``condition) kernel) (← mkAppM ``some #[toExpr φ]))
    let holds ← mkAppOptM ``Form.Holds #[numbers, none, none, env, toExpr φ]
    let toShort := mkApp5 (mkConst ``iff_of_unfolded) holds whole result.expr (mkApp (mkConst ``Iff.refl) whole) (← result.getProof)
    let proof ← mkAppOptM ``condition_iff #[numbers, none, none, none, kernel, toExpr φ, env.appFn!.appArg!, env.appArg!, result.expr,
      hasFormula, ← allFit numbers own.constants, toShort]
    let decidable ← match ← trySynthInstance (mkApp (mkConst ``Decidable) result.expr) with
      | .some found => pure found
      | _ => mkAppOptM ``decidable_of_iff #[result.expr, holds, toShort, ← mkAppOptM ``Form.decide #[numbers, none, none, toExpr φ, env]]
    let statement ← instantiateMVars (← mkForallFVars xs (mkApp2 (mkConst ``Iff) accepted result.expr))
    let proof ← instantiateMVars (← mkLambdaFVars xs proof)
    let test ← withLocalDeclD `h statement fun h => do
      let test ← mkLambdaFVars xs (testTerm accepted result.expr decidable (mkAppN h xs))
      mkLambdaFVars #[h] (test.beta (values.constants.map (·.2) ++ values.dtypes).toArray)
    return (result.expr, { theorem? := some (statement, proof), test := ← instantiateMVars test })

/-- The formula `φ` holds for no constants, as far as `shorten` sees. -/
private def holdsNever (φ : Form) (values : Values) : MetaM Bool := do
  let types ← (values.constants.map (·.2) ++ values.dtypes).mapM (inferType ·)
  withLocalDeclsD (types.toArray.zipIdx.map fun (type, i) => (Name.mkSimple s!"c{i}", fun _ => pure type)) fun xs => do
    let constants := (values.constants.map (·.1)).toArray.zip (xs.take values.constants.length)
    let whole ← statement { numbers := values.numbers, constants, dtypes := xs.drop values.constants.length } φ
    return (← shorten whole).expr.isFalse

/-- The condition is `check` itself. -/
private def itself (k : Kernel) (values : Values) : MetaM KernelTest := do
  let (kernel, env) := (k.toExpr, ← values.env)
  let accepted ← acceptedTerm values.numbers kernel env
  return { test := testTerm accepted accepted (← synthInstance (mkApp (mkConst ``Decidable) accepted)) (mkApp (mkConst ``Iff.refl) accepted) }

/-- The condition of a kernel. -/
def conditionOf (reading : Reading) : MetaM KernelCondition := do
  let (k, s) ← match (kernel reading).run {} with
    | .ok found => pure found
    | .error reason => return .uncovered reason
  let values? ← try Except.ok <$> values reading s catch error => pure (.error (← error.toMessageData.toString))
  let values ← match values? with
    | .ok values => pure values
    | .error reason => return .uncovered reason
  let tables (m : Mode) : Option (List Need) := (runTables k.known (KStmt.programs m k.body) k.tables).map (·.1)
  match tables .triton, tables .lowered with
  | some needs, some lowered =>
      if let some reason := (unanswered needs).or (unanswered lowered) then return .uncovered reason
      let φ := Form.short k.known (.both (forms lowered) (forms needs))
      let before ← saveState
      try
        let (statement, test) ← proved k φ values
        test.check
        if statement.isTrue then
          before.restore
          trace[triton.condition] "the types are accepted for all values of the constants, which is proved"
          return .always
        if statement.isFalse then
          before.restore
          return .never (← holdsNever ((forms needs).short k.known) values)
        return .on test
      catch error =>
        -- This is no error of the kernel. Lean leaves a theorem that it does not accept as an axiom.
        before.restore
        trace[triton.condition] "the proof for the condition fails: {error.toMessageData}"
        return .uncovered "Lean does not accept the proof"
  | _, _ =>
      if let some reason := runsWithoutAnswer k then return .uncovered reason
      return .on (← itself k values)

end VeriTile.Triton.DSL.Checked
