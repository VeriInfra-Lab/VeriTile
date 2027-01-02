import VeriTile.Triton.Checked.Env

/-
What Triton does with a kernel while it compiles, as a program of a small language.

`P` has one form for each way in which a part of the kernel changes what the names hold.
The typing rules stand in its leaves, as trees of questions about the constants. `runs`
is the meaning for given constants, in the order in which Triton goes through a kernel; it
is the definition that is trusted and compared with Triton. `Sound.lean` answers it for all
constants together.
-/

namespace VeriTile.Triton.DSL.Checked
open Types

/-- A name of the kernel. -/
abbrev Var := Nat

/-! ## What a name holds -/

/-- `limit`: the backend has no such operation, so Triton compiles the kernel only if nothing
uses the value. `constexpr` as in `Types.Held`. `written`: the part of the kernel that is
visited has assigned the name. -/
inductive Slot where
  | unbound
  | held (type : TTy) (constexpr written limit : Bool) (folded : TensorConst := .runtime)

def Slot.isWritten : Slot → Bool
  | .unbound => false
  | .held _ _ w _ _ => w

def Slot.clear : Slot → Slot
  | .held t c _ l n => .held t c false l n
  | s => s

/-- Clear the write flag as for any branch. A repeated test also
determines which constant reached this arm. -/
def Slot.enterArm (test : Option Nat) (truth : Bool) : Slot → Slot
  | .held t c _ l k => .held t c false l (match test with
      | some i => k.inArm i truth
      | none => k)
  | .unbound => .unbound

/-- `after` is what an arm made of `before`. -/
def Slot.restore (before after : Slot) : Slot := match after with
  | .held t c w l n => .held t c (w || before.isWritten) l n
  | s => s

/-! ### Names of indices in a value -/

def replace (i : Lean.Name) (e : PyExpr) : PyExpr → PyExpr
  | .name n k => if n = i then (match k with | .float => .toFloat e | .string => .string "" | _ => e) else .name n k
  | .neg a => .neg (replace i e a)
  | .invert a => .invert (replace i e a)
  | .not a => .not (replace i e a)
  | .toFloat a => .toFloat (replace i e a)
  | .binary o a b => .binary o (replace i e a) (replace i e b)
  | .compare o a b => .compare o (replace i e a) (replace i e b)
  | .extremum l a b => .extremum l (replace i e a) (replace i e b)
  | a => a

def free (i : Lean.Name) : PyExpr → Bool
  | .name n _ => n ≠ i
  | .neg a | .invert a | .not a | .toFloat a => free i a
  | .binary _ a b | .compare _ a b | .extremum _ a b => free i a && free i b
  | .bool _ | .int _ | .float _ | .string _ => true
  | .index .. => false

def replaceNum (i : Lean.Name) (e : PyExpr) : PyNum → PyNum
  | .bool (.unknown a) => .bool (.unknown (replace i e a))
  | .int (.unknown a) => .int (.unknown (replace i e a))
  | .float (.unknown a) => .float (.unknown (replace i e a))
  | n => n

def freeNum (i : Lean.Name) : PyNum → Bool
  | .bool (.unknown a) | .int (.unknown a) | .float (.unknown a) => free i a
  | _ => true

/-- The index can occur in a Python number or in the source of a converted integer. -/
def Slot.replace (i : Lean.Name) (e : PyExpr) : Slot → Slot
  | .held (.py n) c w l _ => .held (.py (replaceNum i e n)) c w l
  | .held t c w l k => .held t c w l (k.mapExpr (Checked.replace i e))
  | s => s

def Slot.free (i : Lean.Name) : Slot → Bool
  | .held (.py n) _ _ _ _ => freeNum i n
  | .held (.string (.unknown a)) _ _ _ _ => Checked.free i a
  | .held (.tuple parts) _ _ _ k => k.allExpr (Checked.free i) && parts.all fun
      | .tensor _ | .ptr _ => true
      | _ => false
  | .held _ _ _ _ k => k.allExpr (Checked.free i)
  | _ => true

def Slot.folded : Slot → TensorConst
  | .held t _ _ _ k => .ofValue t k.common
  | _ => .runtime

/-! ### States -/

/-- The first entry of a name counts. A name without one is not bound. -/
abbrev St := List (Var × Slot)

def St.get : St → Var → Slot
  | [], _ => .unbound
  | (y, a) :: s, x => if x = y then a else St.get s x

def St.set (s : St) (x : Var) (a : Slot) : St := (x, a) :: s.filter (·.1 ≠ x)

def St.mapSlots (s : St) (f : Slot → Slot) : St := s.map fun p => (p.1, f p.2)

/-! ## Questions, and reads of names -/

/-- `Cases` that also read names. -/
inductive W (α : Type) where
  | ok (a : α)
  | error (r : Reject)
  | ask (c : Condition) (next : Bool → W α)
  | askDType (p : Lean.Name) (next : FloatDType → W α)
  | read (x : Var) (next : Slot → W α)

def W.bind {α β} : W α → (α → W β) → W β
  | .ok a, f => f a
  | .error r, _ => .error r
  | .ask c n, f => .ask c fun b => (n b).bind f
  | .askDType p n, f => .askDType p fun d => (n d).bind f
  | .read x n, f => .read x fun s => (n s).bind f

instance : Monad W := { pure := .ok, bind := W.bind }

def rejected {α} (reason : String) (subject : String := "") : W α := .error { kind := .tritonRejects, subject, reason }
def unsupported {α} (reason : String) (subject : String := "") : W α := .error { kind := .unsupported, subject, reason }

/-- A tree with a result that is no error. -/
def possible {α} : Cases Reject α → Bool
  | .ok _ => true
  | .error _ => false
  | .ask _ _ n => possible (n true) || possible (n false)
  | .askDType _ n => possible (n .real) || possible (n .fp32) || possible (n .fp16) || possible (n .bf16) || possible (n .f8e4) || possible (n .f8e5)

/-- For which types the kernel is read. -/
inductive Mode where
  /-- Those of Triton. -/
  | triton
  /-- Those of the kernel that is lowered. Each named number has its usual type there, and the parts that the DSL
  leaves out are missing. -/
  | lowered

/-- The rule as the lowering takes it (`Cases.family`): a question that has a usual answer is not asked. The other
answer counts only if the usual one gives no result. -/
def usual {α} : Cases Reject α → Cases Reject α
  | .ok a => .ok a
  | .error r => .error r
  | .ask c (.expect b) n =>
      let yes := usual (n b)
      if possible yes then yes else .ask c .both fun b => usual (n b)
  | .ask c .both n => .ask c .both fun b => usual (n b)
  | .askDType p n => .askDType p fun d => usual (n d)

def Mode.cases {α} : Mode → Cases Reject α → Cases Reject α
  | .triton, r => r
  | .lowered, r => usual r

/-- Both answers count, whatever the role of the question is. -/
def ofCases {α} : Cases Reject α → W α
  | .ok a => .ok a
  | .error r => .error r
  | .ask c _ n =>
      if answered c then .ask (asked c) fun b => ofCases (n b)
      else .error { kind := .unsupported, subject := "", reason := "the check does not compute this constant" }
  | .askDType p n => .askDType p fun d => ofCases (n d)

/-- A rule, and whether its result has a limit of the backend. -/
def limited {α} (m : Mode) (r : Rule α) : W (α × Bool) := (fun p => (p.1, p.2.isSome)) <$> ofCases (m.cases (r.run none))

/-- A rule whose result is used. -/
def used {α} (m : Mode) (r : Rule α) : W α := ofCases (m.cases r.used)

variable {R : Type} [Field R] [LinearOrder R]

def W.run {α} (v : Env R) (s : St) : W α → Except Reject α
  | .ok a => .ok a
  | .error r => .error r
  | .ask c n => (n (v.answer c)).run v s
  | .askDType p n => (n (v.dtype p)).run v s
  | .read x n => (n (s.get x)).run v s

/-! ## Programs -/

/-- What Triton knows of the condition of an `if`. -/
inductive Test where
  | known (truth : Bool)
  | runtime
  deriving DecidableEq

inductive P where
  | set (x : Var) (value : W Slot)
  | check (value : W Unit)
  /-- One arm for a known condition, else both. -/
  | branch (test : W Test) (yes no : List P) (repeated : Option Nat := none)
  /-- `for x in tl.static_range(…)`. The constant `indexName (2 * j)` stands for the index, and
  `indexName (2 * j + 1)` for that of the iteration before. -/
  | staticFor (x : Var) (j : Nat) (range : W StaticRange) (body : List P)
  /-- A loop that the program does: `for` with its index and what it holds, or `while`. -/
  | loop (index : Option (Var × W Slot)) (body : List P)

/-! ### Names after an `if` or a loop at run time -/

private def held? : Slot → Option Held
  | .unbound => none
  | .held t c _ _ _ => some { type := t, constexpr := c }

private def assigned? : Slot → Option TTy
  | .held t _ true _ _ => some t
  | _ => none

private def hasLimit : Slot → Bool
  | .held _ _ _ l _ => l
  | _ => false

/-- A rule that asks nothing. -/
def decided {α} (r : Rule α) : Except Reject α := match r.run none with
  | .ok (a, none) => .ok a
  | .ok (_, some e) | .error e => .error e
  | _ => .error { kind := .unsupported, subject := "", reason := "a question where none is expected" }

/-- The first slot is what the name holds before the statement. A name that an arm binds without
an assignment (an index, or a constexpr) ends with it. -/
def joinIf (before a b : Slot) (repeated : Option Nat := none) : Except Reject Slot :=
  -- The new type, if the arm changed the name.
  let changed (s : Slot) : Option TTy := match before, s with
    | _, .held t _ true _ _ => some t
    | .held (.py _) .., _ | .unbound, _ => none
    | .held .., .held (.py n) .. => some (.py n)
    | _, _ => none
  match changed a, changed b with
  | none, none => .ok before
  | first, second => do
      match ← decided (joinBranches "a name" (held? before) first second) with
      | none => return .unbound
      | some h => return .held h.type h.constexpr true (hasLimit a || hasLimit b) (.joinAt repeated a.folded b.folded)

/-- The index of a `static_range` in the body, where the name held a value of the program. -/
private def becomesIndex : Slot → Slot → Bool
  -- Triton compares only values of its own around a loop. A constexpr has its old value after it.
  | .held (.py _) .., _ | .held (.string _) .., _ | .held (.dtype _) .., _ | .held .none .., _ | .unbound, _ => false
  | .held .., .held (.py _) .. => true
  | _, _ => false

/-- A name that the body leaves with a limit may be read in the next iteration. -/
def joinLoop (before after : Slot) : Except Reject Slot :=
  if becomesIndex before after then
    .error { kind := .tritonRejects, subject := "a name", reason := "a loop at run time cannot give it a Python number" }
  else if after.isWritten then do
    if before matches .unbound then return .unbound
    if hasLimit after && !hasLimit before then
      throw { kind := .unsupported, subject := "", reason := "a value without a version in the backend goes around a loop" }
    match ← decided (loopCarried "a name" (held? before) (assigned? after)) with
    | none => return .unbound
    | some h => return .held h.type h.constexpr true (hasLimit before)
  else return before

/-! ### The meaning -/

/-- The index of the loop, as a Python number. -/
def indexExpr (r : StaticRange) (name : Lean.Name) : PyExpr :=
  .name name (if r.start.expr.nonneg && (match r.step with | .known n => decide (0 < n) | _ => false) then .natural else .integer)

def indexSlot (r : StaticRange) (j : Nat) (before : Slot) : Slot :=
  .held (.py (.int (.unknown (indexExpr r (indexName (2 * j)))))) true before.isWritten false

/-- The last index of the loop. -/
def lastIndex (r : StaticRange) : PyExpr := match r.start, r.count, r.step with
  | .known a, .known n, .known d => .int (a + (n - 1) * d)
  | .known 0, n, .known 1 => .binary .sub n.expr (.int 1)
  | a, n, d => .binary .add a.expr (.binary .mul (.binary .sub n.expr (.int 1)) d.expr)

/-- The index of the iteration `k`. -/
def indexAt (v : Env R) (r : StaticRange) (k : Int) : Int := Eval.int v r.start.expr + k * Eval.int v r.step.expr

/-- The constants in the iteration `k`. -/
def Env.iteration (v : Env R) (r : StaticRange) (j : Nat) (k : Int) : Env R :=
  (v.bind (indexName (2 * j)) (indexAt v r k)).bind (indexName (2 * j + 1)) (indexAt v r (k - 1))

def iterate {σ} (step : Nat → σ → Except Reject σ) : Nat → Nat → σ → Except Reject σ
  | 0, _, s => .ok s
  | n + 1, k, s => step k s >>= iterate step n (k + 1)

def keys {α} (s : List (Var × α)) : List Var := s.map (·.1)

/-- Every name of the lists once. -/
def names (xs : List Var) : List Var := xs.foldr (fun x all => if member x all then all else x :: all) []

def joinAll (join : Var → Except Reject Slot) : List Var → Except Reject St
  | [] => .ok []
  | x :: xs => do return (x, ← join x) :: (← joinAll join xs)

/-- The slots of a list are those of the arm `a`, after an `if` before which the names held `s`. -/
def St.restore (s a : St) : St := a.map fun p => (p.1, (s.get p.1).restore p.2)

/-- A name that keeps the index of an iteration beyond the next one. -/
private def reused {α} : Except Reject α :=
  .error { kind := .unsupported, subject := "", reason := "a value of an earlier iteration of tl.static_range" }

/-- After an iteration: the names speak of its index as that of the iteration before. -/
def St.next (s : St) (r : StaticRange) (j : Nat) : Except Reject St :=
  if (keys s).all fun y => (s.get y).free (indexName (2 * j + 1)) then
    .ok (s.mapSlots (.replace (indexName (2 * j)) (indexExpr r (indexName (2 * j + 1)))))
  else reused

mutual
/-- What Triton does with a part of a kernel for these constants. -/
def P.run (v : Env R) : P → St → Except Reject St
  | .set x w, s => do .ok (s.set x (← w.run v s))
  | .check w, s => do
      let _ ← w.run v s
      .ok s
  | .branch t yes no repeated, s => do
      match ← t.run v s with
      | .known true => do .ok (s.restore (← runs v yes (s.mapSlots (.enterArm repeated true))))
      | .known false => do .ok (s.restore (← runs v no (s.mapSlots (.enterArm repeated false))))
      | .runtime => do
          let a ← runs v yes (s.mapSlots (.enterArm repeated true))
          let b ← runs v no (s.mapSlots (.enterArm repeated false))
          joinAll (fun x => joinIf (s.get x) (a.get x) (b.get x) repeated) (names (keys s ++ keys a ++ keys b))
  | .staticFor x j r body, s => do
      let r ← r.run v s
      let s ← iterate (fun k s => do (← runs (v.iteration r j k) body (s.set x (indexSlot r j (s.get x)))).next r j)
        (Eval.int v r.count.expr).toNat 0 s
      .ok (s.mapSlots (.replace (indexName (2 * j + 1)) (lastIndex r)))
  | .loop none body, s => do
      let a ← runs v body (s.mapSlots .clear)
      joinAll (fun x => joinLoop (s.get x) (a.get x)) (names (keys s ++ keys a))
  | .loop (some (i, w)) body, s => do
      let c ← w.run v s
      let a ← runs v body ((s.set i c).mapSlots .clear)
      -- The index is a tensor after the loop too, whatever the body assigns to it. It has no value there.
      .ok ((← joinAll (fun x => if x = i then .ok .unbound else joinLoop (s.get x) (a.get x)) (names (keys s ++ keys a))).set i c)
def runs (v : Env R) : List P → St → Except Reject St
  | [], s => .ok s
  | p :: ps, s => do runs v ps (← p.run v s)
end

end VeriTile.Triton.DSL.Checked
