import VeriTile.Triton.Source
import VeriTile.Meta.Specification
import VeriTile.Triton.Float.ScalarArithmeticLaws

/-! Contextual fp32 rewrites using strict scalar certificates in the fixed model.
The original scalar domains remain explicit, independently of empirical rules.
The domain names the actual expressions at their program point, including
intermediate products and exponentials. Shapes remain symbolic.

These are contextual execution equalities: the two runs return the same state
or both fail. They preserve successful execution, but do not independently
assert that every surrounding instruction is supported by the interpreter. -/

namespace VeriTile.Triton.FP.GuardedRewrite
open Structural Guarded

inductive Operation where
  | add | mul
  deriving DecidableEq

def sameShape : (shape : TileShape) → Broadcast shape shape shape
  | [] => .nil
  | _ :: rest => .consSame (sameShape rest)

@[simp] theorem sameShape_left (shape : TileShape) (i : TileIndex shape) :
    (sameShape shape).leftIndex i = i := by
  induction shape with
  | nil => rfl
  | cons n rest ih => simp [sameShape, ih]

@[simp] theorem sameShape_right (shape : TileShape) (i : TileIndex shape) :
    (sameShape shape).rightIndex i = i := by
  induction shape with
  | nil => rfl
  | cons n rest ih => simp [sameShape, ih]

def expression (op : Operation) (a b : Op .real shape) : Op .real shape :=
  match op with
  | .add => .add .real (sameShape shape) a b
  | .mul => .mul .real (sameShape shape) a b

def assignment (op : Operation) (out : RegName) (a b : Op .real shape) : ComputeStmt :=
  .assign .real shape out (.compute (.alg .fp32 (expression op a b)))

/-- A finite check at a concrete program point. The prefix is part of the
condition, so register overwrites and intermediate expressions are retained. -/
structure Site where
  before : List ComputeStmt
  shape : TileShape
  left : Op .real shape
  right : Op .real shape

/-- Check every value actually evaluated at the rewrite site. A failed prefix
or operand evaluation remains a failed execution on both sides of the rewrite;
it is not used as a premise claiming that the program successfully ran. -/
def Site.Holds {α : Type} [Inhabited α] (site : Site) (M : Algebra α)
    (D : Domain α) (s : State α) : Prop :=
  ∀ t, run M site.before s = some t →
    ∀ a b, Structural.evalOp M (some .fp32) site.left t = some a →
      Structural.evalOp M (some .fp32) site.right t = some b →
        (∀ i, D .finite (a i)) ∧ (∀ i, D .finite (b i))

structure Program where
  kernel : ComputeKernel
  domain : List Site

def Equivalent (R : Spec.Assumptions GuardedFragment) (lhs rhs : Program) : Prop :=
  ∀ (α : Type) [Inhabited α] (M : Algebra α) (D : Domain α), Models R M D →
    ∀ s, (∀ site ∈ lhs.domain, site.Holds M D s) →
      Structural.exec M lhs.kernel s = Structural.exec M rhs.kernel s

instance : Spec.ProgramSyntax Program where
  Statement := GuardedFragment
  theory := Guarded.fp32Theory
  Signature := (List RegionName × List RegionName) × List Site
  signature p := ((p.kernel.inputs, p.kernel.outputs), p.domain)
  body p := [⟨[], p.kernel.surfaceBody, .real, none⟩]
  structural := some (fun _ _ => False)
  numerical := Equivalent
  sameContext := fun lhs rhs => lhs = rhs

private theorem eval_add {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bc : Broadcast a b c)
    (x : Op .real a) (y : Op .real b) (s : State α) :
    Structural.evalOp M p (.add .real bc x y) s =
      ((Structural.evalOp M p x s).bind fun vx =>
        (Structural.evalOp M p y s).bind fun vy =>
          some (bop (M.binary p .real .add) bc vx vy)) := rfl

private theorem eval_mul {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (bc : Broadcast a b c)
    (x : Op .real a) (y : Op .real b) (s : State α) :
    Structural.evalOp M p (.mul .real bc x y) s =
      ((Structural.evalOp M p x s).bind fun vx =>
        (Structural.evalOp M p y s).bind fun vy =>
          some (bop (M.binary p .real .mul) bc vx vy)) := rfl

@[spec_rule] theorem contextual_add_commute {α : Type} [Inhabited α]
    (R : Spec.Assumptions GuardedFragment) (M : Algebra α) (D : Domain α)
    (hM : Models R M D) (s : State α) (before after : List ComputeStmt)
    (out : RegName) (a b : Op .real shape)
    (hd : ({ before := before, shape := shape, left := a, right := b } : Site).Holds M D s) :
    Contextual M s before after (assignment .add out a b) (assignment .add out b a) :=
  add_commute R M D hM s ⟨before, shape, a, b⟩ out after hd

@[spec_rule] theorem contextual_mul_commute {α : Type} [Inhabited α]
    (R : Spec.Assumptions GuardedFragment) (M : Algebra α) (D : Domain α)
    (hM : Models R M D) (s : State α) (before after : List ComputeStmt)
    (out : RegName) (a b : Op .real shape)
    (hd : ({ before := before, shape := shape, left := a, right := b } : Site).Holds M D s) :
    Contextual M s before after (assignment .mul out a b) (assignment .mul out b a) :=
  mul_commute R M D hM s ⟨before, shape, a, b⟩ out after hd

end VeriTile.Triton.FP.GuardedRewrite
