import VeriTile.Triton.Checked.Form
import Lean.ToExpr

/-! The data of a kernel and its formula as Lean terms. -/

open Lean

namespace VeriTile.Triton.DSL.Checked
open Types

deriving instance ToExpr for ConstantKind
deriving instance ToExpr for BinaryOp
deriving instance ToExpr for CompareOp
deriving instance ToExpr for PyExpr
deriving instance ToExpr for PyValue
deriving instance ToExpr for FloatDType
deriving instance ToExpr for Width
deriving instance ToExpr for Elem
deriving instance ToExpr for MathFunction
deriving instance ToExpr for Reduction
deriving instance ToExpr for AtomicOp
deriving instance ToExpr for Op
deriving instance ToExpr for Condition
deriving instance ToExpr for StaticRange
deriving instance ToExpr for Form

private def floatBits : PyValue Float → PyExpr
  | .known x => .float x.toBits
  | .unknown e => e

private def numExpr : PyNum → Expr
  | .bool b => mkApp (mkConst ``PyNum.bool) (toExpr b)
  | .int n => mkApp (mkConst ``PyNum.int) (toExpr n)
  | .float x => mkApp (mkConst ``PyNum.float) (mkApp2 (mkConst ``PyValue.unknown) (mkConst ``Float) (toExpr (floatBits x)))

private def listExpr (type : Name) (xs : List Expr) : Expr :=
  xs.foldr (fun x all => mkApp3 (mkConst ``List.cons [.zero]) (mkConst type) x all) (mkApp (mkConst ``List.nil [.zero]) (mkConst type))

private partial def typeExpr : TTy → Expr
  | .tensor e => mkApp (mkConst ``TTy.tensor) (toExpr e)
  | .ptr e => mkApp (mkConst ``TTy.ptr) (toExpr e)
  | .blockPtr e => mkApp (mkConst ``TTy.blockPtr) (toExpr e)
  | .descriptor e => mkApp (mkConst ``TTy.descriptor) (toExpr e)
  | .dtype e => mkApp (mkConst ``TTy.dtype) (toExpr e)
  | .py n => mkApp (mkConst ``TTy.py) (numExpr n)
  | .none => mkConst ``TTy.none
  | .string s => mkApp (mkConst ``TTy.string) (toExpr s)
  | .tuple ts => mkApp (mkConst ``TTy.tuple) (listExpr ``TTy (ts.map typeExpr))

private partial def exprExpr : KExpr → Expr
  | .value t => mkApp (mkConst ``KExpr.value) (typeExpr t)
  | .name x => mkApp (mkConst ``KExpr.name) (toExpr x)
  | .op o args => mkApp2 (mkConst ``KExpr.op) (toExpr o) (listExpr ``KExpr (args.map exprExpr))
  | .boolOp b args => mkApp2 (mkConst ``KExpr.boolOp) (toExpr b) (listExpr ``KExpr (args.map exprExpr))
  | .conditional c a b => mkApp3 (mkConst ``KExpr.conditional) (exprExpr c) (exprExpr a) (exprExpr b)

private partial def stmtExpr : KStmt → Expr
  | .assign x e => mkApp2 (mkConst ``KStmt.assign) (toExpr x) (exprExpr e)
  | .assignTuple w xs e => mkApp3 (mkConst ``KStmt.assignTuple) (toExpr w) (toExpr xs) (exprExpr e)
  | .constexpr x e => mkApp2 (mkConst ``KStmt.constexpr) (toExpr x) (exprExpr e)
  | .index x e => mkApp2 (mkConst ``KStmt.index) (toExpr x) (exprExpr e)
  | .eval e => mkApp (mkConst ``KStmt.eval) (exprExpr e)
  | .store p x m => mkApp3 (mkConst ``KStmt.store) (exprExpr p) (exprExpr x) (exprExpr m)
  | .staticAssert e => mkApp (mkConst ``KStmt.staticAssert) (exprExpr e)
  | .branch t yes no repeated => mkApp4 (mkConst ``KStmt.branch) (exprExpr t) (body yes) (body no) (toExpr repeated)
  | .while_ t b => mkApp2 (mkConst ``KStmt.while_) (exprExpr t) (body b)
  | .forRange x a b c s => mkApp5 (mkConst ``KStmt.forRange) (toExpr x) (exprExpr a) (exprExpr b) (exprExpr c) (body s)
  | .staticFor x j a b c s => mkApp6 (mkConst ``KStmt.staticFor) (toExpr x) (toExpr j) (exprExpr a) (exprExpr b) (exprExpr c) (body s)
  | .leftOut b => mkApp (mkConst ``KStmt.leftOut) (body b)
  | .ret => mkConst ``KStmt.ret
where body (ss : List KStmt) : Expr := listExpr ``KStmt (ss.map stmtExpr)

/-- The kernel as a term. -/
def Kernel.toExpr (k : Kernel) : Expr :=
  let start := k.start.map fun (x, s) =>
    let s := match s with
      | .value t => mkApp (mkConst ``Start.value) (typeExpr t)
      | .dtype p => mkApp (mkConst ``Start.dtype) (Lean.toExpr p)
      | .ptr p => mkApp (mkConst ``Start.ptr) (Lean.toExpr p)
    mkApp4 (mkConst ``Prod.mk [.zero, .zero]) (mkConst ``Var) (mkConst ``Start) (Lean.toExpr x) s
  let pair := mkApp2 (mkConst ``Prod [.zero, .zero]) (mkConst ``Var) (mkConst ``Start)
  let start := start.foldr (fun x all => mkApp3 (mkConst ``List.cons [.zero]) pair x all) (mkApp (mkConst ``List.nil [.zero]) pair)
  mkApp4 (mkConst ``Kernel.mk) (Lean.toExpr k.names) (Lean.toExpr k.constants) start (listExpr ``KStmt (k.body.map stmtExpr))

end VeriTile.Triton.DSL.Checked
