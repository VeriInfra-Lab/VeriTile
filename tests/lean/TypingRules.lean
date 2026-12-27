import Lean.Elab.Command
import VeriTile.Triton.DSL.Types
import tests.lean.TypingRulesData

/-!
# The typing rules against Triton

`TypingRulesData` holds what Triton 3.7.1 answers for every pair of operand
types and every operation. This file asks the rules the same questions, writes
their answers in the same form, and fails on any difference.
-/

open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Triton.DSL.Types

namespace VeriTile.Tests.TypingRules

/-! ## Reading the operands -/

def elements : List Elem :=
  [.int1, .fp8e4nv, .fp8e5, .fp16, .bf16, .fp32, .fp64] ++
  [true, false].flatMap fun signed => [Width.w8, .w16, .w32, .w64].map (.int signed)

def readElem (s : String) : Except String Elem :=
  match elements.find? (·.name == s) with
  | some e => .ok e
  | none => .error s!"unknown element type {s}"

def readBits (s : String) : UInt64 :=
  s.foldl (fun n c => n * 16 + (if c.isDigit then c.toNat - '0'.toNat else c.toNat - 'a'.toNat + 10).toUInt64) 0

/-- The parts of a label at its commas outside parentheses. -/
def parts (s : String) : List String :=
  let (_, done, last) := s.foldl (init := (0, #[], "")) fun (depth, done, last) c =>
    if c == ',' && depth == 0 then (depth, done.push last, "")
    else (if c == '(' then depth + 1 else if c == ')' then depth - 1 else depth, done, last.push c)
  (done.push last).toList

def after (s : String) (n : Nat) : String := String.ofList (s.toList.drop n)

partial def readType (s : String) : Except String TTy := do
  if s == "none" then return .none
  -- The one dtype in the tables is `tl.float32`.
  if s == "dtype" then return .dtype .fp32
  if s.startsWith "bool:" then return .py (.bool (s == "bool:1"))
  if s.startsWith "int:" then
    let some n := (after s 4).toInt? | throw s!"unknown number {s}"
    return .py (.int (.known n))
  if s.startsWith "float:" then return .py (.float (Float.ofBits (readBits (after s 6))))
  if s.startsWith "*" then return .ptr (← readElem (after s 1))
  if s.startsWith "&" then return .blockPtr (← readElem (after s 1))
  if s.startsWith "(" then return .tuple (← (parts ((after s 1).dropEnd 1).toString).mapM readType)
  if s.any (· == ',') then return .tuple (← (parts s).mapM readType)
  return .tensor (← readElem s)

/-! ## Writing the answers as Triton's IR does -/

def irType : Elem → String
  | .fp8e4nv => "f8E4M3FN" | .fp8e5 => "f8E5M2" | .fp16 => "f16" | .bf16 => "bf16"
  | .fp32 => "f32" | .fp64 => "f64"
  | e => s!"i{e.bits}"

def hex (x : UInt64) : String :=
  let digits := String.ofList (Nat.toDigits 16 x.toNat)
  "".pushn '0' (16 - digits.length) ++ digits

partial def showType : TTy → String
  | .tensor e => e.name
  | .ptr e => s!"*{e}"
  | .blockPtr e => s!"&{e}"
  | .py (.bool (some b)) => s!"K bool:{if b then 1 else 0}"
  | .py (.int (.known n)) => s!"K int:{n}"
  | .py (.float (some x)) => s!"K float:{if x.isNaN then "7ff8000000000000" else hex x.toBits}"
  | .py _ => "K unknown"
  | .none => "none"
  | .dtype e => s!"dtype:{e}"
  | .string => "string"
  | .tuple ts => "(" ++ ", ".intercalate (ts.map showType) ++ ")"

/-- An integer extension or truncation; `signed` chooses the extension. -/
def resize (a b : Elem) (signed : Bool) : List String :=
  if a.bits == b.bits then [] else
  [s!"{if b.bits < a.bits then "trunci" else if signed then "extsi" else "extui"} {irType a} {irType b}"]

/-- The operation of one conversion. -/
def step (a b : Elem) : List String :=
  let named (op : String) := [s!"{op} {irType a} {irType b}"]
  if b == .int1 then [if a.isInt then s!"cmpi.ne {irType a}" else s!"cmpf.une {irType a}"]
  else if a.isFp8 || b.isFp8 then
    [s!"fp_to_fp {irType a} {irType b}{if b.bits < a.bits then " rtne" else ""}"]
  else match a.isInt, b.isInt with
    | true, true => resize a b a.isSigned
    | true, false => named (if a.isSigned then "sitofp" else "uitofp")
    | false, true => named (if b.isSigned then "fptosi" else "fptoui")
    | false, false => named (if b.bits < a.bits then "truncf" else "extf")

def steps (a : Elem) : List Elem → List String
  | [] => []
  | b :: rest => step a b ++ steps b rest

def isZero : TTy → Bool
  | .py n => n.compare .eq (.int (.known 0)) == some true
  | _ => false

/-- The conversions of an operand. A number in fp8 is an fp32 constant that is
cut, except for zero. -/
def showUse (t : TTy) (u : Use) : List String :=
  match t, u.constant with
  | .ptr e, _ => match u.route with
    | b :: rest => s!"ptr_to_int *{irType e} {irType b}" :: steps b rest
    | [] => []
  | .tensor e, _ => steps e u.route
  | _, some c => (if c.elem.isFp8 && !isZero t then [s!"truncf f32 {irType c.elem}"] else []) ++ steps c.elem u.route
  | _, none => []

def cell (shown : String) (operations : List String) : String :=
  if operations.isEmpty then shown else s!"{shown} | {";".intercalate operations}"

/-- The operation of an operator, without its type. -/
def operation (op : String) (e : Elementwise) : String :=
  let sign := if e.signed then "s" else "u"
  if e.compute.isInt then match op with
    | "add" => "addi" | "sub" => "subi" | "mul" => "muli"
    | "floordiv" => s!"div{sign}i" | "mod" => s!"rem{sign}i"
    | "and" => "andi" | "or" => "ori" | "xor" => "xori" | "shl" => "shli" | "shr" => s!"shr{sign}i"
    | "eq" | "ne" => s!"cmpi.{op}"
    | "lt" | "le" | "gt" | "ge" => s!"cmpi.{sign}{op}"
    | "minimum" | "min" => s!"min{sign}i" | "maximum" | "max" => s!"max{sign}i"
    | "umulhi" => "mulhiui"
    | _ => op
  else match op with
    | "add" => "addf" | "sub" => "subf" | "mul" => "mulf" | "truediv" | "fdiv" => "divf" | "mod" => "remf"
    | "ne" => "cmpf.une" | "eq" | "lt" | "le" | "gt" | "ge" => s!"cmpf.o{op}"
    | "minimum" | "min" => "minnumf" | "maximum" | "max" => "maxnumf"
    | "div_rn" => "precise_divf"
    | _ => op

/-- `conversions` says whether the table shows them. -/
def showElementwise (op : String) (conversions : Bool) (a b : TTy) (e : Elementwise) : String :=
  let before := if !conversions then [] else
    showUse a e.left ++ showUse b e.right ++
    (if e.common == e.compute then [] else step e.common e.compute ++ step e.common e.compute)
  cell e.result.name (before ++ [s!"{operation op e} {irType e.compute}"])

def showOffset (conversions : Bool) (o : Offset) : String :=
  let negate := if o.negate then [s!"subi {irType o.offset}"] else []
  let extend := if conversions && o.zeroExtend then [s!"extui {irType o.offset} i64"] else []
  cell (showType (.ptr o.pointer)) (negate ++ extend ++ [s!"addptr *{irType o.pointer}"])

def showPlan (op : String) (conversions : Bool) (a b : TTy) : Plan → String
  | .constant n => showType (.py n)
  | .elementwise e => showElementwise op conversions a b e
  | .offset o => showOffset conversions o
  | .pointers (.blockPtr e) => cell s!"&{e}" [s!"{op} *tensor<16x32x{irType e}>"]
  | .pointers t => cell (showType t) [s!"{op} *{match t with | .ptr e => irType e | _ => ""}"]

/-! ## The question of each table -/

def binaryOps : List (String × BinaryOp) :=
  [("add", .add), ("sub", .sub), ("mul", .mul), ("truediv", .truediv), ("floordiv", .floordiv), ("mod", .mod),
   ("pow", .pow), ("and", .and), ("or", .or), ("xor", .xor), ("shl", .shl), ("shr", .shr)]

def compareOps : List (String × CompareOp) :=
  [("lt", .lt), ("le", .le), ("gt", .gt), ("ge", .ge), ("eq", .eq), ("ne", .ne)]

def atomicOps : List (String × AtomicOp) :=
  [("atomic_add", .add), ("atomic_max", .max), ("atomic_min", .min), ("atomic_and", .and), ("atomic_or", .or),
   ("atomic_xor", .xor), ("atomic_xchg", .xchg)]

def mathFunctions : List MathFunction :=
  [.exp, .exp2, .log, .log2, .sin, .cos, .sqrt, .rsqrt, .erf, .floor, .ceil, .sqrtRn]

def fixed (n : Int) : TTy := .py (.int (.known n))

def showRange (r : Range) : String :=
  let extend (b : Bound) := resize b.own r.index r.index.isSigned
  let ends := if r.descending then extend r.stop ++ extend r.start else extend r.start ++ extend r.stop
  let index := irType r.index
  cell r.index.name (ends ++ extend r.step ++ [s!"for {index}"] ++
    if r.descending then [s!"subi {index}", s!"addi {index}"] else [])

def showLoad (pointer other : TTy) (l : Load) : String :=
  let value := (l.other.map (showUse other)).getD []
  match pointer with
  | .blockPtr _ => cell l.result.name [s!"load *tensor<16x32x{irType l.memory}>"]
  | _ =>
      let asByte := if l.result == .int1 then ["bitcast *i1 *i8"] else []
      let asBool := if l.result == .int1 then ["cmpi.ne i8"] else []
      cell l.result.name (asByte ++ value ++ [s!"load *{irType l.memory}"] ++ asBool)

def showStore (pointer value : TTy) (s : Store) : String :=
  let asByte := if pointer matches .ptr .int1 then ["bitcast *i1 *i8"] else []
  let target := if pointer matches .blockPtr _ then s!"*tensor<16x32x{irType s.memory}>" else s!"*{irType s.memory}"
  cell "void" (asByte ++ showUse value s.value ++ [s!"store {target}"])

def runtimeCondition (t : TTy) : Rule (Option Bool × List String) := do
  match ← condition t with
  | .constant value => return (value, [])
  | .runtime use => return (none, showUse t use)

def showHeld (name : Option Held) : Rule String :=
  match name with
  | some ⟨.none, true⟩ => .ok "K none"
  | some held => .ok (showType held.type)
  | none => .error ⟨.tritonRejects, "`v`", "it has no value"⟩

/-- An operand of the tables about names; `unset` is no assignment. A number
becomes a tensor. -/
def readAssigned (s : String) : Except String (Option TTy) := do
  if s == "unset" then return none
  match assigned (← readType s) with
  | .ok t => return some t
  | .error r => throw r.message

def readBefore (s : String) : Except String (Option Held) := do
  if s == "constexpr:5" then return some { type := fixed 5 }
  if s == "constexpr:none" then return some { type := .none, constexpr := true }
  return (← readAssigned s).map ({ type := · })

def reductions : List (String × Reduction) :=
  [("sum", .sum), ("max", .max), ("min", .min), ("max_indices", .maxWithIndices), ("min_indices", .minWithIndices),
   ("argmax", .argmax), ("argmin", .argmin), ("cumsum", .cumsum), ("cumprod", .cumprod), ("xor_sum", .xorSum),
   ("reduce_or", .reduceOr), ("softmax", .softmax), ("sort", .sort), ("topk", .topk), ("topk_all", .topk),
   ("histogram", .histogram)]

/-- The outer error is a mistake in the table or in this file. -/
def answer (table row column : String) : Except String (Rule String) := do
  if let some op := binaryOps.lookup table then
    let (a, b) := (← readType row, ← readType column)
    return (binary op a b).map (showPlan table (table ∈ ["mul", "truediv"]) a b)
  if let some op := compareOps.lookup table then
    let (a, b) := (← readType row, ← readType column)
    return (Types.compare op a b).map (showPlan table (table == "lt") a b)
  if let some op := atomicOps.lookup table then
    let (value, elem) := (← readType row, ← readElem column)
    return (atomic op (.ptr elem) value).map fun (e, use) => cell e.name (showUse value use)
  match table with
  | "minimum" | "maximum" =>
      let (a, b) := (← readType row, ← readType column)
      return (extremum (table == "maximum") a b).map (showElementwise table false a b)
  | "min" | "max" =>
      let (a, b) := (← readType row, ← readType column)
      return (pythonExtremum (table == "max") a b).map (showPlan table false a b)
  | "fdiv" | "div_rn" | "umulhi" =>
      let (a, b) := (← readType row, ← readType column)
      let rule := if table == "fdiv" then fdiv else if table == "div_rn" then divRn else umulhi
      return (rule a b).map (showElementwise table false a b)
  | "where" =>
      let (a, b) := (← readType row, ← readType column)
      return (where_ (.tensor .int1) a b).map (showPlan "select" true a b ·.2)
  | "ifexp" =>
      let (a, b) := (← readType row, ← readType column)
      return (conditionalArms a b).map (showType ·.1)
  | "cdiv" => return (cdiv (← readType row) (← readType column)).map (showType ·.quotient.type)
  | "bool_and" | "bool_or" =>
      let isAnd := table == "bool_and"
      let operands := [← readType row, ← readType column]
      return (boolOp isAnd operands).map fun
        -- An operand of these tables is a `constexpr`.
        | .operand n => if operands[n]? matches some .none then "K none" else showType (operands.getD n .string)
        | .combine ns => cell "int1" ((ns.flatMap fun n => match operands.getD n .string with
              | .ptr e => showUse (.ptr e) { route := [.int64, .int1] }
              | _ => []) ++ [if isAnd then "andi i1" else "ori i1"])
        | .byTruth .. => "unknown"
  | "offset" =>
      let (p, k) := (TTy.ptr .fp32, ← readType row)
      let plan ← match column with
        | "p+k" => pure (binary .add p k) | "k+p" => pure (binary .add k p)
        | "p-k" => pure (binary .sub p k) | "k-p" => pure (binary .sub k p)
        | _ => throw s!"unknown column {column}"
      return plan.map (showPlan "" true p k)
  | "clamp" | "fma" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      let (x, a, b) := (← readType row, ← readType a, ← readType b)
      let rule := if table == "clamp" then clamp x a b else fma x a b
      return rule.map fun t => cell t.compute.name [s!"{if table == "clamp" then "clampf" else "fma"} {irType t.compute}"]
  | "neg" | "pos" | "invert" =>
      let x ← readType row
      let rule := if table == "neg" then neg x else if table == "pos" then pos x else invert x
      return rule.map fun
        | .tensor e => cell e.name
            [s!"{if table == "invert" then "xori" else if e.isInt then "subi" else "subf"} {irType e}"]
        | t => showType t
  | "not" =>
      let x ← readType row
      return (not_ x).map fun
        | .elementwise e => cell "int1" (showUse x e.left ++ ["xori i1"])
        | plan => showType plan.type
  | "abs" =>
      return (Types.abs (← readType row)).map fun e =>
        cell e.name (if e.isFloat then [s!"absf {irType e}"] else if e.isSigned then [s!"absi {irType e}"] else [])
  | "assign" => return (assigned (← readType row)).map showType
  | "to_tensor" => return (toTensorCall (← readType row)).map showType
  | "if_condition" => return (runtimeCondition (← readType row)).map fun
      | (some value, _) => if value then "int32" else "fp32"
      | (none, test) => cell "int32" test
  | "ifexp_condition" => return (runtimeCondition (← readType row)).map fun
      | (some value, _) => if value then "K int:1" else "K int:2"
      | (none, test) => cell "int32" test
  | "while_condition" => return (whileCondition (← readType row)).map fun _ => "K int:1"
  | "where_condition" =>
      let c ← readType row
      return (where_ c (.tensor .int32) (.tensor .int32)).map fun (use, _) => cell "int32" (showUse c use ++ ["select i32"])
  | "math" =>
      let some f := mathFunctions.find? (·.name == column) | throw s!"unknown column {column}"
      return (math f (← readType row)).map fun e =>
        cell e.name [s!"{if column == "sqrt_rn" then "precise_sqrt" else column} {irType e}"]
  | "libdevice" =>
      let x ← readType row
      return (libdevice column x).map fun e =>
        let own := match ownType x with | .ok (own, _) => irType own | .error _ => ""
        -- A predicate returns int32, which `!= 0` makes int1.
        cell e.name (s!"extern_elementwise {own}" :: if e == .int1 then ["cmpi.ne i32"] else [])
  | "libdevice_pow" =>
      return (libdevicePow (← readType row) (← readType column)).map fun e =>
        cell e.name [s!"extern_elementwise {irType e}"]
  | "sigmoid" => return (sigmoid (← readType row)).map Elem.name
  | "cast" | "cast_rtz" | "cast_rtne" | "to" =>
      let (x, target) := (← readType row, ← readElem column)
      let rule := match table with
        | "to" => castMethod x target
        | "cast_rtz" => cast x target (some .towardZero)
        | "cast_rtne" => cast x target (some .nearestEven)
        | _ => cast x target
      return rule.map fun c =>
        cell target.name (if c.towardZero then [s!"fp_to_fp f32 {irType target} rtz"] else showUse x c.use)
  | "bitcast" =>
      let (x, target) := (← readType row, ← readElem column)
      return (bitcast x target).map fun
        | .convert use => cell target.name (showUse x use)
        | .reinterpret constant =>
            let own := match constant, x with
              | some c, _ => c.elem
              | _, .tensor e => e
              | _, _ => target
            cell target.name (if irType own == irType target then [] else [s!"bitcast {irType own} {irType target}"])
  | "full" =>
      let (x, target) := (← readType row, ← readElem column)
      return (full x target).map fun use => cell target.name (showUse x use)
  | "load" => let p ← readType row; return (load p).map (showLoad p .none)
  | "load_other" =>
      let (x, p) := (← readType row, TTy.ptr (← readElem column))
      return (load p (.py (.bool true)) x).map (showLoad p x)
  | "load_mask" => return (load (.ptr .fp32) (← readType row) (.py (.float (some 0.0)))).map (showLoad (.ptr .fp32) .none)
  | "store" | "store_block" =>
      let (x, e) := (← readType row, ← readElem column)
      let p := if table == "store" then TTy.ptr e else .blockPtr e
      return (store p x).map (showStore p x)
  | "store_mask" =>
      let one : TTy := .py (.float (some 1.0))
      return (store (.ptr .fp32) one (← readType row)).map (showStore (.ptr .fp32) one)
  | "store_atomic_mask" =>
      return (atomic .add (.ptr .fp32) (.py (.float (some 1.0))) (← readType row)).map fun (e, _) =>
        cell e.name [s!"atomic_rmw.fadd *{irType e}"]
  | "atomic_cas" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      let e ← readElem row
      return (atomicCas (.ptr e) (← readType a) (← readType (if b == "same" then a else b))).map fun (result, _) =>
        cell result.name [s!"atomic_cas *{irType e}"]
  | "block_index" =>
      let x ← readType row
      return (if column ∈ ["shape", "stride"] then blockExtent x else blockOffset x).map fun use => cell "&fp32" (showUse x use)
  | "block_base" => return (blockBase (← readType row)).map fun e => showType (.blockPtr e)
  | "descriptor_index" =>
      let x ← readType row
      return (if column == "offset" then blockOffset x else descriptorExtent (column == "stride") x).map fun use =>
        cell "fp32" (showUse x use)
  | "descriptor_load" => return (descriptorLoad (← readElem row)).map Elem.name
  | "descriptor_store" =>
      let (value, memory) := (← readElem row, ← readElem column)
      return (descriptorStore memory value).map fun use => cell "void" (showUse (.tensor value) use)
  | "descriptor_atomic_add" => return (descriptorAtomicAdd (← readElem column) (← readElem row)).map fun _ => "void"
  | "reduce" =>
      let e ← readElem row
      match column with
      | "gather_index" => return (gatherIndex e).map fun _ => "fp32 | gather f32"
      -- Movements of elements keep the type.
      | "flip" | "zeros_like" | "trans" => return .ok e.name
      -- The position that comes with the value.
      | "max_index" => return (reduce .maxWithIndices e).map fun _ => "int32"
      | _ =>
        let some kind := reductions.lookup column | throw s!"unknown column {column}"
        return (reduce kind e none (column == "topk")).map fun r =>
          cell r.result.name (if kind == .histogram then [s!"histogram {irType e}"] else [])
  | "sum_dtype" | "cumsum_dtype" =>
      let (e, target) := (← readElem row, ← readElem column)
      return (reduce (if table == "sum_dtype" then .sum else .cumsum) e (some target)).map (·.result.name)
  | "dot" =>
      let [b, target, acc] := parts column | throw s!"unknown column {column}"
      let a ← readElem row
      let b ← if b == "same" then pure a else readElem b
      let target ← if target == "default" then pure .fp32 else readElem target
      let acc ← if acc == "" then pure none else some <$> readElem acc
      return (dot a b target acc).map fun e => cell e.name [s!"dot {irType a}"]
  | "cat" | "join" =>
      let (a, b) := (← readElem row, ← readElem column)
      return (joinBlocks table (.tensor a) (.tensor b)).map fun e => cell e.name [s!"{table} {irType e}"]
  | "arange" => return (arange (← readType row) (← readType column)).map fun _ => "int32"
  | "range" => return (range (← readType row) (← readType column)).map showRange
  | "range_step" => return (range (← readType row) (fixed 10) (← readType column)).map showRange
  | "static_range" => return (staticRange [← readType row, ← readType column]).map fun _ => "K int:1"
  | "branch" =>
      let [a, b] := parts column | throw s!"unknown column {column}"
      -- Only the pointer parameters are one value in both arms.
      let identical := a == b && a.startsWith "*"
      return (joinBranches "v" (← readBefore row) (← readAssigned a) (← readAssigned b) identical) >>= showHeld
  | "loop_for" | "loop_while" =>
      return (loopCarried "v" (← readBefore row) (← readAssigned column)) >>= showHeld
  | _ => throw "there is no rule for this table"

/-! ## The comparison -/

structure Table where
  name : String
  columns : Array String := #[]
  codes : Std.HashMap String String := {}
  width : Nat := 1
  rows : Array (String × Array String) := #[]

def splitCodes (width : Nat) (s : String) : Array String := Id.run do
  let mut out := #[]
  let mut rest := s.toList
  while !rest.isEmpty do
    out := out.push (String.ofList (rest.take width))
    rest := rest.drop width
  return out

def readTables (text : String) : Array Table := Id.run do
  let mut tables := #[]
  for line in text.splitOn "\n" do
    let body := after line 2
    if line.startsWith "# " then tables := tables.push { name := body }
    else if line.isEmpty then continue
    else
      let some t := tables.back? | continue
      let t := if line.startsWith "| " then { t with columns := (body.splitOn " ").toArray }
        else if line.startsWith "= " then
          let code := (body.takeWhile (· != ' ')).toString
          { t with width := code.length, codes := t.codes.insert code (after body (code.length + 1)) }
        else
          let label := (body.takeWhile (· != ' ')).toString
          { t with rows := t.rows.push (label, splitCodes t.width (after body (label.length + 1))) }
      tables := tables.pop.push t
  return tables

/-- Every error names what the operands are. -/
def namesOperands (table row column : String) (r : Reject) : Bool :=
  let named (label : String) := match readType label with
    | .ok t => (r.message.splitOn t.describe).length > 1
    | .error _ => true
  if ((binaryOps.lookup table).isSome || (compareOps.lookup table).isSome ||
      table ∈ ["where", "minimum", "maximum", "min", "max", "cdiv", "fdiv", "ifexp", "static_range"]) then named row && named column
  -- The tables about names show them only if they had a value before.
  else named row || table ∈ ["branch", "loop_for", "loop_while"] || (table, row) == ("load_mask", "none")

def compareTables (text : String) : Except String (Nat × Array String) := do
  let mut count := 0
  let mut differences := #[]
  for t in readTables text do
    for (row, codes) in t.rows do
      unless codes.size == t.columns.size do
        throw s!"{t.name} {row}: {codes.size} cells for {t.columns.size} columns"
      for (column, code) in t.columns.zip codes do
        if code.startsWith "~" then continue
        let expected := if code.startsWith "-" then none else t.codes[code]?
        if expected.isNone && !code.startsWith "-" then throw s!"{t.name}: no text for {code}"
        count := count + 1
        let place := s!"{t.name} {row} {column}"
        match answer t.name row column with
        | .error e => throw s!"{place}: {e}"
        | .ok (.ok found) =>
            unless expected == some found do
              differences := differences.push s!"{place}: Triton {expected.getD "rejects"}, the rule {found}"
        | .ok (.error r) =>
            if let some expected := expected then
              differences := differences.push s!"{place}: Triton {expected}, the rule: {r.message}"
            else unless namesOperands t.name row column r do
              differences := differences.push s!"{place}: the error does not name the operands: {r.message}"
  return (count, differences)

run_cmd do
  match compareTables typingTables with
  | .error e => throwError e
  | .ok (count, differences) =>
      if count < 70000 then throwError "only {count} cells were compared"
      unless differences.isEmpty do
        throwError "{differences.size} differences:\n{"\n".intercalate (differences.toList.take 40)}"

/-! ## Named constants, dtype parameters and messages

Triton knows the value of every constant; these rules are the DSL's own. -/

def natural : TTy := .py (.int .natural)
def integer : TTy := .py (.int .integer)
def real : TTy := .py (.float none)

def constants : Rule Plan → List Constant
  | .ok (.elementwise e) => e.left.constant.toList ++ e.right.constant.toList
  | .ok (.offset o) => o.use.constant.toList
  | _ => []

-- A named integer beside a tensor must fit the type that Triton gives it.
#guard constants (binary .add (.tensor .int8) integer) == [⟨.int8, [.inRange (-128) 127]⟩]
#guard constants (binary .add (.tensor .int8) natural) == [⟨.int8, [.inRange 0 127]⟩]
#guard constants (binary .add (.tensor .uint32) integer) == [⟨.uint32, [.inRange 0 (2 ^ 32 - 1)]⟩]
#guard constants (binary .mul (.tensor .fp16) integer) == [⟨.fp16, [.inRange (-2 ^ 63) (2 ^ 64 - 1)]⟩]
-- Where it brings its own type, that type is int32.
#guard constants (Types.compare .lt (.tensor .int8) integer) == [⟨.int32, [.inRange (-2 ^ 31) (2 ^ 31 - 1)]⟩]
#guard constants (binary .add (.ptr .fp32) natural) == [⟨.int32, [.inRange 0 (2 ^ 31 - 1)]⟩]
#guard constants (binary .add (.tensor .int1) natural) == [⟨.int32, [.inRange 0 (2 ^ 31 - 1)]⟩]
-- A named float keeps the type of a float tensor and is fp32 elsewhere.
#guard constants (binary .add (.tensor .bf16) real) == [⟨.bf16, []⟩]
#guard constants (binary .mul (.tensor .int32) real) == [⟨.fp32, [.normalFloat32]⟩]

-- Python computes on named constants too; a known zero divisor is still an error.
#guard (binary .floordiv natural (fixed 4)).map (showPlan "" false natural natural) matches .ok "K unknown"
#guard (binary .floordiv natural (fixed 0)) matches .error _
#guard (range (fixed 0) (fixed 8) natural) matches .ok _
#guard (range (fixed 0) (fixed 8) integer) matches .error ⟨.unsupported, _, _⟩

-- Decimal literals round to the nearest double.
#guard (PyFloat.ofDecimal 1 (-1)).toBits == 0x3FB999999999999A
#guard (PyFloat.ofDecimal 5 (-324)).toBits == 1
#guard (PyFloat.ofDecimal 9007199254740993 0).toBits == 0x4340000000000000
#guard (PyFloat.ofDecimal 1 309).isInf

-- The truth of a named constant decides which operand an `and` gives.
#guard (boolOp true [.py (.bool none), .tensor .int1, .tensor .int1]) matches
  .ok (.byTruth 0 (.combine [1, 2]) (.operand 0))

/-- The type of `x + 0.5` for a tensor of a dtype parameter `E`, and of `x / 2`. -/
def familyResults (e : FloatDType) : Except String (String × String) := do
  let run (op : BinaryOp) (b : TTy) := match Family.lift (fun e => binary op (.tensor e) b) (.ofParameter `E) with
    | .ok (f : Family Plan) => showType (f.eval fun _ => e).type
    | .error r => r.message
  return (run .mul (.py (.float (some 1.0))), run .truediv (.py (.int (.known 2))))

#guard familyResults .bf16 matches .ok ("bf16",
  "Triton rejects `/` between fp8e4nv and the Python integer 2 for E = fp8e4nv: \
the backend has no arithmetic on fp8e4nv; cast to a wider type")
#guard familyResults .f8e5 matches .ok ("fp8e5", _)

-- Two parameters of one name have one value.
#guard (Family.lift₂ (fun a b => store (.ptr a) (.tensor b)) (.ofParameter `E) (.ofParameter `E)) matches .ok _
#guard (Family.lift₂ (fun a b => store (.ptr a) (.tensor b)) (.ofParameter `E) (.ofParameter `F)) matches .error _

def message {α} : Rule α → String
  | .ok _ => ""
  | .error r => r.message

#guard message (binary .add (.tensor .uint32) (fixed (-1))) ==
  "Triton rejects `+` between uint32 and the Python integer -1: a negative number cannot become uint32; cast one of them"
#guard message (binary .floordiv (.tensor .int32) (.tensor .uint32)) ==
  "Triton rejects `//` between int32 and uint32: int32 and uint32 differ in signedness; cast one of them"
#guard message (store (.blockPtr .fp16) (.tensor .fp32)) ==
  "Triton rejects tl.store of fp32 to a block pointer to fp16: the value is fp32 and memory holds fp16; cast the value"
#guard message (joinBranches "v" (some { type := .tensor .int32 }) (some (.tensor .fp32)) none) ==
  "Triton rejects the values of `v` after this `if`: it was int32 before and becomes fp32"
#guard message (range (fixed 0) (fixed 8) integer) ==
  "range from the Python integer 0 to the Python integer 8 with step a Python integer is not supported: \
the sign of the step must be known"

end VeriTile.Tests.TypingRules
