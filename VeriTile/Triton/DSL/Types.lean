import VeriTile.Triton.Core.Types
import VeriTile.Triton.DSL.PythonNumber
import Lean.Data.Name

/-
The types of Triton 3.7.1 and its typing rules, as pure functions.

Each rule names the Triton source that it follows: `S` is `language/semantic.py`,
`C` is `language/core.py`, `M` is `language/math.py`, `L` is
`language/standard.py` and `G` is `compiler/code_generator.py`. The backend is
every pass after the frontend when Triton compiles for an sm90 GPU.
`tests/lean/TypingRules.lean` compares every rule with Triton itself.

Where Triton may skip an operand, the rule takes a function that types an
operand, and calls it only where Triton looks.

Shapes are not part of these rules.
-/

namespace VeriTile.Triton.DSL.Types

/-! ## Types -/

inductive Width where
  | w8 | w16 | w32 | w64
  deriving DecidableEq, Repr

def Width.bits : Width → Nat
  | .w8 => 8 | .w16 => 16 | .w32 => 32 | .w64 => 64

/-- The type of a tensor element. -/
inductive Elem where
  | int1
  | int (signed : Bool) (width : Width)
  | fp8e4nv | fp8e5 | fp16 | bf16 | fp32 | fp64
  deriving DecidableEq, Repr

namespace Elem

abbrev int32 : Elem := .int true .w32
abbrev int64 : Elem := .int true .w64
abbrev int8 : Elem := .int true .w8
abbrev uint32 : Elem := .int false .w32
abbrev uint64 : Elem := .int false .w64

/-- The name that Triton prints (C 615). -/
def name : Elem → String
  | .int1 => "int1"
  | .int signed width => (if signed then "int" else "uint") ++ toString width.bits
  | .fp8e4nv => "fp8e4nv" | .fp8e5 => "fp8e5" | .fp16 => "fp16" | .bf16 => "bf16"
  | .fp32 => "fp32" | .fp64 => "fp64"

instance : ToString Elem := ⟨name⟩

def bits : Elem → Nat
  | .int1 => 1
  | .int _ width => width.bits
  | .fp8e4nv | .fp8e5 => 8
  | .fp16 | .bf16 => 16
  | .fp32 => 32
  | .fp64 => 64

def isInt : Elem → Bool
  | .int1 | .int .. => true
  | _ => false

def isFloat (e : Elem) : Bool := !e.isInt

/-- int1 counts as unsigned (C 405-410). -/
def isSigned : Elem → Bool
  | .int signed _ => signed
  | _ => false

def isFp8 : Elem → Bool
  | .fp8e4nv | .fp8e5 => true
  | _ => false

def isFp16OrBf16 : Elem → Bool
  | .fp16 | .bf16 => true
  | _ => false

/-- bool, integer, float: the order in which a Python number may adapt (C 394-397, 517-525). -/
def kind : Elem → Nat
  | .int1 => 0
  | .int .. => 1
  | _ => 2

/-- The numbers of an integer type; Triton allows 0 and 1 in int1. -/
def range : Elem → Option (Int × Int)
  | .int1 => some (0, 1)
  | .int true width => some (-2 ^ (width.bits - 1), 2 ^ (width.bits - 1) - 1)
  | .int false width => some (0, 2 ^ width.bits - 1)
  | _ => none

/-- The compiled program has one type for int32 and uint32. -/
def sameBits (a b : Elem) : Bool := a == b || (a.isInt && b.isInt && a.bits == b.bits)

/-- The element type of a dtype parameter's value. The library writes fp64 as `real`. -/
def ofFloatDType : FloatDType → Elem
  | .real => .fp64 | .fp32 => .fp32 | .fp16 => .fp16 | .bf16 => .bf16
  | .f8e4 => .fp8e4nv | .f8e5 => .fp8e5

end Elem

/-- What Triton holds for an expression or a name. -/
inductive TTy where
  | tensor (elem : Elem)
  | ptr (elem : Elem)
  | blockPtr (elem : Elem)
  /-- A `constexpr` number, which has no element type yet. -/
  | py (number : PyNum)
  | none
  | dtype (elem : Elem)
  | string (value : PyValue String)
  | tuple (parts : List TTy)
  deriving Repr

/-- The type as an error message shows it. -/
def TTy.describe : TTy → String
  | .tensor e => e.name
  | .ptr e => s!"a pointer to {e}"
  | .blockPtr e => s!"a block pointer to {e}"
  | .py n => n.describe
  | .none => "None"
  | .dtype e => s!"the dtype {e}"
  | .string (.known text) => s!"the Python string {text.quote}"
  | .string (.unknown names) => s!"a Python string that depends on {names.describe}"
  | .tuple parts => "(" ++ ", ".intercalate (parts.attach.map fun ⟨t, _⟩ => t.describe) ++ ")"

instance : ToString TTy := ⟨TTy.describe⟩

/-! ## Errors -/

inductive RejectKind where
  /-- Triton does not compile the kernel. -/
  | tritonRejects
  /-- Triton compiles the kernel only where its optimizer removes the operation,
  for example because the result is not used. The DSL does not follow the
  optimizer and rejects every such kernel. -/
  | rejectedUnlessRemoved
  /-- A limit of the DSL: Triton may compile the kernel. -/
  | unsupported
  deriving DecidableEq, Repr

structure Reject where
  kind : RejectKind
  /-- The operation with the types of its operands. -/
  subject : String
  reason : String
  deriving Repr

def Reject.message (r : Reject) : String :=
  match r.kind with
  | .tritonRejects => s!"Triton rejects {r.subject}: {r.reason}"
  | .rejectedUnlessRemoved => s!"{r.subject} is not supported: {r.reason}. \
Triton compiles this only where its optimizer removes the operation"
  | .unsupported => s!"{r.subject} is not supported: {r.reason}"

abbrev Rule := Except Reject

private def reject {α} (reason : String) : Rule α := .error ⟨.tritonRejects, "", reason⟩

/-- A rule at work. A later pass of Triton runs only if the frontend accepts the
whole operation, so the reason why it fails waits in the state. -/
abbrev Check := StateT (Option String) Rule

private def backendRejects (reason : String) : Check Unit := modify (·.or (some reason))

private def unsupported {α} (reason : String) : Rule α := .error ⟨.unsupported, "", reason⟩

/-- The result of a rule. An error names the operation. -/
private def within {α} (subject : String) (check : Check α) : Rule α :=
  match check.run none with
  | .error r => .error (if r.subject.isEmpty then { r with subject } else r)
  | .ok (_, some reason) => .error ⟨.rejectedUnlessRemoved, subject, reason⟩
  | .ok (x, none) => .ok x

private def between {α} (operation : String) (a b : TTy) : Check α → Rule α :=
  within s!"{operation} between {a} and {b}"

private def ofPython {α} : Except PyError α → Rule α
  | .ok x => .ok x
  | .error (.raises reason) => reject reason
  | .error (.unsupported reason) => unsupported reason

/-! ## Constants -/

/-- What must hold of a named constant whose value is not known, so that Triton
gives it the type that the rule chose. -/
inductive Assumption where
  | inRange (low high : Int)
  /-- Zero, infinite, nan, or of a size that fp32 holds as a normal number. -/
  | normalFloat32
  deriving DecidableEq, Repr

/-- The type in which a Python number is written. -/
structure Constant where
  elem : Elem
  assumes : List Assumption := []
  deriving DecidableEq, Repr

private def assumeRange (known : PyInt) (low high : Int) : List Assumption :=
  [.inRange (if known.nonneg then max low 0 else low) high]

private def largestFloat32 : Float := PyFloat.ofRatio (2 ^ 128 - 2 ^ 104) 1
private def smallestNormalFloat32 : Float := PyFloat.ofRatio 1 (2 ^ 126)

/-- The type of a Python number where no tensor decides (S 129-158). -/
def toTensor : PyNum → Rule Constant
  | .bool _ => .ok ⟨.int1, []⟩
  | .int (.known n) =>
      if -2 ^ 31 ≤ n && n < 2 ^ 31 then .ok ⟨.int32, []⟩
      else if 2 ^ 31 ≤ n && n < 2 ^ 32 then .ok ⟨.uint32, []⟩
      else if -2 ^ 63 ≤ n && n < 2 ^ 63 then .ok ⟨.int64, []⟩
      else if 2 ^ 63 ≤ n && n < 2 ^ 64 then .ok ⟨.uint64, []⟩
      else reject s!"the integer {n} does not fit 64 bits"
  | .int n => .ok ⟨.int32, assumeRange n (-2 ^ 31) (2 ^ 31 - 1)⟩
  | .float (.unknown _) => .ok ⟨.fp32, [.normalFloat32]⟩
  | .float (.known x) =>
      let size := x.abs
      if x.isNaN || x.isInf || x == 0 || (smallestNormalFloat32 ≤ size && size ≤ largestFloat32)
      then .ok ⟨.fp32, []⟩ else .ok ⟨.fp64, []⟩

/-- fp8 has this number exactly: `digits` significant bits, the last one at
`2 ^ low` or higher, up to `largest`. -/
private def representable (x : Float) (digits : Nat) (low : Int) (largest : Float) : Bool :=
  let (m, e) := PyFloat.parts x
  let zeros := (List.range 53).find? (fun k => m.natAbs / 2 ^ k % 2 == 1) |>.getD 0
  m.natAbs.log2 + 1 - zeros ≤ digits && e + zeros ≥ low && x.abs ≤ largest

/-- A Python number written directly in a type (S 596-608). It is not converted:
an integer type takes no float but zero, and wraps an integer that fits 64 bits. -/
def writeConstant (number : PyNum) (elem : Elem) : Check Constant := do
  match elem, number with
  | .int1, _ => return ⟨elem, []⟩
  | .int signed _, .float (.known x) =>
      if x == 0 then return ⟨elem, []⟩
      reject s!"a float cannot be written as {if signed then "a signed" else "an unsigned"} integer"
  | .int .., .float (.unknown names) =>
      unsupported s!"zero is the only float that an integer type takes, and {names.missing}"
  | .int signed _, _ =>
      let (low, high) : Int × Int := if signed then (-2 ^ 63, 2 ^ 63 - 1) else (0, 2 ^ 64 - 1)
      match number.toInt? with
      | some (.known n) =>
          if low ≤ n && n ≤ high then return ⟨elem, []⟩
          reject s!"the number must lie between {low} and {high}"
      | some n => return ⟨elem, assumeRange n low high⟩
      | none => return ⟨elem, []⟩
  | _, _ =>
      let value ← ofPython number.toFloat
      unless elem.isFp8 do return ⟨elem, []⟩
      -- The number is written in fp32 and cut to fp8 (S 602-604). The backend
      -- folds the cut only if it loses nothing.
      let x ← match value with
        | .known x => pure x
        | .unknown names => unsupported s!"{elem} takes only the numbers that it has exactly, and {names.missing}"
      let x := x.toFloat32.toFloat
      let exact := if elem == .fp8e5 then x.isNaN || x.isInf || representable x 3 (-16) 57344.0
        else !x.isNaN && !x.isInf && representable x 4 (-10) 448.0
      unless x == 0 || exact do backendRejects s!"{elem} does not have this number exactly"
      return ⟨elem, []⟩

/-! ## Conversions -/

/-- How an operand reaches the type in which the operation needs it. -/
structure Use where
  /-- For a Python number, the type in which it is written. -/
  constant : Option Constant := none
  /-- The conversions that follow, by their target types. -/
  route : List Elem := []
  deriving DecidableEq, Repr

/-- The conversions of a cast between element types (S 804-909). -/
def castRoute (source target : Elem) : Check (List Elem) := do
  if source == target then return []
  if source.isFp8 || target.isFp8 then
    if source.isInt || target.isInt then
      reject s!"there is no conversion from {source} to {target}"
    if source == .fp64 || target == .fp64 || (source.isFp8 && target.isFp8) then
      backendRejects s!"the backend has no conversion from {source} to {target}"
    return [target]
  -- fp16 and bf16 reach every other type through fp32 (S 839-842).
  if source.isFp16OrBf16 && target != .fp32 then return [.fp32, target]
  return [target]

/-- An operand as a tensor of its own type: `to_tensor` (S 118-127). -/
def ownType : TTy → Rule (Elem × Use)
  | .tensor e => .ok (e, {})
  | .py n => do
      let c ← toTensor n
      return (c.elem, { constant := some c })
  | t => reject s!"{t} is not a tensor or a number"

/-- `tl.to_tensor(x)` (S 118-127): a pointer stays as it is. -/
def toTensorCall (x : TTy) : Rule TTy :=
  within s!"tl.to_tensor of {x}" do
    if x matches .ptr _ | .blockPtr _ then return x
    return .tensor (← ownType x).1

/-- `to_tensor` and then a cast, as store, `other=`, atomics and `tl.cast` do. -/
def castUse (source : TTy) (target : Elem) : Check Use := do
  match source with
  | .ptr _ =>
      -- S 893-899
      if target == .int64 || target == .uint64 then return { route := [target] }
      if target == .int1 then return { route := [.int64, .int1] }
      reject s!"a pointer converts only to a 64-bit integer or int1, not to {target}"
  | _ =>
      let (own, use) ← ownType source
      return { use with route := ← castRoute own target }

/-- The operand is a Python number of this known value. -/
private def isNumber (t : TTy) (n : Int) : Bool :=
  match t with
  | .py number => number.compare .eq (.int (.known n)) == .known true
  | _ => false

inductive Rounding where
  | nearestEven | towardZero
  deriving DecidableEq, Repr

structure Cast where
  use : Use
  /-- The last conversion rounds toward zero. -/
  towardZero : Bool := false
  deriving DecidableEq, Repr

/-- `tl.cast(x, target)` and `x.to(target)`, with `fp_downcast_rounding` (S 804-909). -/
def cast (source : TTy) (target : Elem) (rounding : Option Rounding := none) : Rule Cast :=
  within s!"the cast of {source} to {target}" do
    let use ← castUse source target
    let some rounding := rounding | return { use }
    if use.route.isEmpty then return { use }
    if source matches .ptr _ then reject "a rounding mode needs a cast to a narrower float"
    let (own, _) ← ownType source
    unless own.isFloat && target.isFloat && target.bits < own.bits do
      reject "a rounding mode needs a cast to a narrower float"
    if rounding == .nearestEven then return { use }
    -- The other casts have no version that rounds toward zero, which
    -- does not matter for a zero that the backend converts itself.
    unless own == .fp32 && (target != .fp8e4nv || isNumber source 0) do
      backendRejects "the backend cannot round this cast toward zero"
    return { use, towardZero := true }

/-- The methods of a tensor exist on a tensor only: `x.to(...)` on a Python
number is an error (G 1507-1515). -/
def castMethod (source : TTy) (target : Elem) (rounding : Option Rounding := none) : Rule Cast :=
  match source with
  | .py _ => within s!"`.to` on {source}" (reject "a Python number has no methods; use tl.cast")
  | _ => cast source target rounding

inductive Bitcast where
  | convert (use : Use)
  /-- The bits are kept and read in the new type. -/
  | reinterpret (constant : Option Constant)
  deriving DecidableEq, Repr

/-- `tl.cast(x, target, bitcast=True)` (S 786-802). -/
def bitcast (source : TTy) (target : Elem) : Rule Bitcast :=
  within s!"the bitcast of {source} to {target}" do
    if source matches .ptr _ then return .convert (← castUse source target)
    let (own, use) ← ownType source
    if own == target then return .convert use
    unless own.bits == target.bits do
      reject s!"{own} has {own.bits} bits and {target} has {target.bits}"
    return .reinterpret use.constant

/-- `tl.full(shape, value, elem)` (S 610-622). -/
def full (value : TTy) (elem : Elem) : Rule Use :=
  within s!"tl.full with {value} as {elem}" do
    match value with
    | .py n => return { constant := some (← writeConstant n elem) }
    -- None is written as False.
    | .none => if elem == .int1 then return { constant := some ⟨elem, []⟩ } else reject "None is not a number"
    | _ => castUse value elem

/-! ## Promotion -/

/-- The common type of two integer types (S 53-66). -/
def integerPromote (a b : Elem) : Elem :=
  if a.isSigned == b.isSigned then (if a.bits > b.bits then a else b)
  else if !a.isSigned then (if a.bits ≥ b.bits then a else b)
  else if b.bits ≥ a.bits then b else a

/-- `/`, `//` and `%` have no fp16 or bf16 version and do not mix signs. -/
abbrev DivOrMod := Bool

/-- Rules 1 to 6 of `computation_type_impl` (S 81-116). -/
def tensorPromote (a b : Elem) (divOrMod : DivOrMod := false) : Rule Elem := do
  let either (e : Elem) := a == e || b == e
  if either .fp64 then return .fp64
  if either .fp32 then return .fp32
  if either .fp16 then return if divOrMod then .fp32 else .fp16
  if a == .bf16 && b == .bf16 then return if divOrMod then .fp32 else .bf16
  if either .bf16 then return .fp32
  if a.isFp8 && b.isFp8 then return if a == b then a else .fp16
  unless a.isInt && b.isInt do
    reject s!"{a} and {b} have no common type"
  if divOrMod && a.isSigned != b.isSigned then
    reject s!"{a} and {b} differ in signedness; cast one of them"
  return integerPromote a b

/-- Rule 0 (S 72-80): the type of a tensor beside a Python number of the same or
a lower kind. `none` if the number has a higher kind. -/
def weakPromote (tensor number : Elem) (divOrMod : DivOrMod := false) : Option Elem :=
  if number.kind ≤ tensor.kind then
    some (if divOrMod && tensor.isFp16OrBf16 then .fp32 else tensor)
  else none

/-- A Python number written in the common type of a binary operation (S 194-205).
`own` is its own type if that took part in the choice of the common type. -/
private def numberInCommon (n : PyNum) (own : Option Constant) (common : Elem) : Check Use := do
  let some (low, high) := common.range |
    let c ← writeConstant n common
    let assumes := match own, n with
      | some own, _ => own.assumes
      | none, .int (.known _) => []
      | none, .int i => assumeRange i (-2 ^ 63) (2 ^ 64 - 1)
      | none, _ => []
    return { constant := some { c with assumes } }
  match n.toInt? with
  | some (.known i) =>
      if i < 0 && !common.isSigned then
        reject s!"a negative number cannot become {common}; cast one of them"
      unless low ≤ i && i ≤ high do
        reject s!"{common} holds only {low} to {high}"
      return { constant := some ⟨common, []⟩ }
  | some i =>
      if n matches .bool _ then return { constant := some ⟨common, []⟩ }
      -- The own type is int32 (`toTensor`).
      let (low, high) := if own.isSome then (max low (-2 ^ 31), min high (2 ^ 31 - 1)) else (low, high)
      return { constant := some ⟨common, assumeRange i low high⟩ }
  -- A float beside integers has a float as common type.
  | none => reject s!"a float cannot become {common}"

/-- The common type of two operands and how each reaches it. -/
structure Common where
  elem : Elem
  left : Use
  right : Use
  deriving DecidableEq, Repr

/-- `binary_op_type_checking_impl` without pointers (S 175-210). A Python number
adapts to the tensor beside it. -/
def weakCommon (a b : TTy) (divOrMod : DivOrMod := false) : Check Common := do
  match a, b with
  | .tensor a, .tensor b =>
      let elem ← tensorPromote a b divOrMod
      return ⟨elem, { route := ← castRoute a elem }, { route := ← castRoute b elem }⟩
  | .tensor a, .py n =>
      let (elem, use) ← beside a n
      return ⟨elem, { route := ← castRoute a elem }, use⟩
  | .py n, .tensor b =>
      let (elem, use) ← beside b n
      return ⟨elem, use, { route := ← castRoute b elem }⟩
  | .py m, .py n =>
      let (own, other) := (← toTensor m, ← toTensor n)
      let elem ← tensorPromote own.elem other.elem divOrMod
      return ⟨elem, ← numberInCommon m own elem, ← numberInCommon n other elem⟩
  | _, _ =>
      let bad := if a matches .tensor _ | .py _ then b else a
      reject s!"{bad} is not a tensor or a number"
where
  beside (tensor : Elem) (n : PyNum) : Check (Elem × Use) := do
    let own ← toTensor n
    match weakPromote tensor own.elem divOrMod with
    | some elem => return (elem, ← numberInCommon n none elem)
    | none =>
        let elem ← tensorPromote tensor own.elem divOrMod
        return (elem, ← numberInCommon n own elem)

/-- The same after `to_tensor` on both operands, which fixes the type of a Python
number first (C 1016-1079, 2543-2610). -/
def strongCommon (a b : TTy) (divOrMod : DivOrMod := false) : Check Common := do
  let ((x, left), (y, right)) := (← ownType a, ← ownType b)
  let elem ← tensorPromote x y divOrMod
  return ⟨elem, { left with route := ← castRoute x elem }, { right with route := ← castRoute y elem }⟩

/-! ## Binary operators -/

/-- Triton allows no larger block (`_utils.py` 69-72). -/
def largestBlock : Nat := 1048576

/-- An operation on two operands of one type. -/
structure Elementwise where
  left : Use
  right : Use
  /-- The type that both operands reach first. -/
  common : Elem
  /-- The type in which the operation runs: `common`, or fp32 for `/` on
  integers, which are converted once more. -/
  compute : Elem
  result : Elem
  /-- Whether the operation reads its integers as signed. -/
  signed : Bool
  deriving DecidableEq, Repr

private def Elementwise.of (c : Common) (result : Elem := c.elem) : Elementwise :=
  ⟨c.left, c.right, c.elem, c.elem, result, c.elem.isSigned⟩

/-- `pointer + offset` (S 230-275). The offset keeps its own type. -/
structure Offset where
  pointer : Elem
  offset : Elem
  use : Use
  /-- `p - k` is `p + (0 - k)`, computed in the type of `k` first. -/
  negate : Bool
  /-- An unsigned offset below 64 bits is extended with zeros; any other offset
  counts as signed. -/
  zeroExtend : Bool
  deriving DecidableEq, Repr

inductive Plan where
  /-- Triton computes the result while it compiles. -/
  | constant (value : PyNum)
  /-- The result is a string or a tuple, which Triton builds while it compiles. -/
  | value (type : TTy)
  | elementwise (operation : Elementwise)
  | offset (operation : Offset)
  /-- A choice between two pointers of this type. -/
  | pointers (type : TTy)
  deriving Repr

def Plan.type : Plan → TTy
  | .constant n => .py n
  | .value t => t
  | .elementwise e => .tensor e.result
  | .offset o => .ptr o.pointer
  | .pointers t => t

private def pointerOffset (pointer : Elem) (offset : TTy) (negate : Bool) : Rule Plan := do
  let (own, use) ← match offset with
    | .ptr _ | .blockPtr _ => reject "two pointers cannot be combined"
    | _ => ownType offset
  if own.isFloat then reject "the offset of a pointer must be an integer"
  return .offset ⟨pointer, own, use, negate, !own.isSigned && own.bits < 64⟩

/-- The backend has no arithmetic on fp8. It still compiles an operation that it
can remove, such as `x * 1`. -/
private def fp8Arithmetic (op : BinaryOp) (a b : TTy) (compute : Elem) : Check Unit := do
  let removed := match op with
    | .sub => isNumber b 0
    | .mul => isNumber a 1 || isNumber b 1
    | .truediv => isNumber b 1
    | _ => false
  if compute.isFp8 && !removed then
    backendRejects s!"the backend has no arithmetic on {compute}; cast to a wider type"

private def onBlockPointer (a b : TTy) : Rule Unit := do
  if a matches .blockPtr _ || b matches .blockPtr _ then
    reject "a block pointer is moved by tl.advance only"

/-- A string or tuple of `size` parts, `count` times. -/
private def repeated {α} (size : Nat) (parts : α) (repeatParts : Nat → α → α) (count : PyInt) : Rule α :=
  match count with
  | .known n =>
      if size * n.toNat > largestBlock then unsupported "the result is too long"
      else return repeatParts n.toNat parts
  | .unknown _ names => unsupported s!"the length of the result must be known, and {names.missing}"

/-- The operators that Python and Triton have on strings and tuples (C 1301-1308). -/
private def onSequences (op : BinaryOp) (a b : TTy) : Rule (Option TTy) := do
  let strings (n : Nat) (s : String) := String.join (List.replicate n s)
  let tuples (n : Nat) (parts : List TTy) := (List.replicate n parts).flatten
  match op, a, b with
  | .add, .string s, .string t => return some (.string (s.map₂ (· ++ ·) t))
  | .add, .tuple s, .tuple t => return some (.tuple (s ++ t))
  | .mul, .string s, .py n | .mul, .py n, .string s =>
      let some n := n.toInt? | reject "a string cannot be repeated by a float"
      match s with
      | .known text => return some (.string (.known (← repeated text.length text strings n)))
      | .unknown names => return some (.string (.unknown names))
  | .mul, .tuple parts, .py n =>
      let some n := n.toInt? | reject "a tuple cannot be repeated by a float"
      return some (.tuple (← repeated parts.length parts tuples n))
  | .mod, .string _, .tensor _ | .mod, .string _, .ptr _ | .mod, .string _, .blockPtr _ =>
      reject "a tensor cannot be written into a string"
  | .mod, .string _, _ => unsupported "the DSL does not format strings"
  | _, .string _, _ | _, _, .string _ => reject "a string takes only `+` with a string and `*` with an integer"
  | _, .tuple _, _ | _, _, .tuple _ => reject "a tuple takes only `+` with a tuple and `*` with an integer after it"
  | _, _, _ => return none

private def binaryPlan (op : BinaryOp) (a b : TTy) : Check Plan := do
  if let (.py m, .py n) := (a, b) then return .constant (← ofPython (PyNum.arith op m n))
  if let some t ← onSequences op a b then return .value t
  onBlockPointer a b
  match op, a, b with
  | .pow, _, _ => reject "`**` needs two Python numbers"
  | .add, .ptr p, k | .add, k, .ptr p => pointerOffset p k false
  | .sub, .ptr p, k => pointerOffset p k true
  | _, .ptr _, _ | _, _, .ptr _ => reject "a pointer takes only `p + n`, `n + p` and `p - n`"
  | _, _, _ =>
  let c ← weakCommon a b (op matches .truediv | .floordiv | .mod)
  fp8Arithmetic op a b c.elem
  match op with
  | .add | .sub | .mul | .mod => return .elementwise (.of c)
  | .truediv =>
      -- S 300-303: integers are divided in fp32.
      let compute := if c.elem.isInt then .fp32 else c.elem
      if compute == .fp16 then backendRejects "the backend cannot divide in fp16; cast to fp32"
      return .elementwise { Elementwise.of c with compute, result := compute, signed := false }
  | _ =>
      unless c.elem.isInt do reject s!"it needs integers, and the common type is {c.elem}"
      let signed := match op, a, b with
        -- C 998-1014: the original type of the left tensor decides, or that of
        -- the count beside a Python number.
        | .shr, .tensor x, _ | .shr, .py _, .tensor x => x.isSigned
        | _, _, _ => c.elem.isSigned
      return .elementwise { Elementwise.of c with signed }

/-- `+ - * / // % ** & | ^ << >>` (S 230-361, 412-466; C 230-345, 892-1014). -/
def binary (op : BinaryOp) (a b : TTy) : Rule Plan := between s!"`{op.symbol}`" a b (binaryPlan op a b)

/-- `==` of two values that are not tensors or tuples: a Python value differs from
every value of another kind. -/
private def samePython (a b : TTy) : Option (PyValue Bool) :=
  match a, b with
  | .py m, .py n => some (PyNum.compare .eq m n)
  | .none, .none => some (.known true)
  | .dtype x, .dtype y => some (.known (x == y))
  | .string s, .string t => some (s.map₂ (· == ·) t)
  | .none, .py _ | .none, .dtype _ | .none, .string _ | .py _, .none | .py _, .dtype _ | .py _, .string _
  | .dtype _, .none | .dtype _, .py _ | .dtype _, .string _ | .dtype _, .tuple _
  | .string _, .none | .string _, .py _ | .string _, .dtype _ => some (.known false)
  | _, _ => none

/-- Python compares the parts of two tuples of one length up to the first difference. -/
private def sameTuple : List TTy → List TTy → Rule (PyValue Bool)
  | a :: as, b :: bs => do
      match samePython a b with
      | some (.known true) => sameTuple as bs
      | some (.known false) => return .known false
      | some (.unknown names) => unsupported s!"the parts are compared one after the other, and {names.missing}"
      | none => unsupported "the DSL compares only numbers, strings, dtypes and None inside a tuple"
  | _, _ => return .known true

/-- `< <= > >= == !=` (S 496-572; C 92-96, 266-300, 1016-1080, 1310-1312). A
comparison of two Python values is a Python bool. -/
def compare (op : CompareOp) (a b : TTy) : Rule Plan :=
  between s!"`{op.symbol}`" a b do
    let equality (same : PyValue Bool) : Rule Plan := match op with
      | .eq => return .constant (.bool same)
      | .ne => return .constant (.bool (same.map not))
      | _ => reject "the values have no order"
    match a, b with
    | .py m, .py n => return .constant (.bool (PyNum.compare op m n))
    | .string s, .string t => return .constant (.bool (s.map₂ (fun s t => op.holds (some (Ord.compare s t))) t))
    | .tuple as, .tuple bs =>
        unless op matches .eq | .ne do reject "tuples have no order"
        if as.length == bs.length then equality (← sameTuple as bs) else equality (.known false)
    | _, _ =>
    if let some same := samePython a b then return ← equality same
    match a, b with
    | .ptr _, _ | _, .ptr _ | .blockPtr _, _ | _, .blockPtr _ => reject "pointers cannot be compared"
    | _, _ =>
      let c ← strongCommon a b
      if c.elem.isFp8 then backendRejects s!"the backend cannot compare {c.elem}; cast to a wider type"
      return .elementwise (.of c .int1)

/-- `tl.where(condition, x, y)` (S 1678-1692, C 2494-2514): the use of the
condition, and the choice. The result is a tensor also for two Python numbers. -/
def where_ (condition a b : TTy) : Rule (Use × Plan) := do
  let test ← within s!"tl.where with the condition {condition}" (castUse condition .int1)
  between "tl.where" a b do
    match a, b with
    | .ptr x, .ptr y | .blockPtr x, .blockPtr y =>
        unless x == y do reject "the two pointers have different types"
        return (test, .pointers a)
    | _, _ => return (test, .elementwise (.of (← weakCommon a b)))

/-- bf16 has no minimum, maximum or clamp and becomes fp32 (C 2712-2718). -/
private def widenBf16 (t : TTy) : TTy := if t matches .tensor .bf16 then .tensor .fp32 else t

private def usedFrom (t : TTy) (use : Use) : Use :=
  if t matches .tensor .bf16 then { use with route := .fp32 :: use.route } else use

/-- `tl.minimum` and `tl.maximum` (C 2543-2583, S 363-395). -/
def extremum (largest : Bool) (a b : TTy) : Rule Elementwise :=
  between (if largest then "tl.maximum" else "tl.minimum") a b do
    let c ← strongCommon (widenBf16 a) (widenBf16 b)
    return .of { c with left := usedFrom a c.left, right := usedFrom b c.right }

/-- Python's `min` and `max` (C 3482-3527): Python's own on numbers. -/
def pythonExtremum (largest : Bool) (a b : TTy) : Rule Plan := do
  match a, b with
  | .py m, .py n =>
      between (if largest then "`max`" else "`min`") a b do
        return .constant (← ofPython (PyNum.extremum largest m n))
  | _, _ => return .elementwise (← extremum largest a b)

/-- `tl.fdiv` (M 194-200, S 331-338) converts nothing. -/
def fdiv (a b : TTy) : Rule Elementwise :=
  between "tl.fdiv" a b do
    let ((x, left), (y, right)) := (← ownType a, ← ownType b)
    unless x.isFloat && y.isFloat do reject "both operands must be floats"
    unless x == y do reject s!"{x} and {y} are not the same type; cast one of them"
    unless x == .fp32 || x == .fp64 do backendRejects s!"the backend divides fp32 and fp64 only"
    return .of ⟨x, left, right⟩

private def onlyTypes (allowed : List Elem) (ts : List TTy) : Rule Unit :=
  ts.forM fun
    | .tensor e =>
        unless allowed.contains e do
          reject s!"a tensor operand must be {" or ".intercalate (allowed.map Elem.name)}"
    | _ => .ok ()

/-- `tl.math.div_rn` (M 203-210). The frontend checks the type of a tensor only. -/
def divRn (a b : TTy) : Rule Elementwise :=
  between "tl.math.div_rn" a b do
    onlyTypes [.fp32] [a, b]
    let c ← strongCommon a b
    unless c.elem.isFloat do reject s!"it computes in fp32, and the common type is {c.elem}"
    unless c.elem == .fp32 do backendRejects s!"the backend computes it in fp32, and the common type is {c.elem}"
    return .of c

/-- `tl.math.umulhi` (M 84-91). The frontend checks the type of a tensor only. It reads its operands as unsigned. -/
def umulhi (a b : TTy) : Rule Elementwise :=
  between "tl.math.umulhi" a b do
    onlyTypes [.int32, .int64, .uint32, .uint64] [a, b]
    let c ← strongCommon a b
    unless c.elem.isInt do reject s!"it cannot compute in {c.elem}"
    if c.elem == .int1 then backendRejects "the backend cannot compute it in int1"
    return .of { c with }

structure Ternary where
  first : Use
  second : Use
  third : Use
  compute : Elem
  deriving DecidableEq, Repr

private def Use.next (use : Use) (own target : Elem) : Check Use :=
  return { use with route := use.route ++ (← castRoute own target) }

/-- `tl.clamp(x, low, high)` (C 2587-2607, S 397-407): the bounds are joined
first, then each with `x`. -/
def clamp (x low high : TTy) : Rule Ternary :=
  within s!"tl.clamp of {x} to {low} and {high}" do
    let bounds ← strongCommon (widenBf16 low) (widenBf16 high)
    let (own, use) ← ownType (widenBf16 x)
    let compute ← tensorPromote own bounds.elem
    unless compute.isFloat do reject s!"it computes in a float type, and the common type is {compute}"
    if compute.isFp8 then backendRejects s!"the backend has no tl.clamp on {compute}"
    return ⟨usedFrom x (← use.next own compute), usedFrom low (← bounds.left.next bounds.elem compute),
      usedFrom high (← bounds.right.next bounds.elem compute), compute⟩

/-- `tl.fma(x, y, z)` (M 240-249): `x` and `y` are joined, then `z` with them. -/
def fma (x y z : TTy) : Rule Ternary :=
  within s!"tl.fma of {x}, {y} and {z}" do
    let factors ← strongCommon x y
    let (own, use) ← ownType z
    let compute ← tensorPromote own factors.elem
    unless compute.isFloat do reject s!"it computes in a float type, and the common type is {compute}"
    if compute.isFp8 then backendRejects s!"the backend has no tl.fma on {compute}"
    return ⟨← factors.left.next factors.elem compute, ← factors.right.next factors.elem compute,
      ← use.next own compute, compute⟩

/-- The three operations of `tl.cdiv(x, d)`, which is `(x + (d - 1)) // d` (L 34-43). -/
structure Cdiv where
  less : Plan
  sum : Plan
  quotient : Plan
  deriving Repr

def cdiv (x d : TTy) : Rule Cdiv :=
  between "tl.cdiv" x d do
    let less ← binaryPlan .sub d (.py (.int (.known 1)))
    let sum ← binaryPlan .add x less.type
    return ⟨less, sum, ← binaryPlan .floordiv sum.type d⟩

/-! ## Operators and functions with one operand -/

/-- `-x` is `0 - x` in the type of `x` (S 475-480). -/
def neg (x : TTy) : Rule TTy :=
  within s!"`-` on {x}" do
    match x with
    | .py n => return .py n.neg
    | .tensor e =>
        if e.isFp8 then backendRejects s!"the backend has no arithmetic on {e}; cast to a wider type"
        return x
    | _ => reject "it needs a number"

/-- `+x` exists for Python numbers only (C 317). -/
def pos (x : TTy) : Rule TTy :=
  within s!"`+` on {x}" do
    match x with
    | .py n => return .py n.pos
    | _ => reject "it needs a Python number"

/-- `~x` (S 482-487). -/
def invert (x : TTy) : Rule TTy :=
  within s!"`~` on {x}" do
    match x with
    | .py n => return .py (← ofPython n.invert)
    | .tensor e =>
        unless e.isInt do reject "it needs an integer"
        return x
    | _ => reject "it needs an integer"

/-- `tl.abs` (M 175-191). An unsigned integer or int1 stays as it is. -/
def abs (x : TTy) : Rule Elem :=
  within s!"tl.abs on {x}" (return (← ownType x).1)

inductive MathFunction where
  | exp | exp2 | log | log2 | sin | cos | sqrt | rsqrt | erf | floor | ceil | sqrtRn
  deriving DecidableEq, Repr

def MathFunction.name : MathFunction → String
  | .exp => "exp" | .exp2 => "exp2" | .log => "log" | .log2 => "log2" | .sin => "sin" | .cos => "cos"
  | .sqrt => "sqrt" | .rsqrt => "rsqrt" | .erf => "erf" | .floor => "floor" | .ceil => "ceil"
  | .sqrtRn => "sqrt_rn"

/-- `tl.math.exp` and the like (M 8-30, 94-237): fp32 and fp64. `sqrt_rn`
takes an fp32 tensor, and the backend has it for fp32 only. The result has the type of the operand. -/
def math (function : MathFunction) (x : TTy) : Rule Elem :=
  within s!"tl.math.{function.name} on {x}" do
    let (own, _) ← ownType x
    if function == .sqrtRn then onlyTypes [.fp32] [x]
    unless own == .fp32 || own == .fp64 do reject "it needs fp32 or fp64"
    if function == .sqrtRn && own != .fp32 then backendRejects "the backend computes it in fp32"
    return own

/-- The results of the functions of `triton.language.extra.libdevice` that take
one operand, by the type of that operand. -/
def libdeviceTable : List (String × List (Elem × Elem)) :=
  let both := [(.fp32, .fp32), (.fp64, .fp64)]
  (["exp", "log", "expm1", "log1p", "rsqrt", "tanh", "tan", "atan", "cosh", "sinh", "erf"].map (·, both)) ++
  [("llrint", [(.fp32, .int64), (.fp64, .int64)]), ("finitef", [(.fp32, .int1)]), ("isfinited", [(.fp64, .int1)])]

/-- A libdevice function takes only the types in its table (C 3418-3457). -/
def libdevice (function : String) (x : TTy) : Rule Elem :=
  within s!"libdevice.{function} on {x}" do
    let some table := libdeviceTable.lookup function | unsupported "there is no rule for this function"
    let (own, _) ← ownType x
    let some result := table.lookup own |
      reject s!"it needs {" or ".intercalate (table.map (·.1.name))}"
    return result

/-- `libdevice.pow`: the exponent has the type of the base, or is int32. -/
def libdevicePow (base exponent : TTy) : Rule Elem :=
  between "libdevice.pow" base exponent do
    let ((x, _), (y, _)) := (← ownType base, ← ownType exponent)
    unless (x == .fp32 || x == .fp64) && (y == x || y == .int32) do
      reject "it needs two operands of fp32 or of fp64, or an int32 exponent"
    return x

/-- `tl.sigmoid(x)` is `1 / (1 + exp(-x))` (L 46-52). -/
def sigmoid (x : TTy) : Rule Elem :=
  within s!"tl.sigmoid on {x}" do
    let negated ← match x with
      | .py n => pure (TTy.py n.neg)
      | _ => pure x
    let (own, _) ← ownType negated
    unless own == .fp32 || own == .fp64 do reject "it needs fp32 or fp64"
    return own

/-! ## Memory -/

/-- An int1 in memory is a byte (S 1050-1054, 1282-1286, 1899-1900). -/
def memoryElem (e : Elem) : Elem := if e == .int1 then .int8 else e

private def boolMask (mask : TTy) : Rule Unit :=
  match mask with
  | .none | .tensor .int1 | .py (.bool _) => .ok ()
  | _ => reject s!"the mask is {mask}, and it must be int1"

structure Load where
  /-- The type in which memory is read. -/
  memory : Elem
  other : Option Use
  result : Elem
  deriving DecidableEq, Repr

/-- `tl.load(pointer, mask, other)` (S 1005-1085). `other` is cast to the element
type; there is no range check. -/
def load (pointer : TTy) (mask other : TTy := .none) : Rule Load :=
  let options := (if mask matches .none then "" else s!" with mask={mask}") ++
    (if other matches .none then "" else s!" with other={other}")
  within s!"tl.load from {pointer}{options}" do
    match pointer with
    | .blockPtr e =>
        unless mask matches .none && other matches .none do
          reject "a block pointer takes no mask and no other value"
        return ⟨memoryElem e, none, memoryElem e⟩
    | .ptr e =>
        boolMask mask
        if other matches .none then return ⟨memoryElem e, none, e⟩
        if mask matches .none then reject "`other` needs a mask"
        return ⟨memoryElem e, some (← castUse other (memoryElem e)), e⟩
    | _ => reject "it needs a pointer"

structure Store where
  memory : Elem
  value : Use
  deriving DecidableEq, Repr

/-- `tl.store(pointer, value, mask)` (S 1221-1315). Through a pointer the value
is cast to the element type. Through a block pointer it must have that type. -/
def store (pointer value : TTy) (mask : TTy := .none) : Rule Store :=
  within s!"tl.store of {value} to {pointer}" do
    match pointer with
    | .blockPtr e =>
        unless mask matches .none do reject "a block pointer takes no mask"
        let (own, use) ← ownType value
        unless own == memoryElem e do
          reject s!"the value is {own} and memory holds {memoryElem e}; cast the value"
        return ⟨memoryElem e, use⟩
    | .ptr e =>
        boolMask mask
        return ⟨memoryElem e, ← castUse value (memoryElem e)⟩
    | _ => reject "it needs a pointer"

inductive AtomicOp where
  | add | max | min | and | or | xor | xchg
  deriving DecidableEq, Repr

def AtomicOp.name : AtomicOp → String
  | .add => "add" | .max => "max" | .min => "min" | .and => "and" | .or => "or" | .xor => "xor" | .xchg => "xchg"

/-- `tl.atomic_add` and the like (S 1325-1488). The value is cast to the element
type, which is also the type of the result. -/
def atomic (op : AtomicOp) (pointer value : TTy) (mask : TTy := .none) : Rule (Elem × Use) :=
  within s!"tl.atomic_{op.name} of {value} at {pointer}" do
    let .ptr e := pointer | reject "it needs a pointer"
    if e.bits < 16 || (e.isInt && e.bits == 16) then reject s!"it has no version for {e}"
    if e.isFp16OrBf16 && op != .add then reject s!"it has no version for {e}"
    -- C 2429: the mask must be a tensor.
    unless mask matches .none | .tensor .int1 do reject s!"the mask is {mask}, and it must be an int1 tensor"
    return (e, ← castUse value e)

/-- `tl.atomic_cas(pointer, cmp, value)` (S 1317-1323) converts nothing. The
result has the type of `value`. -/
def atomicCas (pointer cmp value : TTy) : Rule (Elem × Use × Use) :=
  within s!"tl.atomic_cas of {cmp} and {value} at {pointer}" do
    let .ptr e := pointer | reject "it needs a pointer"
    unless e.bits ≥ 16 do reject "it needs elements of 16, 32 or 64 bits"
    let ((x, first), (y, second)) := (← ownType cmp, ← ownType value)
    unless x.sameBits e && y.sameBits e do
      reject s!"the values are {x} and {y}, and memory holds {e}"
    return (y, first, second)

/-- A Python number as an index of a block pointer or tensor descriptor. -/
private def pythonIndex (n : PyNum) (elem : Elem) : Rule Use := do
  let some (low, high) := elem.range | reject "it needs an integer"
  match n with
  -- A Python bool is written as int1, which the pointer does not take (S 1864-1865).
  | .bool _ => reject "it needs an integer, not a bool"
  | .float _ => reject "it needs an integer, not a float"
  | .int (.known i) =>
      unless low ≤ i && i ≤ high do reject s!"the value must lie between {low} and {high}"
      return { constant := some ⟨elem, []⟩ }
  | .int i => return { constant := some ⟨elem, assumeRange i low high⟩ }

/-- `shape` and `strides` of `tl.make_block_ptr`: 64 bits (S 1860-1889). -/
def blockExtent (x : TTy) : Rule Use :=
  within s!"{x} as a shape or stride of tl.make_block_ptr" do
    match x with
    | .py n => pythonIndex n .int64
    | .tensor e =>
        unless e.isInt do reject "it needs an integer"
        return { route := if e.bits == 64 then [] else [.int64] }
    | _ => reject "it needs an integer"

/-- `offsets` of `tl.make_block_ptr`, `tl.advance` and the methods of a tensor
descriptor: 32 bits, without a conversion (S 1860-1889). -/
def blockOffset (x : TTy) : Rule Use :=
  within s!"{x} as an offset of a block" do
    match x with
    | .py n => pythonIndex n .int32
    | .tensor e =>
        unless e == .int32 || e == .uint32 do reject "it needs a 32-bit integer; cast it with .to(tl.int32)"
        return {}
    | _ => reject "it needs a 32-bit integer"

/-- The element type of a block pointer made from `base` (S 1891-1926). -/
def blockBase (base : TTy) : Rule Elem :=
  within s!"tl.make_block_ptr from {base}" do
    let .ptr e := base | reject "it needs a pointer"
    return memoryElem e

/-- `shape` (int32) and `strides` (int64) of `tl.make_tensor_descriptor`: a tensor
is cast, a Python number is written in the type (S 1958-1959). -/
def descriptorExtent (stride : Bool) (x : TTy) : Rule Use :=
  let target := if stride then Elem.int64 else .int32
  within s!"{x} as a {if stride then "stride" else "shape"} of tl.make_tensor_descriptor" do
    match x with
    | .py n => return { constant := some (← writeConstant n target) }
    | .tensor _ | .ptr _ => castUse x target
    | _ => reject "it needs an integer"

/-- The type that a load through a tensor descriptor gives (S 1101-1111). -/
def descriptorLoad (memory : Elem) : Rule Elem :=
  within s!"a tensor descriptor of {memory}" do
    if memory == .int1 then reject "it cannot hold int1"
    return memory

/-- A store through a tensor descriptor casts the value (S 1118-1123). -/
def descriptorStore (memory value : Elem) : Rule Use :=
  within s!"a store of {value} through a tensor descriptor of {memory}" do
    if memory == .int1 then reject "it cannot hold int1"
    return { route := ← castRoute value memory }

/-- `atomic_add` of a tensor descriptor casts nothing (S 1125-1131). -/
def descriptorAtomicAdd (memory value : Elem) : Rule Unit :=
  within s!"an atomic_add of {value} through a tensor descriptor of {memory}" do
    unless [Elem.uint32, .int32, .uint64, .fp32, .fp16, .bf16].contains memory do
      reject s!"it has no version for {memory}"
    unless value.sameBits memory do reject "the value must have the type of memory; cast it"

/-! ## Reductions, scans and dot -/

inductive Reduction where
  | sum | max | min | maxWithIndices | minWithIndices | argmax | argmin
  | cumsum | cumprod | xorSum | reduceOr | softmax | sort | topk | histogram
  deriving DecidableEq, Repr

def Reduction.name : Reduction → String
  | .sum => "tl.sum" | .max => "tl.max" | .min => "tl.min"
  | .maxWithIndices => "tl.max with indices" | .minWithIndices => "tl.min with indices"
  | .argmax => "tl.argmax" | .argmin => "tl.argmin" | .cumsum => "tl.cumsum" | .cumprod => "tl.cumprod"
  | .xorSum => "tl.xor_sum" | .reduceOr => "tl.reduce_or" | .softmax => "tl.softmax"
  | .sort => "tl.sort" | .topk => "tl.topk" | .histogram => "tl.histogram"

/-- The type in which `tl.sum` and `tl.cumsum` add (L 268-284). -/
private def sumType (e : Elem) (dtype : Option Elem) : Elem :=
  match dtype with
  | some d => d
  | none => if e.isInt && e.bits < 32 then (if e.isSigned then .int32 else .uint32) else e

/-- `tl.max` and `tl.min` compute in 32 bits at least; an integer becomes int32
also if it is unsigned (L 185-191). -/
private def extremumType (e : Elem) : Elem :=
  if e.bits ≥ 32 then e else if e.isFloat then .fp32 else .int32

private def bf16AsFp32 (e : Elem) : Elem := if e == .bf16 then .fp32 else e

/-- How a reduction or scan uses its operand. -/
structure Reduce where
  /-- The conversions of the operand before the reduction. -/
  route : List Elem
  /-- The type in which elements are combined. -/
  compute : Elem
  result : Elem
  deriving DecidableEq, Repr

/-- A reduction or scan of a block of `e` (L 56-68, 177-375, 423-480; S 1804-1815).
`dtype` is the argument of that name of `tl.sum` and `tl.cumsum`. `partialTopk`:
`tl.topk` keeps fewer elements than there are, which takes a `tl.max` in between. -/
def reduce (kind : Reduction) (e : Elem) (dtype : Option Elem := none) (partialTopk : Bool := false) : Rule Reduce :=
  within s!"{kind.name} on {e}{(dtype.map (s!" with dtype={·}")).getD ""}" do
    if dtype.isSome && !(kind matches .sum | .cumsum) then reject "it takes no dtype"
    let first := match kind with
      | .cumsum | .cumprod | .max | .min | .maxWithIndices | .minWithIndices | .argmax | .argmin | .softmax =>
          bf16AsFp32 e
      | _ => e
    let compute := match kind with
      | .sum | .cumsum => sumType first dtype
      | .max | .min | .softmax => extremumType first
      | .topk => if partialTopk then extremumType e else e
      | _ => first
    if kind matches .xorSum | .reduceOr | .histogram | .softmax then
      if (kind matches .softmax) != e.isFloat then
        reject s!"it needs {if kind matches .softmax then "a float" else "an integer"}"
    let sorted := kind matches .sort | .topk
    if (if sorted then e else compute).isFp8 then
      backendRejects "the backend cannot combine fp8; cast to a wider type"
    if kind matches .histogram && e.bits != 32 then backendRejects "the backend needs a 32-bit integer"
    let result := match kind with
      | .argmax | .argmin | .histogram => .int32
      | _ => compute
    return ⟨(← castRoute e first) ++ (← castRoute first compute), compute, result⟩

/-- `tl.gather(x, index, axis)` has the type of `x` and takes any integer index (S 1751-1752). -/
def gatherIndex (index : Elem) : Rule Unit :=
  within s!"tl.gather with an index of {index}" do
    unless index.isInt do reject "the index must be an integer"

/-- `tl.dot(a, b, acc, out_dtype=...)` (S 1490-1581). -/
def dot (a b : Elem) (outDType : Elem := .fp32) (acc : Option Elem := none) : Rule Elem :=
  within s!"tl.dot of {a} and {b} with out_dtype={outDType}" do
    unless a.isFp8 && b.isFp8 do
      for e in [a, b] do
        unless e == .int8 || (e.isFloat && !e.isFp8) do reject s!"it cannot multiply {e}"
      unless a == b do reject "both operands must have the same type"
    let result ←
      if a == .int8 then pure .int32
      else if outDType == .bf16 then reject "use out_dtype=tl.float32 and cast the result"
      else match a with
        | .fp32 | .bf16 => pure .fp32
        | .fp64 => pure .fp64
        | _ => pure outDType
    if let some acc := acc then
      unless acc == outDType do reject s!"acc is {acc}, and it must be {outDType}"
      -- Only a use of the result shows that its type is wrong.
      unless acc.sameBits result do backendRejects s!"acc is {acc}, and the product is {result}"
    else if result == outDType && a.isFloat && a.bits ≤ 16 && result != .fp16 && result != .fp32 then
      -- S 1553-1564: the sum starts at a zero of fp16 or fp32.
      reject s!"without acc, out_dtype must be fp16 or fp32"
    if a.isFloat && a.bits ≤ 16 && result != .fp16 && result != .fp32 then
      backendRejects s!"the backend has no product of {a} in {result}"
    return result

/-- `tl.join` and `tl.cat` convert nothing (S 653-681). The result has the type
of the first operand. -/
def joinBlocks (function : String) (a b : TTy) : Rule Elem :=
  between s!"tl.{function}" a b do
    let (.tensor x, .tensor y) := (a, b) | reject "it needs two tensors"
    unless x.sameBits y do reject "the types differ; cast one of them"
    return x

/-! ## Ranges -/

/-- `tl.arange(start, stop)` (S 578-594): int32, and the length if it is known. -/
def arange (start stop : TTy) : Rule (Option Nat) :=
  within s!"tl.arange from {start} to {stop}" do
    let integer (t : TTy) : Rule (Option Int) := do
      let .py n := t | reject "both ends must be Python integers"
      let some i := n.toInt? | reject "both ends must be Python integers"
      let some v := i.value? | return none
      unless 0 ≤ v && v < 2 ^ 32 do reject s!"{v} does not lie between 0 and {(2 : Int) ^ 32 - 1}"
      return some v
    let (some low, some high) := (← integer start, ← integer stop) | return none
    unless low < high do reject "the end must be greater than the start"
    let length := (high - low).toNat
    unless 2 ^ length.log2 == length do reject s!"the length {length} is not a power of two"
    if length > largestBlock then reject s!"a block has at most {largestBlock} elements"
    return some length

/-- One end or the step of a range. It is extended to the index type by the sign
of the *index type*: a uint8 of 200 beside an int32 becomes -56 (G 1229-1232). -/
structure Bound where
  own : Elem
  constant : Option Constant
  deriving DecidableEq, Repr

structure Range where
  index : Elem
  start : Bound
  stop : Bound
  step : Bound
  /-- The step is a negative Python number: Triton counts up from `stop` to
  `start` and gives `start - i + stop` (G 1203-1208). The loop compares its index
  as a signed number for every index type. -/
  descending : Bool
  deriving DecidableEq, Repr

/-- `range(start, stop, step)` and `tl.range` (G 1161-1232). Triton visits the
body also if the range is empty. -/
def range (start stop : TTy) (step : TTy := .py (.int (.known 1))) : Rule Range :=
  within s!"range from {start} to {stop} with step {step}" do
    let descending ← match step with
      | .py n => match n.toInt? with
          | none => reject "it needs integers"
          | some (.known n) => pure (decide (n < 0))
          | some (.unknown true _) => pure false
          | some (.unknown false names) => unsupported s!"the sign of the step must be known, and {names.missing}"
      | _ => pure false
    let step := match step, descending with
      | .py n, true => TTy.py n.neg
      | _, _ => step
    let bound (t : TTy) : Rule Bound := do
      let (own, use) ← ownType t
      unless own.isInt do reject s!"it needs integers, and {t} is {own}"
      return ⟨own, use.constant⟩
    let (start, stop, step) := (← bound start, ← bound stop, ← bound step)
    let ends := if descending then integerPromote stop.own start.own else integerPromote start.own stop.own
    return ⟨integerPromote ends step.own, start, stop, step, descending⟩

/-! ## What Triton visits

Triton visits a kernel in order and does not look at every part of it: an operand
after a deciding constant, the other arm of an `if` with a known condition, the
body of an empty `tl.static_range` or a statement after `return` may hold any
error. The rules of this section therefore take actions, and run only those that
Triton visits. `m` is the monad of the caller, `visit` types one expression. -/

/-- A result of a visit that has a type, such as the type alone. -/
class HasType (α : Type) where
  type : α → TTy

instance : HasType TTy := ⟨id⟩

section Visits
variable {m : Type → Type} [Monad m] [MonadExceptOf Reject m]

private def ofRule {α} : Rule α → m α
  | .ok x => pure x
  | .error r => throw r

/-- The result if a named constant leads here. An error counts only then. -/
private def attempt {α} (action : m α) : m (Rule α) :=
  tryCatch (.ok <$> action) fun r => pure (.error r)

/-- Python's `bool(x)`, and `none` for a tensor. -/
def pythonTruth : TTy → Option (PyValue Bool)
  | .tensor _ | .ptr _ | .blockPtr _ => none
  | .none => some (.known false)
  | .py n => some n.truth
  | .string s => some (s.map (!·.isEmpty))
  | .tuple parts => some (.known (!parts.isEmpty))
  | .dtype _ => some (.known true)

/-- What an `and` or `or` gives, with the operands that Triton visits. -/
inductive BoolPlan (α : Type) where
  /-- This operand, with its own type. -/
  | operand (value : α)
  /-- `&` or `|` of the int1 values of these operands, at least two: Triton
  combines the last two first. -/
  | combine (values : List α)
  /-- The truth of this operand depends on named constants: false for `and` and
  true for `or` make it the result, and otherwise the result is `rest`. An error
  in `rest` counts only then. -/
  | mayDecide (names : Unknowns) (value : α) (rest : Except Reject (BoolPlan α))
  deriving Repr

/-- `and` and `or` (G 1442-1492). Triton visits the operands from left to right.
A Python value that decides the result is the result, and the operands after it
are not visited. Any other Python value is dropped. -/
def boolOp {ε α} [HasType α] (visit : ε → m α) (isAnd : Bool) (first : ε) (rest : List ε) : m (BoolPlan α) :=
  go [] first rest
where
  finish (last : α) : List α → Rule (BoolPlan α)
    | [] => return .operand last
    | [only] => return .operand only
    | tensors => do
        let types := tensors.map HasType.type
        within s!"`{if isAnd then "and" else "or"}` of {" and ".intercalate (types.map TTy.describe)}" do
          for t in types do
            -- S 437-449: the value is read as int1 without a conversion.
            unless t matches .tensor .int1 | .ptr _ do
              reject s!"{t} is not int1; compare it with 0 first"
          return .combine tensors
  go (tensors : List α) (operand : ε) (rest : List ε) : m (BoolPlan α) := do
    let value ← visit operand
    let next (tensors : List α) : m (BoolPlan α) := match rest with
      | [] => ofRule (finish value tensors)
      | operand :: rest => go tensors operand rest
    match pythonTruth (HasType.type value) with
    | none => next (tensors ++ [value])
    | some (.known truth) => if truth == isAnd then next tensors else return .operand value
    | some (.unknown names) => return .mayDecide names value (← attempt (next tensors))

inductive Condition where
  /-- Decided while Triton compiles. -/
  | constant (value : PyValue Bool)
  /-- Decided when the kernel runs, after these conversions to int1. -/
  | runtime (use : Use)
  deriving DecidableEq, Repr

/-- The condition of `if` (G 928-957) and of `a if c else b` (G 961-1010). -/
def condition (t : TTy) : Rule Condition :=
  within s!"{t} as a condition" do
    match t with
    | .none => return .constant (.known false)
    | .py (.float _) => reject "a Python float cannot decide a branch"
    | .py n => return .constant n.truth
    | .tensor _ | .ptr _ => return .runtime (← castUse t .int1)
    | _ => reject "it is not a number"

/-- What Triton visits of an `if`. -/
inductive Arms (α β : Type) where
  /-- The condition is known, and this is the arm that it chooses. -/
  | one (arm : α)
  /-- A condition that depends on these names chooses an arm. At least one arm
  has no error. -/
  | byTruth (names : Unknowns) (ifTrue ifFalse : Rule α)
  /-- The condition is decided when the kernel runs. Triton visits both arms. -/
  | both (test : Use) (joined : β)
  deriving Repr

/-- An `if` (G 928-957). `arm true` visits the body and `arm false` the `else`
part; `join` is the rule for two arms that are both in the kernel. -/
def branch {τ α β} [HasType τ] (test : m τ) (arm : Bool → m α) (join : α → α → Rule β) : m (Arms α β) := do
  match ← ofRule (condition (HasType.type (← test))) with
  | .constant (.known truth) => return .one (← arm truth)
  | .constant (.unknown names) =>
      match ← attempt (arm true), ← attempt (arm false) with
      | .error r, .error _ => throw r
      | ifTrue, ifFalse => return .byTruth names ifTrue ifFalse
  | .runtime use =>
      let ifTrue ← arm true
      let ifFalse ← arm false
      return .both use (← ofRule (join ifTrue ifFalse))

/-- `while c:` takes an int1 tensor only (G 1106-1113). -/
def whileCondition (t : TTy) : Rule Unit :=
  within s!"{t} as the condition of `while`" do
    unless t matches .tensor .int1 do reject "it must be an int1 tensor, such as a comparison"

/-- The arms of `a if c else b` where the condition is decided when the kernel
runs (G 969-977). Both become tensors and must have one type. -/
def conditionalArms (a b : TTy) : Rule (TTy × Use × Use) :=
  between "`... if ... else ...`" a b do
    match a, b with
    | .ptr x, .ptr y | .blockPtr x, .blockPtr y =>
        unless x == y do reject "the arms must have the same type"
        return (a, {}, {})
    | _, _ =>
      let ((x, first), (y, second)) := (← ownType a, ← ownType b)
      unless x == y do reject s!"the arms are {x} and {y}; cast one of them"
      return (.tensor x, first, second)

/-- `a if c else b` (G 961-1010). A known condition gives the arm as it is. For
two arms, the type and how each arm reaches it. -/
def conditional {ε α} [HasType α] (visit : ε → m α) (test ifTrue ifFalse : ε) :
    m (Arms α ((α × Use) × (α × Use) × TTy)) :=
  branch (visit test) (fun truth => visit (if truth then ifTrue else ifFalse)) fun a b => do
    let (type, first, second) ← conditionalArms (HasType.type a) (HasType.type b)
    return ((a, first), (b, second), type)

/-- The indices of a `tl.static_range`. -/
structure StaticRange where
  start : PyInt := .known 0
  stop : PyInt
  /-- Not a known zero. -/
  step : PyInt := .known 1
  deriving DecidableEq, Repr

/-- `tl.static_range` of one, two or three arguments (C 3239-3270, G 1165-1173). -/
def staticRange (first : TTy) (second third : Option TTy := none) : Rule StaticRange :=
  within s!"tl.static_range({", ".intercalate ((first :: second.toList ++ third.toList).map TTy.describe)})" do
    let integer (t : TTy) : Check PyInt := do
      let .py n := t | reject s!"{t} is not a Python integer"
      let some n := n.toInt? | reject s!"{t} is not a Python integer"
      return n
    let first ← integer first
    let second ← second.mapM integer
    let step ← (third.mapM integer).map (·.getD (.known 1))
    if step == .known 0 then reject "the step is zero"
    return match second with
      | none => { stop := first, step }
      | some stop => { start := first, stop, step }

/-- The number of indices. -/
def StaticRange.count (r : StaticRange) : PyValue Nat :=
  let length (ends : Int × Int) (step : Int) : Nat :=
    let (start, stop) := ends
    if step > 0 then ((stop - start + step - 1) / step).toNat else ((start - stop - step - 1) / -step).toNat
  (r.start.value.map₂ (·, ·) r.stop.value).map₂ length r.step.value

/-- What a loop over a `tl.static_range` leaves. -/
inductive StaticLoop (σ : Type) where
  /-- Triton visited the body once for each index. -/
  | done (after : σ)
  /-- The number of indices depends on these names. `after` is the state after
  one index or more. An error in it counts only if there is an index. -/
  | byCount (names : Unknowns) (after : Rule σ)
  deriving Repr

/-- `for i in tl.static_range(...)` (G 1165-1173): Triton visits the body once for
each index, which is a Python integer there, and not at all in an empty range.
`body` takes the index and the state that the visit before left.

If the number of indices is not known, the types must not depend on it: `same`
says whether a second visit leaves the types that the first left. -/
def staticFor {σ} (indices : StaticRange) (body : PyInt → σ → m σ) (same : σ → σ → Bool) (before : σ) :
    m (StaticLoop σ) := do
  match indices.count, indices.start.value.map₂ (·, ·) indices.step.value with
  | .known count, .known (start, step) =>
      let mut state := before
      for i in [0:count] do state ← body (.known (start + i * step)) state
      return .done state
  | .unknown names, _ | .known _, .unknown names =>
      let upward := indices.step.nonneg
      let index := PyInt.unknown (indices.start.nonneg && upward || indices.start.nonneg && indices.stop.nonneg ||
        indices.stop.nonneg && !upward && indices.step.value?.isSome) names
      return .byCount names (← attempt do
        let once ← body index before
        unless same once (← body index once) do
          ofRule <| within "this loop over tl.static_range" <|
            unsupported s!"the types after it depend on the number of indices, and {names.missing}"
        return once)

/-- The statements of a list (G 497-507). Triton stops after a `return` of the
list itself. After an `if` with a known condition it goes on, even if the chosen
arm returns. -/
def statements {ε σ} (isReturn : ε → Bool) (visit : σ → ε → m σ) (state : σ) : List ε → m σ
  | [] => pure state
  | s :: rest => do
      let state ← visit state s
      if isReturn s then return state
      statements isReturn visit state rest

end Visits

/-- `tl.static_assert(test, message)` (G 1575-1595). The result names the
constants on which the test depends: it must hold for them. Triton visits the
message only after the test failed and ignores an error in it, so this rule does
not take it. -/
def staticAssert (test : TTy) : Rule (Option Unknowns) :=
  within s!"tl.static_assert of {test}" do
    match test with
    | .py (.bool (.known true)) => return none
    | .py (.bool (.known false)) => reject "the test is false"
    | .py (.bool (.unknown names)) => return some names
    | _ => reject "the test must be a Python bool"

/-- `assert test, message` and `tl.device_assert(test, message, mask)`
(G 1310-1313, C 3079-3101, S 1850-1855). Triton visits all operands. Only `debug`
keeps the test, which must be int1 then. -/
def deviceAssert (debug : Bool) (test : TTy) (message : TTy := .string (.known "")) (mask : TTy := .none) : Rule Unit :=
  within s!"the assertion of {test}{if mask matches .none then "" else s!" with mask={mask}"}" do
    let test ← toTensorCall test
    let mask ← match mask with
      | .none => pure (.tensor .int1)
      | _ => toTensorCall mask
    unless debug do return
    unless message matches .string _ do reject s!"the message is {message}, and it must be a string"
    unless test matches .tensor .int1 do reject "the test must be int1"
    unless mask matches .tensor .int1 do reject "the mask must be int1"

/-- `tl.assume(test)` (C 2987-2991, S 1857-1858). -/
def assume (test : TTy) : Rule Unit :=
  within s!"tl.assume of {test}" do
    unless (← ownType test).1 == .int1 do reject "the test must be int1"

/-- `not x` (S 451-454, C 335). A tensor is read as int1 without a conversion. -/
def not_ (x : TTy) : Rule Plan :=
  within s!"`not` on {x}" do
    if let some truth := pythonTruth x then return .constant (.bool (truth.map not))
    match x with
    | .tensor .int1 | .ptr _ =>
        let use ← castUse x .int1
        return .elementwise ⟨use, use, .int1, .int1, .int1, false⟩
    | _ => reject "it needs int1; compare the value with 0"

/-! ## Names -/

/-- What a name holds after `name = value` (G 707-728): a Python number becomes a
tensor. -/
def assigned (value : TTy) : Rule TTy :=
  within s!"the assignment of {value}" do
    match value with
    | .py n => return .tensor (← toTensor n).elem
    | .string _ => reject "a string cannot be assigned to a name"
    | .tuple parts => return .tuple (← parts.attach.mapM fun ⟨t, _⟩ => assigned t)
    | t => return t
termination_by sizeOf value

/-- What a name holds before a branch or a loop. -/
structure Held where
  type : TTy
  /-- The name is a `tl.constexpr` parameter or a `tl.static_range` index, and
  nothing was assigned to it since. A Python number in a name always is. -/
  constexpr : Bool := type matches .py _
  deriving Repr

/-- Triton holds the value as one of its own objects. After an assignment None
and a dtype are plain Python values. -/
private def isTritonValue : TTy → Bool
  | .none | .dtype _ | .string _ => false
  | _ => true

mutual
private def sameType : TTy → TTy → Bool
  | .tensor a, .tensor b | .ptr a, .ptr b | .blockPtr a, .blockPtr b => a == b
  | .py _, .py _ => true
  | .tuple as, .tuple bs => sameTypes as bs
  | _, _ => false
private def sameTypes : List TTy → List TTy → Bool
  | [], [] => true
  | a :: as, b :: bs => sameType a b && sameTypes as bs
  | _, _ => false
end

mutual
/-- The compiled program has the same types for both. -/
private def sameLowered : TTy → TTy → Bool
  | .tensor a, .tensor b => a.sameBits b
  | .ptr a, .ptr b | .blockPtr a, .blockPtr b => (memoryElem a).sameBits (memoryElem b)
  | .tuple as, .tuple bs => sameLoweredAll as bs
  | _, _ => false
private def sameLoweredAll : List TTy → List TTy → Bool
  | [], [] => true
  | a :: as, b :: bs => sameLowered a b && sameLoweredAll as bs
  | _, _ => false
end

/-- A name after an `if` that is decided when the kernel runs (G 797-852).
`before` is its type before the `if`, `then_` and `else_` the types that the arms
assign, `none` where it is not assigned. `identical` says that both arms leave the
very same value. The result is `none` if the name has no value afterwards. -/
def joinBranches (name : String) (before : Option Held) (then_ else_ : Option TTy) (identical : Bool := false) :
    Rule (Option Held) :=
  within s!"the values of `{name}` after this `if`" do
    let agree (a b : TTy) : Rule (Option Held) := do
      unless isTritonValue a && isTritonValue b do reject "both arms must assign a tensor or a pointer"
      unless sameType a b do reject s!"it is {a} in one arm and {b} in the other"
      return some { type := a }
    match then_, else_ with
    | none, none => return before
    | _, _ =>
      match before with
      | some ⟨old, constexpr⟩ =>
          if constexpr && !identical then reject s!"it is {old}, a compile-time constant, and cannot change here"
          if isTritonValue old && !identical then
            for new in [then_.getD old, else_.getD old] do
              unless sameType old new do reject s!"it was {old} before and becomes {new}"
            return before
          match then_, else_ with
          | some a, some b => agree a b
          | _, _ => return before
      | none => match then_, else_ with
          | some a, some b => agree a b
          | _, _ => return none

/-- A name after a `for` or `while` whose body assigns `after` (G 453-491,
1077-1085). It keeps its type. The parts of a tuple may change their sign,
because Triton compares only the compiled types; they keep the type before the
loop. -/
def loopCarried (name : String) (before : Option Held) (after : Option TTy) : Rule (Option Held) :=
  within s!"the change of `{name}` in this loop" do
    match before, after with
    | none, _ => return none
    | some _, none => return before
    | some ⟨old, constexpr⟩, some new =>
        unless isTritonValue old && !constexpr && isTritonValue new do
          reject s!"it is {old} before the loop and cannot change in it"
        let kept := match old, new with
          | .tuple _, .tuple _ => sameLowered old new
          | _, _ => sameType old new
        unless kept do reject s!"it is {old} before the loop and becomes {new}"
        return before

/-! ## dtype parameters -/

/-- A value that may differ with the dtype parameters of a kernel: one entry for
each of the six dtypes of a parameter. -/
inductive Family (α : Type) where
  | same (value : α)
  | byDType (parameter : Lean.Name) (fp64 fp32 fp16 bf16 fp8e4nv fp8e5 : Family α)
  deriving Repr

namespace Family

abbrev Assignment := Lean.Name → FloatDType

def eval {α} (assignment : Assignment) : Family α → α
  | .same x => x
  | .byDType p a b c d e f => match assignment p with
    | .real => a.eval assignment | .fp32 => b.eval assignment | .fp16 => c.eval assignment
    | .bf16 => d.eval assignment | .f8e4 => e.eval assignment | .f8e5 => f.eval assignment

def parameters {α} : Family α → List Lean.Name
  | .same _ => []
  | .byDType p a b c d e f =>
      [p] ∪ a.parameters ∪ b.parameters ∪ c.parameters ∪ d.parameters ∪ e.parameters ∪ f.parameters

/-- The element type of a dtype parameter. -/
def ofParameter (parameter : Lean.Name) : Family Elem :=
  let entry (d : FloatDType) := Family.same (Elem.ofFloatDType d)
  .byDType parameter (entry .real) (entry .fp32) (entry .fp16) (entry .bf16) (entry .f8e4) (entry .f8e5)

/-- One function of the assignment as a family. -/
def tabulate {α} (parameters : List Lean.Name) (f : Assignment → α) : Family α :=
  go parameters fun _ => .real
where
  go : List Lean.Name → Assignment → Family α
    | [], assignment => .same (f assignment)
    | p :: rest, assignment =>
        let entry (d : FloatDType) := go rest fun q => if q == p then d else assignment q
        .byDType p (entry .real) (entry .fp32) (entry .fp16) (entry .bf16) (entry .f8e4) (entry .f8e5)

/-- The results if there is one for every dtype. An error says for which dtypes
it arises. -/
def all {α} : Family (Rule α) → Rule (Family α)
  | .same x => return .same (← x)
  | .byDType p a b c d e f => do
      let entry (d : FloatDType) (x : Rule (Family α)) : Rule (Family α) :=
        match x with
        | .error r => .error { r with subject := s!"{r.subject} for {p} = {Elem.ofFloatDType d}" }
        | ok => ok
      return .byDType p (← entry .real a.all) (← entry .fp32 b.all) (← entry .fp16 c.all) (← entry .bf16 d.all)
        (← entry .f8e4 e.all) (← entry .f8e5 f.all)

/-- A rule with one operand, for every dtype. -/
def lift {α β} (rule : α → Rule β) (x : Family α) : Family (Rule β) :=
  tabulate x.parameters fun s => rule (x.eval s)

/-- A rule with two operands, for every dtype. -/
def lift₂ {α β γ} (rule : α → β → Rule γ) (x : Family α) (y : Family β) : Family (Rule γ) :=
  tabulate (x.parameters ∪ y.parameters) fun s => rule (x.eval s) (y.eval s)

/-- A rule that visits its operands itself, for every dtype of the kernel's dtype
`parameters`. What it visits may differ from dtype to dtype. -/
def liftVisits {ε α β} (parameters : List Lean.Name) (rule : (ε → Rule α) → Rule β)
    (visit : ε → Family (Rule α)) : Family (Rule β) :=
  tabulate parameters fun s => rule fun operand => (visit operand).eval s

end Family

end VeriTile.Triton.DSL.Types
