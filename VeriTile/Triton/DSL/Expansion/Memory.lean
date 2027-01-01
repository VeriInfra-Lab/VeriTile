/-
VeriTile.Triton.DSL.Expansion.Memory

Memory-surface expansion helpers.
-/

import VeriTile.Triton.DSL.Expansion.Common
import VeriTile.Triton.DSL.Expansion.PythonIndex
import VeriTile.Triton.Core.SignedCast

open Lean

namespace VeriTile.Triton.DSL

/-- `cache_modifier=` and `volatile=` on `tl.load`/`tl.store` are cache and
ordering hints with no effect on single-program memory semantics. Triton 3.7.1
accepts only these literal values and raises an error for any other. -/
def checkMemoryHint (op : String) (name : String) (val : TSyntax `tritonExpr) : MacroM Unit := do
  match name with
  | "cache_modifier" =>
      let allowed := if op == "tl.load" then ["", ".ca", ".cg", ".cv"] else ["", ".wb", ".cg", ".cs", ".wt"]
      match val with
      | `(tritonExpr| $s:str) =>
          unless allowed.contains s.getString do
            Macro.throwError s!"{op}: Triton 3.7.1 does not support cache_modifier \"{s.getString}\""
      | _ => Macro.throwError s!"{op}: cache_modifier must be a string literal"
  | _ =>
      match val with
      | `(tritonExpr| True) | `(tritonExpr| False) | `(tritonExpr| true) | `(tritonExpr| false) => pure ()
      | _ => Macro.throwError s!"{op}: volatile must be True or False"


/-- The cache modifier that a load names. -/
private def cacheModifier? (kwargs : TSyntaxArray `tritonMemKwarg) : Option String :=
  kwargs.findSome? fun kw => match kw with
    | `(tritonMemKwarg| cache_modifier=$modifier:str) => some modifier.getString
    | `(tritonMemKwarg| $name:ident = $modifier:str) =>
        if name.getId.getString! == "cache_modifier" then some modifier.getString else none
    | _ => none

/-- Whether a load has `volatile=True`. -/
private def isVolatile (kwargs : TSyntaxArray `tritonMemKwarg) : MacroM Bool :=
  kwargs.anyM fun kw => match kw with
    | `(tritonMemKwarg| volatile=True) => pure Bool.true
    | `(tritonMemKwarg| $name:ident = $value:tritonExpr) => match value with
        | `(tritonExpr| True) | `(tritonExpr| true) => pure (name.getId.getString! == "volatile")
        | _ => pure Bool.false
    | _ => pure Bool.false

private def numArrayAsNatListTerm (axes : TSyntaxArray `num) :
    MacroM (TSyntax `term) := do
  let axisTerms : Array (TSyntax `term) :=
    axes.map fun n => (⟨n.raw⟩ : TSyntax `term)
  let rec go : List (TSyntax `term) → MacroM (TSyntax `term)
    | [] => `(([] : List Nat))
    | d :: rest => do
        let tail ← go rest
        `(($d : Nat) :: $tail)
  go axisTerms.toList

/-- A literal at a signed element type keeps its low bits, read as signed. -/
private def wrapOther (dtype : DInfo) (v : Int) : Int :=
  let width : Option Nat := match dtype with
    | .int8 => some 8
    | .int32 => some 32
    | _ => none
  match width with
  | some w =>
      let m := v % (2 ^ w : Int)
      if m ≥ (2 ^ (w - 1) : Int) then m - 2 ^ w else m
  | none => v

private def intConst (v : Int) : MacroM (TSyntax `term) := do
  let t : TSyntax `term := ⟨Syntax.mkNumLit (toString v.natAbs)⟩
  if v < 0 then `(Op.constInt (-($t : Int))) else `(Op.constInt ($t : Int))

/-- The integer Triton 3.7.1 gives a Python float `other` on an integer load.
The float is an fp32 constant and the conversion to the element type
(`fptosi`, `fptoui`) truncates it toward zero: 2.5 is 2 and -0.5 is 0. `none`
for a literal outside the fp32 range. -/
private def truncatedOther? (negative : Bool) (literal : Syntax) : Option Int :=
  match literalRational? literal with
  | some (_, n, d) =>
      if n == 0 then some 0
      else match pythonFloatAsFP32? n d with
        | some (a, b) => let q : Int := Int.ofNat (a / b); some (if negative then -q else q)
        -- Below the normal range the constant is zero or subnormal.
        | none => if n * 2 ^ 126 < d then some 0 else none
  | none => none

/-- A written Python float, with its sign. -/
private def floatLiteral? (e : TSyntax `tritonExpr) : Option (Bool × Syntax) :=
  match e with
  | `(tritonExpr| $x:scientific) => some (Bool.false, x.raw)
  | `(tritonExpr| -$x:scientific) => some (Bool.true, x.raw)
  | _ => none

/-- The truncated value of a float `other`, when the element type holds it.
The conversion of a value the type does not hold has no defined result in
Triton (LLVM poison), so it is rejected. `bounds?` is the range of the
storage type named on the load. The integer carriers `.int` and `.nat` do
not record a width; without a named type their bounds are those of the
narrowest type they stand for (int16, uint8). -/
private def floatOtherValue (dtype : DInfo) (negative : Bool) (literal : Syntax)
    (bounds? : Option (Int × Int) := none) : MacroM Int := do
  let some v := truncatedOther? negative literal
    | Macro.throwError "tl.load: a float `other` outside the fp32 range has no defined conversion to an integer element type"
  let (lo, hi) : Int × Int := bounds?.getD <| match dtype with
    | .int8 | .bool => (-128, 127)
    | .int32 => (-2 ^ 31, 2 ^ 31 - 1)
    | .nat => (0, 255)
    | _ => (-2 ^ 15, 2 ^ 15 - 1)
  unless lo ≤ v && v ≤ hi do
    Macro.throwError "tl.load: the float `other` does not fit the integer element type; Triton's conversion of it has no defined value"
  return v

/-- The value range of an integer storage type named on a load. -/
private def storageBounds? : TSyntax `tritonDType → Option (Int × Int)
  | `(tritonDType| tl.int8) => some (-2 ^ 7, 2 ^ 7 - 1)
  | `(tritonDType| tl.int16) => some (-2 ^ 15, 2 ^ 15 - 1)
  | `(tritonDType| tl.int32) => some (-2 ^ 31, 2 ^ 31 - 1)
  | `(tritonDType| tl.int64) => some (-2 ^ 63, 2 ^ 63 - 1)
  | `(tritonDType| tl.uint8) => some (0, 2 ^ 8 - 1)
  | `(tritonDType| tl.uint16) => some (0, 2 ^ 16 - 1)
  | `(tritonDType| tl.uint32) => some (0, 2 ^ 32 - 1)
  | `(tritonDType| tl.uint64) => some (0, 2 ^ 64 - 1)
  | _ => none

private def expandLoadOtherAs? (dtype : DInfo) (e : TSyntax `tritonExpr)
    (bounds? : Option (Int × Int) := none) :
    MacroM (Option EOut) := do
  if let some (negative, literal) := floatLiteral? e then
    match dtype with
    | .nat =>
        let v ← floatOtherValue dtype negative literal bounds?
        let n : TSyntax `num := Syntax.mkNumLit (toString v.toNat)
        return some ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩
    | .int | .int8 | .int32 =>
        let v ← floatOtherValue dtype negative literal bounds?
        return some ⟨← intConst v, dtype, SInfo.scalar, none, none⟩
    | .bool =>
        -- An int1 element is stored as a byte: the float becomes a byte and
        -- the loaded byte is compared with zero.
        let v ← floatOtherValue dtype negative literal
        let b ← if v != 0 then `(Bool.true) else `(Bool.false)
        return some ⟨← `(Op.constBool $b), .bool, SInfo.scalar, none, none⟩
    | _ => pure ()
  match dtype with
  | .nat =>
      match e with
      | `(tritonExpr| $n:num) =>
          pure (some ⟨← `(Op.constNat $n), .nat, SInfo.scalar, none, none⟩)
      | `(tritonExpr| 0.0) =>
          pure (some ⟨← `(Op.constNat 0), .nat, SInfo.scalar, none, none⟩)
      | _ => pure none
  | .int | .int8 | .int32 =>
      match e with
      -- Triton 3.7.1 converts a literal `other` to the element type and keeps
      -- its low bits: `other=300` on int8 is 44, `-129` is 127, and
      -- `3000000000` on int32 is -1294967296.
      | `(tritonExpr| $n:num) =>
          let v := wrapOther dtype (Int.ofNat n.getNat)
          pure (some ⟨← intConst v, dtype, SInfo.scalar, none, none⟩)
      | `(tritonExpr| -$n:num) =>
          let v := wrapOther dtype (-(Int.ofNat n.getNat))
          pure (some ⟨← intConst v, dtype, SInfo.scalar, none, none⟩)
      | `(tritonExpr| 0.0) =>
          pure (some ⟨← `(Op.constInt 0), dtype, SInfo.scalar, none, none⟩)
      | `(tritonExpr| $($t:term)) =>
          -- A dynamic integer is not certified to fit the pointer element
          -- type. Keep its wide carrier until the implicit load conversion.
          pure (some ⟨← `(Op.constInt $t), .int, SInfo.scalar, none, none⟩)
      | _ => pure none
  | .bool =>
      -- An int1 element is stored as a byte. Triton 3.7.1 truncates an
      -- integer literal to that byte (`trunci i32 to i8`) and compares the
      -- loaded byte with zero: 2 and -1 are true, 256 is false.
      let byte (v : Int) : MacroM (Option EOut) := do
        let b ← if v % 256 != 0 then `(Bool.true) else `(Bool.false)
        pure (some ⟨← `(Op.constBool $b), .bool, SInfo.scalar, none, none⟩)
      match e with
      | `(tritonExpr| $n:num) => byte (Int.ofNat n.getNat)
      | `(tritonExpr| -$n:num) => byte (-(Int.ofNat n.getNat))
      | `(tritonExpr| $($t:term)) =>
          pure (some ⟨← `(Op.constBool $t), .bool, SInfo.scalar, none, none⟩)
      | _ => pure none
  | _ =>
      pure none

private partial def isNoneSyntax (stx : Syntax) : Bool :=
  match stx with
  | Syntax.atom _ val => val == "None"
  | Syntax.ident _ _ name _ => name == `None
  | Syntax.node _ _ args => args.any isNoneSyntax
  | _ => Bool.false

private def isNoneExpr (e : TSyntax `tritonExpr) : Bool :=
  isNoneSyntax e.raw

/-- A mask is a Bool. A Python integer reads as a float in the expansion. -/
def ensureMask (mask : TSyntax `tritonExpr) (dtype : DInfo) (ctx : String) : MacroM Unit := withRef mask do
  if dtype != .bool && (pythonIntegerLiteralValue? mask).isSome then
    Macro.throwError s!"{ctx}: a Bool is needed here, got an integer"
  ensureDType .bool dtype ctx

/-- A missing Python mask is exactly None (possibly parenthesized), never an
arbitrary expression containing that token. -/
partial def isNoneMask (e : TSyntax `tritonExpr) : Bool :=
  if e.raw.getKind == choiceKind then isNoneMask ⟨e.raw[0]⟩ else
  match e with
  | `(tritonExpr| None) => Bool.true
  | `(tritonExpr| ($inner:tritonExpr)) => isNoneMask inner
  | _ => Bool.false

private def dtypeName : DInfo → String
  | .real => "real"
  | .fp32 => "fp32"
  | .fp16 => "fp16"
  | .bf16 => "bf16"
  | .f8e4 => "f8e4"
  | .f8e5 => "f8e5"
  | .int => "int"
  | .int8 => "int8"
  | .int32 => "int32"
  | .nat => "nat"
  | .bool => "bool"
  | .ptr => "ptr"
  | .blockPtr => "blockPtr"
  | .floatVar name => name

/-- The value of the Python number `source`, expanded as `e`, that Triton 3.7.1
makes a tensor and converts to fp32 or, with `fp64`, to fp64. A Python float in
the normal fp32 range is an fp32 tensor: its fp32 value replaces a literal that
fp32 does not hold exactly, and a constexpr float carries the fp32 rounding in
its term. A Python integer is an integer tensor and is converted once, so fp64
holds it as written. Other values are returned unchanged. -/
def pythonNumberThroughFP32 (env : Env) (source : TSyntax `tritonExpr) (e : EOut)
    (fp64 : Bool) : MacroM EOut := do
  if e.dtype != .real || e.computeDType?.isSome then return e
  match e.term with
  | `(Op.const $v) =>
      if fp64 && integerLiteralTerm v then return e
      let constexprFloat := (namedPythonFloat? source).isSome ||
        (source.raw[0].isIdent && env.realConstants.contains source.raw[0].getId.toString)
      let changed := match literalRational? v with
        | some (_, n, d) => match pythonFloatAsFP32? n d with
          | some v32 => !sameRational v32 (n, d)
          | none => Bool.false
        | none => constexprFloat
      unless changed do return e
      return { e with term := ← `(Op.castFloat FloatDType.fp32 FloatDType.real
        (Op.constFloat FloatDType.fp32 $v)) }
  | _ => return e

/-- The place in Triton's order of the floating element type that `other=` is
converted to, when `other` is a choice on constexprs with a Python number on some
path and a tensor on another, or, for fp64, numbers alone. -/
private def loadedChoice? (env : Env) (fp64 : Bool) (dtype : DInfo)
    (other : TSyntax `tritonExpr) : Option Nat := do
  let values ← staticValues? env (withoutSign other)
  unless values.any (isPythonNumber env) do none
  let rank ← match dtype with
    | .bf16 => some 0
    | .fp16 => some 1
    | .fp32 => some 2
    | .real => if fp64 then some 3 else none
    | _ => none
  if rank != 3 && values.all (isPythonNumber env) then none else some rank

/-- `elementType` is the element type of the pointer. A load whose `dtype=` is
written has it there already. -/
partial def expandLoad (expandExpr : ExprExpander)
    (expandStaticPtrExpr : StaticPtrExpander) (env : Env)
    (p : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg)
    (defaultDType : Option DInfo := none)
    (positionalMask : Option (TSyntax `tritonExpr) := none)
    (fp64Storage : Bool := Bool.false) (elementType : Option (TSyntax `tritonDType) := none) :
    MacroM EOut := do
  let mut maskTerm : Option (TSyntax `term × SInfo) := none
  let mut maskRef : Syntax := .missing
  let mut maskSeen := positionalMask.isSome
  match positionalMask with
  | none => pure ()
  | some mask => do
      unless isNoneMask mask do
        let mask' ← expandExpr env mask
        ensureMask mask mask'.dtype "tl.load mask"
        maskRef := mask
        maskTerm := some (mask'.term, mask'.shape)
  let mut otherSyntax : Option (TSyntax `tritonExpr) := none
  let mut dtype? : Option DInfo := none
  -- The storage type as written; it names the integer width, which `dtype?` does not.
  let mut storage? : Option (TSyntax `tritonDType) := none
  let mut elementType? : Option IntegerType := none
  let mut boundaryCheck? : Option (TSyntax `term) := none
  let mut boundaryAxes : List Nat := []
  let mut paddingOption? : Option String := none
  let mut padding : TSyntax `term ← `(PaddingOption.unspecified)
  for kw in kwargs do
    match kw with
    | `(tritonMemKwarg| boundary_check=$axes:term) =>
        if boundaryCheck?.isSome then
          Macro.throwError "tl.load: duplicate `boundary_check=` kwarg"
        boundaryCheck? := some axes
    | `(tritonMemKwarg| boundary_check=($axes:term)) =>
        if boundaryCheck?.isSome then
          Macro.throwError "tl.load: duplicate `boundary_check=` kwarg"
        boundaryCheck? := some axes
    | `(tritonMemKwarg| boundary_check=([$axes:num,*] : $_ty:term)) =>
        if boundaryCheck?.isSome then
          Macro.throwError "tl.load: duplicate `boundary_check=` kwarg"
        boundaryCheck? := some (← numArrayAsNatListTerm axes)
        boundaryAxes := axes.getElems.toList.map (·.getNat)
        unless boundaryAxes.eraseDups.length == boundaryAxes.length do
          Macro.throwError "tl.load: a dimension is repeated in `boundary_check`; Triton rejects this"
    | `(tritonMemKwarg| boundary_check=($axes:num,*)) =>
        if boundaryCheck?.isSome then
          Macro.throwError "tl.load: duplicate `boundary_check=` kwarg"
        boundaryCheck? := some (← numArrayAsNatListTerm axes)
        boundaryAxes := axes.getElems.toList.map (·.getNat)
        unless boundaryAxes.eraseDups.length == boundaryAxes.length do
          Macro.throwError "tl.load: a dimension is repeated in `boundary_check`; Triton rejects this"
    | `(tritonMemKwarg| padding_option=$value:str) =>
        if paddingOption?.isSome then
          Macro.throwError "tl.load: duplicate `padding_option=` kwarg"
        paddingOption? := some value.getString
        padding := ← paddingOptionTerm value.getString
    | `(tritonMemKwarg| eviction_policy="evict_last") =>
        pure ()
    | `(tritonMemKwarg| eviction_policy="evict_first") =>
        -- Cache-eviction hint only; no semantic content.
        pure ()
    | `(tritonMemKwarg| eviction_policy=$policy:str) =>
        unless ["", "evict_first", "evict_last"].contains policy.getString do
          Macro.throwError ("tl.load: eviction policy `" ++ policy.getString ++ "` is not supported; Triton rejects this")
    | `(tritonMemKwarg| cache_modifier=$modifier:str) =>
        unless ["", ".ca", ".cg", ".cv"].contains modifier.getString do
          Macro.throwError ("tl.load: cache modifier `" ++ modifier.getString ++ "` is not supported; Triton rejects this")
    | `(tritonMemKwarg| volatile=True) | `(tritonMemKwarg| volatile=False) =>
        pure ()
    | `(tritonMemKwarg| tl.__element_type=$dt:tritonDType) =>
        elementType? := dtypeIntegerType? dt
    | `(tritonMemKwarg| $name:ident = $dt:tritonDType) =>
        unless name.getId.getString! == "dtype" do
          Macro.throwError
            ("tl.load: unknown kwarg `" ++ name.getId.toString ++
             "`. Only `mask`, `other`, `dtype`, `boundary_check`, `padding_option`, and `eviction_policy` are recognized.")
        if dtype?.isSome then
          Macro.throwError "tl.load: duplicate `dtype=` kwarg"
        dtype? := some (← expandStorageDType dt)
        storage? := some dt
    | `(tritonMemKwarg| $name:ident = $val:tritonExpr) =>
        match name.getId.getString! with
        | "mask"  =>
            if maskSeen then Macro.throwError "tl.load: duplicate `mask=` argument"
            maskSeen := Bool.true
            unless isNoneMask val do
              let val' ← expandExpr env val
              ensureMask val val'.dtype "tl.load mask"
              maskRef := val
              maskTerm := some (val'.term, val'.shape)
        | "other" =>
            otherSyntax := some val
        | "dtype" =>
            if dtype?.isSome then
              Macro.throwError "tl.load: duplicate `dtype=` kwarg"
            dtype? := some (← expandStorageDTypeExpr val)
        | "cache_modifier" | "volatile" =>
            checkMemoryHint "tl.load" name.getId.getString! val
        | unknown =>
            let msg : String :=
              "tl.load: unknown kwarg `" ++ unknown ++
              "`. Only `mask`, `other`, `dtype`, `boundary_check`, `padding_option`, `cache_modifier`, `eviction_policy` and `volatile` are recognized."
            Macro.throwError msg
    | other => ErrorText.unsupported other.raw "argument"
  if ← isVolatile kwargs then
    if let some modifier := cacheModifier? kwargs then
      if [".ca", ".cg"].contains modifier then
        Macro.throwError s!"tl.load: `volatile=True` with cache_modifier \"{modifier}\"; Triton does not compile this"
  let explicitOrDefaultDType := dtype?.orElse (fun _ => defaultDType)
  let loadDType (spDType? : Option DInfo := none) : DInfo :=
    explicitOrDefaultDType.orElse (fun _ => spDType?) |>.getD .real
  let mkLoadOutWithDType (outDType : DInfo) (mem mask : TSyntax `term)
      (shape : SInfo) (block : Bool) : MacroM EOut := do
    if !block && paddingOption?.any (fun value => !value.isEmpty) then
      Macro.throwError "tl.load: nonempty `padding_option` requires a block pointer"
    -- A lane that reads no memory holds an unspecified value of the element
    -- type: a masked-off lane without `other`, and a lane of a block pointer
    -- outside its tensor without padding. An integer load records the type.
    let undefinedLane := match mask with
      | `(MaskOpt.mask $_) => Bool.true
      | _ => block && boundaryCheck?.isSome && paddingOption?.all (·.isEmpty)
    let integerType? : Option IntegerType :=
      if !undefinedLane || ![DInfo.int, .int8, .int32, .nat].contains outDType then none
      else elementType? <|> storage?.bind dtypeIntegerType? <|>
        match outDType with
        | .int8 => some (.tensor Bool.true 8)
        | .int32 => some (.tensor Bool.true 32)
        | _ => none
    let loadPadding ← match integerType? with
      | some (.tensor signed width) => do
          let type ← intTypeTerm signed width
          `(PaddingOption.unspecifiedInt $type)
      -- Any other load of an ordinary pointer has no use for the option.
      | _ => if block then pure padding else `(PaddingOption.zero)
    if block && paddingOption? == some "nan" &&
        !([DInfo.real, .fp32, .fp16, .bf16, .f8e4, .f8e5].contains outDType) then
      Macro.throwError "tl.load: padding option `nan` is not supported for integer block pointers; Triton rejects this"
    match outDType with
    | .fp32 =>
        let algTerm ← `(Op.load TileDType.real $mem $mask $loadPadding)
        pure ⟨algTerm, .real, shape,
          some (← fp32ComputeLoadExpr mem mask loadPadding), some .fp32⟩
    | .real =>
        let algTerm ← `(Op.load TileDType.real $mem $mask $loadPadding)
        if dtype? == some .real then
          pure ⟨algTerm, .real, shape, some (← fp64ComputeExpr algTerm), some .real⟩
        else pure ⟨algTerm, .real, shape, none, none⟩
    | _ =>
        let dt ← outDType.term
        pure ⟨← `(Op.load $dt $mem $mask $loadPadding), outDType, shape, none, none⟩
  let staticPtr? ←
    if boundaryCheck?.isSome then
      pure none
    else
      expandStaticPtrExpr env p
  let outDType := loadDType (staticPtr?.bind (fun sp => sp.regionDType?))
  -- Signed storage read through the natural carrier is not the type of its values.
  storage? := storage? <|> elementType.filter fun type =>
    outDType != .nat || (dtypeIntegerType? type matches some (.tensor Bool.false _))
  let mkLoadOut (mem mask : TSyntax `term) (shape : SInfo) (block : Bool := Bool.false) : MacroM EOut := do
    mkLoadOutWithDType outDType mem mask shape block
  if let some boundaryCheck := boundaryCheck? then
    if maskTerm.isSome || otherSyntax.isSome then
      Macro.throwError "tl.load: block-pointer `boundary_check` cannot be combined with `mask` or `other`"
    let p' ← expandExpr env p
    withRef p <| ensureDType .blockPtr p'.dtype "tl.load block pointer"
    let rank := match p'.shape with | .dims dims => dims.length
    if boundaryAxes.any (· ≥ rank) then
      Macro.throwError "tl.load: `boundary_check` names a dimension the block pointer does not have; Triton rejects this"
    return ← mkLoadOut (← `(MemAccess.blockPtr $p'.term $boundaryCheck)) (← `(MaskOpt.none)) p'.shape Bool.true
  let otherIsNone := otherSyntax.any isNoneExpr
  let otherTerm ←
    match otherSyntax with
    | none => pure none
    | some other => do
        if isNoneExpr other then
          pure none
        else do
          -- `other` is converted to the element type: a value of another integer
          -- type keeps its low bits.
          let other ← match storage?.bind dtypeIntegerType? with
            | some (.tensor signed width) =>
                let some type := storage? | pure other
                if ![DInfo.int, .nat].contains outDType then pure other
                else if let some value := writtenIntegerValue? other then
                  let low := value % (2 ^ width : Int)
                  let low := if signed && low ≥ 2 ^ (width - 1) then low - 2 ^ width else low
                  if low == value then pure other
                  else
                    let digits : TSyntax `num := ⟨Syntax.mkNumLit (toString low.natAbs)⟩
                    if low < 0 then `(tritonExpr| -$digits:num) else `(tritonExpr| $digits:num)
                else match operandInteger? env other with
                  | some (.tensor signed' width') =>
                      if signed == signed' && width' ≤ width then pure other
                      else `(tritonExpr| tl.cast($other:tritonExpr, $type:tritonDType))
                  | some .python =>
                      if width ≥ 32 then pure other
                      else `(tritonExpr| tl.cast(tl.full([], $other:tritonExpr, tl.int32), $type:tritonDType))
                  | _ => pure other
            | _ => pure other
          let source := other
          -- A choice on constexprs with a Python number in it is converted as
          -- `tl.cast` converts it (`typedNumberChoice?`).
          let fp64 : Bool := outDType == .real && (dtype? == some .real || fp64Storage)
          let other ← match loadedChoice? env fp64 outDType other with
            | some rank => do
                let type ← floatDTypeOfRank rank
                `(tritonExpr| tl.cast($other, $type:tritonDType))
            | none =>
                if fp64 then pure ((← float64Tensor? other).getD other) else
                -- An integer that fp32 may not hold, with a float on another path.
                let values := (staticValues? env (withoutSign other)).getD []
                let large (e : TSyntax `tritonExpr) : Bool := operandInteger? env e == some .python &&
                  !(integerLiteral? e).any (·.natAbs ≤ 2 ^ 24)
                if [DInfo.int, .int8, .int32, .nat].contains outDType && values.any large &&
                    values.any (fun e => (operandInteger? env e).isNone) then Macro.throwErrorAt other choicePerPath
                pure other
          -- A named integer takes the element type, as a written one does.
          let other ←
            if [DInfo.int, .int8, .int32, .nat].contains outDType then
              match ← namedPythonInteger? env other with
              | some (term, Bool.true) => `(tritonExpr| $($term))
              | _ => pure other
            else if outDType == .bool then pure other
            else pure ((← namedRealNumber? env other).getD other)
          -- An int1 element is a byte in memory, compared with zero when read:
          -- an integer that is no literal is converted to that byte.
          let other ←
            if outDType == .bool && (writtenIntegerValue? other).isNone &&
                (operandInteger? env other matches some (.tensor _ _) | some .python) then
              `(tritonExpr| tl.cast($other, tl.int8) != 0)
            else pure other
          -- A Python float that is not written out is an fp32 constant, converted
          -- to the element type (to a byte for int1).
          let other ←
            if (floatLiteral? other).isNone && (env.oneTypeOf? other matches some (.py (.float _))) then
              match outDType with
              | .bool => `(tritonExpr| tl.cast($other, tl.int8) != 0)
              | .int8 => `(tritonExpr| tl.cast($other, tl.int8))
              | .int32 => `(tritonExpr| tl.cast($other, tl.int32))
              | .int | .nat => match storage? with
                  | some type => `(tritonExpr| tl.cast($other, $type:tritonDType))
                  | none => pure other
              | _ => pure other
            else pure other
          let other' ←
            match ← expandLoadOtherAs? outDType other (storage?.bind storageBounds?) with
            | some out => pure out
            | none => expandExpr env other
          -- Any other value of another type is converted as `tl.cast` does it.
          let integral (dtype : DInfo) : Bool := [DInfo.nat, .int, .int8, .int32, .bool].contains dtype
          let narrow (dtype : DInfo) : Bool := [DInfo.fp16, .bf16, .f8e4, .f8e5].contains dtype
          let other' ← match storage? with
            | none => pure other'
            | some type =>
                let differs : Bool := match outDType with
                  | .int | .nat => integral other'.dtype && other'.dtype != outDType
                  | .bool | .int8 | .int32 => Bool.false
                  | .fp32 => other'.dtype == .bool
                  | .real => integral other'.dtype || narrow other'.dtype
                  | _ => integral other'.dtype
                if differs then expandExpr env (← `(tritonExpr| tl.cast($other, $type:tritonDType)))
                else pure other'
          -- A float tensor `other` on an integer load is converted to the
          -- element type as a cast converts it (`fptosi`); on an int1 load it
          -- becomes a byte that is compared with zero.
          let other' ←
            if ![DInfo.real, .fp32, .fp16, .bf16].contains other'.dtype then pure other'
            else match outDType with
              | .real =>
                  -- The parts computed in fp32 and in fp64 keep their precision.
                  if dtype? == some .real || fp64Storage then
                    pure { other' with term := ← other'.ownPrecisionTerm }
                  else pure other'
              | .int8 => expandExpr env (← `(tritonExpr| tl.cast($other, tl.int8)))
              | .int32 => expandExpr env (← `(tritonExpr| tl.cast($other, tl.int32)))
              | .bool => expandExpr env (← `(tritonExpr| tl.cast($other, tl.int8) != 0))
              | .int | .nat =>
                  -- int16, int64 and the unsigned types: the width is the
                  -- storage type named on the load.
                  match storage? with
                  | some dt =>
                      if (storageBounds? dt).isSome then
                        expandExpr env (← `(tritonExpr| tl.cast($other, $dt:tritonDType)))
                      else pure other'
                  | none => pure other'
              | _ => pure other'
          -- `other=0.1` for fp64 storage is the fp32 value of 0.1 widened.
          -- (Narrow storage already takes the fp32 value where rounding
          -- through fp32 differs.)
          let other' ← do
            if !fp64 then pure other'
            else pythonNumberThroughFP32 env source other' (fp64 := Bool.true)
          -- Triton converts `other` to the pointer element dtype, including
          -- signed integer narrowing before a masked value enters the program.
          -- fp32 uses the existing real-carrier compute-load representation.
          let other' ← match outDType with
            | .fp16 | .bf16 | .f8e4 | .f8e5 | .floatVar _ =>
                coerceFloatOperand outDType other'
            | .int8 | .int32 => do
                if other'.dtype == outDType then pure other'
                else do
                  let value ← match other'.dtype with
                    | .int | .int8 | .int32 => pure other'.term
                    | .nat => `(Op.castNatToInt $other'.term)
                    | .bool => `(Op.boolToInt $other'.term)
                    | _ => Macro.throwError "tl.load: signed integer other requires an integer or Bool expression"
                  let width : TSyntax `term ← if outDType == .int8 then `(8) else `(32)
                  -- A constant has no evaluation effects. Fold its signed
                  -- bit interpretation; retain the explicit operation for
                  -- runtime expressions and register references.
                  let narrowed ← match value with
                    | `(Op.constInt $literal) =>
                        `(Op.constInt ((BitVec.ofInt $width $literal).toInt))
                    | _ => `(Op.intToSigned $width $value)
                  pure ⟨narrowed, outDType, other'.shape, none, none⟩
            | .fp32 =>
                -- A narrow float or an integer beside fp32 storage is
                -- converted to fp32.
                if [DInfo.bf16, .fp16, .f8e4, .f8e5, .int, .int8, .int32, .nat].contains other'.dtype then
                  explicitFloatCast .fp32 other'
                else pure other'
            | _ => pure other'
          pure (some (other'.term, other'.dtype, other'.shape, other'.computeDType?))
  if let some (_, otherDType, _, _) := otherTerm then
    unless otherDType == outDType || (outDType == .fp32 && otherDType == .real) do
      Macro.throwError
        ("tl.load other: dtype must match load result dtype (load " ++
          dtypeName outDType ++ ", other " ++ dtypeName otherDType ++ ")")
  match maskTerm, otherTerm with
  | none, none =>
      if otherIsNone then
        Macro.throwError
          "tl.load: `other=None` requires `mask=`. (Triton: `other` is meaningful only when some lanes are masked off.)"
      match staticPtr? with
      | some sp =>
          let r := sp.region
          let off ← accessOffsetTerm sp.offset
          mkLoadOut (← `(MemAccess.region $r $off)) (← `(MaskOpt.none)) sp.shape
      | none =>
          let p' ← expandExpr env p
          if p'.dtype == .blockPtr then
            mkLoadOut (← `(MemAccess.blockPtr $p'.term ([] : List Nat))) (← `(MaskOpt.none)) p'.shape Bool.true
          else
            withRef p <| ensureDType .ptr p'.dtype "tl.load pointer"
            mkLoadOut (← `(MemAccess.ptr $p'.term)) (← `(MaskOpt.none)) p'.shape
  | some (m, mShape), other? =>
      -- The pointer and the mask are broadcast to each other; `other` is then
      -- broadcast to them.
      let lanes (mem : SInfo) : MacroM (SInfo × TSyntax `term × TSyntax `term) := do
        if mem.eq SInfo.scalar && !mShape.eq SInfo.scalar then
          Macro.throwErrorAt maskRef "tl.load: a tensor `mask` for a scalar pointer; Triton rejects this"
        let (_, common) ← broadcastTerm mem mShape "tl.load mask"
        let shape := if mem.sameLengths common then mem else common
        let m' ← coerceShape m mShape shape "tl.load mask"
        let mask ← match other? with
          | none => `(MaskOpt.mask $m')
          | some (o, _, oShape, _) =>
              let o' ← coerceShape o oShape shape "tl.load other"
              `(MaskOpt.maskOther $m' $o')
        pure (shape, m', mask)
      match staticPtr? with
      | some sp =>
          let r := sp.region
          let (shape, m', mask) ← lanes sp.shape
          let offset ← match sp.offset with
            | `(Op.castIntToNat $inner) =>
                let inner ← coerceShape inner sp.shape shape "tl.load pointer"
                `(Op.castIntToNat $inner)
            | offset => coerceShape offset sp.shape shape "tl.load pointer"
          let off ← accessOffsetTerm offset (some m')
          mkLoadOut (← `(MemAccess.region $r $off)) mask shape
      | none =>
          let p' ← expandExpr env p
          withRef p <| ensureDType .ptr p'.dtype "tl.load pointer"
          let (shape, _, mask) ← lanes p'.shape
          let ptr ← coerceShape p'.term p'.shape shape "tl.load pointer"
          mkLoadOut (← `(MemAccess.ptr $ptr)) mask shape
  | none, some _ =>
      Macro.throwError
        "tl.load: `other=` requires `mask=`. (Triton: `other` is meaningful only when some lanes are masked off.)"

/-- Triton 3.7.1 broadcasts only a scalar into a block pointer; a tensor must
have the shape of the block. -/
def ensureBlockValueShape (value block : SInfo) : MacroM Unit := do
  unless value.eq SInfo.scalar || value.sameLengths block do
    Macro.throwError ("tl.store: a value of shape " ++ value.shown ++ " for a block pointer of shape " ++
      block.shown ++ "; Triton broadcasts only a scalar here and rejects this")

/-- A compute expression read at the lanes `index` of the shape `target`. Every
operation in it acts lane by lane, so its operands are read at those lanes. -/
partial def remapCompute (ctx : String) (lanes : SInfo) (index expr : TSyntax `term) :
    MacroM (TSyntax `term) := do
  let target ← lanes.term
  let through (inner : TSyntax `term → MacroM (TSyntax `term)) : MacroM (TSyntax `term) := do
    let position ← inner (← `($index lane))
    `(fun lane => $position)
  match expr with
  | `(($inner:term)) => remapCompute ctx lanes index inner
  | `(ComputeExpr.alg $op) => `(ComputeExpr.alg (Op.remap $target $index $op))
  | `(ComputeExpr.compute $op) => do
      let op ← remapCompute ctx lanes index op
      `(ComputeExpr.compute $op)
  | `(ComputeExpr.isFinite $precision $e) =>
      let e ← remapCompute ctx lanes index e
      `(ComputeExpr.isFinite $precision $e)
  | `(ComputeExpr.fma $precision $ab $abc $a $b $c) =>
      let (same, _) ← broadcastTerm lanes lanes ctx
      let a ← remapCompute ctx lanes (← through fun i => `(Broadcast.leftIndex $ab (Broadcast.leftIndex $abc $i))) a
      let b ← remapCompute ctx lanes (← through fun i => `(Broadcast.rightIndex $ab (Broadcast.leftIndex $abc $i))) b
      let c ← remapCompute ctx lanes (← through fun i => `(Broadcast.rightIndex $abc $i)) c
      `(ComputeExpr.fma $precision $same $same $a $b $c)
  | `(ComputeExpr.fmaTyped $dtype $ab $abc $a $b $c) =>
      let (same, _) ← broadcastTerm lanes lanes ctx
      let a ← remapCompute ctx lanes (← through fun i => `(Broadcast.leftIndex $ab (Broadcast.leftIndex $abc $i))) a
      let b ← remapCompute ctx lanes (← through fun i => `(Broadcast.rightIndex $ab (Broadcast.leftIndex $abc $i))) b
      let c ← remapCompute ctx lanes (← through fun i => `(Broadcast.rightIndex $abc $i)) c
      `(ComputeExpr.fmaTyped $dtype $same $same $a $b $c)
  | `(ComputeOp.alg $precision $op) => `(ComputeOp.alg $precision (Op.remap $target $index $op))
  | `(ComputeOp.const $_) => `(ComputeOp.full $target $expr)
  | `(ComputeOp.full $_ $child) => `(ComputeOp.full $target $child)
  | `(ComputeOp.load $precision $mem $mask $padding) =>
      -- The lanes are read before they are broadcast.
      `(ComputeOp.alg $precision (Op.remap $target $index
        (Op.load (ComputeDType.eraseDType $precision) $mem $mask $padding)))
  | `(ComputeOp.bitcast $src $dst $width $e) =>
      let e ← remapCompute ctx lanes index e
      `(ComputeOp.bitcast $src $dst $width $e)
  | _ => Macro.throwError (ctx ++ ": broadcasting this compute operation is unsupported")

/-- The value a store or an atomic addition writes, at the shape of its
pointer: `algValue` is the broadcast exact value, and a value with its own
precision keeps it. -/
def shapedComputeValue (ctx : String) (v : EOut) (valueExpr : TSyntax `term)
    (target : SInfo) (algValue : TSyntax `term) : MacroM (TSyntax `term) := do
  if v.shape.eq target then return valueExpr
  match v.computeTerm with
  | none => `(ComputeExpr.alg $algValue)
  | some ce =>
    let shape ← target.term
    match ce with
    | `(ComputeExpr.alg $op) =>
        let op ← coerceShape op v.shape target (ctx ++ " value")
        `(ComputeExpr.alg $op)
    | `(ComputeExpr.compute (ComputeOp.alg $precision $value)) =>
        if v.shape.eq SInfo.scalar then
          return ← `(ComputeExpr.compute (ComputeOp.full $shape (ComputeOp.alg $precision $value)))
        let value ← coerceShape value v.shape target (ctx ++ " value")
        `(ComputeExpr.compute (ComputeOp.alg $precision $value))
    | `(ComputeExpr.compute $op) =>
        if v.shape.eq SInfo.scalar then
          return ← `(ComputeExpr.compute (ComputeOp.full $shape $op))
        let (bc, _) ← broadcastTerm v.shape target (ctx ++ " value")
        remapCompute ctx target (← `(Broadcast.leftIndex $bc)) ce
    | _ =>
        let (bc, _) ← broadcastTerm v.shape target (ctx ++ " value")
        remapCompute ctx target (← `(Broadcast.leftIndex $bc)) ce

/-- A pointer has no conversion to the element type of another. -/
def rejectPointerValue (what : String) (dtype : DInfo) : MacroM Unit := do
  if dtype == .ptr || dtype == .blockPtr then
    Macro.throwError s!"{what} is a pointer; Triton converts one only to int64, and in the DSL an address is not a number"

/-- Whether the Triton type of the value `v` stored through a block pointer is
known to differ from the element type. A written integer has the type Triton
gives its value (`literalTensorType?`), a named one is int32, a Python float is
fp32, or fp64 where it is written and outside the normal range of fp32. A value
whose type is not known here is no mismatch. -/
def blockElementMismatch (env : Env) (v : TSyntax `tritonExpr) (v' : EOut) (element : ElementType)
    (signedWidth? : Option Nat) : MacroM Bool := do
  if boolLiteralSyntax env v || pythonBoolean env v then return element.carrier != .bool
  match operandInteger? env v with
  | some .bool => return element.carrier != .bool
  | some type =>
      let .tensor signed width := type.asTensor v | return Bool.false
      return element.integer? != some (signed, width)
  | none => pure ()
  let pythonFloat := floatConstantSyntax v || (namedPythonFloat? v).isSome
  let wideFloat := isFloat64Number v
  let floatWidth? : MacroM (Option Nat) :=
    if pythonFloat then pure (some (if wideFloat then 64 else 32)) else floatSourceWidth? v'
  -- A Lean term or a Lean name without a known type may be a number of any type.
  let unknown : Bool := match withoutParentheses v with
    | `(tritonExpr| $($_:term)) => Bool.true
    | `(tritonExpr| $i:ident) =>
        let name := i.getId.toString
        !(env.any (·.1 == name) || env.pointerArguments.contains name || env.realConstants.contains name)
    | _ => Bool.false
  if unknown && !pythonFloat then return Bool.false
  let differs (width? : Option Nat) : Bool := match element.integer?, width? with
    | none, _ => Bool.true
    | some type, some width => type != (Bool.true, width)
    | some _, none => Bool.false
  match v'.dtype with
  | .bool => return element.carrier != .bool
  | .int8 => return differs (some 8)
  | .int32 => return differs (some 32)
  | .int | .nat => return differs signedWidth?
  | .real | .fp32 =>
      if element.integer?.isSome then return Bool.true
      match element.carrier with
      | .real =>
          -- Memory without a declared type holds any float.
          return element.float64 && (← floatWidth?).any (· != 64)
      | .fp32 => return (← floatWidth?) == some 64
      | _ => return Bool.true
  | .fp16 | .bf16 | .f8e4 | .f8e5 =>
      return element.carrier != v'.dtype && (element.carrier != .real || element.float64)
  -- The type of `storage_dtype(d)` is chosen at the call.
  | .floatVar _ => return element.carrier != v'.dtype && element.carrier != .real
  | .ptr | .blockPtr => return Bool.true

partial def expandStore (expandExpr : ExprExpander)
    (expandStaticPtrExpr : StaticPtrExpander) (env : Env)
    (p v : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg)
    (positionalMask : Option (TSyntax `tritonExpr) := none)
    (destinationDType? : Option DInfo := none)
    (destinationUnsignedWidth? valueUnsignedWidth? : Option Nat := none)
    (destinationInt16 : Bool := Bool.false)
    (sourceSignedWidth? : Option Nat := none)
    (destinationFP64 : Bool := Bool.false) :
    MacroM StmtExpansion := do
  let mut maskTerm : Option (TSyntax `term × SInfo) := none
  let mut maskRef : Syntax := .missing
  let mut maskSeen := positionalMask.isSome
  match positionalMask with
  | none => pure ()
  | some mask => do
      unless isNoneMask mask do
        let mask' ← expandExpr env mask
        ensureMask mask mask'.dtype "tl.store mask"
        maskRef := mask
        maskTerm := some (mask'.term, mask'.shape)
  let mut dtype? : Option DInfo := none
  let mut boundaryCheck? : Option (TSyntax `term) := none
  let mut boundaryAxes : List Nat := []
  let mut evictionPolicySeen := Bool.false
  for kw in kwargs do
    match kw with
    | `(tritonMemKwarg| eviction_policy="evict_last")
    | `(tritonMemKwarg| eviction_policy="evict_first") =>
        if evictionPolicySeen then
          Macro.throwError "tl.store: duplicate `eviction_policy=` kwarg"
        -- These source cache hints do not change memory semantics.
        evictionPolicySeen := Bool.true
    | `(tritonMemKwarg| cache_modifier=$modifier:str) =>
        unless ["", ".wb", ".cg", ".cs", ".wt"].contains modifier.getString do
          Macro.throwError ("tl.store: cache modifier `" ++ modifier.getString ++ "` is not supported; Triton rejects this")
    | `(tritonMemKwarg| volatile=True) | `(tritonMemKwarg| volatile=False) =>
        Macro.throwError "tl.store: `volatile` is only valid on tl.load"
    | `(tritonMemKwarg| eviction_policy=$policy:str) =>
        unless ["", "evict_first", "evict_last"].contains policy.getString do
          Macro.throwError ("tl.store: eviction policy `" ++ policy.getString ++ "` is not supported; Triton rejects this")
        if evictionPolicySeen then
          Macro.throwError "tl.store: duplicate `eviction_policy=` kwarg"
        evictionPolicySeen := Bool.true
    | `(tritonMemKwarg| boundary_check=$axes:term) =>
        if boundaryCheck?.isSome then
          Macro.throwError "tl.store: duplicate `boundary_check=` kwarg"
        boundaryCheck? := some axes
    | `(tritonMemKwarg| boundary_check=($axes:term)) =>
        if boundaryCheck?.isSome then
          Macro.throwError "tl.store: duplicate `boundary_check=` kwarg"
        boundaryCheck? := some axes
    | `(tritonMemKwarg| boundary_check=([$axes:num,*] : $_ty:term)) =>
        if boundaryCheck?.isSome then
          Macro.throwError "tl.store: duplicate `boundary_check=` kwarg"
        boundaryCheck? := some (← numArrayAsNatListTerm axes)
        boundaryAxes := axes.getElems.toList.map (·.getNat)
        unless boundaryAxes.eraseDups.length == boundaryAxes.length do
          Macro.throwError "tl.store: a dimension is repeated in `boundary_check`; Triton rejects this"
    | `(tritonMemKwarg| boundary_check=($axes:num,*)) =>
        if boundaryCheck?.isSome then
          Macro.throwError "tl.store: duplicate `boundary_check=` kwarg"
        boundaryCheck? := some (← numArrayAsNatListTerm axes)
        boundaryAxes := axes.getElems.toList.map (·.getNat)
        unless boundaryAxes.eraseDups.length == boundaryAxes.length do
          Macro.throwError "tl.store: a dimension is repeated in `boundary_check`; Triton rejects this"
    | `(tritonMemKwarg| padding_option=$_:str) =>
        Macro.throwError "tl.store: `padding_option` is only valid on tl.load"
    | `(tritonMemKwarg| $name:ident = $dt:tritonDType) =>
        unless name.getId.getString! == "dtype" do
          Macro.throwError
            ("tl.store: unknown kwarg `" ++ name.getId.toString ++
             "`. Only `mask`, `dtype`, and `boundary_check` are recognized (Triton's tl.store has no `other`).")
        if dtype?.isSome then
          Macro.throwError "tl.store: duplicate `dtype=` kwarg"
        dtype? := some (← expandDType dt)
    | `(tritonMemKwarg| $name:ident = $kval:tritonExpr) =>
        match name.getId.getString! with
        | "mask"  =>
            if maskSeen then
              Macro.throwError "tl.store: duplicate `mask=` kwarg"
            maskSeen := Bool.true
            unless isNoneMask kval do
              let kval' ← expandExpr env kval
              ensureMask kval kval'.dtype "tl.store mask"
              maskRef := kval
              maskTerm := some (kval'.term, kval'.shape)
        | "dtype" =>
            if dtype?.isSome then
              Macro.throwError "tl.store: duplicate `dtype=` kwarg"
            dtype? := some (← expandDTypeExpr kval)
        | "eviction_policy" =>
            Macro.throwError "tl.store: eviction_policy requires literal evict_first or evict_last"
        | "cache_modifier" =>
            checkMemoryHint "tl.store" "cache_modifier" kval
        | unknown =>
            let msg : String :=
              "tl.store: unknown kwarg `" ++ unknown ++
              "`. Only `mask`, `dtype`, and `boundary_check` are recognized (Triton's tl.store has no `other`)."
            Macro.throwError msg
    | other => ErrorText.unsupported other.raw "argument"
  let storeExpected := dtype?.getD .real
  -- Triton 3.7.1 converts no value that is stored through a block pointer
  -- (`_store_block_pointer`): it must have the element type.
  let blockStore ← do
    if boundaryCheck?.isSome then pure Bool.true
    else if (← expandStaticPtrExpr env p).isSome then pure Bool.false
    else
      try pure ((← expandExpr env p).dtype == .blockPtr) catch _ => pure Bool.false
  -- Triton makes a Python integer an int32 or int64 tensor and then
  -- converts it to the element type, so a literal that does not fit an int8,
  -- int16, int32 or unsigned region is stored as its low bits: 300 to int8 is 44
  -- and -1 to uint8 is 255.
  let v ← do
    let destination? : Option DInfo := if blockStore then none else destinationDType?
    let some n := pythonIntegerLiteralValue? v | pure v
    let wrapped? : Option Int := match destination? with
      | some .int8 => some (BitVec.ofInt 8 n).toInt
      | some .int32 => some (BitVec.ofInt 32 n).toInt
      | some .int => if destinationInt16 then some (BitVec.ofInt 16 n).toInt else none
      | some .nat => destinationUnsignedWidth?.map fun width => n % (2 ^ width : Int)
      | _ => none
    match wrapped? with
    | some m =>
        if m == n then pure v
        else
          let lit : TSyntax `num := Syntax.mkNumLit (toString m.natAbs)
          if m < 0 then `(tritonExpr| -$lit:num) else `(tritonExpr| $lit:num)
    | none => pure v
  let v' ←
    match ← expandLeanAntiquoteAs? storeExpected v with
    | some out => pure out
    | none => expandExpr env v
  withRef v <| rejectPointerValue "tl.store: the value" v'.dtype
  -- Triton converts a stored value to the element type of the pointer. When
  -- the destination region has a declared element type that differs from the
  -- value's, apply the same conversion as an explicit `tl.cast`. An integer
  -- stored to an int8 or int32 region keeps its low 8 or 32 bits read as a
  -- signed number, as Triton's `trunci` does: 300 stored to int8 is 44. An
  -- integer stored to a uint8, uint16 or uint32 region is reduced modulo
  -- 2^8, 2^16 or 2^32, so -1 stored to uint8 is 255. A Python integer
  -- literal that already fits the region, and an unsigned value no wider
  -- than the region, are stored as they are. An index on the natural carrier
  -- (a program id, a `tl.arange` value) is an int32 in Triton and is stored
  -- unchanged to 32-bit and 64-bit storage; a value beyond 2^31 there is
  -- int32 overflow, which the model does not track. A value stored to int16
  -- storage keeps its low 16 bits read as signed; int64 storage keeps the
  -- value, since a value beyond 64 bits is overflow the model does not track.
  let destination? : Option DInfo := destinationDType?
  let integral (d : DInfo) : Bool := d == .nat || d == .int || d == .int8 || d == .int32
  if blockStore then
    if let some element := (pointerElementIn? env p).orElse fun _ => destinationDType?.map fun carrier =>
        { carrier, float64 := destinationFP64
          integer? := match carrier with
            | .int8 => some (Bool.true, 8)
            | .int32 => some (Bool.true, 32)
            | .int => some (Bool.true, if destinationInt16 then 16 else 64)
            | .nat => destinationUnsignedWidth?.map ((Bool.false, ·))
            | _ => none } then
      if ← blockElementMismatch env v v' element sourceSignedWidth? then
        withRef v <| Macro.throwError
          "tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly"
  -- The value of a block store has the element type, so the conversion below
  -- only puts it on the register and the cells of that type. A named integer is
  -- int32 (`blockElementMismatch`), and has no value where int32 cannot hold it.
  let (v, v') ← if blockStore && destination? == some .int32 && (literalInteger? v).isNone &&
      operandInteger? env v == some .python && (← pythonNumber? env v).isSome then do
      let v ← `(tritonExpr| tl.__python_integer($v:tritonExpr, tl.int32))
      pure (v, ← expandExpr env v)
    else pure (v, v')
  -- A Python float stored to fp64 storage is an fp32 tensor first.
  let v' ← if destination?.isSome && destinationFP64 then
      pythonNumberThroughFP32 env v v' (fp64 := Bool.true)
    else pure v'
  let fitsSigned (width : Nat) : Bool :=
    match pythonIntegerLiteralValue? v with
    | some n => (BitVec.ofInt width n).toInt == n
    | none => Bool.false
  let fitsUnsigned (width : Nat) : Bool :=
    match pythonIntegerLiteralValue? v with
    | some n => 0 ≤ n && n < 2 ^ width
    | none => Bool.false
  let v' ← match destination? with
    | none => pure v'
    | some dst => do
        -- A call adapter that already wrote the store conversion
        -- (`tl.implicit_store_cast`) is not converted a second time.
        let converted := match v with
          | `(tritonExpr| tl.implicit_store_cast($_:tritonExpr, $_:tritonDType)) => Bool.true
          | _ => Bool.false
        let same :=
          if converted && integral dst && integral v'.dtype then Bool.true
          -- A declared fp32 region holds the real carrier at fp32 precision;
          -- a value on the typed fp32 carrier is moved onto it by the cast.
          else if dst == .fp32 then
            v'.dtype == .real && v'.computeDType? == some .fp32
          else if dst == .int8 then
            v'.dtype == .int8 || (integral v'.dtype && fitsSigned 8) ||
              (v'.dtype == .int && sourceSignedWidth?.any (· ≤ 8))
          else if dst == .int32 then
            v'.dtype == .int32 || v'.dtype == .int8 || (integral v'.dtype && fitsSigned 32) ||
              (v'.dtype == .int && sourceSignedWidth?.any (· ≤ 32)) ||
              (v'.dtype == .nat && valueUnsignedWidth?.isNone)
          else if dst == .int && destinationInt16 then
            v'.dtype == .int8 || (integral v'.dtype && fitsSigned 16) ||
              (v'.dtype == .int && sourceSignedWidth?.any (· ≤ 16)) ||
              (v'.dtype == .nat && valueUnsignedWidth? == some 8)
          else if dst == .nat then
            match destinationUnsignedWidth? with
            | some width =>
                v'.dtype == .nat &&
                  (valueUnsignedWidth?.any (· ≤ width) || fitsUnsigned width ||
                    (valueUnsignedWidth?.isNone && 32 ≤ width))
            | none => integral v'.dtype
          else if integral dst then
            -- int64 storage reinterprets a uint64 value: 2^63 or more is negative.
            integral v'.dtype && !(v'.dtype == .nat && valueUnsignedWidth? == some 64)
          else dst == v'.dtype
        let target? : Option (TSyntax `tritonDType) ← match dst with
          | .fp32 => some <$> `(tritonDType| tl.float32)
          | .fp16 => some <$> `(tritonDType| tl.float16)
          | .bf16 => some <$> `(tritonDType| tl.bfloat16)
          | .f8e4 => some <$> `(tritonDType| tl.float8e4nv)
          | .f8e5 => some <$> `(tritonDType| tl.float8e5)
          | .floatVar "dtype" => some <$> `(tritonDType| DTYPE)
          | .floatVar "out_dtype" => some <$> `(tritonDType| OUT_DTYPE)
          | .floatVar name => do
              let name := mkIdent (Name.mkSimple name)
              some <$> `(tritonDType| storage_dtype($name:ident))
          -- Storage declared fp64 (not an untyped `.real` region): an integer
          -- or narrower float is converted.
          | .real =>
              if destinationFP64 then some <$> `(tritonDType| tl.float64) else pure none
          | .int32 => some <$> `(tritonDType| tl.int32)
          | .int8 => some <$> `(tritonDType| tl.int8)
          | .int =>
              if destinationInt16 then some <$> `(tritonDType| tl.int16)
              else some <$> `(tritonDType| tl.int64)
          | .nat => match destinationUnsignedWidth? with
              | some 8 => some <$> `(tritonDType| tl.uint8)
              | some 16 => some <$> `(tritonDType| tl.uint16)
              | some 64 => some <$> `(tritonDType| tl.uint64)
              | _ => some <$> `(tritonDType| tl.uint32)
          | _ => pure none
        match target? with
        | some target =>
            if same then pure v'
            else if dst == .int && !destinationInt16 && v'.dtype == .nat &&
                valueUnsignedWidth? == some 64 then
              pure { v' with term := ← `(Op.intToSigned 64 (Op.castNatToInt $v'.term)),
                             dtype := .int, computeTerm := none }
            else if v'.dtype == .bool && !integral dst then
              -- Triton stores 1.0 or 0.0, both exact in every float format.
              let selected ← `(tritonExpr| tl.where($v:tritonExpr, 1.0, 0.0))
              expandExpr env (← `(tritonExpr| tl.cast($selected:tritonExpr, $target:tritonDType)))
            else expandExpr env (← `(tritonExpr| tl.cast($v:tritonExpr, $target:tritonDType)))
        | none => pure v'
  -- Integer widths are not modelled, but the carrier is: signed storage holds
  -- signed cells and unsigned storage natural cells, and a load reads its
  -- region's carrier. A nonnegative value stored to signed storage is
  -- written as a signed cell. A signed value stored to unsigned storage is
  -- converted by Triton and wraps when negative, which needs the width.
  let v' ← match destination? with
    | some dst => do
        let signed (d : DInfo) : Bool := d == .int || d == .int8 || d == .int32
        if signed dst && v'.dtype == .nat then
          pure { v' with term := ← `(Op.castNatToInt $v'.term), dtype := .int, computeTerm := none }
        else if dst == .nat && signed v'.dtype && destinationUnsignedWidth?.isNone then
          Macro.throwError "tl.store: a signed integer stored to unsigned storage is converted and wraps when negative; convert it explicitly, for example with `.to(tl.uint32)`"
        else pure v'
    | none => pure v'
  let v' := v'.forgetStorageWidth
  let valueExpr ←
    match v'.computeTerm with
    | some ce => pure ce
    | none => `(ComputeExpr.alg $v'.term)
  let shapedValue := shapedComputeValue "tl.store" v' valueExpr
  let storeDType := dtype?.getD v'.dtype
  unless storeDType == v'.dtype do
    Macro.throwError s!"tl.store: `dtype=` names {storeDType.shown}, and the value is {v'.dtype.shown}"
  if let some boundaryCheck := boundaryCheck? then
    if maskTerm.isSome then
      Macro.throwError "tl.store: block-pointer `boundary_check` cannot be combined with `mask`"
    let p' ← expandExpr env p
    withRef p <| ensureDType .blockPtr p'.dtype "tl.store block pointer"
    let rank := match p'.shape with | .dims dims => dims.length
    if boundaryAxes.any (· ≥ rank) then
      Macro.throwError "tl.store: `boundary_check` names a dimension the block pointer does not have; Triton rejects this"
    withRef v <| ensureBlockValueShape v'.shape p'.shape
    let vTerm ← withRef v <| coerceShape v'.term v'.shape p'.shape "tl.store value"
    let sh ← p'.shape.term
    let dt ← storeDType.term
    let valueExpr' ← shapedValue p'.shape vTerm
    return (← `(Stmt.store $dt $sh (MemAccess.blockPtr $p'.term $boundaryCheck) $vTerm MaskOpt.none),
      ← `(ComputeStmt.store $dt $sh (MemAccess.blockPtr $p'.term $boundaryCheck) $valueExpr' MaskOpt.none),
      env, v'.computeTerm.isSome)
  match maskTerm with
  | none =>
      match ← expandStaticPtrExpr env p with
      | some sp =>
          let vTerm ← withRef v <| coerceShape v'.term v'.shape sp.shape "tl.store value"
          let r := sp.region
          let off ← accessOffsetTerm sp.offset
          let sh ← sp.shape.term
          let dt ← storeDType.term
          let valueExpr' ← shapedValue sp.shape vTerm
          pure (← `(Stmt.store $dt $sh (MemAccess.region $r $off) $vTerm MaskOpt.none),
            ← `(ComputeStmt.store $dt $sh (MemAccess.region $r $off) $valueExpr' MaskOpt.none),
            env, v'.computeTerm.isSome)
      | none =>
          let p' ← expandExpr env p
          if p'.dtype == .blockPtr then
            withRef v <| ensureBlockValueShape v'.shape p'.shape
            let vTerm ← withRef v <| coerceShape v'.term v'.shape p'.shape "tl.store value"
            let sh ← p'.shape.term
            let dt ← storeDType.term
            let valueExpr' ← shapedValue p'.shape vTerm
            pure (← `(Stmt.store $dt $sh (MemAccess.blockPtr $p'.term ([] : List Nat)) $vTerm MaskOpt.none),
              ← `(ComputeStmt.store $dt $sh (MemAccess.blockPtr $p'.term ([] : List Nat)) $valueExpr' MaskOpt.none),
              env, v'.computeTerm.isSome)
          else
            withRef p <| ensureDType .ptr p'.dtype "tl.store pointer"
            let vTerm ← withRef v <| coerceShape v'.term v'.shape p'.shape "tl.store value"
            let sh ← p'.shape.term
            let dt ← storeDType.term
            let valueExpr' ← shapedValue p'.shape vTerm
            pure (← `(Stmt.store $dt $sh (MemAccess.ptr $p'.term) $vTerm MaskOpt.none),
              ← `(ComputeStmt.store $dt $sh (MemAccess.ptr $p'.term) $valueExpr' MaskOpt.none),
              env, v'.computeTerm.isSome)
  | some (m, mShape) =>
      match ← expandStaticPtrExpr env p with
      | some sp =>
          let vTerm ← withRef v <| coerceShape v'.term v'.shape sp.shape "tl.store value"
          let m' ← withRef maskRef <| coerceShape m mShape sp.shape "tl.store mask"
          let r := sp.region
          let off ← accessOffsetTerm sp.offset (some m')
          let sh ← sp.shape.term
          let dt ← storeDType.term
          let valueExpr' ← shapedValue sp.shape vTerm
          pure (← `(Stmt.store $dt $sh (MemAccess.region $r $off) $vTerm (MaskOpt.mask $m')),
            ← `(ComputeStmt.store $dt $sh (MemAccess.region $r $off) $valueExpr' (MaskOpt.mask $m')),
            env, v'.computeTerm.isSome)
      | none =>
          let p' ← expandExpr env p
          withRef p <| ensureDType .ptr p'.dtype "tl.store pointer"
          let vTerm ← withRef v <| coerceShape v'.term v'.shape p'.shape "tl.store value"
          let m' ← withRef maskRef <| coerceShape m mShape p'.shape "tl.store mask"
          let sh ← p'.shape.term
          let dt ← storeDType.term
          let valueExpr' ← shapedValue p'.shape vTerm
          pure (← `(Stmt.store $dt $sh (MemAccess.ptr $p'.term) $vTerm (MaskOpt.mask $m')),
            ← `(ComputeStmt.store $dt $sh (MemAccess.ptr $p'.term) $valueExpr' (MaskOpt.mask $m')),
            env, v'.computeTerm.isSome)

/-- `sem=` and `scope=` of an atomic, checked against the values Triton
3.7.1 accepts. They order the atomic against other memory operations, which
are not modelled; the value an atomic reads and writes does not depend on
them. `true` when `kw` is one of them. -/
def atomicOrderingKwarg (op : String) (kw : TSyntax `tritonMemKwarg) : MacroM Bool := do
  match kw with
  | `(tritonMemKwarg| sem=$v:str) =>
      unless ["relaxed", "acquire", "release", "acq_rel"].contains v.getString do
        Macro.throwError (op ++ ": memory order `" ++ v.getString ++ "` is not supported; Triton rejects this")
      return Bool.true
  | `(tritonMemKwarg| scope=$v:str) =>
      unless ["gpu", "cta", "sys"].contains v.getString do
        Macro.throwError (op ++ ": scope `" ++ v.getString ++ "` is not supported; Triton rejects this")
      return Bool.true
  | _ => return Bool.false

partial def expandAtomicAdd (expandExpr : ExprExpander)
    (expandStaticPtrExpr : StaticPtrExpander) (env : Env)
    (p v : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg)
    (width : Option (TSyntax `term) := none)
    (floating fp64 : Bool := Bool.false) :
    MacroM StmtExpansion := do
  let mut maskTerm : Option (TSyntax `term × SInfo) := none
  let mut maskRef : Syntax := .missing
  for kw in kwargs do
    if ← atomicOrderingKwarg "tl.atomic_add" kw then continue
    match kw with
    | `(tritonMemKwarg| boundary_check=$_:term) =>
        Macro.throwError "tl.atomic_add: `boundary_check=` is not supported; block-pointer atomics are deferred"
    | `(tritonMemKwarg| padding_option=$_:str) =>
        Macro.throwError "tl.atomic_add: `padding_option` is only valid on tl.load"
    | `(tritonMemKwarg| $name:ident = $_:tritonDType) =>
        Macro.throwError
          ("tl.atomic_add: unknown kwarg `" ++ name.getId.toString ++
           "`. Only `mask`, `sem` and `scope` are recognized; Triton rejects any other")
    | `(tritonMemKwarg| $name:ident = $kval:tritonExpr) =>
        match name.getId.getString! with
        | "mask" =>
            if isNoneMask kval then continue
            let kval' ← expandExpr env kval
            ensureMask kval kval'.dtype "tl.atomic_add mask"
            maskRef := kval
            maskTerm := some (kval'.term, kval'.shape)
        | unknown =>
            Macro.throwError
              ("tl.atomic_add: unknown kwarg `" ++ unknown ++
               "`. Only `mask`, `sem` and `scope` are recognized; Triton rejects any other")
    | _ =>
        Macro.throwError
          "tl.atomic_add: only `mask`, `sem` and `scope` are recognized; Triton rejects any other keyword"
  -- A constexpr is read in the element type of the memory: an integer where
  -- `width` names one, so that the sum reads and writes integer cells.
  let v' ←
    if width.isSome then expandExpr env v
    else match ← expandLeanAntiquoteAs? .real v with
      | some out => pure out
      | none => expandExpr env v
  let v' := v'.forgetStorageWidth
  -- `floating` says that the storage is fp32 or fp64, and `fp64` which one.
  let v' ← if floating then pythonNumberThroughFP32 env v v' fp64 else pure v'
  let valueExpr ←
    match v'.computeTerm with
    | some ce => pure ce
    | none => `(ComputeExpr.alg $v'.term)
  let atomicDType := v'.dtype
  let hnum ← atomicDType.numericProof
  -- The element type of the memory an integer sum is written to: Triton 3.7.1
  -- keeps its low bits there (see `IntMode.atomicFit?`). The default `none`
  -- is the exact reading, as for a floating element.
  let widthTerm : TSyntax `term ← match width with
    | some w => `((some $w : Option IntCheck))
    | none => `((none : Option IntCheck))
  match maskTerm with
  | none =>
      match ← expandStaticPtrExpr env p with
      | some sp =>
          let vTerm ← coerceAtomicOperand v'.term v'.shape sp.shape "tl.atomic_add value"
          let sh ← sp.shape.term
          let valueExpr' ← shapedComputeValue "tl.atomic_add" v' valueExpr sp.shape vTerm
          let off ← accessOffsetTerm sp.offset
          pure (← `(Stmt.atomicAdd $hnum $sh (MemAccess.region $sp.region $off) $vTerm MaskOpt.none $widthTerm),
            ← `(ComputeStmt.atomicAdd $hnum $sh (MemAccess.region $sp.region $off) $valueExpr' MaskOpt.none $widthTerm),
            env, v'.computeTerm.isSome)
      | none =>
          let p' ← expandExpr env p
          withRef p <| ensureDType .ptr p'.dtype "tl.atomic_add pointer"
          let vTerm ← coerceAtomicOperand v'.term v'.shape p'.shape "tl.atomic_add value"
          let sh ← p'.shape.term
          let valueExpr' ← shapedComputeValue "tl.atomic_add" v' valueExpr p'.shape vTerm
          pure (← `(Stmt.atomicAdd $hnum $sh (MemAccess.ptr $p'.term) $vTerm MaskOpt.none $widthTerm),
            ← `(ComputeStmt.atomicAdd $hnum $sh (MemAccess.ptr $p'.term) $valueExpr' MaskOpt.none $widthTerm),
            env, v'.computeTerm.isSome)
  | some (m, mShape) =>
      match ← expandStaticPtrExpr env p with
      | some sp =>
          let vTerm ← coerceAtomicOperand v'.term v'.shape sp.shape "tl.atomic_add value"
          let m' ← coerceAtomicOperand m mShape sp.shape "tl.atomic_add mask"
          let sh ← sp.shape.term
          let valueExpr' ← shapedComputeValue "tl.atomic_add" v' valueExpr sp.shape vTerm
          let off ← accessOffsetTerm sp.offset (some m')
          pure (← `(Stmt.atomicAdd $hnum $sh (MemAccess.region $sp.region $off) $vTerm (MaskOpt.mask $m') $widthTerm),
            ← `(ComputeStmt.atomicAdd $hnum $sh (MemAccess.region $sp.region $off) $valueExpr' (MaskOpt.mask $m') $widthTerm),
            env, v'.computeTerm.isSome)
      | none =>
          let p' ← expandExpr env p
          withRef p <| ensureDType .ptr p'.dtype "tl.atomic_add pointer"
          let vTerm ← coerceAtomicOperand v'.term v'.shape p'.shape "tl.atomic_add value"
          let m' ← coerceAtomicOperand m mShape p'.shape "tl.atomic_add mask"
          let sh ← p'.shape.term
          let valueExpr' ← shapedComputeValue "tl.atomic_add" v' valueExpr p'.shape vTerm
          pure (← `(Stmt.atomicAdd $hnum $sh (MemAccess.ptr $p'.term) $vTerm (MaskOpt.mask $m') $widthTerm),
            ← `(ComputeStmt.atomicAdd $hnum $sh (MemAccess.ptr $p'.term) $valueExpr' (MaskOpt.mask $m') $widthTerm),
            env, v'.computeTerm.isSome)

end VeriTile.Triton.DSL
