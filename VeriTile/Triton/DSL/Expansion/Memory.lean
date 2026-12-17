/-
VeriTile.Triton.DSL.Expansion.Memory

Memory-surface expansion helpers.
-/

import VeriTile.Triton.DSL.Expansion.Common
import VeriTile.Triton.Core.SignedCast

open Lean

namespace VeriTile.Triton.DSL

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

private def expandLoadOtherAs? (dtype : DInfo) (e : TSyntax `tritonExpr) :
    MacroM (Option EOut) := do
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
      match e with
      | `(tritonExpr| 0) =>
          pure (some ⟨← `(Op.constBool Bool.false), .bool, SInfo.scalar, none, none⟩)
      | `(tritonExpr| 1) =>
          pure (some ⟨← `(Op.constBool Bool.true), .bool, SInfo.scalar, none, none⟩)
      | `(tritonExpr| 0.0) =>
          pure (some ⟨← `(Op.constBool Bool.false), .bool, SInfo.scalar, none, none⟩)
      | `(tritonExpr| 1.0) =>
          pure (some ⟨← `(Op.constBool Bool.true), .bool, SInfo.scalar, none, none⟩)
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

/-- A missing Python mask is exactly None (possibly parenthesized), never an
arbitrary expression containing that token. -/
private partial def isNoneMask (e : TSyntax `tritonExpr) : Bool :=
  if e.raw.getKind == choiceKind then isNoneMask ⟨e.raw[0]⟩ else
  match e with
  | `(tritonExpr| None) => Bool.true
  | `(tritonExpr| ($inner:tritonExpr)) => isNoneMask inner
  | _ => Bool.false

private def dtypeName : DInfo → String
  | .fp32Argument => "external fp32 argument"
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

partial def expandLoad (expandExpr : ExprExpander)
    (expandStaticPtrExpr : StaticPtrExpander) (env : Env)
    (p : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg)
    (defaultDType : Option DInfo := none)
    (positionalMask : Option (TSyntax `tritonExpr) := none) :
    MacroM EOut := do
  let mut maskTerm : Option (TSyntax `term × SInfo) := none
  let mut maskSeen := positionalMask.isSome
  match positionalMask with
  | none => pure ()
  | some mask => do
      unless isNoneMask mask do
        let mask' ← expandExpr env mask
        ensureDType .bool mask'.dtype "tl.load mask"
        maskTerm := some (mask'.term, mask'.shape)
  let mut otherSyntax : Option (TSyntax `tritonExpr) := none
  let mut dtype? : Option DInfo := none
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
    | `(tritonMemKwarg| $name:ident = $dt:tritonDType) =>
        unless name.getId.getString! == "dtype" do
          Macro.throwError
            ("tl.load: unknown kwarg `" ++ name.getId.toString ++
             "`. Only `mask`, `other`, `dtype`, `boundary_check`, `padding_option`, and `eviction_policy` are recognized.")
        if dtype?.isSome then
          Macro.throwError "tl.load: duplicate `dtype=` kwarg"
        dtype? := some (← expandStorageDType dt)
    | `(tritonMemKwarg| $name:ident = $val:tritonExpr) =>
        match name.getId.getString! with
        | "mask"  =>
            if maskSeen then Macro.throwError "tl.load: duplicate `mask=` argument"
            maskSeen := Bool.true
            unless isNoneMask val do
              let val' ← expandExpr env val
              ensureDType .bool val'.dtype "tl.load mask"
              maskTerm := some (val'.term, val'.shape)
        | "other" =>
            otherSyntax := some val
        | "dtype" =>
            if dtype?.isSome then
              Macro.throwError "tl.load: duplicate `dtype=` kwarg"
            dtype? := some (← expandStorageDTypeExpr val)
        | unknown =>
            let msg : String :=
              "tl.load: unknown kwarg `" ++ unknown ++
              "`. Only `mask`, `other`, `dtype`, `boundary_check`, `padding_option`, and `eviction_policy` are recognized."
            Macro.throwError msg
    | _ => Macro.throwUnsupported
  let explicitOrDefaultDType := dtype?.orElse (fun _ => defaultDType)
  let loadDType (spDType? : Option DInfo := none) : DInfo :=
    explicitOrDefaultDType.orElse (fun _ => spDType?) |>.getD .real
  let mkLoadOutWithDType (outDType : DInfo) (mem mask : TSyntax `term)
      (shape : SInfo) (block : Bool) : MacroM EOut := do
    if !block && paddingOption?.any (fun value => !value.isEmpty) then
      Macro.throwError "tl.load: nonempty `padding_option` requires a block pointer"
    -- Ordinary pointer loads do not use padding. Retain their existing AST.
    let loadPadding ← if block then pure padding else `(PaddingOption.zero)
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
  let mkLoadOut (mem mask : TSyntax `term) (shape : SInfo) (block : Bool := Bool.false) : MacroM EOut := do
    mkLoadOutWithDType outDType mem mask shape block
  if let some boundaryCheck := boundaryCheck? then
    if maskTerm.isSome || otherSyntax.isSome then
      Macro.throwError "tl.load: block-pointer `boundary_check` cannot be combined with `mask` or `other`"
    let p' ← expandExpr env p
    ensureDType .blockPtr p'.dtype "tl.load block pointer"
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
          let other' ←
            match ← expandLoadOtherAs? outDType other with
            | some out => pure out
            | none => expandExpr env other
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
          let off := sp.offset
          mkLoadOut (← `(MemAccess.region $r $off)) (← `(MaskOpt.none)) sp.shape
      | none =>
          let p' ← expandExpr env p
          if p'.dtype == .blockPtr then
            mkLoadOut (← `(MemAccess.blockPtr $p'.term ([] : List Nat))) (← `(MaskOpt.none)) p'.shape Bool.true
          else
            ensureDType .ptr p'.dtype "tl.load pointer"
            mkLoadOut (← `(MemAccess.ptr $p'.term)) (← `(MaskOpt.none)) p'.shape
  | some (m, mShape), none =>
      match staticPtr? with
      | some sp =>
          let r := sp.region
          let off := sp.offset
          let m' ← coerceShape m mShape sp.shape "tl.load mask"
          mkLoadOut (← `(MemAccess.region $r $off)) (← `(MaskOpt.mask $m')) sp.shape
      | none =>
          let p' ← expandExpr env p
          ensureDType .ptr p'.dtype "tl.load pointer"
          let m' ← coerceShape m mShape p'.shape "tl.load mask"
          mkLoadOut (← `(MemAccess.ptr $p'.term)) (← `(MaskOpt.mask $m')) p'.shape
  | some (m, mShape), some (o, _, oShape, _) =>
      match staticPtr? with
      | some sp =>
          let r := sp.region
          let off := sp.offset
          let m' ← coerceShape m mShape sp.shape "tl.load mask"
          let o' ← coerceShape o oShape sp.shape "tl.load other"
          mkLoadOut (← `(MemAccess.region $r $off)) (← `(MaskOpt.maskOther $m' $o')) sp.shape
      | none =>
          let p' ← expandExpr env p
          ensureDType .ptr p'.dtype "tl.load pointer"
          let m' ← coerceShape m mShape p'.shape "tl.load mask"
          let o' ← coerceShape o oShape p'.shape "tl.load other"
          mkLoadOut (← `(MemAccess.ptr $p'.term)) (← `(MaskOpt.maskOther $m' $o')) p'.shape
  | none, some _ =>
      Macro.throwError
        "tl.load: `other=` requires `mask=`. (Triton: `other` is meaningful only when some lanes are masked off.)"

/-- Triton 3.7.1 broadcasts only a scalar into a block pointer; a tensor must
have the block's rank, and literal dimensions must agree. -/
def ensureBlockValueShape (value block : SInfo) : MacroM Unit := do
  let .dims valueDims := value
  let .dims blockDims := block
  if valueDims.isEmpty then return
  let literal? (d : TSyntax `term) : Option Nat :=
    match d with
    | `(($n:num : Nat)) => some n.getNat
    | `($n:num) => some n.getNat
    | _ => none
  let differs := (valueDims.zip blockDims).any fun (a, b) =>
    match literal? a, literal? b with
    | some x, some y => x != y
    | _, _ => Bool.false
  if valueDims.length != blockDims.length || differs then
    Macro.throwError
      "tl.store: the value does not have the shape of the block pointer; Triton broadcasts only a scalar here and rejects this"

partial def expandStore (expandExpr : ExprExpander)
    (expandStaticPtrExpr : StaticPtrExpander) (env : Env)
    (p v : TSyntax `tritonExpr) (kwargs : TSyntaxArray `tritonMemKwarg)
    (positionalMask : Option (TSyntax `tritonExpr) := none)
    (destinationDType? : Option DInfo := none)
    (sourceSignedWidth? sourceUnsignedWidth? : Option Nat := none)
    (float64Destination : Bool := Bool.false) :
    MacroM StmtExpansion := do
  let mut maskTerm : Option (TSyntax `term × SInfo) := none
  let mut maskSeen := positionalMask.isSome
  match positionalMask with
  | none => pure ()
  | some mask => do
      unless isNoneMask mask do
        let mask' ← expandExpr env mask
        ensureDType .bool mask'.dtype "tl.store mask"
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
             "`. Only `mask`, `dtype`, and `boundary_check` are recognized (Triton's tl.store has no `other`; see issue #16).")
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
              ensureDType .bool kval'.dtype "tl.store mask"
              maskTerm := some (kval'.term, kval'.shape)
        | "dtype" =>
            if dtype?.isSome then
              Macro.throwError "tl.store: duplicate `dtype=` kwarg"
            dtype? := some (← expandDTypeExpr kval)
        | "eviction_policy" =>
            Macro.throwError "tl.store: eviction_policy requires literal evict_first or evict_last"
        | unknown =>
            let msg : String :=
              "tl.store: unknown kwarg `" ++ unknown ++
              "`. Only `mask`, `dtype`, and `boundary_check` are recognized (Triton's tl.store has no `other`; see issue #16)."
            Macro.throwError msg
    | _ => Macro.throwUnsupported
  let storeExpected := dtype?.getD .real
  let v' ←
    match ← expandLeanAntiquoteAs? storeExpected v with
    | some out => pure out
    | none => expandExpr env v
  -- Triton converts a stored value to the element type of the pointer. When
  -- the destination region has a declared element type that differs from the
  -- value's, apply the same conversion as an explicit `tl.cast`. Integer
  -- values in integer regions are left alone: integer widths are not modelled.
  let destination? : Option DInfo :=
    if boundaryCheck?.isSome then none else destinationDType?
  let integral (d : DInfo) : Bool := d == .nat || d == .int || d == .int8 || d == .int32
  -- A Python integer outside the element type keeps its low bits: Triton
  -- 3.7.1 stores -1294967296 for `tl.store(p, 3000000000)` into int32.
  let literal? : Option Int := match v with
    | `(tritonExpr| $n:num) => some (Int.ofNat n.getNat)
    | `(tritonExpr| -$e:tritonExpr) =>
        match e with
        | `(tritonExpr| $n:num) => some (-(Int.ofNat n.getNat))
        | _ => none
    | _ => none
  let width? : Option Nat := match destination? with
    | some .int32 => some 32
    | some .int8 => some 8
    | _ => none
  let v ← match width? with
    | some width => wrapIntegerLiteral width v
    | none => pure v
  -- Triton 3.7.1 does not convert a value stored through a block pointer: the
  -- element types must be equal. The kinds, the float formats and the known
  -- integer widths are compared here.
  let blockStore ← do
    if boundaryCheck?.isSome then pure Bool.true
    else if (← expandStaticPtrExpr env p).isSome then pure Bool.false
    else
      try pure ((← expandExpr env p).dtype == .blockPtr) catch _ => pure Bool.false
  if blockStore then
    if let some dst := destinationDType? then
      let floating (d : DInfo) : Bool :=
        d == .real || d == .fp32 || d == .fp16 || d == .bf16 || d == .f8e4 || d == .f8e5
      let narrowFloat (d : DInfo) : Bool := d == .fp16 || d == .bf16 || d == .f8e4 || d == .f8e5
      let valueWidth? : Option Nat :=
        if literal?.isSome then some 32 else sourceSignedWidth?
      let dstWidth? : Option Nat := match dst with
        | .int32 => some 32
        | .int8 => some 8
        | _ => none
      let mismatch :=
        (integral dst && !integral v'.dtype && literal?.isNone) ||
        (floating dst && (!floating v'.dtype || literal?.isSome)) ||
        (narrowFloat dst && v'.dtype != dst) ||
        (dst == .fp32 && narrowFloat v'.dtype) ||
        (integral dst && integral v'.dtype &&
          match dstWidth?, valueWidth? with
          | some a, some b => a != b
          | _, _ => Bool.false)
      if mismatch then
        Macro.throwError
          "tl.store: the value does not have the element type of the block pointer; Triton does not convert it and rejects this. Convert it explicitly"
  let destination? := if blockStore then none else destination?
  let v' ← match destination? with
    | none => pure v'
    | some dst => do
        let same :=
          -- A declared fp32 region holds the real carrier at fp32 precision;
          -- a value on the typed fp32 carrier is moved onto it by the cast.
          if dst == .fp32 then
            v'.dtype == .real && v'.computeDType? == some .fp32
          else if integral dst then
            -- Triton truncates a wider integer to the element type and
            -- reinterprets an unsigned one of the same width. The conversion
            -- is applied when the width of the value is known.
            let narrows :=
              match width?, sourceSignedWidth?, sourceUnsignedWidth? with
              | some width, some source, _ => width < source
              | some width, none, some source => width ≤ source
              | _, _, _ => Bool.false
            integral v'.dtype && !narrows
          else dst == v'.dtype
        let target? : Option (TSyntax `tritonDType) ← match dst with
          | .fp32 => some <$> `(tritonDType| tl.float32)
          | .fp16 => some <$> `(tritonDType| tl.float16)
          | .bf16 => some <$> `(tritonDType| tl.bfloat16)
          | .f8e4 => some <$> `(tritonDType| tl.float8e4nv)
          | .f8e5 => some <$> `(tritonDType| tl.float8e5)
          | .int32 => some <$> `(tritonDType| tl.int32)
          | .int8 => some <$> `(tritonDType| tl.int8)
          | .int => some <$> `(tritonDType| tl.int64)
          | .nat => some <$> `(tritonDType| tl.uint32)
          -- A region declared `tl.float64` holds real cells; Triton converts
          -- an integer, a Bool or a narrower float stored into it to fp64.
          | .real =>
              if float64Destination then some <$> `(tritonDType| tl.float64) else pure none
          | _ => pure none
        match target? with
        | some target =>
            if same then pure v'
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
        else if dst == .nat && signed v'.dtype then
          Macro.throwError "tl.store: a signed integer stored to unsigned storage is converted and wraps when negative; convert it explicitly, for example with `.to(tl.uint32)`"
        else pure v'
    | none => pure v'
  let v' := v'.forgetStorageWidth
  let valueExpr ←
    match v'.computeTerm with
    | some ce => pure ce
    | none => `(ComputeExpr.alg $v'.term)
  let shapedValue (target : SInfo) (algValue : TSyntax `term) :
      MacroM (TSyntax `term) := do
    if v'.shape.eq target then return valueExpr
    match v'.computeTerm with
    | none => `(ComputeExpr.alg $algValue)
    | some ce =>
      match ce with
      | `(ComputeExpr.alg $op) =>
          let op ← coerceShape op v'.shape target "tl.store value"
          `(ComputeExpr.alg $op)
      | `(ComputeExpr.compute $op) =>
          let shape ← target.term
          if v'.shape.eq SInfo.scalar then
            return ← `(ComputeExpr.compute (ComputeOp.full $shape $op))
          match op with
          | `(ComputeOp.alg $precision $value) =>
              let value ← coerceShape value v'.shape target "tl.store value"
              `(ComputeExpr.compute (ComputeOp.alg $precision $value))
          | `(ComputeOp.full $_ $child) =>
              `(ComputeExpr.compute (ComputeOp.full $shape $child))
          | _ => Macro.throwError "tl.store: broadcasting this compute operation is unsupported"
      | _ => Macro.throwError "tl.store: broadcasting this compute expression is unsupported"
  let storeDType := dtype?.getD v'.dtype
  unless storeDType == v'.dtype do
    Macro.throwError "tl.store: `dtype=` must match the value dtype"
  if let some boundaryCheck := boundaryCheck? then
    if maskTerm.isSome then
      Macro.throwError "tl.store: block-pointer `boundary_check` cannot be combined with `mask`"
    let p' ← expandExpr env p
    ensureDType .blockPtr p'.dtype "tl.store block pointer"
    let rank := match p'.shape with | .dims dims => dims.length
    if boundaryAxes.any (· ≥ rank) then
      Macro.throwError "tl.store: `boundary_check` names a dimension the block pointer does not have; Triton rejects this"
    ensureBlockValueShape v'.shape p'.shape
    let vTerm ← coerceShape v'.term v'.shape p'.shape "tl.store value"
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
          let vTerm ← coerceShape v'.term v'.shape sp.shape "tl.store value"
          let r := sp.region
          let off := sp.offset
          let sh ← sp.shape.term
          let dt ← storeDType.term
          let valueExpr' ← shapedValue sp.shape vTerm
          pure (← `(Stmt.store $dt $sh (MemAccess.region $r $off) $vTerm MaskOpt.none),
            ← `(ComputeStmt.store $dt $sh (MemAccess.region $r $off) $valueExpr' MaskOpt.none),
            env, v'.computeTerm.isSome)
      | none =>
          let p' ← expandExpr env p
          if p'.dtype == .blockPtr then
            ensureBlockValueShape v'.shape p'.shape
            let vTerm ← coerceShape v'.term v'.shape p'.shape "tl.store value"
            let sh ← p'.shape.term
            let dt ← storeDType.term
            let valueExpr' ← shapedValue p'.shape vTerm
            pure (← `(Stmt.store $dt $sh (MemAccess.blockPtr $p'.term ([] : List Nat)) $vTerm MaskOpt.none),
              ← `(ComputeStmt.store $dt $sh (MemAccess.blockPtr $p'.term ([] : List Nat)) $valueExpr' MaskOpt.none),
              env, v'.computeTerm.isSome)
          else
            ensureDType .ptr p'.dtype "tl.store pointer"
            let vTerm ← coerceShape v'.term v'.shape p'.shape "tl.store value"
            let sh ← p'.shape.term
            let dt ← storeDType.term
            let valueExpr' ← shapedValue p'.shape vTerm
            pure (← `(Stmt.store $dt $sh (MemAccess.ptr $p'.term) $vTerm MaskOpt.none),
              ← `(ComputeStmt.store $dt $sh (MemAccess.ptr $p'.term) $valueExpr' MaskOpt.none),
              env, v'.computeTerm.isSome)
  | some (m, mShape) =>
      match ← expandStaticPtrExpr env p with
      | some sp =>
          let vTerm ← coerceShape v'.term v'.shape sp.shape "tl.store value"
          let m' ← coerceShape m mShape sp.shape "tl.store mask"
          let r := sp.region
          let off := sp.offset
          let sh ← sp.shape.term
          let dt ← storeDType.term
          let valueExpr' ← shapedValue sp.shape vTerm
          pure (← `(Stmt.store $dt $sh (MemAccess.region $r $off) $vTerm (MaskOpt.mask $m')),
            ← `(ComputeStmt.store $dt $sh (MemAccess.region $r $off) $valueExpr' (MaskOpt.mask $m')),
            env, v'.computeTerm.isSome)
      | none =>
          let p' ← expandExpr env p
          ensureDType .ptr p'.dtype "tl.store pointer"
          let vTerm ← coerceShape v'.term v'.shape p'.shape "tl.store value"
          let m' ← coerceShape m mShape p'.shape "tl.store mask"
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
    (width : Option (TSyntax `term) := none) :
    MacroM StmtExpansion := do
  let mut maskTerm : Option (TSyntax `term × SInfo) := none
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
            let kval' ← expandExpr env kval
            ensureDType .bool kval'.dtype "tl.atomic_add mask"
            maskTerm := some (kval'.term, kval'.shape)
        | unknown =>
            Macro.throwError
              ("tl.atomic_add: unknown kwarg `" ++ unknown ++
               "`. Only `mask`, `sem` and `scope` are recognized; Triton rejects any other")
    | _ =>
        Macro.throwError
          "tl.atomic_add: only `mask`, `sem` and `scope` are recognized; Triton rejects any other keyword"
  let atomicExpected : DInfo := .real
  let v' ←
    match ← expandLeanAntiquoteAs? atomicExpected v with
    | some out => pure out
    | none => expandExpr env v
  let v' := v'.forgetStorageWidth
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
          let vTerm ← coerceShape v'.term v'.shape sp.shape "tl.atomic_add value"
          let sh ← sp.shape.term
          let valueExpr' ←
            match v'.computeTerm with
            | some _ => pure valueExpr
            | none => `(ComputeExpr.alg $vTerm)
          pure (← `(Stmt.atomicAdd $hnum $sh (MemAccess.region $sp.region $sp.offset) $vTerm MaskOpt.none $widthTerm),
            ← `(ComputeStmt.atomicAdd $hnum $sh (MemAccess.region $sp.region $sp.offset) $valueExpr' MaskOpt.none $widthTerm),
            env, v'.computeTerm.isSome)
      | none =>
          let p' ← expandExpr env p
          ensureDType .ptr p'.dtype "tl.atomic_add pointer"
          let vTerm ← coerceShape v'.term v'.shape p'.shape "tl.atomic_add value"
          let sh ← p'.shape.term
          let valueExpr' ←
            match v'.computeTerm with
            | some _ => pure valueExpr
            | none => `(ComputeExpr.alg $vTerm)
          pure (← `(Stmt.atomicAdd $hnum $sh (MemAccess.ptr $p'.term) $vTerm MaskOpt.none $widthTerm),
            ← `(ComputeStmt.atomicAdd $hnum $sh (MemAccess.ptr $p'.term) $valueExpr' MaskOpt.none $widthTerm),
            env, v'.computeTerm.isSome)
  | some (m, mShape) =>
      match ← expandStaticPtrExpr env p with
      | some sp =>
          let vTerm ← coerceShape v'.term v'.shape sp.shape "tl.atomic_add value"
          let m' ← coerceShape m mShape sp.shape "tl.atomic_add mask"
          let sh ← sp.shape.term
          let valueExpr' ←
            match v'.computeTerm with
            | some _ => pure valueExpr
            | none => `(ComputeExpr.alg $vTerm)
          pure (← `(Stmt.atomicAdd $hnum $sh (MemAccess.region $sp.region $sp.offset) $vTerm (MaskOpt.mask $m') $widthTerm),
            ← `(ComputeStmt.atomicAdd $hnum $sh (MemAccess.region $sp.region $sp.offset) $valueExpr' (MaskOpt.mask $m') $widthTerm),
            env, v'.computeTerm.isSome)
      | none =>
          let p' ← expandExpr env p
          ensureDType .ptr p'.dtype "tl.atomic_add pointer"
          let vTerm ← coerceShape v'.term v'.shape p'.shape "tl.atomic_add value"
          let m' ← coerceShape m mShape p'.shape "tl.atomic_add mask"
          let sh ← p'.shape.term
          let valueExpr' ←
            match v'.computeTerm with
            | some _ => pure valueExpr
            | none => `(ComputeExpr.alg $vTerm)
          pure (← `(Stmt.atomicAdd $hnum $sh (MemAccess.ptr $p'.term) $vTerm (MaskOpt.mask $m') $widthTerm),
            ← `(ComputeStmt.atomicAdd $hnum $sh (MemAccess.ptr $p'.term) $valueExpr' (MaskOpt.mask $m') $widthTerm),
            env, v'.computeTerm.isSome)

end VeriTile.Triton.DSL
