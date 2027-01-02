/-
VeriTile.Triton.Float.EvalOpR

Rounding-model-parametric expression evaluation (#447).

`evalOpR R` is `evalOp` with one difference: the `Op.castFloat` case applies
the model's rounding at the destination dtype (`RoundingModel.cast`) instead
of the identity round-trip (`FloatDType.cast`). Every other case is a verbatim
copy that threads `R` through the recursion. The degeneration theorem
`evalOpR_triv` states that the trivial model recovers `evalOp` exactly, so
the existing semantics is the `R = .triv` instance of this one.

This file deliberately does NOT modify `evalOp` or anything it depends on:
the parametric evaluator is an addition, not a replacement.
-/

import VeriTile.Triton.Semantics.EvalOp
import VeriTile.Triton.Core.Integer
import VeriTile.Triton.Float.RoundingModel
import VeriTile.Triton.Float.MachineModel

namespace VeriTile.Triton

set_option maxHeartbeats 800000 in
/-- `evalOp` parametrized by a `RoundingModel`: float casts round at the
destination dtype (rounding-event site 1 of 2; site 2 is the narrowing
store, see `StepR`). Verbatim `evalOp` otherwise. -/
noncomputable def evalOpR (R : MachineModel) :
    Op dtype shape → BlockState → Option (Tile dtype shape)
  | .const c, _ => some (Tile.scalar (Ext.fin c : Ext))
  | .constFloat h c, _ => some (Tile.scalar (h.ofReal c))
  | .constNat n, _ => some (Tile.scalar n)
  | .constInt n, _ => some (Tile.scalar n)
  | .constBool b, _ => some (Tile.scalar b)
  | .negInf, _ => some (Tile.scalar Ext.negInf)
  | .programId axis, s => some (Tile.scalar (s.pids axis))
  | .numPrograms axis, s => some (Tile.scalar (s.numPids axis))
  | .ref dtype shape name, s => s.regs dtype shape name
  | .arange n, _ => some (Tile.vec (fun i => i.val))
  | .philox4x32 cfg plan field seed c0 c1 c2 c3, s => do
      let vs ← evalOpR R seed s
      let v0 ← evalOpR R c0 s
      let v1 ← evalOpR R c1 s
      let v2 ← evalOpR R c2 s
      let v3 ← evalOpR R c3 s
      let result ← Random.Direct.evalField cfg plan field (vs.data PUnit.unit)
        ⟨v0.data, v1.data, v2.data, v3.data⟩
      return ⟨result⟩
  | .uniform32 word, s => do
      let v ← evalOpR R word s
      if Random.Direct.uniformInputsValid v.data then
        some ⟨fun i => Ext.fin (Random.uniformReal (BitVec.ofNat 32 (v.data i)))⟩
      else none
  | .rand cfg seed offsets, s => do
      let vs ← evalOpR R seed s
      let vo ← evalOpR R offsets s
      let seedValue := vs.data PUnit.unit
      if cfg.inputsValid seedValue vo.data then
        some ⟨fun i => Ext.fin (Random.randReal seedValue (vo.data i)
          cfg.offsetType.offsetWidth cfg.nRounds)⟩
      else none
  | .randTensor cfg seed offsets, s => do
      let vs ← evalOpR R seed s
      let vo ← evalOpR R offsets s
      if cfg.tensorInputsValid vs.data vo.data then
        some ⟨fun i => Ext.fin (Random.randReal (vs.data i) (vo.data i)
          cfg.offsetType.offsetWidth cfg.nRounds)⟩
      else none
  | .broadcast e shape, s => do
      let v ← evalOpR R e s
      some ⟨fun _ => v.data PUnit.unit⟩
  | .full shape e, s => do
      let v ← evalOpR R e s
      some ⟨fun _ => v.data PUnit.unit⟩
  | .withPrecision _ _ a, s => evalOpR R a s
  | .castFloat src dst a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => R.round.cast src dst (va.data i)⟩
  | .castFloatTowardZero src dst a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => R.round.castTowardZero src dst (va.data i)⟩
  | .negFloat dtype a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => dtype.ofExt (dtype.toExt (va.data i)).neg⟩
  | .absFloat dtype a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => dtype.ofExt (dtype.toExt (va.data i)).abs⟩
  | .floatToInt _ src width a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => s.toSignedInt width i (src.toExt (va.data i))⟩
  | .floatToNat _ src width a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => s.toUnsignedInt width i (src.toExt (va.data i))⟩
  | .castNatToInt a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => Int.ofNat (va.data i)⟩
  | .castIntToNat a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => (va.data i).toNat⟩
  | .castRealToInt8 a, s => do
      let va ← evalOpR R a s
      some ⟨fun i => Ext.realToInt8 (va.data i)⟩
  | .decodeFloat8E5 dst a, s => do
      Float8E5Bits.decodeTile dst (← evalOpR R a s)
  | .add h bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop h.add bc va vb)
  | .sub h bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop h.sub bc va vb)
  | .mul h bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop h.mul bc va vb)
  | .div h bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop h.div bc va vb)
  | .divRN bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop NumericDType.real.div bc va vb)
  | .floorDiv h bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop h.floorDiv bc va vb)
  | .mod h bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop h.mod bc va vb)
  | .bitAnd bc a b, s => return Tile.bop (· &&& ·) bc (← evalOpR R a s) (← evalOpR R b s)
  | .bitOr bc a b, s => return Tile.bop (· ||| ·) bc (← evalOpR R a s) (← evalOpR R b s)
  | .bitXor bc a b, s => return Tile.bop (· ^^^ ·) bc (← evalOpR R a s) (← evalOpR R b s)
  | .shiftLeft bc a b, s => return Tile.bop (· <<< ·) bc (← evalOpR R a s) (← evalOpR R b s)
  | .shiftIn t left bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some ⟨fun i => s.shiftLane t left i (va.data (bc.leftIndex i)) (vb.data (bc.rightIndex i))⟩
  | .shiftRight bc a b, s => return Tile.bop (· >>> ·) bc (← evalOpR R a s) (← evalOpR R b s)
  | .exp a, s => return Tile.uop Ext.realExp (← evalOpR R a s)
  | .libdeviceExp a, s => return Tile.uop Ext.realExp (← evalOpR R a s)
  | .libdeviceLog a, s => return Tile.uop Ext.realLog (← evalOpR R a s)
  | .libdeviceExpm1 a, s => return Tile.uop Ext.realExpm1 (← evalOpR R a s)
  | .libdeviceTanh a, s => return Tile.uop Ext.realTanh (← evalOpR R a s)
  | .libdeviceLog1p a, s => return Tile.uop Ext.realLog1p (← evalOpR R a s)
  | .exp2 a, s => return Tile.uop Ext.realExp2 (← evalOpR R a s)
  | .log a, s => return Tile.uop Ext.realLog (← evalOpR R a s)
  | .log2 a, s => return Tile.uop Ext.realLog2 (← evalOpR R a s)
  | .sigmoid a, s => return Tile.uop Ext.realSigmoid (← evalOpR R a s)
  | .sqrt a, s => return Tile.uop Ext.realSqrt (← evalOpR R a s)
  | .sqrtRN a, s => return Tile.uop Ext.realSqrt (← evalOpR R a s)
  | .rsqrt a, s => return Tile.uop Ext.realRsqrt (← evalOpR R a s)
  | .libdeviceRsqrt a, s => return Tile.uop Ext.realRsqrt (← evalOpR R a s)
  | .tanh a, s => return Tile.uop Ext.realTanh (← evalOpR R a s)
  | .sin a, s => return Tile.uop Ext.realSin (← evalOpR R a s)
  | .cos a, s => return Tile.uop Ext.realCos (← evalOpR R a s)
  | .tan a, s => return Tile.uop Ext.realTan (← evalOpR R a s)
  | .atan a, s => return Tile.uop Ext.realAtan (← evalOpR R a s)
  | .cosh a, s => return Tile.uop Ext.realCosh (← evalOpR R a s)
  | .sinh a, s => return Tile.uop Ext.realSinh (← evalOpR R a s)
  | .erf a, s => return Tile.uop Ext.realErf (← evalOpR R a s)
  | .minPosInf a, s => return Tile.uop (fun x => Ext.minNum x Ext.posInf) (← evalOpR R a s)
  | .lt h bc a b, s => return Tile.cop h.lt bc (← evalOpR R a s) (← evalOpR R b s)
  | .le h bc a b, s => return Tile.cop h.le bc (← evalOpR R a s) (← evalOpR R b s)
  | .eq h bc a b, s => return Tile.cop h.eq bc (← evalOpR R a s) (← evalOpR R b s)
  | .gt h bc a b, s => return Tile.cop h.gt bc (← evalOpR R a s) (← evalOpR R b s)
  | .ge h bc a b, s => return Tile.cop h.ge bc (← evalOpR R a s) (← evalOpR R b s)
  | .ne h bc a b, s => return Tile.cop h.ne bc (← evalOpR R a s) (← evalOpR R b s)
  | .boolAnd bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop (fun x y : Bool => x && y) bc va vb)
  | .boolOr bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop (fun x y : Bool => x || y) bc va vb)
  | .boolNot a, s => do
      let va ← evalOpR R a s
      some (Tile.uop (fun x : Bool => !x) va)
  | .max2 bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop max bc va vb)
  | .maximumFloat dtype bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop (fun x y => dtype.ofExt
        (max (dtype.toExt x) (dtype.toExt y))) bc va vb)
  | .minimumFloat dtype bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop (fun x y => dtype.ofExt
        (Ext.minNum (dtype.toExt x) (dtype.toExt y))) bc va vb)
  | .pow bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.bop Ext.realPow bc va vb)
  | .libdevicePowi bc a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      if Int32Bits.valuesValid vb.data then some (Tile.libdevicePowi bc va vb) else none
  | .reduceMin axis keepDims a, s => do
      let va ← evalOpR R a s
      Tile.reduceMin axis keepDims va
  | .reduceMax axis keepDims a, s => do
      let va ← evalOpR R a s
      Tile.reduceMax axis keepDims va
  | .reduceMaxNat axis keepDims a, s => do
      let va ← evalOpR R a s
      Tile.reduceMaxNat axis keepDims va
  | .reduceMaxInt axis keepDims a, s => do
      let va ← evalOpR R a s
      Tile.reduceMaxInt axis keepDims va
  | .reduceSumInt axis keepDims a, s => do
      let va ← evalOpR R a s
      Tile.reduceSumInt axis keepDims va
  | .reduceSum axis keepDims a, s => return Tile.reduceSum axis keepDims (← evalOpR R a s)
  | .reduceSumBool axis keepDims a, s => do
      let v ← evalOpR R a s
      return ⟨TileShape.discreteBoolSum axis keepDims v.data⟩
  | .reduceBitNat bitOp axis keepDims a, s => do
      let v ← evalOpR R a s
      return ⟨TileShape.discreteBitFold bitOp.eval axis keepDims v.data⟩
  | .reduceSumTyped dtype axis keepDims a, s =>
      return Tile.reduceSumTyped dtype axis keepDims (← evalOpR R a s)
  | .reduceMaxTyped dtype axis keepDims a, s => do
      Tile.reduceMaxTyped dtype axis keepDims (← evalOpR R a s)
  | .scan op axis dir a, s => return Tile.scan op axis dir (← evalOpR R a s)
  | .scanInt op axis dir a, s => return Tile.scanInt op axis dir (← evalOpR R a s)
  | .argMax axis a, s => return Tile.argMaxDrop axis (← evalOpR R a s)
  | .argMaxInt axis a, s => do
      let v ← evalOpR R a s
      return ⟨TileShape.discreteIntArgMax axis v.data⟩
  | .argMaxTyped dtype axis a _, s => return Tile.argMaxTyped dtype axis (← evalOpR R a s)
  | .indexedMaxValue dtype axis a, s => do
      Tile.reduceMaxTyped dtype axis Bool.false (← evalOpR R a s)
  | .argMin axis a, s => return Tile.argMinDrop axis (← evalOpR R a s)
  | .sort axis a, s => return Tile.sortAxis axis (← evalOpR R a s)
  | .bitonicMerge descending axis a, s => return Tile.bitonicMergeAxis descending axis (← evalOpR R a s)
  | .sortInt axis a, s => return Tile.sortAxisInt axis (← evalOpR R a s)
  | .bitonicMergeInt descending axis a, s => return Tile.bitonicMergeAxisInt descending axis (← evalOpR R a s)
  | .dot (batch := batch) a b _, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.dot batch va vb)
  | .dotTyped left right out (batch := batch) (M := m) (K := k) (N := n) a b _, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      let product := Tile.dot batch (M := m) (K := k) (N := n)
        ⟨fun i => FloatDType.cast left .real (va.data i)⟩
        ⟨fun i => FloatDType.cast right .real (vb.data i)⟩
      some ⟨fun i => FloatDType.cast .real out (product.data i)⟩
  | .dotAcc left right out (batch := batch) (M := m) (K := k) (N := n) a b acc _, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      let vc ← evalOpR R acc s
      let product := Tile.dot batch (M := m) (K := k) (N := n)
        ⟨fun i => FloatDType.cast left .real (va.data i)⟩
        ⟨fun i => FloatDType.cast right .real (vb.data i)⟩
      some ⟨fun i => FloatDType.cast .real out
        (Ext.realAdd (product.data i) (FloatDType.cast out .real (vc.data i)))⟩
  | .dotInt (batch := batch) a b _, s =>
      -- Triton 3.7.1 multiplies int8 operands into an int32 result with no
      -- overflow check, even under `debug=True` (`semantic.dot`): the machine
      -- modes read it as an int32 result that wraps.
      match R.int with
      | .exact => do
          let va ← evalOpR R a s
          let vb ← evalOpR R b s
          some (Tile.dotInt batch va vb)
      | m => do
          let va ← evalOpR R a s
          let vb ← evalOpR R b s
          let v ← (⟨IntType.i32, FitKind.wraps⟩ : IntCheck).fitAll m (Tile.dotInt batch va vb).data
          some ⟨v⟩
  | .expandDim axis a, s => return Tile.expandDim axis (← evalOpR R a s)
  | .where c a b, s => do
      let vc ← evalOpR R c s
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      some (Tile.select vc va vb)
  | .ite c a b, s => do
      let vc ← evalOpR R c s
      if vc.data PUnit.unit then evalOpR R a s else evalOpR R b s
  | .natRequire (shape := shape) c a, s => do
      let vc ← evalOpR R c s
      let va ← evalOpR R a s
      if (TileShape.allIndices shape).all (fun i => vc.data i) then some va else none
  | .intRequire (shape := shape) c a, s => do
      let vc ← evalOpR R c s
      let va ← evalOpR R a s
      if (TileShape.allIndices shape).all (fun i => vc.data i) then some va else none
  | .natFit c a, s =>
      match R.int with
      | .exact =>
          if c.ty.signed || c.kind == .undefined then evalOpR R a s
          else do
            let va ← evalOpR R a s
            some ⟨fun i => va.data i % 2 ^ c.ty.width⟩
      | m => do
          let va ← evalOpR R a s
          let v ← c.fitNatAll m va.data
          some ⟨v⟩
  | .intFit c a, s =>
      match R.int with
      | .exact =>
          if c.ty.signed || c.kind == .undefined then evalOpR R a s
          else do
            let va ← evalOpR R a s
            some ⟨fun i => va.data i % 2 ^ c.ty.width⟩
      | m => do
          let va ← evalOpR R a s
          let v ← c.fitAll m va.data
          some ⟨v⟩
  | .transpose (batch := batch) a, s => do
      let va ← evalOpR R a s
      some (Tile.transpose batch va)
  | .reshape _ a, s => return Tile.reshape (← evalOpR R a s)
  | .remap _ map a, s => return Tile.remap map (← evalOpR R a s)
  | .join a b, s => return Tile.join (← evalOpR R a s) (← evalOpR R b s)
  | .gather _ f a b, s => do
      let va ← evalOpR R a s
      let vb ← evalOpR R b s
      Tile.gather f va vb
  | .split side a, s => return Tile.split side (← evalOpR R a s)
  | .ptrBase region, _ => some (Tile.scalar (Region.cast region, 0))
  | .ptrAdd bc ptr off, s => do
      let ptrs ← evalOpR R ptr s
      let offs ← evalOpR R off s
      some (Tile.ptrAdd bc ptrs offs)
  | .ptrAddInt bc ptr off, s => do
      let ptrs ← evalOpR R ptr s
      let offs ← evalOpR R off s
      some (Tile.ptrAddInt bc ptrs offs)
  | .ptrSub bc ptr off, s => do
      let ptrs ← evalOpR R ptr s
      let offs ← evalOpR R off s
      some (Tile.ptrSub bc ptrs offs)
  | .makeBlockPtr region baseOffset parentShape blockShape strides offsets, _ =>
      some ⟨fun _ =>
        { region := Region.cast region
        , baseOffset := (baseOffset : Int)
        , parentShape := parentShape
        , blockShape := blockShape
        , strides := strides.map (Nat.cast : Nat → Int)
        , offsets := offsets.map (Nat.cast : Nat → Int) }⟩
  | .makeBlockPtrDyn region baseOffset parentShape blockShape strides offsets, s => do
      let base ← evalOpR R baseOffset s
      some ⟨fun _ =>
        { region := region
        , baseOffset := (base.data PUnit.unit : Int)
        , parentShape := parentShape
        , blockShape := blockShape
        , strides := strides.map (Nat.cast : Nat → Int)
        , offsets := offsets.map (Nat.cast : Nat → Int) }⟩
  | .makeBlockPtrDynOffsets region baseOffset parentShape blockShape strides offsets, s => do
      let base ← evalOpR R baseOffset s
      let offsets ← offsets.mapM (fun off => do
        let v ← evalOpR R off s
        some (v.data PUnit.unit))
      some ⟨fun _ =>
        { region := region
        , baseOffset := (base.data PUnit.unit : Int)
        , parentShape := parentShape
        , blockShape := blockShape
        , strides := strides.map (Nat.cast : Nat → Int)
        , offsets := offsets.map (Nat.cast : Nat → Int) }⟩
  | .makeBlockPtrDynMetadata region baseOffset parentShape blockShape strides offsets, s => do
      let base ← evalOpR R baseOffset s
      let strides ← strides.mapM (fun stride => do
        let value ← evalOpR R stride s
        some (value.data PUnit.unit))
      let offsets ← offsets.mapM (fun off => do
        let value ← evalOpR R off s
        some (value.data PUnit.unit))
      some ⟨fun _ => ⟨region,base.data PUnit.unit,parentShape,blockShape,strides,offsets⟩⟩
  | .makeBlockPtrDynShape region baseOffset parentShape blockShape strides offsets, s => do
      let base ← evalOpR R baseOffset s
      let parentShape ← parentShape.mapM (fun extent => do
        let value ← evalOpR R extent s
        some (value.data PUnit.unit))
      let strides ← strides.mapM (fun stride => do
        let value ← evalOpR R stride s
        some (value.data PUnit.unit))
      let offsets ← offsets.mapM (fun off => do
        let value ← evalOpR R off s
        some (value.data PUnit.unit))
      some ⟨fun _ => ⟨region,base.data PUnit.unit,parentShape.map Int.toNat,blockShape,strides,offsets⟩⟩
  | .advanceBlockPtr ptr deltas, s => do
      let p ← evalOpR R ptr s
      some ⟨fun i => (p.data i).advance deltas⟩
  | .advanceBlockPtrDyn ptr deltas, s => do
      let p ← evalOpR R ptr s
      let ds ← deltas.mapM (fun delta => do
        let v ← evalOpR R delta s
        some (v.data PUnit.unit))
      some ⟨fun i => (p.data i).advance ds⟩
  | .load dtype mem mask padding, s => do
      -- The cell a lane reads, its signed address, and whether it is in bounds.
      let addr : TileIndex shape → RegionName × Nat × Int × Bool ←
        match mem with
        | .region region off => do
            let offsets ← evalOpR R off s
            let address : TileIndex shape → Int ←
              match mask with
              | .mask _ =>
                  match off.signedOffset? with
                  | some z => do
                      let integers ← evalOpR R z.op s
                      some fun i => (z.base : Int) + integers.data (z.lane i)
                  | none => some fun i => (offsets.data i : Int)
              | _ => some fun i => (offsets.data i : Int)
            some fun i => (Region.cast region, offsets.data i, address i, true)
        | .ptr ptr => do
            let ptrs ← evalOpR R ptr s
            let active : TileIndex shape → Bool ←
              match mask with
              | .none => some (fun _ : TileIndex shape => true)
              | .mask mask => do
                  let masks ← evalOpR R mask s
                  some (fun i : TileIndex shape => masks.data i)
              | .maskOther mask _ => do
                  let masks ← evalOpR R mask s
                  some (fun i : TileIndex shape => masks.data i)
            if ptrs.ptrLanesValid active then
              some fun i =>
                let p := ptrs.data i
                (p.1, p.2.toNat, p.2, true)
            else none
        | .blockPtr ptr boundaryCheck => do
            let ptrs ← evalOpR R ptr s
            let active : TileIndex shape → Bool ←
              match mask with
              | .none => some (fun _ : TileIndex shape => true)
              | .mask mask => do
                  let masks ← evalOpR R mask s
                  some (fun i : TileIndex shape => masks.data i)
              | .maskOther mask _ => do
                  let masks ← evalOpR R mask s
                  some (fun i : TileIndex shape => masks.data i)
            if ptrs.blockLanesValid boundaryCheck active then
              some fun i =>
                let bp := ptrs.data i
                let idx := TileShape.indexToList shape i
                (bp.region, (bp.address idx).toNat, bp.address idx, bp.inBounds idx boundaryCheck)
            else none
      let read := fun i =>
        let (region, offset, address, ok) := addr i
        if ok then s.readMemValue dtype region offset else s.paddingValue dtype padding region address
      match mask with
      | .none => some ⟨read⟩
      | .mask mask => do
          let masks ← evalOpR R mask s
          some ⟨fun i =>
            let (region, offset, address, ok) := addr i
            if masks.data i then
              if ok then s.readMemValue dtype region offset else s.paddingValue dtype padding region address
            else if ok then s.unspecifiedValue dtype region address padding.intType?
            else s.paddingValue dtype padding region address⟩
      | .maskOther mask other => do
          let masks ← evalOpR R mask s
          let others ← evalOpR R other s
          some ⟨fun i => if masks.data i then read i else others.data i⟩
  | .natToReal a, s => return Tile.natToReal (← evalOpR R a s)
  | .intToReal a, s => return Tile.intToReal (← evalOpR R a s)
termination_by op => sizeOf op
decreasing_by all_goals first
  | decreasing_tactic
  | (rename_i z _; have := z.small; simp; omega)

/-! ## Degeneration to the trivial model

At `RoundingModel.triv` every rounding function is the identity, so the
parametric evaluator collapses onto `evalOp` case by case:
`RoundingModel.triv_cast` discharges the single differing case
(`Op.castFloat`), and every other arm is a verbatim copy whose recursive
occurrences rewrite by the induction hypothesis. Stated as an
equation-compiler recursion (one arm per constructor), mutually with a
pointwise `List.mapM` congruence for the nested offsets list of
`Op.makeBlockPtrDynOffsets`. -/

set_option maxHeartbeats 1600000 in
mutual

/-- The rounding-model-parametric evaluator degenerates to the existing
evaluator at the trivial model: `evalOpR .triv` *is* `evalOp`. -/
theorem evalOpR_triv : ∀ {dtype : TileDType} {shape : TileShape} (op : Op dtype shape)
    (s : BlockState), evalOpR RoundingModel.triv op s = evalOp op s
  | _, _, .const _, _ => by simp only [evalOpR, evalOp]
  | _, _, .constFloat _ _, _ => by simp only [evalOpR, evalOp]
  | _, _, .constNat _, _ => by simp only [evalOpR, evalOp]
  | _, _, .constInt _, _ => by simp only [evalOpR, evalOp]
  | _, _, .constBool _, _ => by simp only [evalOpR, evalOp]
  | _, _, .negInf, _ => by simp only [evalOpR, evalOp]
  | _, _, .programId _, _ => by simp only [evalOpR, evalOp]
  | _, _, .numPrograms _, _ => by simp only [evalOpR, evalOp]
  | _, _, .ref _ _ _, _ => by simp only [evalOpR, evalOp]
  | _, _, .arange _, _ => by simp only [evalOpR, evalOp]
  | _, _, .broadcast e _, s => by simp only [evalOpR, evalOp, evalOpR_triv e s]
  | _, _, .full _ e, s => by simp only [evalOpR, evalOp, evalOpR_triv e s]
  | _, _, .withPrecision _ _ a, s => by
      simpa only [evalOpR, evalOp] using evalOpR_triv a s
  | _, _, .castFloat src dst a, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, RoundingModel.triv_cast]
  | _, _, .castFloatTowardZero src dst a, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, RoundingModel.triv_castTowardZero]
  | _, _, .negFloat dtype a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .absFloat dtype a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .floatToInt _ _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .floatToNat _ _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .castNatToInt a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .castIntToNat a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .castRealToInt8 a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .decodeFloat8E5 dst a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .add _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .sub _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .mul _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .div _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .divRN _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .floorDiv _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .mod _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .bitAnd _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .philox4x32 _ _ _ seed c0 c1 c2 c3, s => by
      simp only [evalOpR, evalOp, evalOpR_triv seed s,
        evalOpR_triv c0 s, evalOpR_triv c1 s, evalOpR_triv c2 s, evalOpR_triv c3 s]
  | _, _, .uniform32 word, s => by
      simp only [evalOpR, evalOp, evalOpR_triv word s]
  | _, _, .rand _ seed offsets, s => by
      simp only [evalOpR, evalOp, evalOpR_triv seed s, evalOpR_triv offsets s]
  | _, _, .randTensor _ seed offsets, s => by
      simp only [evalOpR, evalOp, evalOpR_triv seed s, evalOpR_triv offsets s]
  | _, _, .bitOr _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .bitXor _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .shiftLeft _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .shiftIn _ _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .shiftRight _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .exp a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .libdeviceExp a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .libdeviceLog a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .libdeviceExpm1 a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .libdeviceTanh a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .libdeviceLog1p a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .exp2 a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .log a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .log2 a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .sigmoid a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .sqrt a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .sqrtRN a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .rsqrt a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .libdeviceRsqrt a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .tanh a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .sin a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .cos a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .tan a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .atan a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .cosh a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .sinh a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .erf a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .minPosInf a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .lt _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .le _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .eq _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .gt _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .ge _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .ne _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .boolAnd _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .boolOr _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .boolNot a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .max2 _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .maximumFloat _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .minimumFloat _ _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .pow _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .libdevicePowi _ a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .reduceMin _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceMax _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceMaxNat _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceMaxInt _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceSumInt _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceSum _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceSumBool _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceBitNat _ _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceSumTyped _ _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reduceMaxTyped _ _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .scan _ _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .scanInt _ _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .argMax _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .argMaxInt _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .argMaxTyped _ _ a _, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .indexedMaxValue _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .argMin _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .sort _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .bitonicMerge _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .sortInt _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .bitonicMergeInt _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .dot a b _, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .dotTyped _ _ _ a b _, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .dotAcc _ _ _ a b acc _, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s, evalOpR_triv acc s]
  | _, _, .dotInt a b _, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .expandDim _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .where c a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv c s, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .ite c a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv c s, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .natRequire c a, s => by
      simp only [evalOpR, evalOp, evalOpR_triv c s, evalOpR_triv a s]
  | _, _, .intRequire c a, s => by
      simp only [evalOpR, evalOp, evalOpR_triv c s, evalOpR_triv a s]
  | _, _, .natFit _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .intFit _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .transpose a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .reshape _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .remap _ _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .join a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .gather outSh f a b, s => by
      simp only [evalOpR, evalOp, evalOpR_triv a s, evalOpR_triv b s]
  | _, _, .split _ a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .ptrBase _, _ => by simp only [evalOpR, evalOp]
  | _, _, .ptrAdd _ p o, s => by
      simp only [evalOpR, evalOp, evalOpR_triv p s, evalOpR_triv o s]
  | _, _, .ptrAddInt _ p o, s => by
      simp only [evalOpR, evalOp, evalOpR_triv p s, evalOpR_triv o s]
  | _, _, .ptrSub _ p o, s => by
      simp only [evalOpR, evalOp, evalOpR_triv p s, evalOpR_triv o s]
  | _, _, .makeBlockPtr _ _ _ _ _ _, _ => by simp only [evalOpR, evalOp]
  | _, _, .makeBlockPtrDyn _ base _ _ _ _, s => by
      simp only [evalOpR, evalOp, evalOpR_triv base s]
  | _, _, .makeBlockPtrDynOffsets _ base _ _ _ offsets, s => by
      simp only [evalOpR, evalOp, evalOpR_triv base s, evalOpR_triv_offsets offsets s]
  | _, _, .makeBlockPtrDynMetadata _ base _ _ strides offsets, s => by
      simp only [evalOpR,evalOp,evalOpR_triv base s,
        evalOpR_triv_offsets strides s,evalOpR_triv_offsets offsets s]
  | _, _, .makeBlockPtrDynShape _ base shape _ strides offsets, s => by
      simp only [evalOpR,evalOp,evalOpR_triv base s,
        evalOpR_triv_offsets shape s,evalOpR_triv_offsets strides s,evalOpR_triv_offsets offsets s]
  | _, _, .advanceBlockPtr p _, s => by simp only [evalOpR, evalOp, evalOpR_triv p s]
  | _, _, .advanceBlockPtrDyn p ds, s => by
      simp only [evalOpR, evalOp, evalOpR_triv p s, evalOpR_triv_offsets ds s]
  | _, _, .load _ (.region region off) .none padding, s => by
      simp only [evalOpR, evalOp, evalOpR_triv off s]
  | _, _, .load dt (.region region off) (.mask m) padding, s => by
      cases hz : off.signedOffset? with
      | none => simp only [evalOpR, evalOp, evalOpR_triv off s, evalOpR_triv m s, hz]
      | some z =>
          have := z.small
          simp only [evalOpR, evalOp, evalOpR_triv off s, evalOpR_triv m s, hz,
            evalOpR_triv z.op s]
  | _, _, .load _ (.region region off) (.maskOther m other) padding, s => by
      simp only [evalOpR, evalOp, evalOpR_triv off s, evalOpR_triv m s, evalOpR_triv other s]
  | _, _, .load _ (.ptr p) .none padding, s => by
      simp only [evalOpR, evalOp, evalOpR_triv p s]
  | _, _, .load dt (.ptr p) (.mask m) padding, s => by
      cases dt <;> simp only [evalOpR, evalOp, evalOpR_triv p s, evalOpR_triv m s]
  | _, _, .load _ (.ptr p) (.maskOther m other) padding, s => by
      simp only [evalOpR, evalOp, evalOpR_triv p s, evalOpR_triv m s, evalOpR_triv other s]
  | _, _, .load _ (.blockPtr p _) .none padding, s => by
      simp only [evalOpR, evalOp, evalOpR_triv p s]
  | _, _, .load dt (.blockPtr p _) (.mask m) padding, s => by
      cases dt <;> simp only [evalOpR, evalOp, evalOpR_triv p s, evalOpR_triv m s]
  | _, _, .load _ (.blockPtr p _) (.maskOther m other) padding, s => by
      simp only [evalOpR, evalOp, evalOpR_triv p s, evalOpR_triv m s, evalOpR_triv other s]
  | _, _, .natToReal a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
  | _, _, .intToReal a, s => by simp only [evalOpR, evalOp, evalOpR_triv a s]
termination_by dtype shape op _ => sizeOf op
decreasing_by all_goals (simp_wf <;> omega)

/-- Pointwise `evalOpR_triv` congruence across the `List.mapM` in the
`Op.makeBlockPtrDynOffsets` case (the nested-list recursion of `Op`). -/
private theorem evalOpR_triv_offsets {dtype : TileDType} :
    ∀ (offsets : List (Op dtype [])) (s : BlockState),
    offsets.mapM (fun off => do
      let v ← evalOpR RoundingModel.triv off s
      some (v.data PUnit.unit)) =
    offsets.mapM (fun off => do
      let v ← evalOp off s
      some (v.data PUnit.unit))
  | [], _ => rfl
  | off :: rest, s => by
      simp only [List.mapM_cons, evalOpR_triv off s, evalOpR_triv_offsets rest s]
termination_by offsets _ => sizeOf offsets
decreasing_by all_goals (simp_wf <;> omega)

end

/-- In the exact integer mode a signed integer result is its exact value. -/
theorem evalOpR_natFit_exact_signed (R : RoundingModel) {shape : TileShape} {c : IntCheck}
    (h : c.ty.signed = true) (a : Op .nat shape) (s : BlockState) :
    evalOpR (R : MachineModel) (.natFit c a) s = evalOpR R a s := by
  simp [evalOpR, h]

theorem evalOpR_intFit_exact_signed (R : RoundingModel) {shape : TileShape} {c : IntCheck}
    (h : c.ty.signed = true) (a : Op .int shape) (s : BlockState) :
    evalOpR (R : MachineModel) (.intFit c a) s = evalOpR R a s := by
  simp [evalOpR, h]

@[simp] theorem evalOpR_natFit_exact_i32 (R : RoundingModel) {shape : TileShape}
    (a : Op .nat shape) (s : BlockState) :
    evalOpR (R : MachineModel) (.natFit (IntType.i32 : IntCheck) a) s = evalOpR R a s :=
  evalOpR_natFit_exact_signed R rfl a s

@[simp] theorem evalOpR_natFit_exact_i64 (R : RoundingModel) {shape : TileShape}
    (a : Op .nat shape) (s : BlockState) :
    evalOpR (R : MachineModel) (.natFit (IntType.i64 : IntCheck) a) s = evalOpR R a s :=
  evalOpR_natFit_exact_signed R rfl a s

@[simp] theorem evalOpR_intFit_exact_i32 (R : RoundingModel) {shape : TileShape}
    (a : Op .int shape) (s : BlockState) :
    evalOpR (R : MachineModel) (.intFit (IntType.i32 : IntCheck) a) s = evalOpR R a s :=
  evalOpR_intFit_exact_signed R rfl a s

@[simp] theorem evalOpR_intFit_exact_i64 (R : RoundingModel) {shape : TileShape}
    (a : Op .int shape) (s : BlockState) :
    evalOpR (R : MachineModel) (.intFit (IntType.i64 : IntCheck) a) s = evalOpR R a s :=
  evalOpR_intFit_exact_signed R rfl a s

@[simp] theorem evalOpR_castFloat (R : MachineModel) (src dst : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOpR R (.castFloat src dst a) s = (do
      let va ← evalOpR R a s
      some (⟨fun i => R.round.cast src dst (va.data i)⟩ : Tile dst.toTileDType shape)) := by
  simp [evalOpR]

@[simp] theorem evalOpR_castFloatTowardZero (R : MachineModel) (src dst : FloatDType)
    {shape : TileShape} (a : Op src.toTileDType shape) (s : BlockState) :
    evalOpR R (.castFloatTowardZero src dst a) s = (do
      let va ← evalOpR R a s
      some (⟨fun i => R.round.castTowardZero src dst (va.data i)⟩ :
        Tile dst.toTileDType shape)) := by
  simp [evalOpR]

/-- The signed address of each lane of an offset, before the start of its
buffer is refused. An offset that is not made from an integer has its own value
`offsets`. -/
noncomputable def Op.signedLanesR (offset : Op .nat shape) (R : MachineModel) (s : BlockState)
    (offsets : Tile .nat shape) : Option (TileIndex shape → Int) :=
  match offset.signedOffset? with
  | some z => do
      let integers ← evalOpR R z.op s
      some fun i => (z.base : Int) + integers.data (z.lane i)
  | none => some fun i => (offsets.data i : Int)

theorem Op.signedLanesR_congr (offset : Op .nat shape) {R R' : MachineModel} {s t : BlockState}
    (offsets : Tile .nat shape)
    (h : ∀ z, offset.signedOffset? = some z → evalOpR R z.op s = evalOpR R' z.op t) :
    offset.signedLanesR R s offsets = offset.signedLanesR R' t offsets := by
  cases hz : offset.signedOffset? with
  | none => simp only [Op.signedLanesR, hz]
  | some z => simp only [Op.signedLanesR, hz, h z hz]

/-- A masked load without `other` reads the kept lanes. The others are
unspecified at their signed address. -/
theorem evalOpR_load_region_mask {dtype : TileDType} {shape : TileShape}
    (R : MachineModel) (region : Region dtype) (off : Op .nat shape) (mask : Op .bool shape)
    (padding : PaddingOption) (s : BlockState) :
    evalOpR R (.load dtype (.region region off) (.mask mask) padding) s = (do
      let offsets ← evalOpR R off s
      let address ← off.signedLanesR R s offsets
      let masks ← evalOpR R mask s
      some ⟨fun i => if masks.data i then
          s.readMemValue dtype (Region.cast region) (offsets.data i)
        else s.unspecifiedValue dtype (Region.cast region) (address i) padding.intType?⟩) := by
  cases hz : off.signedOffset? <;>
    simp only [evalOpR, Op.signedLanesR, hz, Option.bind_eq_bind, Option.bind_assoc, Option.bind_some, ite_true]

@[simp] theorem Op.signedLanesR_triv (offset : Op .nat shape) (s : BlockState)
    (offsets : Tile .nat shape) :
    offset.signedLanesR RoundingModel.triv s offsets = offset.signedLanes s offsets := by
  cases hz : offset.signedOffset? <;>
    simp only [Op.signedLanesR, Op.signedLanes, hz, evalOpR_triv]

/-! An access at a signed offset has a value only where the offset is not
below zero; under a mask, only on the lanes the mask keeps. The integer mode
does not enter: the check is on the offset already computed. -/

open Classical in
@[simp high] theorem evalOpR_accessOffset (R : MachineModel) {shape : TileShape}
    (off : Op .int shape) (s : BlockState) :
    evalOpR R (Op.accessOffset off) s =
      (evalOpR R off s).bind fun v =>
        if ∀ i, 0 ≤ v.data i then some ⟨fun i => (v.data i).toNat⟩ else none := by
  cases h : evalOpR R off s with
  | none => simp only [Op.accessOffset, evalOpR, h, Option.bind_eq_bind, Option.bind_none]
  | some v =>
      simp only [Op.accessOffset, evalOpR, h, Option.bind_eq_bind, Option.bind_some,
        Option.pure_def]
      congr 1
      apply propext
      simp only [List.all_eq_true]
      constructor
      · intro hall i
        have := hall i (TileShape.mem_allIndices _ i)
        simpa [Tile.cop, ComparableDType.ge] using this
      · intro hv i _
        simp [Tile.cop, ComparableDType.ge, hv i]

open Classical in
@[simp high] theorem evalOpR_maskedAccessOffset (R : MachineModel) {shape : TileShape}
    (mask : Op .bool shape) (off : Op .int shape) (s : BlockState) :
    evalOpR R (Op.maskedAccessOffset mask off) s =
      (evalOpR R mask s).bind fun m => (evalOpR R off s).bind fun v =>
        if ∀ i, m.data i = true → 0 ≤ v.data i then some ⟨fun i => (v.data i).toNat⟩
        else none := by
  cases hm : evalOpR R mask s with
  | none => simp only [Op.maskedAccessOffset, evalOpR, hm, Option.bind_eq_bind, Option.bind_none]
  | some m =>
      cases h : evalOpR R off s with
      | none => simp only [Op.maskedAccessOffset, evalOpR, hm, h, Option.bind_eq_bind,
          Option.bind_some, Option.bind_none]
      | some v =>
          simp only [Op.maskedAccessOffset, evalOpR, hm, h, Option.bind_eq_bind,
            Option.bind_some, Option.pure_def]
          congr 1
          apply propext
          simp only [List.all_eq_true]
          constructor
          · intro hall i hi
            have := hall i (TileShape.mem_allIndices _ i)
            simpa [Tile.bop, Tile.uop, Tile.cop, ComparableDType.ge, hi] using this
          · intro hv i _
            cases hmi : m.data i with
            | false => simp [Tile.bop, Tile.uop, hmi]
            | true => simp [Tile.bop, Tile.uop, Tile.cop, ComparableDType.ge, hmi, hv i hmi]

end VeriTile.Triton
