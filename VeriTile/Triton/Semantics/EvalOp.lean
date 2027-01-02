/-
VeriTile.Triton.Semantics.EvalOp

Expression evaluation for the typed Triton AST.
-/

import VeriTile.Triton.Semantics.Float8
import VeriTile.Triton.Core.IntegerFit
import VeriTile.Triton.Core.Integer
import VeriTile.Triton.Random.Values
import VeriTile.Triton.Random.UniformValues
import Batteries.Data.Nat.Bitwise

namespace VeriTile.Triton

@[simp] theorem option_match_bind {α β : Type}
    (x : Option α) (f : α → Option β) :
    (match x, f with
      | none, _ => none
      | some a, f => f a) = x.bind f := by
  cases x <;> rfl

set_option maxHeartbeats 800000 in
noncomputable def evalOp : Op dtype shape → BlockState → Option (Tile dtype shape)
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
      let vs ← evalOp seed s
      let v0 ← evalOp c0 s
      let v1 ← evalOp c1 s
      let v2 ← evalOp c2 s
      let v3 ← evalOp c3 s
      let result ← Random.Direct.evalField cfg plan field (vs.data PUnit.unit)
        ⟨v0.data, v1.data, v2.data, v3.data⟩
      return ⟨result⟩
  | .uniform32 word, s => do
      let v ← evalOp word s
      if Random.Direct.uniformInputsValid v.data then
        some ⟨fun i => Ext.fin (Random.uniformReal (BitVec.ofNat 32 (v.data i)))⟩
      else none
  | .rand cfg seed offsets, s => do
      let vs ← evalOp seed s
      let vo ← evalOp offsets s
      let seedValue := vs.data PUnit.unit
      if cfg.inputsValid seedValue vo.data then
        some ⟨fun i => Ext.fin (Random.randReal seedValue (vo.data i)
          cfg.offsetType.offsetWidth cfg.nRounds)⟩
      else none
  | .randTensor cfg seed offsets, s => do
      let vs ← evalOp seed s
      let vo ← evalOp offsets s
      if cfg.tensorInputsValid vs.data vo.data then
        some ⟨fun i => Ext.fin (Random.randReal (vs.data i) (vo.data i)
          cfg.offsetType.offsetWidth cfg.nRounds)⟩
      else none
  | .broadcast e shape, s => do
      let v ← evalOp e s
      some ⟨fun _ => v.data PUnit.unit⟩
  | .full shape e, s => do
      let v ← evalOp e s
      some ⟨fun _ => v.data PUnit.unit⟩
  | .withPrecision _ _ a, s => evalOp a s
  | .castFloat src dst a, s => do
      let va ← evalOp a s
      some ⟨fun i => src.cast dst (va.data i)⟩
  | .castFloatTowardZero src dst a, s => do
      let va ← evalOp a s
      some ⟨fun i => src.cast dst (va.data i)⟩
  | .negFloat dtype a, s => do
      let va ← evalOp a s
      some ⟨fun i => dtype.ofExt (dtype.toExt (va.data i)).neg⟩
  | .absFloat dtype a, s => do
      let va ← evalOp a s
      some ⟨fun i => dtype.ofExt (dtype.toExt (va.data i)).abs⟩
  | .floatToInt _ src width a, s => do
      let va ← evalOp a s
      some ⟨fun i => s.toSignedInt width i (src.toExt (va.data i))⟩
  | .floatToNat _ src width a, s => do
      let va ← evalOp a s
      some ⟨fun i => s.toUnsignedInt width i (src.toExt (va.data i))⟩
  | .castNatToInt a, s => do
      let va ← evalOp a s
      some ⟨fun i => Int.ofNat (va.data i)⟩
  | .castIntToNat a, s => do
      let va ← evalOp a s
      some ⟨fun i => (va.data i).toNat⟩
  | .castRealToInt8 a, s => do
      let va ← evalOp a s
      some ⟨fun i => Ext.realToInt8 (va.data i)⟩
  | .decodeFloat8E5 dst a, s => do
      Float8E5Bits.decodeTile dst (← evalOp a s)
  | .add h bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop h.add bc va vb)
  | .sub h bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop h.sub bc va vb)
  | .mul h bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop h.mul bc va vb)
  | .div h bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop h.div bc va vb)
  | .divRN bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop NumericDType.real.div bc va vb)
  | .floorDiv h bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop h.floorDiv bc va vb)
  | .mod h bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop h.mod bc va vb)
  | .bitAnd bc a b, s => return Tile.bop (· &&& ·) bc (← evalOp a s) (← evalOp b s)
  | .bitOr bc a b, s => return Tile.bop (· ||| ·) bc (← evalOp a s) (← evalOp b s)
  | .bitXor bc a b, s => return Tile.bop (· ^^^ ·) bc (← evalOp a s) (← evalOp b s)
  | .shiftLeft bc a b, s => return Tile.bop (· <<< ·) bc (← evalOp a s) (← evalOp b s)
  | .shiftRight bc a b, s => return Tile.bop (· >>> ·) bc (← evalOp a s) (← evalOp b s)
  | .shiftIn t left bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some ⟨fun i => s.shiftLane t left i (va.data (bc.leftIndex i)) (vb.data (bc.rightIndex i))⟩
  | .exp a, s => return Tile.uop Ext.realExp (← evalOp a s)
  | .libdeviceExp a, s => return Tile.uop Ext.realExp (← evalOp a s)
  | .libdeviceLog a, s => return Tile.uop Ext.realLog (← evalOp a s)
  | .libdeviceExpm1 a, s => return Tile.uop Ext.realExpm1 (← evalOp a s)
  | .libdeviceTanh a, s => return Tile.uop Ext.realTanh (← evalOp a s)
  | .libdeviceLog1p a, s => return Tile.uop Ext.realLog1p (← evalOp a s)
  | .exp2 a, s => return Tile.uop Ext.realExp2 (← evalOp a s)
  | .log a, s => return Tile.uop Ext.realLog (← evalOp a s)
  | .log2 a, s => return Tile.uop Ext.realLog2 (← evalOp a s)
  | .sigmoid a, s => return Tile.uop Ext.realSigmoid (← evalOp a s)
  | .sqrt a, s => return Tile.uop Ext.realSqrt (← evalOp a s)
  | .sqrtRN a, s => return Tile.uop Ext.realSqrt (← evalOp a s)
  | .rsqrt a, s => return Tile.uop Ext.realRsqrt (← evalOp a s)
  | .libdeviceRsqrt a, s => return Tile.uop Ext.realRsqrt (← evalOp a s)
  | .tanh a, s => return Tile.uop Ext.realTanh (← evalOp a s)
  | .sin a, s => return Tile.uop Ext.realSin (← evalOp a s)
  | .cos a, s => return Tile.uop Ext.realCos (← evalOp a s)
  | .tan a, s => return Tile.uop Ext.realTan (← evalOp a s)
  | .atan a, s => return Tile.uop Ext.realAtan (← evalOp a s)
  | .cosh a, s => return Tile.uop Ext.realCosh (← evalOp a s)
  | .sinh a, s => return Tile.uop Ext.realSinh (← evalOp a s)
  | .erf a, s => return Tile.uop Ext.realErf (← evalOp a s)
  | .minPosInf a, s => return Tile.uop (fun x => Ext.minNum x Ext.posInf) (← evalOp a s)
  | .lt h bc a b, s => return Tile.cop h.lt bc (← evalOp a s) (← evalOp b s)
  | .le h bc a b, s => return Tile.cop h.le bc (← evalOp a s) (← evalOp b s)
  | .eq h bc a b, s => return Tile.cop h.eq bc (← evalOp a s) (← evalOp b s)
  | .gt h bc a b, s => return Tile.cop h.gt bc (← evalOp a s) (← evalOp b s)
  | .ge h bc a b, s => return Tile.cop h.ge bc (← evalOp a s) (← evalOp b s)
  | .ne h bc a b, s => return Tile.cop h.ne bc (← evalOp a s) (← evalOp b s)
  | .boolAnd bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop (fun x y : Bool => x && y) bc va vb)
  | .boolOr bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop (fun x y : Bool => x || y) bc va vb)
  | .boolNot a, s => do
      let va ← evalOp a s
      some (Tile.uop (fun x : Bool => !x) va)
  | .max2 bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop max bc va vb)
  | .maximumFloat dtype bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop (fun x y => dtype.ofExt
        (max (dtype.toExt x) (dtype.toExt y))) bc va vb)
  | .minimumFloat dtype bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop (fun x y => dtype.ofExt
        (Ext.minNum (dtype.toExt x) (dtype.toExt y))) bc va vb)
  | .pow bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.bop Ext.realPow bc va vb)
  | .libdevicePowi bc a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      if Int32Bits.valuesValid vb.data then some (Tile.libdevicePowi bc va vb) else none
  | .reduceMin axis keepDims a, s => do
      let va ← evalOp a s
      Tile.reduceMin axis keepDims va
  | .reduceMax axis keepDims a, s => do
      let va ← evalOp a s
      Tile.reduceMax axis keepDims va
  | .reduceMaxNat axis keepDims a, s => do
      let va ← evalOp a s
      Tile.reduceMaxNat axis keepDims va
  | .reduceMaxInt axis keepDims a, s => do
      let va ← evalOp a s
      Tile.reduceMaxInt axis keepDims va
  | .reduceSumInt axis keepDims a, s => do
      let va ← evalOp a s
      Tile.reduceSumInt axis keepDims va
  | .reduceSum axis keepDims a, s => return Tile.reduceSum axis keepDims (← evalOp a s)
  | .reduceSumBool axis keepDims a, s => do
      let v ← evalOp a s
      return ⟨TileShape.discreteBoolSum axis keepDims v.data⟩
  | .reduceBitNat bitOp axis keepDims a, s => do
      let v ← evalOp a s
      return ⟨TileShape.discreteBitFold bitOp.eval axis keepDims v.data⟩
  | .reduceSumTyped dtype axis keepDims a, s =>
      return Tile.reduceSumTyped dtype axis keepDims (← evalOp a s)
  | .reduceMaxTyped dtype axis keepDims a, s => do
      Tile.reduceMaxTyped dtype axis keepDims (← evalOp a s)
  | .scan op axis dir a, s => return Tile.scan op axis dir (← evalOp a s)
  | .scanInt op axis dir a, s => return Tile.scanInt op axis dir (← evalOp a s)
  | .argMax axis a, s => return Tile.argMaxDrop axis (← evalOp a s)
  | .argMaxInt axis a, s => do
      let v ← evalOp a s
      return ⟨TileShape.discreteIntArgMax axis v.data⟩
  | .argMaxTyped dtype axis a _, s => return Tile.argMaxTyped dtype axis (← evalOp a s)
  | .indexedMaxValue dtype axis a, s => do
      Tile.reduceMaxTyped dtype axis Bool.false (← evalOp a s)
  | .argMin axis a, s => return Tile.argMinDrop axis (← evalOp a s)
  | .sort axis a, s => return Tile.sortAxis axis (← evalOp a s)
  | .bitonicMerge descending axis a, s => return Tile.bitonicMergeAxis descending axis (← evalOp a s)
  | .sortInt axis a, s => return Tile.sortAxisInt axis (← evalOp a s)
  | .bitonicMergeInt descending axis a, s => return Tile.bitonicMergeAxisInt descending axis (← evalOp a s)
  | .dot (batch := batch) a b _, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.dot batch va vb)
  | .dotTyped left right out (batch := batch) (M := m) (K := k) (N := n) a b _, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      let product := Tile.dot batch (M := m) (K := k) (N := n)
        ⟨fun i => FloatDType.cast left .real (va.data i)⟩
        ⟨fun i => FloatDType.cast right .real (vb.data i)⟩
      some ⟨fun i => FloatDType.cast .real out (product.data i)⟩
  | .dotAcc left right out (batch := batch) (M := m) (K := k) (N := n) a b acc _, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      let vc ← evalOp acc s
      let product := Tile.dot batch (M := m) (K := k) (N := n)
        ⟨fun i => FloatDType.cast left .real (va.data i)⟩
        ⟨fun i => FloatDType.cast right .real (vb.data i)⟩
      some ⟨fun i => FloatDType.cast .real out
        (Ext.realAdd (product.data i) (FloatDType.cast out .real (vc.data i)))⟩
  | .dotInt (batch := batch) a b _, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.dotInt batch va vb)
  | .expandDim axis a, s => return Tile.expandDim axis (← evalOp a s)
  | .where c a b, s => do
      let vc ← evalOp c s
      let va ← evalOp a s
      let vb ← evalOp b s
      some (Tile.select vc va vb)
  | .ite c a b, s => do
      let vc ← evalOp c s
      if vc.data PUnit.unit then evalOp a s else evalOp b s
  | .natRequire (shape := shape) c a, s => do
      let vc ← evalOp c s
      let va ← evalOp a s
      if (TileShape.allIndices shape).all (fun i => vc.data i) then some va else none
  | .intRequire (shape := shape) c a, s => do
      let vc ← evalOp c s
      let va ← evalOp a s
      if (TileShape.allIndices shape).all (fun i => vc.data i) then some va else none
  | .natFit c a, s =>
      if c.ty.signed || c.kind == .undefined then evalOp a s
      else do
        let va ← evalOp a s
        some ⟨fun i => va.data i % 2 ^ c.ty.width⟩
  | .intFit c a, s =>
      if c.ty.signed || c.kind == .undefined then evalOp a s
      else do
        let va ← evalOp a s
        some ⟨fun i => va.data i % 2 ^ c.ty.width⟩
  | .transpose (batch := batch) a, s => do
      let va ← evalOp a s
      some (Tile.transpose batch va)
  | .reshape _ a, s => return Tile.reshape (← evalOp a s)
  | .remap _ map a, s => return Tile.remap map (← evalOp a s)
  | .join a b, s => return Tile.join (← evalOp a s) (← evalOp b s)
  | .gather _ f a b, s => do
      let va ← evalOp a s
      let vb ← evalOp b s
      Tile.gather f va vb
  | .split side a, s => return Tile.split side (← evalOp a s)
  | .ptrBase region, _ => some (Tile.scalar (Region.cast region, 0))
  | .ptrAdd bc ptr off, s => do
      let ptrs ← evalOp ptr s
      let offs ← evalOp off s
      some (Tile.ptrAdd bc ptrs offs)
  | .ptrSub bc ptr off, s => do
      let ptrs ← evalOp ptr s
      let offs ← evalOp off s
      some (Tile.ptrSub bc ptrs offs)
  | .ptrAddInt bc ptr off, s => do
      let ptrs ← evalOp ptr s
      let offs ← evalOp off s
      some (Tile.ptrAddInt bc ptrs offs)
  | .makeBlockPtr region baseOffset parentShape blockShape strides offsets, _ =>
      some ⟨fun _ =>
        { region := Region.cast region
        , baseOffset := (baseOffset : Int)
        , parentShape := parentShape
        , blockShape := blockShape
        , strides := strides.map (Nat.cast : Nat → Int)
        , offsets := offsets.map (Nat.cast : Nat → Int) }⟩
  | .makeBlockPtrDyn region baseOffset parentShape blockShape strides offsets, s => do
      let base ← evalOp baseOffset s
      some ⟨fun _ =>
        { region := region
        , baseOffset := (base.data PUnit.unit : Int)
        , parentShape := parentShape
        , blockShape := blockShape
        , strides := strides.map (Nat.cast : Nat → Int)
        , offsets := offsets.map (Nat.cast : Nat → Int) }⟩
  | .makeBlockPtrDynOffsets region baseOffset parentShape blockShape strides offsets, s => do
      let base ← evalOp baseOffset s
      let offsets ← offsets.mapM (fun off => do
        let v ← evalOp off s
        some (v.data PUnit.unit))
      some ⟨fun _ =>
        { region := region
        , baseOffset := (base.data PUnit.unit : Int)
        , parentShape := parentShape
        , blockShape := blockShape
        , strides := strides.map (Nat.cast : Nat → Int)
        , offsets := offsets.map (Nat.cast : Nat → Int) }⟩
  | .makeBlockPtrDynMetadata region baseOffset parentShape blockShape strides offsets, s => do
      let base ← evalOp baseOffset s
      let strides ← strides.mapM (fun stride => do
        let value ← evalOp stride s
        some (value.data PUnit.unit))
      let offsets ← offsets.mapM (fun off => do
        let value ← evalOp off s
        some (value.data PUnit.unit))
      some ⟨fun _ => ⟨region,base.data PUnit.unit,parentShape,blockShape,strides,offsets⟩⟩
  | .makeBlockPtrDynShape region baseOffset parentShape blockShape strides offsets, s => do
      let base ← evalOp baseOffset s
      let parentShape ← parentShape.mapM (fun extent => do
        let value ← evalOp extent s
        some (value.data PUnit.unit))
      let strides ← strides.mapM (fun stride => do
        let value ← evalOp stride s
        some (value.data PUnit.unit))
      let offsets ← offsets.mapM (fun off => do
        let value ← evalOp off s
        some (value.data PUnit.unit))
      some ⟨fun _ => ⟨region,base.data PUnit.unit,parentShape.map Int.toNat,blockShape,strides,offsets⟩⟩
  | .advanceBlockPtr ptr deltas, s => do
      let p ← evalOp ptr s
      some ⟨fun i => (p.data i).advance deltas⟩
  | .advanceBlockPtrDyn ptr deltas, s => do
      let p ← evalOp ptr s
      let ds ← deltas.mapM (fun delta => do
        let v ← evalOp delta s
        some (v.data PUnit.unit))
      some ⟨fun i => (p.data i).advance ds⟩
  | .load dtype mem mask padding, s => do
      -- The cell a lane reads, its signed address, and whether it is in bounds.
      let addr : TileIndex shape → RegionName × Nat × Int × Bool ←
        match mem with
        | .region region off => do
            let offsets ← evalOp off s
            let address : TileIndex shape → Int ←
              match mask with
              | .mask _ =>
                  match off.signedOffset? with
                  | some z => do
                      let integers ← evalOp z.op s
                      some fun i => (z.base : Int) + integers.data (z.lane i)
                  | none => some fun i => (offsets.data i : Int)
              | _ => some fun i => (offsets.data i : Int)
            some fun i => (Region.cast region, offsets.data i, address i, true)
        | .ptr ptr => do
            let ptrs ← evalOp ptr s
            let active : TileIndex shape → Bool ←
              match mask with
              | .none => some (fun _ : TileIndex shape => true)
              | .mask mask => do
                  let masks ← evalOp mask s
                  some (fun i : TileIndex shape => masks.data i)
              | .maskOther mask _ => do
                  let masks ← evalOp mask s
                  some (fun i : TileIndex shape => masks.data i)
            if ptrs.ptrLanesValid active then
              some fun i =>
                let p := ptrs.data i
                (p.1, p.2.toNat, p.2, true)
            else none
        | .blockPtr ptr boundaryCheck => do
            let ptrs ← evalOp ptr s
            let active : TileIndex shape → Bool ←
              match mask with
              | .none => some (fun _ : TileIndex shape => true)
              | .mask mask => do
                  let masks ← evalOp mask s
                  some (fun i : TileIndex shape => masks.data i)
              | .maskOther mask _ => do
                  let masks ← evalOp mask s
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
          let masks ← evalOp mask s
          some ⟨fun i =>
            let (region, offset, address, ok) := addr i
            if masks.data i then
              if ok then s.readMemValue dtype region offset else s.paddingValue dtype padding region address
            else if ok then s.unspecifiedValue dtype region address padding.intType?
            else s.paddingValue dtype padding region address⟩
      | .maskOther mask other => do
          let masks ← evalOp mask s
          let others ← evalOp other s
          some ⟨fun i => if masks.data i then read i else others.data i⟩
  | .natToReal a, s => return Tile.natToReal (← evalOp a s)
  | .intToReal a, s => return Tile.intToReal (← evalOp a s)
termination_by op => sizeOf op
decreasing_by all_goals first
  | decreasing_tactic
  | (rename_i z _; have := z.small; simp; omega)

@[simp] theorem evalOp_programId (axis : Nat) (s : BlockState) :
    evalOp (.programId axis) s = some (Tile.scalar (s.pids axis)) := by
  simp [evalOp]

@[simp] theorem evalOp_numPrograms (axis : Nat) (s : BlockState) :
    evalOp (.numPrograms axis) s = some (Tile.scalar (s.numPids axis)) := by
  simp [evalOp]

@[simp] theorem evalOp_const (c : ℝ) (s : BlockState) :
    evalOp (.const c) s = some (Tile.scalar (Ext.fin c : Ext)) := by
  simp [evalOp]

@[simp] theorem evalOp_constNat (n : Nat) (s : BlockState) :
    evalOp (.constNat n) s = some (Tile.scalar n) := by
  simp [evalOp]

@[simp] theorem evalOp_negInf (s : BlockState) :
    evalOp .negInf s = some (Tile.scalar Ext.negInf) := by
  simp [evalOp]

@[simp] theorem evalOp_posInf (s : BlockState) :
    evalOp Op.posInf s = some (Tile.scalar Ext.posInf) := by
  simp only [Op.posInf, evalOp, Option.bind_some, Option.pure_def, Option.bind_eq_bind]
  rfl

@[simp] theorem evalOp_nan (s : BlockState) :
    evalOp Op.nan s = some (Tile.scalar Ext.nan) := by
  simp only [Op.nan, evalOp, Option.bind_some, Option.pure_def, Option.bind_eq_bind]
  rfl

@[simp] theorem evalOp_arange (n : Nat) (s : BlockState) :
    evalOp (.arange n) s = some (Tile.vec (fun i => i.val)) := by
  simp [evalOp]

@[simp] theorem evalOp_ref (dtype : TileDType) (shape : TileShape)
    (name : RegName) (s : BlockState) :
    evalOp (.ref dtype shape name) s = s.regs dtype shape name := by
  simp [evalOp]

@[simp] theorem evalOp_full (shape : TileShape) (e : Op dtype [])
    (s : BlockState) :
    evalOp (.full shape e) s = (do
      let v ← evalOp e s
      some ⟨fun _ => v.data PUnit.unit⟩) := by
  simp [evalOp]

theorem evalOp_negFloat (dtype : FloatDType) (a : Op dtype.toTileDType shape)
    (s : BlockState) :
    evalOp (.negFloat dtype a) s = (do
      let va ← evalOp a s
      some ⟨fun i => dtype.ofExt (dtype.toExt (va.data i)).neg⟩) := by
  simp [evalOp]

/-- `evalOp_negFloat` at the exact dtype, stated at the `TileDType.real` index
that a DSL-lowered negation carries, so `simp` can use it. -/
@[simp] theorem evalOp_negFloat_real (a : Op .real shape) (s : BlockState) :
    @evalOp .real shape (.negFloat .real a) s = (do
      let va ← evalOp a s
      some ⟨fun i => (va.data i).neg⟩) :=
  evalOp_negFloat .real a s

@[simp] theorem evalOp_expandDim (axis : Fin (shape.length + 1))
    (e : Op dtype shape) (s : BlockState) :
    evalOp (.expandDim axis e) s = (do
      let v ← evalOp e s
      some (Tile.expandDim axis v)) := by
  simp [evalOp]

@[simp 1200] theorem evalOp_expandDim_ref
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (name : RegName) (s : BlockState) :
    evalOp (.expandDim axis (.ref dtype shape name)) s = (do
      let v ← s.regs dtype shape name
      some (Tile.expandDim axis v)) := by
  simp [evalOp]

@[simp 1400] theorem evalOp_expandDim_ref_of_regs
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (name : RegName) (s : BlockState) (v : Tile dtype shape)
    (h : s.regs dtype shape name = some v) :
    evalOp (.expandDim axis (.ref dtype shape name)) s =
      some (Tile.expandDim axis v) := by
  simp [evalOp, h]

@[simp] theorem evalOp_castFloat (src dst : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (.castFloat src dst a) s = (do
      let va ← evalOp a s
      some (⟨fun i => src.cast dst (va.data i)⟩ : Tile dst.toTileDType shape)) := by
  simp [evalOp]

@[simp] theorem evalOp_castFloatTowardZero (src dst : FloatDType) {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    evalOp (.castFloatTowardZero src dst a) s = (do
      let va ← evalOp a s
      some (⟨fun i => src.cast dst (va.data i)⟩ : Tile dst.toTileDType shape)) := by
  simp [evalOp]

@[simp] theorem evalOp_add (h : NumericDType dtype)
    (bc : Broadcast a b shape) (x : Op dtype a) (y : Op dtype b)
    (s : BlockState) :
    evalOp (.add h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop h.add bc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_mul (h : NumericDType dtype)
    (bc : Broadcast a b shape) (x : Op dtype a) (y : Op dtype b)
    (s : BlockState) :
    evalOp (.mul h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop h.mul bc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_sub (h : NumericDType dtype)
    (bc : Broadcast a b shape) (x : Op dtype a) (y : Op dtype b)
    (s : BlockState) :
    evalOp (.sub h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop h.sub bc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_div (h : NumericDType dtype)
    (bc : Broadcast a b shape) (x : Op dtype a) (y : Op dtype b)
    (s : BlockState) :
    evalOp (.div h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop h.div bc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_exp (x : Op .real shape) (s : BlockState) :
    evalOp (.exp x) s = (do
      let vx ← evalOp x s
      some (Tile.uop Ext.realExp vx)) := by
  simp [evalOp]

@[simp] theorem evalOp_libdeviceExp (x : Op .real shape) (s : BlockState) :
    evalOp (.libdeviceExp x) s = (do
      let vx ← evalOp x s
      some (Tile.uop Ext.realExp vx)) := by
  simp [evalOp]

@[simp] theorem evalOp_tanh (x : Op .real shape) (s : BlockState) :
    evalOp (.tanh x) s = (do
      let vx ← evalOp x s
      some (Tile.uop Ext.realTanh vx)) := by
  simp [evalOp]

@[simp] theorem evalOp_libdeviceTanh (x : Op .real shape) (s : BlockState) :
    evalOp (.libdeviceTanh x) s = (do
      let vx ← evalOp x s
      some (Tile.uop Ext.realTanh vx)) := by
  simp [evalOp]

@[simp] theorem evalOp_natToReal (x : Op .nat shape) (s : BlockState) :
    evalOp (.natToReal x) s = (do
      let vx ← evalOp x s
      some (Tile.natToReal vx)) := by
  simp [evalOp]

@[simp] theorem evalOp_intToReal (x : Op .int shape) (s : BlockState) :
    evalOp (.intToReal x) s = (do
      let vx ← evalOp x s
      some (Tile.intToReal vx)) := by
  simp [evalOp]

@[simp] theorem evalOp_lt
    (h : ComparableDType dtype) (bc : Broadcast a b shape)
    (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.lt h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.cop h.lt bc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_gt
    (h : ComparableDType dtype) (bc : Broadcast a b shape)
    (x : Op dtype a) (y : Op dtype b) (s : BlockState) :
    evalOp (.gt h bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.cop h.gt bc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_where
    (c : Op .bool shape) (x y : Op dtype shape) (s : BlockState) :
    evalOp (.where c x y) s = (do
      let vc ← evalOp c s
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.select vc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_max2
    (bc : Broadcast a b shape) (x : Op .real a) (y : Op .real b)
    (s : BlockState) :
    evalOp (.max2 bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop max bc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_pow
    (bc : Broadcast a b shape) (x : Op .real a) (y : Op .real b)
    (s : BlockState) :
    evalOp (.pow bc x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.bop Ext.realPow bc vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_natRequire {shape : TileShape}
    (c : Op .bool shape) (a : Op .nat shape) (s : BlockState) :
    evalOp (.natRequire c a) s = (do
      let vc ← evalOp c s
      let va ← evalOp a s
      if (TileShape.allIndices shape).all (fun i => vc.data i) then some va else none) := by
  simp [evalOp]

@[simp] theorem evalOp_intRequire {shape : TileShape}
    (c : Op .bool shape) (a : Op .int shape) (s : BlockState) :
    evalOp (.intRequire c a) s = (do
      let vc ← evalOp c s
      let va ← evalOp a s
      if (TileShape.allIndices shape).all (fun i => vc.data i) then some va else none) := by
  simp [evalOp]

/-- `exec` reads an integer result exactly: a signed result is the exact
integer, an unsigned one is reduced modulo `2^width`. The machine modes of
`evalOpR` read it as Triton does (`IntCheck.fit`). -/
@[simp] theorem evalOp_natFit {shape : TileShape}
    (c : IntCheck) (a : Op .nat shape) (s : BlockState) :
    evalOp (.natFit c a) s =
      (if c.ty.signed || c.kind == .undefined then evalOp a s
      else do
        let va ← evalOp a s
        some ⟨fun i => va.data i % 2 ^ c.ty.width⟩) := by
  rw [evalOp]

@[simp] theorem evalOp_intFit {shape : TileShape}
    (c : IntCheck) (a : Op .int shape) (s : BlockState) :
    evalOp (.intFit c a) s =
      (if c.ty.signed || c.kind == .undefined then evalOp a s
      else do
        let va ← evalOp a s
        some ⟨fun i => va.data i % 2 ^ c.ty.width⟩) := by
  rw [evalOp]

/-- A signed integer result is its exact value in `exec`. -/
theorem evalOp_natFit_signed {shape : TileShape} {c : IntCheck} (h : c.ty.signed = true)
    (a : Op .nat shape) (s : BlockState) : evalOp (.natFit c a) s = evalOp a s := by
  simp [h]

theorem evalOp_intFit_signed {shape : TileShape} {c : IntCheck} (h : c.ty.signed = true)
    (a : Op .int shape) (s : BlockState) : evalOp (.intFit c a) s = evalOp a s := by
  simp [h]

/-- The int32 index arithmetic Triton records is its exact value in `exec`. -/
@[simp] theorem evalOp_natFit_i32 {shape : TileShape} (a : Op .nat shape) (s : BlockState) :
    evalOp (.natFit (IntType.i32 : IntCheck) a) s = evalOp a s :=
  evalOp_natFit_signed rfl a s

@[simp] theorem evalOp_intFit_i32 {shape : TileShape} (a : Op .int shape) (s : BlockState) :
    evalOp (.intFit (IntType.i32 : IntCheck) a) s = evalOp a s :=
  evalOp_intFit_signed rfl a s

/-- A named integer constant taken as an int32 tensor is its value in `exec`. -/
@[simp] theorem evalOp_natFit_i32_undefined {shape : TileShape} (a : Op .nat shape) (s : BlockState) :
    evalOp (.natFit ⟨IntType.i32, FitKind.undefined⟩ a) s = evalOp a s :=
  evalOp_natFit_signed rfl a s

@[simp] theorem evalOp_natFit_i64 {shape : TileShape} (a : Op .nat shape) (s : BlockState) :
    evalOp (.natFit (IntType.i64 : IntCheck) a) s = evalOp a s :=
  evalOp_natFit_signed rfl a s

@[simp] theorem evalOp_intFit_i64 {shape : TileShape} (a : Op .int shape) (s : BlockState) :
    evalOp (.intFit (IntType.i64 : IntCheck) a) s = evalOp a s :=
  evalOp_intFit_signed rfl a s

@[simp] theorem evalOp_libdevicePowi
    (bc : Broadcast a b shape) (x : Op .real a) (n : Op .int b)
    (s : BlockState) :
    evalOp (.libdevicePowi bc x n) s = (do
      let vx ← evalOp x s
      let vn ← evalOp n s
      if Int32Bits.valuesValid vn.data then some (Tile.libdevicePowi bc vx vn) else none) := by
  simp [evalOp]

@[simp] theorem evalOp_reduceMax
    (axis : Fin shape.length) (keepDims : Bool) (x : Op .real shape)
    (s : BlockState) :
    evalOp (.reduceMax axis keepDims x) s = (do
      let vx ← evalOp x s
      Tile.reduceMax axis keepDims vx) := by
  simp [evalOp]

@[simp] theorem evalOp_reduceSum
    (axis : Fin shape.length) (keepDims : Bool) (x : Op .real shape)
    (s : BlockState) :
    evalOp (.reduceSum axis keepDims x) s = (do
      let vx ← evalOp x s
      some (Tile.reduceSum axis keepDims vx)) := by
  simp [evalOp]

@[simp] theorem evalOp_dot
    {options : optParam DotOptions ({} : DotOptions)}
    (batch : TileShape) (x : Op .real (batch ++ [M, K]))
    (y : Op .real (batch ++ [K, N])) (s : BlockState) :
    evalOp (.dot (options := options) (batch := batch) x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.dot batch vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_dotTyped
    (left right out : FloatDType) (batch : TileShape)
    (x : Op left.toTileDType (batch ++ [M, K]))
    (y : Op right.toTileDType (batch ++ [K, N])) (s : BlockState)
    (options : DotOptions := {}) :
    evalOp (.dotTyped left right out (batch := batch) x y options) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      let product := Tile.dot batch (M := M) (K := K) (N := N)
        ⟨fun i => FloatDType.cast left .real (vx.data i)⟩
        ⟨fun i => FloatDType.cast right .real (vy.data i)⟩
      some ⟨fun i => FloatDType.cast .real out (product.data i)⟩) := by
  simp [evalOp]

@[simp] theorem evalOp_dotInt
    {options : optParam DotOptions ({} : DotOptions)}
    (batch : TileShape) (x : Op .int (batch ++ [M, K]))
    (y : Op .int (batch ++ [K, N])) (s : BlockState) :
    evalOp (.dotInt (options := options) (batch := batch) x y) s = (do
      let vx ← evalOp x s
      let vy ← evalOp y s
      some (Tile.dotInt batch vx vy)) := by
  simp [evalOp]

@[simp] theorem evalOp_transpose
    (batch : TileShape) (x : Op dtype (batch ++ [M, N])) (s : BlockState) :
    evalOp (.transpose (batch := batch) x) s = (do
      let vx ← evalOp x s
      some (Tile.transpose batch vx)) := by
  simp [evalOp]

/-- The signed address of each lane of an offset, before the start of its
buffer is refused. An offset that is not made from an integer has its own value
`offsets`. -/
noncomputable def Op.signedLanes (offset : Op .nat shape) (s : BlockState)
    (offsets : Tile .nat shape) : Option (TileIndex shape → Int) :=
  match offset.signedOffset? with
  | some z => do
      let integers ← evalOp z.op s
      some fun i => (z.base : Int) + integers.data (z.lane i)
  | none => some fun i => (offsets.data i : Int)

theorem Op.signedLanes_congr (offset : Op .nat shape) {s t : BlockState}
    (offsets : Tile .nat shape)
    (h : ∀ z, offset.signedOffset? = some z → evalOp z.op s = evalOp z.op t) :
    offset.signedLanes s offsets = offset.signedLanes t offsets := by
  cases hz : offset.signedOffset? with
  | none => simp only [Op.signedLanes, hz]
  | some z => simp only [Op.signedLanes, hz, h z hz]

/-- A masked load without `other` reads the kept lanes. The others are
unspecified at their signed address. -/
theorem evalOp_load_region_mask {dtype : TileDType} {shape : TileShape}
    (region : Region dtype) (off : Op .nat shape) (mask : Op .bool shape)
    (padding : PaddingOption) (s : BlockState) :
    evalOp (.load dtype (.region region off) (.mask mask) padding) s = (do
      let offsets ← evalOp off s
      let address ← off.signedLanes s offsets
      let masks ← evalOp mask s
      some ⟨fun i => if masks.data i then
          s.readMemValue dtype (Region.cast region) (offsets.data i)
        else s.unspecifiedValue dtype (Region.cast region) (address i) padding.intType?⟩) := by
  cases hz : off.signedOffset? <;>
    simp only [evalOp, Op.signedLanes, hz, Option.bind_eq_bind, Option.bind_assoc, Option.bind_some, ite_true]

@[simp] theorem evalOp_load_region_none {dtype : TileDType} {shape : TileShape}
    (region : Region dtype) (offsets : Op .nat shape) (s : BlockState) :
    evalOp (.load dtype (MemAccess.region region offsets) MaskOpt.none) s = (do
      let offs ← evalOp offsets s
      some ⟨fun i => s.readMemValue dtype (Region.cast region) (offs.data i)⟩) := by
  simp [evalOp]

@[simp 1100] theorem evalOp_ref_setReg_same (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (v : Tile dtype shape) :
    evalOp (.ref dtype shape name) (s.setReg name dtype shape v) = some v := by
  simp [evalOp]

@[simp 1100] theorem evalOp_ref_setReg (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape) (v : Tile dtype shape) :
    evalOp (.ref dtype' shape' name') (s.setReg name dtype shape v) =
      if hName : name' = name then
        if hDType : dtype' = dtype then
          if hShape : shape' = shape then
            some (castTile hDType hShape v)
          else
            none
        else
          none
      else
        evalOp (.ref dtype' shape' name') s := by
  simp [evalOp, BlockState.setReg]

@[simp 1100] theorem evalOp_ref_setReg_ne_name (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape) (v : Tile dtype shape)
    (h : name' ≠ name) :
    evalOp (.ref dtype' shape' name') (s.setReg name dtype shape v) =
      evalOp (.ref dtype' shape' name') s := by
  simp [evalOp, h]

@[simp 1100] theorem evalOp_ref_setReg_ne_dtype (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape) (v : Tile dtype shape)
    (hName : name' = name) (h : dtype' ≠ dtype) :
    evalOp (.ref dtype' shape' name') (s.setReg name dtype shape v) = none := by
  simp [evalOp, hName, h]

@[simp 1100] theorem evalOp_ref_setReg_ne_shape (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape) (v : Tile dtype shape)
    (hName : name' = name) (hDType : dtype' = dtype) (h : shape' ≠ shape) :
    evalOp (.ref dtype' shape' name') (s.setReg name dtype shape v) = none := by
  simp [evalOp, hName, hDType, h]

@[simp 1500] theorem evalOp_expandDim_ref_setReg_same
    (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape) :
    evalOp (.expandDim axis (.ref dtype shape name)) (s.setReg name dtype shape v) =
      some (Tile.expandDim axis v) := by
  simp

@[simp 1500] theorem evalOp_expandDim_ref_setReg
    (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape)
    (axis : Fin (shape'.length + 1)) (v : Tile dtype shape) :
    evalOp (.expandDim axis (.ref dtype' shape' name')) (s.setReg name dtype shape v) =
      if hName : name' = name then
        if hDType : dtype' = dtype then
          if hShape : shape' = shape then
            some (Tile.expandDim axis (castTile hDType hShape v))
          else
            none
        else
          none
      else
        evalOp (.expandDim axis (.ref dtype' shape' name')) s := by
  by_cases hName : name' = name
  · subst hName
    by_cases hDType : dtype' = dtype
    · subst hDType
      by_cases hShape : shape' = shape
      · subst hShape
        simp [evalOp, BlockState.setReg]
      · simp [evalOp, BlockState.setReg, hShape]
    · simp [evalOp, BlockState.setReg, hDType]
  · simp [evalOp, BlockState.setReg, hName]

@[simp 1500] theorem evalOp_expandDim_ref_setReg_ne_name
    (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape)
    (axis : Fin (shape'.length + 1)) (v : Tile dtype shape)
    (h : name' ≠ name) :
    evalOp (.expandDim axis (.ref dtype' shape' name')) (s.setReg name dtype shape v) =
      evalOp (.expandDim axis (.ref dtype' shape' name')) s := by
  simp [h]

@[simp 1500] theorem bind_evalOp_expandDim_ref_setReg_same
    {α : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α) :
    (evalOp (.expandDim axis (.ref dtype shape name)) (s.setReg name dtype shape v)).bind f =
      f (Tile.expandDim axis v) := by
  simp

@[simp 1500] theorem bind_evalOp_expandDim_ref_of_regs
    {α : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α)
    (h : s.regs dtype shape name = some v) :
    (evalOp (.expandDim axis (.ref dtype shape name)) s).bind f =
      f (Tile.expandDim axis v) := by
  simp [h]

@[simp 1500] theorem bind_evalOp_expandDim_ref_setReg_ne_name
    {α : Type} (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape)
    (axis : Fin (shape'.length + 1)) (v : Tile dtype shape)
    (f : Tile dtype' (TileShape.insertAxis shape' axis 1) → Option α)
    (h : name' ≠ name) :
    (evalOp (.expandDim axis (.ref dtype' shape' name')) (s.setReg name dtype shape v)).bind f =
    (evalOp (.expandDim axis (.ref dtype' shape' name')) s).bind f := by
  simp [h]

@[simp 1500] theorem bind_bind_evalOp_expandDim_ref_setReg_same
    {α β : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α)
    (g : α → Option β) :
    ((evalOp (.expandDim axis (.ref dtype shape name)) (s.setReg name dtype shape v)).bind f).bind g =
      (f (Tile.expandDim axis v)).bind g := by
  simp

@[simp 1500] theorem bind_bind_bind_evalOp_expandDim_ref_setReg_same
    {α β γ : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α)
    (g : α → Option β) (k : β → Option γ) :
    (((evalOp (.expandDim axis (.ref dtype shape name)) (s.setReg name dtype shape v)).bind f).bind g).bind k =
      ((f (Tile.expandDim axis v)).bind g).bind k := by
  simp

@[simp 1500] theorem bind_bind_bind_bind_evalOp_expandDim_ref_setReg_same
    {α β γ δ : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α)
    (g : α → Option β) (k : β → Option γ) (l : γ → Option δ) :
    ((((evalOp (.expandDim axis (.ref dtype shape name)) (s.setReg name dtype shape v)).bind f).bind g).bind k).bind l =
      (((f (Tile.expandDim axis v)).bind g).bind k).bind l := by
  simp

@[simp 1500] theorem bind_bind_evalOp_expandDim_ref_of_regs
    {α β : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α)
    (g : α → Option β) (h : s.regs dtype shape name = some v) :
    ((evalOp (.expandDim axis (.ref dtype shape name)) s).bind f).bind g =
      (f (Tile.expandDim axis v)).bind g := by
  simp [h]

@[simp 1500] theorem bind_bind_bind_evalOp_expandDim_ref_of_regs
    {α β γ : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α)
    (g : α → Option β) (k : β → Option γ)
    (h : s.regs dtype shape name = some v) :
    (((evalOp (.expandDim axis (.ref dtype shape name)) s).bind f).bind g).bind k =
      ((f (Tile.expandDim axis v)).bind g).bind k := by
  simp [h]

@[simp 1500] theorem bind_bind_bind_bind_evalOp_expandDim_ref_of_regs
    {α β γ δ : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α)
    (g : α → Option β) (k : β → Option γ) (l : γ → Option δ)
    (h : s.regs dtype shape name = some v) :
    ((((evalOp (.expandDim axis (.ref dtype shape name)) s).bind f).bind g).bind k).bind l =
      (((f (Tile.expandDim axis v)).bind g).bind k).bind l := by
  simp [h]

@[simp 1500] theorem bind_bind_evalOp_expandDim_ref_setReg_ne_name
    {α β : Type} (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape)
    (axis : Fin (shape'.length + 1)) (v : Tile dtype shape)
    (f : Tile dtype' (TileShape.insertAxis shape' axis 1) → Option α)
    (g : α → Option β) (h : name' ≠ name) :
    ((evalOp (.expandDim axis (.ref dtype' shape' name')) (s.setReg name dtype shape v)).bind f).bind g =
      ((evalOp (.expandDim axis (.ref dtype' shape' name')) s).bind f).bind g := by
  simp [h]

@[simp 1500] theorem bind_bind_bind_evalOp_expandDim_ref_setReg_ne_name
    {α β γ : Type} (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape)
    (axis : Fin (shape'.length + 1)) (v : Tile dtype shape)
    (f : Tile dtype' (TileShape.insertAxis shape' axis 1) → Option α)
    (g : α → Option β) (k : β → Option γ) (h : name' ≠ name) :
    (((evalOp (.expandDim axis (.ref dtype' shape' name')) (s.setReg name dtype shape v)).bind f).bind g).bind k =
      (((evalOp (.expandDim axis (.ref dtype' shape' name')) s).bind f).bind g).bind k := by
  simp [h]

@[simp 1500] theorem bind_bind_bind_bind_evalOp_expandDim_ref_setReg_ne_name
    {α β γ δ : Type} (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape)
    (axis : Fin (shape'.length + 1)) (v : Tile dtype shape)
    (f : Tile dtype' (TileShape.insertAxis shape' axis 1) → Option α)
    (g : α → Option β) (k : β → Option γ) (l : γ → Option δ)
    (h : name' ≠ name) :
    ((((evalOp (.expandDim axis (.ref dtype' shape' name')) (s.setReg name dtype shape v)).bind f).bind g).bind k).bind l =
      ((((evalOp (.expandDim axis (.ref dtype' shape' name')) s).bind f).bind g).bind k).bind l := by
  simp [h]

@[simp 1500] theorem match_evalOp_expandDim_ref_setReg_same
    {α : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α) :
    (match evalOp (.expandDim axis (.ref dtype shape name)) (s.setReg name dtype shape v), f with
      | none, _ => none
      | some a, f => f a) =
      f (Tile.expandDim axis v) := by
  simp

@[simp 1500] theorem match_evalOp_expandDim_ref_of_regs
    {α : Type} (s : BlockState) (name : RegName)
    (dtype : TileDType) (shape : TileShape) (axis : Fin (shape.length + 1))
    (v : Tile dtype shape)
    (f : Tile dtype (TileShape.insertAxis shape axis 1) → Option α)
    (h : s.regs dtype shape name = some v) :
    (match evalOp (.expandDim axis (.ref dtype shape name)) s, f with
      | none, _ => none
      | some a, f => f a) =
      f (Tile.expandDim axis v) := by
  simp [h]

@[simp 1500] theorem match_evalOp_expandDim_ref_setReg_ne_name
    {α : Type} (s : BlockState) (name name' : RegName)
    (dtype dtype' : TileDType) (shape shape' : TileShape)
    (axis : Fin (shape'.length + 1)) (v : Tile dtype shape)
    (f : Tile dtype' (TileShape.insertAxis shape' axis 1) → Option α)
    (h : name' ≠ name) :
    (match evalOp (.expandDim axis (.ref dtype' shape' name')) (s.setReg name dtype shape v), f with
      | none, _ => none
      | some a, f => f a) =
      (match evalOp (.expandDim axis (.ref dtype' shape' name')) s, f with
        | none, _ => none
        | some a, f => f a) := by
  simp [h]

end VeriTile.Triton
