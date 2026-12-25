/-
VeriTile.Examples.FlashAttention1.Boundary.Bodies

Split-out support for FlashAttention-1 v1 boundary proofs.
-/

import VeriTile.Examples.FlashAttention1.Common

namespace VeriTile.Examples

open VeriTile.Triton

/-! ### Boundary strided helpers — pre-loop / loop body / post-loop

These are the v1 / boundary-mask analogues of the strided helpers above.
They deliberately expose the extra mask registers introduced by the DSL
kernel (`q_mask`, `kv_mask`, `score_mask`, `o_mask`) so the operational
proof can reason about masked loads, masked score lanes, and masked stores
without unfolding the full kernel body every time. -/

def fa1PreLoopStridedBoundary (qReg : RegionName) (M D S_q : Nat)
    (sQB sQH sQS sQD : Nat) (sKB sKH : Nat) (sVB sVH : Nat)
    (sOB sOH : Nat) : List Stmt :=
  [ Stmt.assign .nat [] "pid_qb" (Op.programId 0)
  , Stmt.assign .nat [] "pid_h"  (Op.programId 1)
  , Stmt.assign .nat [] "pid_b"  (Op.programId 2)
  , Stmt.assign .int [] "q_base_off"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.nil (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_b")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sQB))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_h")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sQH)))))))
  , Stmt.assign .int [] "k_base_off"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.nil (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_b")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKB))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_h")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKH)))))))
  , Stmt.assign .int [] "v_base_off"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.nil (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_b")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVB))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_h")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVH)))))))
  , Stmt.assign .int [] "o_base_off"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.nil (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_b")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sOB))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_h")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sOH)))))))
  , Stmt.assign .int [M] "offs_m"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_qb")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat M))))) (Op.castNatToInt (Op.arange M))))
  , Stmt.assign .nat [D] "offs_d" (Op.arange D)
  , Stmt.assign .int [M, D] "q_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "q_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sQS))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sQD)))))))
  , Stmt.assign .bool [M, D] "q_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.constNat 0))))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_q))))
  , Stmt.assign .real [M, D] "q"
      (Op.load .real (MemAccess.region qReg (Op.maskedAccessOffset (Op.ref .bool [M, D] "q_mask") (Op.ref .int [M, D] "q_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [M, D] "q_mask") (Op.broadcast (Op.const 0) [M, D])))
  , Stmt.assign .real [M] "m_i"
      (Op.full [M] Op.negInf)
  , Stmt.assign .real [M] "l_i"
      (Op.full [M] (Op.const 0))
  , Stmt.assign .real [M, D] "o_acc"
      (Op.full [M, D] (Op.const 0))
  ]

def fa1LoopBodyStridedBoundary (kReg vReg : RegionName)
    (M D Bk S_k : Nat) (sKN sKD sVN sVD : Nat) (scale : ℝ) : List Stmt :=
  [ Stmt.assign .int [Bk] "offs_n"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat Bk))))) (Op.castNatToInt (Op.arange Bk))))
  , Stmt.assign .int [Bk, D] "k_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "k_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKN))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKD)))))))
  , Stmt.assign .int [Bk, D] "v_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "v_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVN))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVD)))))))
  , Stmt.assign .bool [Bk, D] "kv_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.constNat 0))))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_k))))
  , Stmt.assign .real [Bk, D] "k"
      (Op.load .real (MemAccess.region kReg (Op.maskedAccessOffset (Op.ref .bool [Bk, D] "kv_mask") (Op.ref .int [Bk, D] "k_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [Bk, D] "kv_mask") (Op.broadcast (Op.const 0) [Bk, D])))
  , Stmt.assign .real [Bk, D] "v"
      (Op.load .real (MemAccess.region vReg (Op.maskedAccessOffset (Op.ref .bool [Bk, D] "kv_mask") (Op.ref .int [Bk, D] "v_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [Bk, D] "kv_mask") (Op.broadcast (Op.const 0) [Bk, D])))
  , Stmt.assign .real [M, Bk] "scores_raw"
      (Op.mul .real Broadcast.scalarR
        (Op.dot (batch := []) (M := M) (K := D) (N := Bk)
          (Op.ref .real [M, D] "q")
          (Op.transpose (batch := []) (M := Bk) (N := D)
            (Op.ref .real [Bk, D] "k")))
        (Op.const scale))
  , Stmt.assign .bool [M, Bk] "score_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.constNat 0)))) (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [Bk] "offs_n"))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_k))))
  , Stmt.assign .real [M, Bk] "scores"
      (Op.where
        (Op.ref .bool [M, Bk] "score_mask")
        (Op.ref .real [M, Bk] "scores_raw")
        (Op.broadcast Op.negInf [M, Bk]))
  , Stmt.assign .real [M] "m_block"
      (Op.reduceMax (shape := [M, Bk]) ⟨1, by simp⟩ (keepDims := Bool.false)
        (Op.ref .real [M, Bk] "scores"))
  , Stmt.assign .real [M] "m_new"
      (Op.maximumFloat .real (Broadcast.consSame Broadcast.nil)
        (Op.ref .real [M] "m_i")
        (Op.ref .real [M] "m_block"))
  , Stmt.assign .real [M] "alpha"
      (Op.exp
        (Op.sub .real (Broadcast.consSame Broadcast.nil)
          (Op.ref .real [M] "m_i")
          (Op.ref .real [M] "m_new")))
  , Stmt.assign .real [M, Bk] "p"
      (Op.exp
        (Op.sub .real (Broadcast.consSame (Broadcast.consR Broadcast.nil))
          (Op.ref .real [M, Bk] "scores")
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "m_new"))))
  , Stmt.assign .real [M] "l_new"
      (Op.add .real (Broadcast.consSame Broadcast.nil)
        (Op.mul .real (Broadcast.consSame Broadcast.nil)
          (Op.ref .real [M] "alpha")
          (Op.ref .real [M] "l_i"))
        (Op.reduceSum (shape := [M, Bk]) ⟨1, by simp⟩ (keepDims := Bool.false)
          (Op.ref .real [M, Bk] "p")))
  , Stmt.assign .real [M, D] "o_acc"
      (Op.add .real (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.mul .real (Broadcast.consSame (Broadcast.consL Broadcast.nil))
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "alpha"))
          (Op.ref .real [M, D] "o_acc"))
        (Op.dot (batch := []) (M := M) (K := Bk) (N := D)
          (Op.ref .real [M, Bk] "p")
          (Op.ref .real [Bk, D] "v")))
  , Stmt.assign .real [M] "m_i"
      (Op.ref .real [M] "m_new")
  , Stmt.assign .real [M] "l_i"
      (Op.ref .real [M] "l_new")
  ]

def fa1LoopBodyStridedCausalBoundary (kReg vReg : RegionName)
    (M D Bk S_k : Nat) (sKN sKD sVN sVD : Nat) (scale : ℝ) : List Stmt :=
  [ Stmt.assign .int [Bk] "offs_n"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat Bk))))) (Op.castNatToInt (Op.arange Bk))))
  , Stmt.assign .int [Bk, D] "k_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "k_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKN))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKD)))))))
  , Stmt.assign .int [Bk, D] "v_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "v_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVN))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVD)))))))
  , Stmt.assign .bool [Bk, D] "kv_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.constNat 0))))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_k))))
  , Stmt.assign .real [Bk, D] "k"
      (Op.load .real (MemAccess.region kReg (Op.maskedAccessOffset (Op.ref .bool [Bk, D] "kv_mask") (Op.ref .int [Bk, D] "k_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [Bk, D] "kv_mask") (Op.broadcast (Op.const 0) [Bk, D])))
  , Stmt.assign .real [Bk, D] "v"
      (Op.load .real (MemAccess.region vReg (Op.maskedAccessOffset (Op.ref .bool [Bk, D] "kv_mask") (Op.ref .int [Bk, D] "v_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [Bk, D] "kv_mask") (Op.broadcast (Op.const 0) [Bk, D])))
  , Stmt.assign .real [M, Bk] "scores_raw"
      (Op.mul .real Broadcast.scalarR
        (Op.dot (batch := []) (M := M) (K := D) (N := Bk)
          (Op.ref .real [M, D] "q")
          (Op.transpose (batch := []) (M := Bk) (N := D)
            (Op.ref .real [Bk, D] "k")))
        (Op.const scale))
  , Stmt.assign .bool [M, Bk] "causal"
      (Op.ge ComparableDType.int (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m"))
        (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [Bk] "offs_n")))
  , Stmt.assign .real [M, Bk] "causal_scores"
      (Op.where
        (Op.ref .bool [M, Bk] "causal")
        (Op.ref .real [M, Bk] "scores_raw")
        (Op.broadcast Op.negInf [M, Bk]))
  , Stmt.assign .bool [M, Bk] "score_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.constNat 0)))) (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [Bk] "offs_n"))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_k))))
  , Stmt.assign .real [M, Bk] "scores"
      (Op.where
        (Op.ref .bool [M, Bk] "score_mask")
        (Op.ref .real [M, Bk] "causal_scores")
        (Op.broadcast Op.negInf [M, Bk]))
  , Stmt.assign .real [M] "m_block"
      (Op.reduceMax (shape := [M, Bk]) ⟨1, by simp⟩ (keepDims := Bool.false)
        (Op.ref .real [M, Bk] "scores"))
  , Stmt.assign .real [M] "m_new"
      (Op.maximumFloat .real (Broadcast.consSame Broadcast.nil)
        (Op.ref .real [M] "m_i")
        (Op.ref .real [M] "m_block"))
  , Stmt.assign .real [M] "alpha"
      (Op.exp
        (Op.sub .real (Broadcast.consSame Broadcast.nil)
          (Op.ref .real [M] "m_i")
          (Op.ref .real [M] "m_new")))
  , Stmt.assign .real [M, Bk] "p"
      (Op.exp
        (Op.sub .real (Broadcast.consSame (Broadcast.consR Broadcast.nil))
          (Op.ref .real [M, Bk] "scores")
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "m_new"))))
  , Stmt.assign .real [M] "l_new"
      (Op.add .real (Broadcast.consSame Broadcast.nil)
        (Op.mul .real (Broadcast.consSame Broadcast.nil)
          (Op.ref .real [M] "alpha")
          (Op.ref .real [M] "l_i"))
        (Op.reduceSum (shape := [M, Bk]) ⟨1, by simp⟩ (keepDims := Bool.false)
          (Op.ref .real [M, Bk] "p")))
  , Stmt.assign .real [M, D] "o_acc"
      (Op.add .real (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.mul .real (Broadcast.consSame (Broadcast.consL Broadcast.nil))
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "alpha"))
          (Op.ref .real [M, D] "o_acc"))
        (Op.dot (batch := []) (M := M) (K := Bk) (N := D)
          (Op.ref .real [M, Bk] "p")
          (Op.ref .real [Bk, D] "v")))
  , Stmt.assign .real [M] "m_i"
      (Op.ref .real [M] "m_new")
  , Stmt.assign .real [M] "l_i"
      (Op.ref .real [M] "l_new")
  ]

def fa1PostLoopStridedBoundary (outReg : RegionName) (M D S_q : Nat)
    (sOM sOD : Nat) : List Stmt :=
  [ Stmt.assign .real [M, D] "out"
      (Op.div .real (Broadcast.consSame (Broadcast.consR Broadcast.nil))
        (Op.ref .real [M, D] "o_acc")
        (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "l_i")))
  , Stmt.assign .int [M, D] "o_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "o_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sOM))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sOD)))))))
  , Stmt.assign .bool [M, D] "o_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [D] "offs_d"))) (Op.castNatToInt (Op.constNat 0))))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_q))))
  , Stmt.store .real [M, D] (MemAccess.region outReg (Op.maskedAccessOffset (Op.ref .bool [M, D] "o_mask") (Op.ref .int [M, D] "o_ptrs"))) (Op.ref .real [M, D] "out") (MaskOpt.mask (Op.ref .bool [M, D] "o_mask"))
  ]

@[simp] theorem fa1ForwardKernelStridedBoundary_body_eq
    (qReg kReg vReg outReg : RegionName)
    (M D Bk numKVBlocks S_q S_k : Nat)
    (sQB sQH sQS sQD : Nat) (sKB sKH sKN sKD : Nat)
    (sVB sVH sVN sVD : Nat) (sOB sOH sOM sOD : Nat)
    (scale : ℝ) :
    (fa1ForwardKernelStridedBoundary qReg kReg vReg outReg M D Bk numKVBlocks S_q S_k
        sQB sQH sQS sQD sKB sKH sKN sKD sVB sVH sVN sVD
        sOB sOH sOM sOD scale).toAlgKernel.body =
      fa1PreLoopStridedBoundary qReg M D S_q
        sQB sQH sQS sQD sKB sKH sVB sVH sOB sOH ++
      [Stmt.forLoop "n" numKVBlocks
        (fa1LoopBodyStridedBoundary kReg vReg M D Bk S_k sKN sKD sVN sVD scale)] ++
      fa1PostLoopStridedBoundary outReg M D S_q sOM sOD := by
  rfl

@[simp] theorem fa1ForwardKernelStridedCausalBoundary_body_eq
    (qReg kReg vReg outReg : RegionName)
    (M D Bk numKVBlocks S_q S_k : Nat)
    (sQB sQH sQS sQD : Nat) (sKB sKH sKN sKD : Nat)
    (sVB sVH sVN sVD : Nat) (sOB sOH sOM sOD : Nat)
    (scale : ℝ) :
    (fa1ForwardKernelStridedCausalBoundary qReg kReg vReg outReg M D Bk numKVBlocks S_q S_k
        sQB sQH sQS sQD sKB sKH sKN sKD sVB sVH sVN sVD
        sOB sOH sOM sOD scale).toAlgKernel.body =
      fa1PreLoopStridedBoundary qReg M D S_q
        sQB sQH sQS sQD sKB sKH sVB sVH sOB sOH ++
      [Stmt.forLoop "n" numKVBlocks
        (fa1LoopBodyStridedCausalBoundary kReg vReg M D Bk S_k sKN sKD sVN sVD scale)] ++
      fa1PostLoopStridedBoundary outReg M D S_q sOM sOD := by
  rfl

/-! ### D-tail boundary strided helpers

These helpers mirror the boundary helpers above, but separate the block
hidden width `Bd` from the logical head dimension `D`. Q/K/V loads and O
stores carry both sequence masks and D-tail masks, combined by
`Op.boolAnd` (DSL `a.logical_and(b)`). -/

def fa1PreLoopStridedBoundaryD (qReg : RegionName)
    (M Bd S_q D : Nat)
    (sQB sQH sQS sQD : Nat) (sKB sKH : Nat) (sVB sVH : Nat)
    (sOB sOH : Nat) : List Stmt :=
  [ Stmt.assign .nat [] "pid_qb" (Op.programId 0)
  , Stmt.assign .nat [] "pid_h"  (Op.programId 1)
  , Stmt.assign .nat [] "pid_b"  (Op.programId 2)
  , Stmt.assign .int [] "q_base_off"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.nil (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_b")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sQB))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_h")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sQH)))))))
  , Stmt.assign .int [] "k_base_off"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.nil (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_b")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKB))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_h")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKH)))))))
  , Stmt.assign .int [] "v_base_off"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.nil (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_b")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVB))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_h")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVH)))))))
  , Stmt.assign .int [] "o_base_off"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.nil (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_b")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sOB))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_h")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sOH)))))))
  , Stmt.assign .int [M] "offs_m"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "pid_qb")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat M))))) (Op.castNatToInt (Op.arange M))))
  , Stmt.assign .nat [Bd] "offs_d" (Op.arange Bd)
  , Stmt.assign .int [M, Bd] "q_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "q_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sQS))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sQD)))))))
  , Stmt.assign .bool [M, Bd] "q_seq_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.constNat 0))))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_q))))
  , Stmt.assign .bool [M, Bd] "q_d_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.constNat 0)))) (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d")))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat D))))
  , Stmt.assign .bool [M, Bd] "q_mask"
      (Op.boolAnd (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.ref .bool [M, Bd] "q_seq_mask")
        (Op.ref .bool [M, Bd] "q_d_mask"))
  , Stmt.assign .real [M, Bd] "q"
      (Op.load .real (MemAccess.region qReg (Op.maskedAccessOffset (Op.ref .bool [M, Bd] "q_mask") (Op.ref .int [M, Bd] "q_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [M, Bd] "q_mask") (Op.broadcast (Op.const 0) [M, Bd])))
  , Stmt.assign .real [M] "m_i"
      (Op.full [M] Op.negInf)
  , Stmt.assign .real [M] "l_i"
      (Op.full [M] (Op.const 0))
  , Stmt.assign .real [M, Bd] "o_acc"
      (Op.full [M, Bd] (Op.const 0))
  ]

def fa1LoopBodyStridedBoundaryD (kReg vReg : RegionName)
    (M Bd Bk S_k D : Nat) (sKN sKD sVN sVD : Nat) (scale : ℝ) : List Stmt :=
  [ Stmt.assign .int [Bk] "offs_n"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat Bk))))) (Op.castNatToInt (Op.arange Bk))))
  , Stmt.assign .int [Bk, Bd] "k_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "k_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKN))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKD)))))))
  , Stmt.assign .int [Bk, Bd] "v_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "v_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVN))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVD)))))))
  , Stmt.assign .bool [Bk, Bd] "kv_seq_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.constNat 0))))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_k))))
  , Stmt.assign .bool [Bk, Bd] "kv_d_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.constNat 0)))) (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d")))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat D))))
  , Stmt.assign .bool [Bk, Bd] "kv_mask"
      (Op.boolAnd (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.ref .bool [Bk, Bd] "kv_seq_mask")
        (Op.ref .bool [Bk, Bd] "kv_d_mask"))
  , Stmt.assign .real [Bk, Bd] "k"
      (Op.load .real (MemAccess.region kReg (Op.maskedAccessOffset (Op.ref .bool [Bk, Bd] "kv_mask") (Op.ref .int [Bk, Bd] "k_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [Bk, Bd] "kv_mask") (Op.broadcast (Op.const 0) [Bk, Bd])))
  , Stmt.assign .real [Bk, Bd] "v"
      (Op.load .real (MemAccess.region vReg (Op.maskedAccessOffset (Op.ref .bool [Bk, Bd] "kv_mask") (Op.ref .int [Bk, Bd] "v_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [Bk, Bd] "kv_mask") (Op.broadcast (Op.const 0) [Bk, Bd])))
  , Stmt.assign .real [M, Bk] "scores_raw"
      (Op.mul .real Broadcast.scalarR
        (Op.dot (batch := []) (M := M) (K := Bd) (N := Bk)
          (Op.ref .real [M, Bd] "q")
          (Op.transpose (batch := []) (M := Bk) (N := Bd)
            (Op.ref .real [Bk, Bd] "k")))
        (Op.const scale))
  , Stmt.assign .bool [M, Bk] "score_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.constNat 0)))) (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [Bk] "offs_n"))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_k))))
  , Stmt.assign .real [M, Bk] "scores"
      (Op.where
        (Op.ref .bool [M, Bk] "score_mask")
        (Op.ref .real [M, Bk] "scores_raw")
        (Op.broadcast Op.negInf [M, Bk]))
  , Stmt.assign .real [M] "m_block"
      (Op.reduceMax (shape := [M, Bk]) ⟨1, by simp⟩ (keepDims := Bool.false)
        (Op.ref .real [M, Bk] "scores"))
  , Stmt.assign .real [M] "m_new"
      (Op.maximumFloat .real (Broadcast.consSame Broadcast.nil)
        (Op.ref .real [M] "m_i")
        (Op.ref .real [M] "m_block"))
  , Stmt.assign .real [M] "alpha"
      (Op.exp
        (Op.sub .real (Broadcast.consSame Broadcast.nil)
          (Op.ref .real [M] "m_i")
          (Op.ref .real [M] "m_new")))
  , Stmt.assign .real [M, Bk] "p"
      (Op.exp
        (Op.sub .real (Broadcast.consSame (Broadcast.consR Broadcast.nil))
          (Op.ref .real [M, Bk] "scores")
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "m_new"))))
  , Stmt.assign .real [M] "l_new"
      (Op.add .real (Broadcast.consSame Broadcast.nil)
        (Op.mul .real (Broadcast.consSame Broadcast.nil)
          (Op.ref .real [M] "alpha")
          (Op.ref .real [M] "l_i"))
        (Op.reduceSum (shape := [M, Bk]) ⟨1, by simp⟩ (keepDims := Bool.false)
          (Op.ref .real [M, Bk] "p")))
  , Stmt.assign .real [M, Bd] "o_acc"
      (Op.add .real (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.mul .real (Broadcast.consSame (Broadcast.consL Broadcast.nil))
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "alpha"))
          (Op.ref .real [M, Bd] "o_acc"))
        (Op.dot (batch := []) (M := M) (K := Bk) (N := Bd)
          (Op.ref .real [M, Bk] "p")
          (Op.ref .real [Bk, Bd] "v")))
  , Stmt.assign .real [M] "m_i"
      (Op.ref .real [M] "m_new")
  , Stmt.assign .real [M] "l_i"
      (Op.ref .real [M] "l_new")
  ]

def fa1LoopBodyStridedCausalBoundaryD (kReg vReg : RegionName)
    (M Bd Bk S_k D : Nat) (sKN sKD sVN sVD : Nat) (scale : ℝ) : List Stmt :=
  [ Stmt.assign .int [Bk] "offs_n"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.nil (Op.castNatToInt (Op.ref .nat [] "n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat Bk))))) (Op.castNatToInt (Op.arange Bk))))
  , Stmt.assign .int [Bk, Bd] "k_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "k_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKN))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sKD)))))))
  , Stmt.assign .int [Bk, Bd] "v_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "v_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVN))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sVD)))))))
  , Stmt.assign .bool [Bk, Bd] "kv_seq_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.constNat 0))))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_k))))
  , Stmt.assign .bool [Bk, Bd] "kv_d_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [Bk] "offs_n")) (Op.castNatToInt (Op.constNat 0)))) (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d")))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat D))))
  , Stmt.assign .bool [Bk, Bd] "kv_mask"
      (Op.boolAnd (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.ref .bool [Bk, Bd] "kv_seq_mask")
        (Op.ref .bool [Bk, Bd] "kv_d_mask"))
  , Stmt.assign .real [Bk, Bd] "k"
      (Op.load .real (MemAccess.region kReg (Op.maskedAccessOffset (Op.ref .bool [Bk, Bd] "kv_mask") (Op.ref .int [Bk, Bd] "k_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [Bk, Bd] "kv_mask") (Op.broadcast (Op.const 0) [Bk, Bd])))
  , Stmt.assign .real [Bk, Bd] "v"
      (Op.load .real (MemAccess.region vReg (Op.maskedAccessOffset (Op.ref .bool [Bk, Bd] "kv_mask") (Op.ref .int [Bk, Bd] "v_ptrs"))) (MaskOpt.maskOther (Op.ref .bool [Bk, Bd] "kv_mask") (Op.broadcast (Op.const 0) [Bk, Bd])))
  , Stmt.assign .real [M, Bk] "scores_raw"
      (Op.mul .real Broadcast.scalarR
        (Op.dot (batch := []) (M := M) (K := Bd) (N := Bk)
          (Op.ref .real [M, Bd] "q")
          (Op.transpose (batch := []) (M := Bk) (N := Bd)
            (Op.ref .real [Bk, Bd] "k")))
        (Op.const scale))
  , Stmt.assign .bool [M, Bk] "causal"
      (Op.ge ComparableDType.int (Broadcast.consR (Broadcast.consL Broadcast.nil))
        (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m"))
        (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [Bk] "offs_n")))
  , Stmt.assign .real [M, Bk] "causal_scores"
      (Op.where
        (Op.ref .bool [M, Bk] "causal")
        (Op.ref .real [M, Bk] "scores_raw")
        (Op.broadcast Op.negInf [M, Bk]))
  , Stmt.assign .bool [M, Bk] "score_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.constNat 0)))) (Op.expandDim ⟨0, by simp⟩ (Op.ref .int [Bk] "offs_n"))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_k))))
  , Stmt.assign .real [M, Bk] "scores"
      (Op.where
        (Op.ref .bool [M, Bk] "score_mask")
        (Op.ref .real [M, Bk] "causal_scores")
        (Op.broadcast Op.negInf [M, Bk]))
  , Stmt.assign .real [M] "m_block"
      (Op.reduceMax (shape := [M, Bk]) ⟨1, by simp⟩ (keepDims := Bool.false)
        (Op.ref .real [M, Bk] "scores"))
  , Stmt.assign .real [M] "m_new"
      (Op.maximumFloat .real (Broadcast.consSame Broadcast.nil)
        (Op.ref .real [M] "m_i")
        (Op.ref .real [M] "m_block"))
  , Stmt.assign .real [M] "alpha"
      (Op.exp
        (Op.sub .real (Broadcast.consSame Broadcast.nil)
          (Op.ref .real [M] "m_i")
          (Op.ref .real [M] "m_new")))
  , Stmt.assign .real [M, Bk] "p"
      (Op.exp
        (Op.sub .real (Broadcast.consSame (Broadcast.consR Broadcast.nil))
          (Op.ref .real [M, Bk] "scores")
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "m_new"))))
  , Stmt.assign .real [M] "l_new"
      (Op.add .real (Broadcast.consSame Broadcast.nil)
        (Op.mul .real (Broadcast.consSame Broadcast.nil)
          (Op.ref .real [M] "alpha")
          (Op.ref .real [M] "l_i"))
        (Op.reduceSum (shape := [M, Bk]) ⟨1, by simp⟩ (keepDims := Bool.false)
          (Op.ref .real [M, Bk] "p")))
  , Stmt.assign .real [M, Bd] "o_acc"
      (Op.add .real (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.mul .real (Broadcast.consSame (Broadcast.consL Broadcast.nil))
          (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "alpha"))
          (Op.ref .real [M, Bd] "o_acc"))
        (Op.dot (batch := []) (M := M) (K := Bk) (N := Bd)
          (Op.ref .real [M, Bk] "p")
          (Op.ref .real [Bk, Bd] "v")))
  , Stmt.assign .real [M] "m_i"
      (Op.ref .real [M] "m_new")
  , Stmt.assign .real [M] "l_i"
      (Op.ref .real [M] "l_new")
  ]

def fa1PostLoopStridedBoundaryD (outReg : RegionName)
    (M Bd S_q D : Nat) (sOM sOD : Nat) : List Stmt :=
  [ Stmt.assign .real [M, Bd] "out"
      (Op.div .real (Broadcast.consSame (Broadcast.consR Broadcast.nil))
        (Op.ref .real [M, Bd] "o_acc")
        (Op.expandDim ⟨1, by simp⟩ (Op.ref .real [M] "l_i")))
  , Stmt.assign .int [M, Bd] "o_ptrs"
      (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.add .int Broadcast.scalarL (Op.ref .int [] "o_base_off") (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sOM))))))) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat sOD)))))))
  , Stmt.assign .bool [M, Bd] "o_seq_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d"))) (Op.castNatToInt (Op.constNat 0))))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat S_q))))
  , Stmt.assign .bool [M, Bd] "o_d_mask"
      (Op.lt ComparableDType.int Broadcast.scalarR
        (Op.intFit (IntType.i32 : IntCheck) (Op.add .int (Broadcast.consR (Broadcast.consL Broadcast.nil)) (Op.intFit (IntType.i32 : IntCheck) (Op.mul .int Broadcast.scalarR (Op.expandDim ⟨1, by simp⟩ (Op.ref .int [M] "offs_m")) (Op.castNatToInt (Op.constNat 0)))) (Op.castNatToInt (Op.expandDim ⟨0, by simp⟩ (Op.ref .nat [Bd] "offs_d")))))
        (Op.castNatToInt (Op.natFit ⟨IntType.i32, FitKind.undefined⟩ (Op.constNat D))))
  , Stmt.assign .bool [M, Bd] "o_mask"
      (Op.boolAnd (Broadcast.consSame (Broadcast.consSame Broadcast.nil))
        (Op.ref .bool [M, Bd] "o_seq_mask")
        (Op.ref .bool [M, Bd] "o_d_mask"))
  , Stmt.store .real [M, Bd] (MemAccess.region outReg (Op.maskedAccessOffset (Op.ref .bool [M, Bd] "o_mask") (Op.ref .int [M, Bd] "o_ptrs"))) (Op.ref .real [M, Bd] "out") (MaskOpt.mask (Op.ref .bool [M, Bd] "o_mask"))
  ]

@[simp] theorem fa1ForwardKernelStridedBoundaryD_body_eq
    (qReg kReg vReg outReg : RegionName)
    (M Bd Bk numKVBlocks S_q S_k D : Nat)
    (sQB sQH sQS sQD : Nat) (sKB sKH sKN sKD : Nat)
    (sVB sVH sVN sVD : Nat) (sOB sOH sOM sOD : Nat)
    (scale : ℝ) :
    (fa1ForwardKernelStridedBoundaryD qReg kReg vReg outReg M Bd Bk numKVBlocks S_q S_k D
        sQB sQH sQS sQD sKB sKH sKN sKD sVB sVH sVN sVD
        sOB sOH sOM sOD scale).toAlgKernel.body =
      fa1PreLoopStridedBoundaryD qReg M Bd S_q D
        sQB sQH sQS sQD sKB sKH sVB sVH sOB sOH ++
      [Stmt.forLoop "n" numKVBlocks
        (fa1LoopBodyStridedBoundaryD kReg vReg M Bd Bk S_k D sKN sKD sVN sVD scale)] ++
      fa1PostLoopStridedBoundaryD outReg M Bd S_q D sOM sOD := by
  rfl

@[simp] theorem fa1ForwardKernelStridedCausalBoundaryD_body_eq
    (qReg kReg vReg outReg : RegionName)
    (M Bd Bk numKVBlocks S_q S_k D : Nat)
    (sQB sQH sQS sQD : Nat) (sKB sKH sKN sKD : Nat)
    (sVB sVH sVN sVD : Nat) (sOB sOH sOM sOD : Nat)
    (scale : ℝ) :
    (fa1ForwardKernelStridedCausalBoundaryD qReg kReg vReg outReg M Bd Bk numKVBlocks S_q S_k D
        sQB sQH sQS sQD sKB sKH sKN sKD sVB sVH sVN sVD
        sOB sOH sOM sOD scale).toAlgKernel.body =
      fa1PreLoopStridedBoundaryD qReg M Bd S_q D
        sQB sQH sQS sQD sKB sKH sVB sVH sOB sOH ++
      [Stmt.forLoop "n" numKVBlocks
        (fa1LoopBodyStridedCausalBoundaryD kReg vReg M Bd Bk S_k D sKN sKD sVN sVD scale)] ++
      fa1PostLoopStridedBoundaryD outReg M Bd S_q D sOM sOD := by
  rfl


end VeriTile.Examples
