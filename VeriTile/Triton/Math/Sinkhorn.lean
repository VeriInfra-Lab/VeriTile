import VeriTile.Triton.Semantics
import VeriTile.Triton.KernelLemmas
import VeriTile.Triton.Math.RealDomain

/-! Finite log-domain Sinkhorn normalization. The mathematical recurrence is
uᵢ = -log Σⱼ exp(zᵢⱼ + vⱼ), then vⱼ = -log Σᵢ exp(zᵢⱼ + uᵢ).
The result is exp(zᵢⱼ + uᵢ + vⱼ); there is no convergence claim. -/
namespace VeriTile.Triton.LogSinkhorn

noncomputable def rowUpdate (z : Tile .real [A, B]) (v : Tile .real [B]) : Tile .real [A] :=
  Tile.bop Ext.realSub .scalarL (Tile.scalar (0 : Ext))
    (Tile.uop Ext.realLog (Tile.reduceSum ⟨1, by simp⟩ false
      (Tile.uop Ext.realExp (Tile.bop Ext.realAdd (.consR (.consSame .nil)) z
        (Tile.expandDim ⟨0, by simp⟩ v)))))

noncomputable def colUpdate (z : Tile .real [A, B]) (u : Tile .real [A]) : Tile .real [B] :=
  Tile.bop Ext.realSub .scalarL (Tile.scalar (0 : Ext))
    (Tile.uop Ext.realLog (Tile.reduceSum ⟨0, by simp⟩ false
      (Tile.uop Ext.realExp (Tile.bop Ext.realAdd (.consSame (.consR .nil)) z
        (Tile.expandDim ⟨1, by simp⟩ u)))))

noncomputable def iterates (z : Tile .real [A, B]) : Nat → Tile .real [A] × Tile .real [B]
  | 0 => (⟨fun _ => (0 : Ext)⟩, ⟨fun _ => (0 : Ext)⟩)
  | i + 1 => let u := rowUpdate z (iterates z i).2; (u, colUpdate z u)

noncomputable def weights (z : Tile .real [A, B]) (iters : Nat) : Tile .real [A, B] :=
  Tile.uop Ext.realExp (Tile.bop Ext.realAdd (.consR (.consSame .nil))
    (Tile.bop Ext.realAdd (.consSame (.consR .nil)) z
      (Tile.expandDim ⟨1, by simp⟩ (iterates z iters).1))
    (Tile.expandDim ⟨0, by simp⟩ (iterates z iters).2))

/-- Shared loop body in both matrix examples; the enclosing kernels contain
its source spelling. This is only the operational bridge to the recurrence. -/
def body (A B : Nat) : List Stmt :=
  [.assign .real [A] "u" (.sub .real .scalarL (.const 0)
    (.log (.reduceSum ⟨1, by simp⟩ false
      (.exp (.add .real (.consR (.consSame .nil)) (.ref .real [A, B] "z")
        (.expandDim ⟨0, by simp⟩ (.ref .real [B] "v"))))))),
   .assign .real [B] "v" (.sub .real .scalarL (.const 0)
    (.log (.reduceSum ⟨0, by simp⟩ false
      (.exp (.add .real (.consSame (.consR .nil)) (.ref .real [A, B] "z")
        (.expandDim ⟨1, by simp⟩ (.ref .real [A] "u")))))))]

/-- Registers other than loop temporaries, memory and launch coordinates are
preserved. In particular later matrix products still use the loaded input. -/
def Invariant (z : Tile .real [A, B]) (origin : BlockState) (i : Nat) (s : BlockState) : Prop :=
  s.regs .real [A, B] "z" = some z ∧
  s.regs .real [A] "u" = some (iterates z i).1 ∧
  s.regs .real [B] "v" = some (iterates z i).2 ∧
  s.mem = origin.mem ∧ s.pids = origin.pids ∧
  (∀ d sh n, n ≠ "u" → n ≠ "v" → n ≠ "iter" → s.regs d sh n = origin.regs d sh n)

set_option maxHeartbeats 1600000 in
theorem loop_run (z : Tile .real [A, B]) (N : Nat) (s : BlockState)
    (hz : s.regs .real [A, B] "z" = some z)
    (hu : s.regs .real [A] "u" = some (iterates z 0).1)
    (hv : s.regs .real [B] "v" = some (iterates z 0).2) :
    ∃ t, stepStmt (.forLoop "iter" N (body A B)) s = some t ∧ Invariant z s N t := by
  apply forLoop_inv (P := Invariant z s)
  · exact ⟨hz, hu, hv, rfl, rfl, fun _ _ _ _ _ _ => rfl⟩
  · intro i t _ ht
    rcases ht with ⟨hz, hu, hv, hm, hp, hr⟩
    let u := rowUpdate z (iterates z i).2
    let v := colUpdate z u
    let out := ((t.setReg "iter" .nat [] (Tile.scalar i)).setReg "u" .real [A] u).setReg "v" .real [B] v
    refine ⟨out, ?_, ?_⟩
    · simp [body, stepStmts, stepStmt, evalOp.eq_def, hz, hv, BlockState.setReg,
        out, u, v, rowUpdate, colUpdate]
      simp [Option.bind, hz]
      rfl
    · simp [out, Invariant, iterates, BlockState.setReg, u, v, hz, hm, hp]
      intro d sh n hnu hnv hni
      simpa [hnu, hnv, hni] using hr d sh n hnu hnv hni

/-- A row-major mathematical matrix read from the initial input memory. -/
def readMatrix (s : BlockState) (r : RegionName) (base : Nat) (A B : Nat) : Tile .real [A, B] :=
  ⟨fun (i, j, _) => (s.readMem r (base + i.val * B + j.val) : Ext)⟩

noncomputable def scale (z : Tile .real [A, B]) (tau : ℝ) : Tile .real [A, B] :=
  Tile.bop Ext.realDiv .scalarR z (Tile.scalar (tau : Ext))

/-! ## The real recurrence and the domains of its logarithms

On real input matrices every tile entry above is a real number. The row
update takes the logarithm of a sum over the `B` columns, and the column update
over the `A` rows. Both sums are positive when they are nonempty, which is
where the logarithms have their usual meaning. -/

/-- The real matrix behind a tile of real entries. -/
def ofReal (z : Fin A → Fin B → ℝ) : Tile .real [A, B] :=
  ⟨fun i => (z i.1 i.2.1 : Ext)⟩

/-- The real vector behind a tile of real entries. -/
def vecOfReal (u : Fin A → ℝ) : Tile .real [A] :=
  ⟨fun i => (u i.1 : Ext)⟩

/-- uᵢ = -log Σⱼ exp(zᵢⱼ + vⱼ). -/
noncomputable def realRow (z : Fin A → Fin B → ℝ) (v : Fin B → ℝ) (i : Fin A) : ℝ :=
  -Real.log (∑ j, Real.exp (z i j + v j))

/-- vⱼ = -log Σᵢ exp(zᵢⱼ + uᵢ). -/
noncomputable def realCol (z : Fin A → Fin B → ℝ) (u : Fin A → ℝ) (j : Fin B) : ℝ :=
  -Real.log (∑ i, Real.exp (z i j + u i))

noncomputable def realIterates (z : Fin A → Fin B → ℝ) : Nat → (Fin A → ℝ) × (Fin B → ℝ)
  | 0 => (fun _ => 0, fun _ => 0)
  | i + 1 => let u := realRow z (realIterates z i).2; (u, realCol z u)

theorem scale_ofReal (z : Fin A → Fin B → ℝ) {tau : ℝ} (hτ : tau ≠ 0) :
    scale (ofReal z) tau = ofReal (fun i j => z i j / tau) := by
  unfold scale ofReal
  apply Tile.ext; intro i
  simp [Tile.bop_data, Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta, hτ]

private theorem neg_log_fin (r : ℝ) (hr : 0 < r) :
    (Ext.fin 0).realSub (Ext.fin r).realLog = Ext.fin (-Real.log r) := by
  rw [Ext.realLog_some r hr]
  simp [Ext.realSub, Ext.neg, Ext.add]

theorem rowUpdate_ofReal (hB : 0 < B) (z : Fin A → Fin B → ℝ) (v : Fin B → ℝ) :
    rowUpdate (ofReal z) (vecOfReal v) = vecOfReal (realRow z v) := by
  unfold rowUpdate vecOfReal ofReal realRow
  apply Tile.ext; rintro ⟨i, ⟨⟩⟩
  simp [Tile.reduceSum, Tile.reduceSumDrop, Tile.bop_data, Tile.uop_data,
    Tile.expandDim_data, TileShape.insertAxisIndex, TileShape.axisDim,
    Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta, ← Ext.coe_zero,
    RealDomain.sum_exp_pos hB]
  exact neg_log_fin _ (RealDomain.sum_exp_pos hB _)

theorem colUpdate_ofReal (hA : 0 < A) (z : Fin A → Fin B → ℝ) (u : Fin A → ℝ) :
    colUpdate (ofReal z) (vecOfReal u) = vecOfReal (realCol z u) := by
  unfold colUpdate vecOfReal ofReal realCol
  apply Tile.ext; rintro ⟨j, ⟨⟩⟩
  simp [Tile.reduceSum, Tile.reduceSumDrop, Tile.bop_data, Tile.uop_data,
    Tile.expandDim_data, TileShape.insertAxisIndex, TileShape.axisDim,
    Broadcast.leftIndex, Broadcast.rightIndex, -Tile.scalar_eta, ← Ext.coe_zero,
    RealDomain.sum_exp_pos hA]
  exact neg_log_fin _ (RealDomain.sum_exp_pos hA _)

/-- On real input the tile recurrence is the real recurrence. -/
theorem iterates_ofReal (hA : 0 < A) (hB : 0 < B) (z : Fin A → Fin B → ℝ) :
    ∀ k, iterates (ofReal z) k = (vecOfReal (realIterates z k).1, vecOfReal (realIterates z k).2)
  | 0 => rfl
  | k + 1 => by
      simp only [iterates, realIterates, iterates_ofReal hA hB z k, rowUpdate_ofReal hB, colUpdate_ofReal hA]

/-- Every logarithm the recurrence takes has a positive argument when the
reduced dimension is nonempty: the row update sums over the `B` columns and
the column update over the `A` rows. -/
theorem realIterates_log_args_pos (z : Fin A → Fin B → ℝ) (hA : 0 < A) (hB : 0 < B) (k : Nat) :
    (∀ i : Fin A, 0 < ∑ j, Real.exp (z i j + (realIterates z k).2 j)) ∧
    (∀ j : Fin B, 0 < ∑ i, Real.exp (z i j + (realRow z (realIterates z k).2) i)) :=
  ⟨fun _ => RealDomain.sum_exp_pos hB _, fun _ => RealDomain.sum_exp_pos hA _⟩

/-- A matrix read from memory whose cells hold the real entries `z` is the
tile of those entries. -/
theorem readMatrix_eq_ofReal (s : BlockState) (r : RegionName) (base A B : Nat)
    (z : Fin A → Fin B → ℝ)
    (h : ∀ i j, s.readMem r (base + i.val * B + j.val) = Ext.fin (z i j)) :
    readMatrix s r base A B = ofReal z := by
  apply Tile.ext; rintro ⟨i, j, ⟨⟩⟩
  exact h i j

/-- The domain of the temperature-scaled recurrence. With `tau ≠ 0` the
logits are divided by a nonzero temperature (`z / tau * tau = z`). With both
dimensions nonempty, at every iteration below `iters` the row and column
updates take logarithms of positive sums. The tile recurrence of the
formula is this real recurrence. -/
theorem scaled_domain (z : Fin A → Fin B → ℝ) {tau : ℝ} (hτ : tau ≠ 0)
    (hA : 0 < A) (hB : 0 < B) (iters : Nat) :
    let zτ := fun i j => z i j / tau
    (∀ i j, zτ i j * tau = z i j) ∧
    (∀ k < iters,
      (∀ i, 0 < ∑ j, Real.exp (zτ i j + (realIterates zτ k).2 j)) ∧
      (∀ j, 0 < ∑ i, Real.exp (zτ i j + (realRow zτ (realIterates zτ k).2) i))) ∧
    iterates (scale (ofReal z) tau) iters =
      (vecOfReal (realIterates zτ iters).1, vecOfReal (realIterates zτ iters).2) := by
  refine ⟨fun i j => div_mul_cancel₀ (z i j) hτ,
    fun k _ => realIterates_log_args_pos _ hA hB k, ?_⟩
  rw [scale_ofReal _ hτ]
  exact iterates_ofReal hA hB _ iters

/-- On real input with both dimensions nonempty the transport weights are
real numbers. -/
theorem weights_ofReal (hA : 0 < A) (hB : 0 < B) (z : Fin A → Fin B → ℝ) (iters : Nat) :
    weights (ofReal z) iters = ofReal (fun i j =>
      Real.exp (z i j + (realIterates z iters).1 i + (realIterates z iters).2 j)) := by
  unfold weights
  rw [iterates_ofReal hA hB]
  unfold ofReal vecOfReal
  apply Tile.ext; rintro ⟨i, j, ⟨⟩⟩
  simp [Tile.bop_data, Tile.uop_data, Tile.expandDim_data, TileShape.insertAxisIndex,
    TileShape.axisDim, Broadcast.leftIndex, Broadcast.rightIndex]

theorem transpose_ofReal (a : Fin A → Fin B → ℝ) :
    Tile.transpose [] (ofReal a) = ofReal (fun j i => a i j) := rfl

/-- The matrix product of two real matrices is real. -/
theorem dot_ofReal {C : Nat} (a : Fin A → Fin B → ℝ) (b : Fin B → Fin C → ℝ) :
    Tile.dot [] (ofReal a) (ofReal b) = ofReal (fun i j => ∑ k, a i k * b k j) := by
  apply Tile.ext; rintro ⟨i, j, ⟨⟩⟩
  rw [Tile.dot_nil_data]
  simp only [ofReal, Ext.realMul_coe_coe, ← Ext.coe_sum]

theorem add_ofReal (a b : Fin A → Fin B → ℝ) :
    Tile.bop Ext.realAdd (.consSame (.consSame .nil)) (ofReal a) (ofReal b) =
      ofReal (fun i j => a i j + b i j) := by
  apply Tile.ext; rintro ⟨i, j, ⟨⟩⟩
  simp [ofReal, Tile.bop_data, Broadcast.leftIndex, Broadcast.rightIndex]

/-- A finite value is the embedding of its real part. -/
theorem eq_fin_unbotD {x : Ext} {r : ℝ} (h : x = Ext.fin r) : x = Ext.fin (x.unbotD 0) := by
  subst h; simp

theorem address_injective (base S D : Nat) :
    Function.Injective (fun i : TileIndex [S, D] => base + i.1.val * D + i.2.1.val) := by
  rintro ⟨a, b, _⟩ ⟨c, d, _⟩ h
  dsimp only [Prod.fst, Prod.snd] at h
  have h' : a.val * D + b.val = c.val * D + d.val :=
    Nat.add_left_cancel (by simpa only [Nat.add_assoc] using h)
  have hcol := congrArg (fun n => n % D) h'
  rw [Nat.add_comm (a.val * D), Nat.add_comm (c.val * D)] at hcol
  simp only [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt b.isLt, Nat.mod_eq_of_lt d.isLt] at hcol
  obtain rfl : b = d := Fin.ext hcol
  have hrow := Nat.eq_of_mul_eq_mul_right (Nat.zero_lt_of_lt b.isLt) (Nat.add_right_cancel h')
  obtain rfl : a = c := Fin.ext hrow
  rfl


/-- Cell frame for one row-major matrix store. -/
theorem scatter_frame {ι : Type} (r : RegionName) (off : ι → Nat) (v : ι → Ext)
    (l : List ι) (s : BlockState) (r' : RegionName) (o : Nat)
    (h : r' ≠ r ∨ ∀ i, o ≠ off i) :
    (l.foldl (fun st i => st.writeMem r (off i) (v i)) s).mem r' o = s.mem r' o := by
  by_cases hr : r' = r
  · subst r'
    exact BlockState.foldl_writeMem_mem_preserve_unhit off v l o
      (fun i _ he => (h.resolve_left (by simp)) i he.symm) s
  · exact BlockState.foldl_writeMem_mem_preserve_other_region off v l r' hr o s

/-- Reading a different output buffer survives a subsequent scatter store. -/
theorem scatter_read_other {ι : Type} (r : RegionName) (off : ι → Nat) (v : ι → Ext)
    (l : List ι) (s : BlockState) (r' : RegionName) (o : Nat) (h : r' ≠ r) :
    (l.foldl (fun st i => st.writeMem r (off i) (v i)) s).readMem r' o = s.readMem r' o := by
  simp only [BlockState.readMem, BlockState.foldl_writeMem_mem_preserve_other_region off v l r' h o s]

end VeriTile.Triton.LogSinkhorn
