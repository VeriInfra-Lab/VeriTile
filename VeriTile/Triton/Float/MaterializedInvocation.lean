import VeriTile.Triton.Float.ProgramIO

/-! Per-CTA materialization of actual Structural source results.

A codec acts on one floating payload at one fixed address; `mapCell` retains
all dtype tags and all discrete payloads. Each launch starts with fresh local
registers and default masked-load fallback values, then uses the ordinary
`Invocation` ABI setup. The next launch receives the decoded actual result
memory. No memory transformer, runner, or safety predicate is configurable.
-/
namespace VeriTile.Triton.FP.Structural
noncomputable section

structure MaterializedInvocation (α β : Type) where
  source : Invocation β
  encode : α → β
  decodeAt : RegionName → Nat → β → α
  decode_encode : ∀ region offset value, decodeAt region offset (encode value) = value

namespace MaterializedInvocation
variable {α β : Type}

/-- Only floating payloads are embedded; integer/address channels keep their
original values and tags. -/
def embed (job : MaterializedInvocation α β) (memory : RegionName → Nat → Cell α) :
    RegionName → Nat → Cell β := fun region offset => mapCell job.encode (memory region offset)

/-- Finish each actual stored scalar at the fixed address's selected owner. -/
def finish (job : MaterializedInvocation α β) (memory : RegionName → Nat → Cell β) :
    RegionName → Nat → Cell α :=
  fun region offset => mapCell (job.decodeAt region offset) (memory region offset)

/-- The selected source model's fresh local state. `Invocation.initial`
subsequently installs its concrete arguments, pids and numPids. `poison` gives
the integers of poison lanes, which a public judgment quantifies over. -/
def embedded [Inhabited β] (job : MaterializedInvocation α β)
    (memory : RegionName → Nat → Cell α) (poison : PoisonValues β := fun _ _ _ _ => 0) : State β where
  mem := job.embed memory
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun dtype _ _ => defaultValue dtype
  poison := poison

def run [Inhabited β] (job : MaterializedInvocation α β)
    (memory : RegionName → Nat → Cell α) (poison : PoisonValues β := fun _ _ _ _ => 0) :
    Option (RegionName → Nat → Cell α) :=
  (job.source.run (job.embedded memory poison)).map (fun final => job.finish final.mem)

/-- Safety is checked in the same embedded predecessor state as execution. -/
def Safe [Inhabited β] (job : MaterializedInvocation α β) (bounds : RegionName → Nat)
    (memory : RegionName → Nat → Cell α) (poison : PoisonValues β := fun _ _ _ _ => 0) : Prop :=
  job.source.Safe bounds (job.embedded memory poison)

@[simp] theorem finish_embed (job : MaterializedInvocation α β)
    (memory : RegionName → Nat → Cell α) : job.finish (job.embed memory) = memory := by
  funext region offset
  simp only [finish,embed]
  cases memory region offset with
  | mk dtype value => cases dtype <;> simp [mapCell,mapValue,job.decode_encode]

/-- An unchanged actual source cell remains exactly unchanged after decoding,
including its tag and any discrete payload. -/
theorem finish_frame (job : MaterializedInvocation α β)
    (before : RegionName → Nat → Cell α) (after : RegionName → Nat → Cell β)
    (region : RegionName) (offset : Nat)
    (unchanged : after region offset = job.embed before region offset) :
    job.finish after region offset = before region offset := by
  change mapCell _ (after region offset) = _
  rw [unchanged]
  exact congrFun (congrFun (job.finish_embed before) region) offset

theorem run_eq [Inhabited β] (job : MaterializedInvocation α β)
    (memory : RegionName → Nat → Cell α) (final : State β) {poison : PoisonValues β}
    (executed : job.source.run (job.embedded memory poison) = some final) :
    job.run memory poison = some (job.finish final.mem) := by
  simp only [run,executed,Option.map_some]

end MaterializedInvocation

/-- Every CTA receives the materialized actual memory of its predecessor. -/
def runMaterializedSchedule {α β : Type} [Inhabited β] (jobs : List (MaterializedInvocation α β))
    (memory : RegionName → Nat → Cell α) (poison : PoisonValues β := fun _ _ _ _ => 0) :
    Option (RegionName → Nat → Cell α) :=
  match jobs with
  | [] => some memory
  | job :: rest => (job.run memory poison).bind fun next => runMaterializedSchedule rest next poison

/-- All actual reached invocations are checked, even when no output channel is
active. Execution success is separately required by the public IO judgment. -/
def MaterializedScheduleSafe {α β : Type} [Inhabited β] (bounds : RegionName → Nat)
    (jobs : List (MaterializedInvocation α β)) (memory : RegionName → Nat → Cell α)
    (poison : PoisonValues β := fun _ _ _ _ => 0) : Prop :=
  match jobs with
  | [] => True
  | job :: rest => job.Safe bounds memory poison ∧
      ∀ next, job.run memory poison = some next → MaterializedScheduleSafe bounds rest next poison

@[simp] theorem runMaterializedSchedule_singleton {α β : Type} [Inhabited β]
    (job : MaterializedInvocation α β) (memory : RegionName → Nat → Cell α) (poison : PoisonValues β) :
    runMaterializedSchedule [job] memory poison = job.run memory poison := by
  cases h : job.run memory poison <;> simp [runMaterializedSchedule,h]

@[simp] theorem materializedScheduleSafe_singleton {α β : Type} [Inhabited β]
    (bounds : RegionName → Nat) (job : MaterializedInvocation α β)
    (memory : RegionName → Nat → Cell α) (poison : PoisonValues β) :
    MaterializedScheduleSafe bounds [job] memory poison ↔ job.Safe bounds memory poison := by
  simp [MaterializedScheduleSafe]

theorem runMaterializedSchedule_append {α β : Type} [Inhabited β]
    (xs ys : List (MaterializedInvocation α β)) (memory : RegionName → Nat → Cell α) (poison : PoisonValues β) :
    runMaterializedSchedule (xs ++ ys) memory poison =
      (runMaterializedSchedule xs memory poison).bind fun next =>
        runMaterializedSchedule ys next poison := by
  induction xs generalizing memory with
  | nil => rfl
  | cons job rest ih =>
    simp only [List.cons_append,runMaterializedSchedule]
    cases h : job.run memory poison <;> simp [ih]

theorem materializedScheduleSafe_append {α β : Type} [Inhabited β]
    (bounds : RegionName → Nat) (xs ys : List (MaterializedInvocation α β))
    (memory : RegionName → Nat → Cell α) (poison : PoisonValues β) :
    MaterializedScheduleSafe bounds (xs ++ ys) memory poison ↔
      MaterializedScheduleSafe bounds xs memory poison ∧
      ∀ next, runMaterializedSchedule xs memory poison = some next →
        MaterializedScheduleSafe bounds ys next poison := by
  induction xs generalizing memory with
  | nil => simp [MaterializedScheduleSafe,runMaterializedSchedule]
  | cons job rest ih =>
    simp only [List.cons_append,MaterializedScheduleSafe,runMaterializedSchedule]
    cases h : job.run memory poison <;> simp [ih,and_assoc]

end
end VeriTile.Triton.FP.Structural
