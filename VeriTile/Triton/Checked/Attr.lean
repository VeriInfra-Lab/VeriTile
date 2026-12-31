import Lean.Meta.Tactic.Simp.RegisterCommand

/-- The rewrites that make the condition of a kernel readable (`DSL/Typing/Condition.lean`). No other rule is used, so
the condition does not change with the simp set of a library. -/
register_simp_attr condition_simps
