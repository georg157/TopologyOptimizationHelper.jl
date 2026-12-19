/-
Guarantees of the optimizer (src/algorithms.jl, src/pipeline.jl): it terminates, it never
revisits a design, and it can take only finitely many steps with a large gain.
Natural-language statements and the mapping to the code: proofs/README.md.
Core Lean 4 only (no Mathlib). Check with `lean proofs/Guarantees.lean`.
-/

namespace Guarantees

/-! ## 1. Termination: a run has at most `B` stages -/

/-- One stage of `optimize_binary`: the factorizations it used (at least one: every stage
starts by factorizing its starting point) and whether it improved the best binary design. -/
structure Stage where
  cost : Nat
  improved : Bool
  pos : 0 < cost

/-- The cycling loop, counting stages: a stage runs while budget is left, and the loop
continues only after an improving stage. `stage used` is the stage run with `used`
factorizations spent so far. Lean accepts this definition only because it terminates. -/
def stages (B : Nat) (stage : Nat → Stage) (used : Nat) : Nat :=
  if h : used < B then
    if (stage used).improved then 1 + stages B stage (used + (stage used).cost) else 1
  else 0
termination_by B - used
decreasing_by have := (stage used).pos; omega

/-- A run with budget `B` has at most `B` stages, whatever the stages do. -/
theorem stages_le (B : Nat) (stage : Nat → Stage) (used : Nat) :
    stages B stage used ≤ B - used := by
  unfold stages
  split
  · split
    · have ih := stages_le B stage (used + (stage used).cost)
      have := (stage used).pos
      omega
    · omega
  · omega
termination_by B - used
decreasing_by have := (stage used).pos; omega

/-! ## 2. No bouncing: strictly improving sequences never revisit a design -/

/-- If every step strictly improves (for any transitive relation `r`), every later point is
strictly better than every earlier one. -/
theorem chain {α : Type} (r : α → α → Prop) (trans : ∀ a b c, r a b → r b c → r a c)
    (s : Nat → α) (h : ∀ k, r (s k) (s (k + 1))) : ∀ i j, i < j → r (s i) (s j) := by
  intro i j hij
  induction j with
  | zero => omega
  | succ j ih =>
    by_cases hj : i = j
    · subst hj; exact h i
    · exact trans _ _ _ (ih (by omega)) (h j)

/-- **No revisits.** If each accepted design scores strictly better than the previous one
(`r` a strict order: transitive and irreflexive), no design occurs twice. This covers the
accepted points of a line search (sufficient increase, `_wolfe`) and the best binary designs
of `optimize_binary` (cycling continues only on strict improvement). -/
theorem no_revisit {α β : Type} (r : α → α → Prop)
    (trans : ∀ a b c, r a b → r b c → r a c) (irrefl : ∀ a, ¬ r a a)
    (score : β → α) (d : Nat → β) (h : ∀ k, r (score (d k)) (score (d (k + 1)))) :
    ∀ i j, i < j → d i ≠ d j := by
  intro i j hij heq
  have := chain r trans (fun k => score (d k)) h i j hij
  simp only [heq] at this
  exact irrefl _ this

/-- The score of `optimize_binary`: (resonant within its linewidth of ω, LDOS), ordered
lexicographically: any resonant design beats any non-resonant one. -/
def lexLt {α : Type} (r : α → α → Prop) : Bool × α → Bool × α → Prop
  | (a, x), (b, y) => (a = false ∧ b = true) ∨ (a = b ∧ r x y)

theorem lexLt_trans {α : Type} (r : α → α → Prop) (trans : ∀ a b c, r a b → r b c → r a c) :
    ∀ a b c, lexLt r a b → lexLt r b c → lexLt r a c := by
  intro ⟨a, x⟩ ⟨b, y⟩ ⟨c, z⟩ h1 h2
  simp only [lexLt] at *
  rcases h1 with ⟨ha, hb⟩ | ⟨hab, hxy⟩ <;> rcases h2 with ⟨hb', hc⟩ | ⟨hbc, hyz⟩
  · subst hb; cases hb'
  · subst hbc; exact Or.inl ⟨ha, hb⟩
  · subst hab; exact Or.inl ⟨hb', hc⟩
  · subst hab; subst hbc; exact Or.inr ⟨rfl, trans _ _ _ hxy hyz⟩

theorem lexLt_irrefl {α : Type} (r : α → α → Prop) (irrefl : ∀ a, ¬ r a a) :
    ∀ a, ¬ lexLt r a a := by
  intro ⟨a, x⟩ h
  simp only [lexLt] at h
  rcases h with ⟨h1, h2⟩ | ⟨_, h⟩
  · rw [h1] at h2; cases h2
  · exact irrefl _ h

/-- The best binary designs of `optimize_binary` are pairwise distinct. -/
theorem binary_designs_distinct {α β : Type} (r : α → α → Prop)
    (trans : ∀ a b c, r a b → r b c → r a c) (irrefl : ∀ a, ¬ r a a)
    (score : β → Bool × α) (d : Nat → β) (h : ∀ k, lexLt r (score (d k)) (score (d (k + 1)))) :
    ∀ i j, i < j → d i ≠ d j :=
  no_revisit (lexLt r) (lexLt_trans r trans) (lexLt_irrefl r irrefl) score d h

/-! ## 3. No stalling: finitely many steps with a large gain -/

/-- Sum of the first `N` gains. -/
def psum (d : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => psum d n + d n

/-- Number of the first `N` steps whose gain is at least `ε`. -/
def bigSteps (d : Nat → Int) (ε : Int) : Nat → Nat
  | 0 => 0
  | n + 1 => bigSteps d ε n + if ε ≤ d n then 1 else 0

/-- Gains telescope: if step `k` gains at least `d k`, the first `N` steps gain their sum. -/
theorem telescope (f d : Nat → Int) (h : ∀ k, f k + d k ≤ f (k + 1)) :
    ∀ N, f 0 + psum d N ≤ f N := by
  intro N
  induction N with
  | zero => simp [psum]
  | succ n ih => have := h n; simp only [psum]; omega

theorem bigSteps_mul_le (d : Nat → Int) (ε : Int) (hd : ∀ k, 0 ≤ d k) :
    ∀ N, (bigSteps d ε N : Int) * ε ≤ psum d N := by
  intro N
  induction N with
  | zero => simp [bigSteps, psum]
  | succ n ih =>
    simp only [bigSteps, psum]
    by_cases hε : ε ≤ d n
    · simp only [hε, ite_true]
      rw [Int.natCast_add, Int.add_mul]
      have : ((1 : Nat) : Int) * ε = ε := by simp
      rw [this]
      exact Int.add_le_add ih hε
    · simp only [hε, ite_false, Nat.add_zero]
      have := hd n
      omega

/-- **Finitely many large steps.** If the objective is bounded above by `U` (for the LDOS,
`ldos_bound` gives such a `U`) and every accepted step gains at least `d k ≥ 0` (sufficient
increase: `d k = c₁ · |gᵀs|`), then at most `(U − f 0)/ε` steps gain `ε` or more, for every
budget `N`. So the guaranteed gains `c₁|gᵀs|` must tend to 0: the iteration cannot keep
making large moves without approaching a stationary point. -/
theorem finitely_many_large_steps (f d : Nat → Int) (U ε : Int)
    (hstep : ∀ k, f k + d k ≤ f (k + 1)) (hd : ∀ k, 0 ≤ d k) (hU : ∀ k, f k ≤ U) :
    ∀ N, (bigSteps d ε N : Int) * ε ≤ U - f 0 := by
  intro N
  have h1 := bigSteps_mul_le d ε hd N
  have h2 := telescope f d hstep N
  have h3 := hU N
  omega

end Guarantees
