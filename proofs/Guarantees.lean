/-
Guarantees of the optimizer (src/optimize/: binary.jl, gray.jl, ridge.jl, lbfgs.jl): it
terminates, it does not revisit a design while it improves, and it can take only finitely many
steps with a large gain.
Natural-language statements and the mapping to the code: proofs/README.md.
Core Lean 4 only (no Mathlib). Check with `lean proofs/Guarantees.lean`.
-/

namespace Guarantees

/-! ## 1. Termination: a run has at most `B` stages -/

/-- One stage of `optimize_binary`: the pole solves used from its start to the start of the next
stage (at least one: every stage begins by solving at its starting point), and whether another
stage is wanted after it. Nothing is assumed about how that is decided, so the model covers the
gray, ramp and binary stages alike. -/
structure Stage where
  cost : Nat
  continues : Bool
  pos : 0 < cost

/-- The number of stages of a run in which `used` pole solves are already spent: a stage starts
only while budget is left. `stage used` is the stage that starts at `used`. Since `used` grows
with every stage, each value occurs at most once in a run, so every run has this form. Lean
accepts the definition only because the recursion terminates. -/
def stages (B : Nat) (stage : Nat → Stage) (used : Nat) : Nat :=
  if h : used < B then
    if (stage used).continues then 1 + stages B stage (used + (stage used).cost) else 1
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

/-! ## 2. No revisits: a strictly improving sequence never returns to a design

Runs are finite, so the statements are about the first `N` steps, for any `N`. -/

/-- If each of the first `N` steps strictly improves (for any transitive relation `r`), every later
point is strictly better than every earlier one. -/
theorem chain {α : Type} (r : α → α → Prop) (trans : ∀ a b c, r a b → r b c → r a c)
    (s : Nat → α) (N : Nat) (h : ∀ k, k < N → r (s k) (s (k + 1))) :
    ∀ i j, i < j → j ≤ N → r (s i) (s j) := by
  intro i j hij hj
  induction j with
  | zero => omega
  | succ j ih =>
    by_cases hi : i = j
    · subst hi; exact h i (by omega)
    · exact trans _ _ _ (ih (by omega) (by omega)) (h j (by omega))

/-- **No revisits.** If each accepted design scores strictly better than the previous one
(`r` a strict order: transitive and irreflexive), no design occurs twice. This covers the
accepted points of one run of `lbfgs_box` (strict increase, `_wolfe`) and the successive best
binary designs of `optimize_binary` (a design replaces the best only if it scores higher). -/
theorem no_revisit {α β : Type} (r : α → α → Prop)
    (trans : ∀ a b c, r a b → r b c → r a c) (irrefl : ∀ a, ¬ r a a)
    (score : β → α) (d : Nat → β) (N : Nat)
    (h : ∀ k, k < N → r (score (d k)) (score (d (k + 1)))) :
    ∀ i j, i < j → j ≤ N → d i ≠ d j := by
  intro i j hij hj heq
  have := chain r trans (fun k => score (d k)) N h i j hij hj
  simp only [heq] at this
  exact irrefl _ this

/-- The score of `optimize_binary`: (ω within the linewidth of the resonance, log LDOS), ordered
lexicographically: any design on target beats any design off target. -/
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

/-- The successive best binary designs of `optimize_binary` are pairwise distinct. -/
theorem binary_designs_distinct {α β : Type} (r : α → α → Prop)
    (trans : ∀ a b c, r a b → r b c → r a c) (irrefl : ∀ a, ¬ r a a)
    (score : β → Bool × α) (d : Nat → β) (N : Nat)
    (h : ∀ k, k < N → lexLt r (score (d k)) (score (d (k + 1)))) :
    ∀ i j, i < j → j ≤ N → d i ≠ d j :=
  no_revisit (lexLt r) (lexLt_trans r trans) (lexLt_irrefl r irrefl) score d N h

/-! ## 3. Finitely many steps with a large gain

Stated for any ordered additive group `R`, which includes the integers, the rationals and the
real numbers. `n • ε` is `ε` added `n` times. -/

section Gains
open Lean.Grind Std

variable {R : Type} [IntModule R] [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedAdd R]

/-- Sum of the first `N` gains. -/
def psum (d : Nat → R) : Nat → R
  | 0 => 0
  | n + 1 => psum d n + d n

open Classical in
/-- Number of the first `N` steps whose gain is at least `ε`. -/
noncomputable def bigSteps (d : Nat → R) (ε : R) : Nat → Nat
  | 0 => 0
  | n + 1 => bigSteps d ε n + if ε ≤ d n then 1 else 0

/-- Gains telescope: if step `k` gains at least `d k`, the first `N` steps gain their sum. -/
theorem telescope (f d : Nat → R) (N : Nat) (h : ∀ k, k < N → f k + d k ≤ f (k + 1)) :
    f 0 + psum d N ≤ f N := by
  induction N with
  | zero => simp only [psum]; grind
  | succ n ih =>
    have h1 := ih (fun k hk => h k (by omega))
    have h2 := h n (by omega)
    simp only [psum]; grind

theorem bigSteps_smul_le (d : Nat → R) (ε : R) (N : Nat) (hd : ∀ k, k < N → 0 ≤ d k) :
    bigSteps d ε N • ε ≤ psum d N := by
  induction N with
  | zero => simp only [bigSteps, psum]; grind
  | succ n ih =>
    have h1 := ih (fun k hk => hd k (by omega))
    have h2 := hd n (by omega)
    simp only [bigSteps, psum]
    split
    · rw [NatModule.add_nsmul, NatModule.one_nsmul]; grind
    · simp only [Nat.add_zero]; grind

/-- **Finitely many large steps.** If the objective stays below `U` and each of the first `N` steps
gains at least `d k ≥ 0` (sufficient increase: `d k = c₁ gᵀs` where that is positive), then the
number of steps that gain `ε` or more, times `ε`, is at most `U − f 0`. For `ε > 0` the number is
therefore at most `(U − f 0)/ε`, however large `N` is. -/
theorem finitely_many_large_steps (f d : Nat → R) (U ε : R) (N : Nat)
    (hstep : ∀ k, k < N → f k + d k ≤ f (k + 1)) (hd : ∀ k, k < N → 0 ≤ d k) (hU : f N ≤ U) :
    bigSteps d ε N • ε ≤ U - f 0 := by
  have h1 := bigSteps_smul_le d ε N hd
  have h2 := telescope f d N hstep
  grind

end Gains

/-- The case of integers, as a check that the general statement applies. -/
example (f d : Nat → Int) (U ε : Int) (N : Nat) (hstep : ∀ k, k < N → f k + d k ≤ f (k + 1))
    (hd : ∀ k, k < N → 0 ≤ d k) (hU : f N ≤ U) : bigSteps d ε N • ε ≤ U - f 0 :=
  finitely_many_large_steps f d U ε N hstep hd hU

end Guarantees
