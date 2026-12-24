/-
Reciprocity: the Helmholtz (and Maxwell) matrix with a PML can be made symmetric, K = Kᵀ, in any
coordinates and any number of dimensions. The argument generalizes Appendix B of Optics Express 34(5), 7629.
Statement in words, the step from the equation to the matrix, and the mapping to the code: proofs/README.md.
Core Lean 4 only (no Mathlib). Check with `lean proofs/Symmetry.lean`.
-/

namespace Symmetry
open Lean.Grind

/- The numbers: any commutative ring, so the complex numbers a PML needs are included. Nothing below
uses complex conjugation: the matrices are symmetric, not Hermitian. -/
variable {R : Type} [CommRing R]

/-! ## Finite sums -/

/-- `f 0 + … + f (n - 1)` -/
def sum : Nat → (Nat → R) → R
  | 0, _ => 0
  | n + 1, f => sum n f + f n

theorem sum_congr {n : Nat} {f g : Nat → R} (h : ∀ i, i < n → f i = g i) : sum n f = sum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sum_zero (n : Nat) : sum n (fun _ => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih]; grind

theorem sum_add (n : Nat) (f g : Nat → R) : sum n (fun i => f i + g i) = sum n f + sum n g := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih]; grind

theorem mul_sum (n : Nat) (c : R) (f : Nat → R) : c * sum n f = sum n (fun i => c * f i) := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [← ih]; grind

theorem sum_comm (n m : Nat) (f : Nat → Nat → R) :
    sum n (fun i => sum m (fun j => f i j)) = sum m (fun j => sum n (fun i => f i j)) := by
  induction n with
  | zero => simp only [sum]; rw [sum_zero]
  | succ n ih => simp only [sum]; rw [ih, sum_add]

/-! ## 1. The weighted form is symmetric

`D` takes the `n` unknowns to differences on `m` links: a gradient for scalar waves, a curl for Maxwell.
`W` holds the lengths, areas and volumes of the coordinates, those of the PML, and `1/μ`. -/

/-- The matrix `D₁ᵀ W D₂` -/
def form (m : Nat) (D₁ D₂ W : Nat → Nat → R) (i j : Nat) : R :=
  sum m fun k => sum m fun l => D₁ k i * (W k l * D₂ l j)

/-- `(D₁ᵀ W D₂)ᵀ = D₂ᵀ W D₁` for symmetric `W`. With different `D₁`, `D₂` this is a Bloch-periodic
cell, where transposing reverses the Bloch vector. -/
theorem form_transpose (m : Nat) (D₁ D₂ W : Nat → Nat → R)
    (hW : ∀ k l, k < m → l < m → W k l = W l k) (i j : Nat) :
    form m D₁ D₂ W i j = form m D₂ D₁ W j i := by
  unfold form
  rw [sum_comm]
  refine sum_congr fun l hl => sum_congr fun k hk => ?_
  rw [hW k l hk hl]; grind

/-- **Symmetry.** `Dᵀ W D` is symmetric whenever `W` is. -/
theorem form_symmetric (m : Nat) (D W : Nat → Nat → R)
    (hW : ∀ k l, k < m → l < m → W k l = W l k) (i j : Nat) :
    form m D D W i j = form m D D W j i :=
  form_transpose m D D W hW i j

/-- **`W` is symmetric in any coordinates.** For a change of coordinates with Jacobian `J` in `d` dimensions,
orthogonal or not, real or complex, a symmetric material `a` becomes `J a Jᵀ / det J` (the paper's
transformation-optics formula; `c` is `1/det J`), which is symmetric. -/
theorem transformed_material_symmetric (d : Nat) (J a : Nat → Nat → R) (c : R)
    (ha : ∀ k l, k < d → l < d → a k l = a l k) (i j : Nat) :
    c * form d (fun k i => J i k) (fun k i => J i k) a i j =
      c * form d (fun k i => J i k) (fun k i => J i k) a j i := by
  rw [form_symmetric d _ a ha i j]

/-! ## 2. The rescaling that also keeps the mass matrix `diag ε`

The discretized operator is `V⁻¹ Dᵀ W D`, with `V i` the volume of cell `i`. It is not symmetric. Let `t i` be a
square root of `V i`, and `r i = 1 / t i`: both exist for complex `V i ≠ 0`. -/

/-- `S A S⁻¹` for `S = diag t`, `S⁻¹ = diag r` -/
def rescale (t r : Nat → R) (A : Nat → Nat → R) (i j : Nat) : R := t i * A i j * r j

/-- `S (V⁻¹ Dᵀ W D) S⁻¹ = S⁻¹ Dᵀ W D S⁻¹`, where `V⁻¹ = r²` -/
theorem rescale_eq (m : Nat) (D W : Nat → Nat → R) (t r : Nat → R) (i j : Nat) (htr : t i * r i = 1) :
    rescale t r (fun i j => r i * r i * form m D D W i j) i j = r i * form m D D W i j * r j := by
  unfold rescale; grind

/-- **The rescaled operator is symmetric.** -/
theorem rescale_symmetric (n m : Nat) (D W : Nat → Nat → R) (t r : Nat → R)
    (hW : ∀ k l, k < m → l < m → W k l = W l k) (htr : ∀ i, i < n → t i * r i = 1)
    (i j : Nat) (hi : i < n) (hj : j < n) :
    rescale t r (fun i j => r i * r i * form m D D W i j) i j =
      rescale t r (fun i j => r i * r i * form m D D W i j) j i := by
  rw [rescale_eq m D W t r i j (htr i hi), rescale_eq m D W t r j i (htr j hj),
    form_symmetric m D W hW i j]
  grind

/-- The rescaling leaves a diagonal mass matrix as it is. -/
theorem rescale_diagonal (t r ε : Nat → R) (i j : Nat) (htr : t i * r i = 1) :
    rescale t r (fun i j => if i = j then ε i else 0) i j = if i = j then ε i else 0 := by
  unfold rescale
  by_cases h : i = j
  · subst h; simp only [ite_true]; grind
  · simp only [h, ite_false]; grind

/-- **It is the same problem.** `A e = b` holds exactly when `(S A S⁻¹)(S e) = S b`. With `A = K − ω² diag ε` and
`b = 0` this says that the resonances are the same, with the modes scaled by `t`. -/
theorem same_solutions (n : Nat) (A : Nat → Nat → R) (t r e b : Nat → R)
    (htr : ∀ i, i < n → t i * r i = 1) :
    (∀ i, i < n → sum n (fun j => A i j * e j) = b i) ↔
      ∀ i, i < n → sum n (fun j => rescale t r A i j * (t j * e j)) = t i * b i := by
  have key (i : Nat) : sum n (fun j => rescale t r A i j * (t j * e j)) =
      t i * sum n (fun j => A i j * e j) := by
    rw [mul_sum]
    refine sum_congr fun j hj => ?_
    have := htr j hj
    unfold rescale; grind
  constructor
  · intro h i hi; rw [key, h i hi]
  · intro h i hi
    have h1 := h i hi
    rw [key] at h1
    have h2 := htr i hi
    grind

/-- The LDOS is the same: `∫ b e dV` before the rescaling is `(S b)ᵀ (S e)` after it. -/
theorem same_ldos (n : Nat) (t V e b : Nat → R) (hV : ∀ i, i < n → t i * t i = V i) :
    sum n (fun i => V i * (b i * e i)) = sum n (fun i => t i * b i * (t i * e i)) := by
  refine sum_congr fun i hi => ?_
  rw [← hV i hi]; grind

/-! ## 3. The matrices in the code and in the paper -/

/-- `laplacian` on a polar grid builds `GᵀG` with `G = diag(q) D diag(r)`, where `q² = W` on each link. That
is the rescaled operator above. -/
theorem code_matrix (m : Nat) (D : Nat → Nat → R) (q w r : Nat → R)
    (hq : ∀ k, k < m → q k * q k = w k) (i j : Nat) :
    sum m (fun k => q k * D k i * r i * (q k * D k j * r j)) =
      r i * sum m (fun k => D k i * (w k * D k j)) * r j := by
  have : r i * sum m (fun k => D k i * (w k * D k j)) * r j =
      r i * r j * sum m (fun k => D k i * (w k * D k j)) := by grind
  rw [this, mul_sum]
  refine sum_congr fun k hk => ?_
  rw [← hq k hk]; grind

/-- `GᵀG` is symmetric for every matrix `G`. -/
theorem gram_symmetric (m : Nat) (G : Nat → Nat → R) (i j : Nat) :
    sum m (fun k => G k i * G k j) = sum m (fun k => G k j * G k i) :=
  sum_congr fun k _ => by grind

/-- Cartesian coordinates: the stretches `sx`, `sy` have the volume `sx sy` and, along `x`, the weight
`sx sy / sx²`. This is the `sy / sx` of the paper's UPML operator. (`ix = 1/sx`.) -/
theorem cartesian_weight (sx sy ix : R) (h : sx * ix = 1) : sx * sy * (ix * ix) = sy * ix := by grind

/-- Cartesian coordinates, rescaled: along `x` the stretch `sy` cancels, because it does not change there. What
is left is the paper's symmetrized operator `sx^(-1/2) ∂ sx⁻¹ ∂ sx^(-1/2)`. (`ri`, `rj`, `ry` are the inverse
roots of `sx` at the two nodes and of `sy`; `ix` is `1/sx` on the link.) -/
theorem cartesian_rescaled (ri rj ry sy ix : R) (h : ry * ry * sy = 1) :
    ri * ry * (sy * ix) * (rj * ry) = ri * ix * rj := by grind

end Symmetry
