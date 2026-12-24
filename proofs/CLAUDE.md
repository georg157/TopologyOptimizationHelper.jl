# CLAUDE.md — proofs/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

What the optimizer provably does, and why the matrices are symmetric in any coordinates. Read this before changing the stage loop,
the line search, or how a grid's lengths enter `src/waves/pml.jl`.

## Context
- `README.md` states each theorem in words and says which code it is about; `Guarantees.lean` (optimizer) and
  `Symmetry.lean` (matrices) prove it.
- The proofs are about a model of the algorithm. Keeping the model faithful to the code is manual work.

## Rules
- `Symmetry.lean` starts from the discretized operator `V⁻¹ Dᵀ W D`. The step from the equation to that form is argued in
  README.md, so a new coordinate system must be written in that form, with a symmetric `W`. Check with `make proofs`.
- `Guarantees.lean` formalizes the claims in README.md (termination, no revisits, finitely many
  large steps). Core Lean 4 only: no Mathlib, no lakefile. Check with
  `lean proofs/Guarantees.lean`, using the version in `lean-toolchain` (CI runs it).
- If you change the stage loop (`optimize_binary`), the leave rule, or the line-search
  acceptance test (`_wolfe`), check that README.md's theorems and their mapping to the code
  still hold, and update both files together.
- Do not weaken a statement just to make a proof go through. If a guarantee no longer holds,
  say so in README.md.
