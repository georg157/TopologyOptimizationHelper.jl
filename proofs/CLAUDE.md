# CLAUDE.md — proofs/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

What the optimizer provably does. Read this before changing the stage loop or the line search.

## Context
- `README.md` states each theorem in words and says which code it is about; `Guarantees.lean` proves it.
- The proofs are about a model of the algorithm. Keeping the model faithful to the code is manual work.

## Rules
- `Guarantees.lean` formalizes the claims in README.md (termination, no revisits, finitely many
  large steps). Core Lean 4 only: no Mathlib, no lakefile. Check with
  `lean proofs/Guarantees.lean`, using the version in `lean-toolchain` (CI runs it).
- If you change the stage loop (`optimize_binary`), the leave rule, or the line-search
  acceptance test (`_wolfe`), check that README.md's theorems and their mapping to the code
  still hold, and update both files together.
- Do not weaken a statement just to make a proof go through. If a guarantee no longer holds,
  say so in README.md.
