# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

## Before exploring, read these

- **`docs/decisions.md`**: every process and design decision, with its reason. Add new decisions here, not in `docs/adr/`.
- **`CONTEXT.md`** at the repo root, if it exists: the project glossary.

If `CONTEXT.md` doesn't exist, proceed silently. `/domain-modeling` creates it when terms get resolved.

## Use the glossary's vocabulary

Use terms as defined in `CONTEXT.md`. If a concept is missing, note it for `/domain-modeling`.

## Flag decision conflicts

If your output contradicts a logged decision, say so explicitly and name it (e.g. "Contradicts D9").
