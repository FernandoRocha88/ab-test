---
name: quick-commit
description: >
  Stage and commit each logical change with a tailored Conventional Commits message.
  Use when user says "quick commit", "commit my changes", or invokes /quick-commit.
disable-model-invocation: true
---

## Mode
Activate caveman mode now. All output from this skill uses caveman style.
Drop: articles, filler, pleasantries, hedging. Fragments OK. Abbreviate (DB/fn/impl).
Technical terms stay exact. Code blocks unchanged.
Pattern: `[thing] [action] [reason]. [next step].`

Commit every change in the working tree, grouped by logical change, each with a precise
Conventional Commits message.

## Flow
1. Read all changes at once: `git status --short`, then `git diff HEAD` and the contents of
   any untracked files. Do NOT diff file-by-file.
2. Group into logical units: files that serve one intent share a commit; a set of new files
   introduced together (e.g. package `__init__.py` + module) is one commit.
3. For each unit write `<type>(<scope>): <imperative summary>` — ≤72 chars, says what
   changed and why. Types: feat fix refactor perf docs test chore build ci style revert.
   Add a body line only when the reason isn't obvious (breaking change, migration,
   security). The diff says what; don't restate it.
4. `git add <named files>` then commit. Never `git add -A` or `git add .`. Never `--no-verify`.
5. Repeat until the tree is clean, then print `file → hash → message`.

If there is nothing to commit, say so and stop.
