# anti-bird-system

Anti-bird system project configured with a lean **Core + Spec Flow** subset of [mattpocock/skills](https://github.com/mattpocock/skills) (pinned in [`skills-lock.json`](skills-lock.json)) to preserve Gemini model efficiency.

## Installed Skills (`.agents/skills/`)

**User-invoked (7):**
- `setup-matt-pocock-skills` — repo config (`docs/agents/` & `AGENTS.md`)
- `grill-with-docs` — requirements interview + lazy `GLOSSARY.md` / ADRs
- `to-spec` — synthesize conversation into a GitHub spec issue
- `to-tickets` — split spec into vertical-slice GitHub issues with blocking edges
- `implement` — build a ticket using `tdd` and close with `code-review`
- `handoff` — compact a long session for a fresh agent window
- `retro` — move recurring mistakes into automated checks/tooling

**Model-invoked (7):**
- `grilling` — interview primitive (used by `grill-with-docs`)
- `domain-modeling` — glossary & ADR discipline (used by `grill-with-docs`)
- `codebase-design` — deep-module vocabulary (referenced by `tdd`)
- `writing-for-agents` — style guide for steering files (required by `retro`)
- `tdd` — red-green-refactor workflow
- `diagnosing-bugs` — disciplined bug diagnosis loop
- `code-review` — two-axis review (Standards vs Spec)

## Agent Configuration

- [`AGENTS.md`](AGENTS.md) — minimal pointers-only entry point (keeps always-on context small)
- [`docs/agents/issue-tracker.md`](docs/agents/issue-tracker.md) — GitHub Issues via `gh` CLI (trimmed of unused `wayfinder` section)
- [`docs/agents/domain.md`](docs/agents/domain.md) — single-context domain docs layout (`GLOSSARY.md` + `docs/adr/`, created lazily)

## Keeping Gemini Efficient

- Keep `AGENTS.md` lean (pointers only — details live under `docs/`).
- Work **1 ticket per fresh session** (`implement`), and use `handoff` before context grows too long.
- Run `retro` periodically to shift repeatable rules into linters/tests instead of prompt text.
