# anti-bird-system

Project setup with a lean subset of [mattpocock/skills](https://github.com/mattpocock/skills) (pinned at commit `688f28b1fffc493a91d0d92f4a41ec1a8a853194`), chosen to preserve Gemini model efficiency and context budget.

## Agent skills

### Issue tracker

Issues and specs for this repo live as GitHub issues on `tincubus/anti-bird-system`, managed via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` at the repo root and `docs/adr/` for ADRs, created lazily when resolved). See `docs/agents/domain.md`.

## Recommended workflow (context-efficient)

1. **`grill-with-docs`** — align on requirements and record terms/ADRs before coding.
2. **`to-spec` → `to-tickets`** — turn the conversation into a spec issue and vertical-slice ticket issues with blocking edges.
3. **`implement`** *(1 ticket per fresh session)* — drives `tdd` and closes out with `code-review`.
4. **`diagnosing-bugs`** — structured loop for hard bugs.
5. **`handoff`** — compact a long session before context degrades.
6. **`retro`** — push recurring mistakes into checks/tooling instead of bloating `AGENTS.md`.
