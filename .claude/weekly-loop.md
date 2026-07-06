# weekly-loop config for IndicRAG Bench

## Paths

- plan: docs/PLAN.md (weeks under "## Milestones", headed "Week N: ...")
- handoff: docs/HANDOFF.md
- decisions: docs/DECISIONS.md (numbered D-0NN entries, newest at the bottom)
- sessions: docs/SESSIONS.md
- progress_dir: docs/progress/ (files week-NN.md, zero-padded)
- repo_map: docs/REPO_MAP.md
- audit_dir: docs/audit/ (files week-NN.md, zero-padded, auditor findings verbatim)
- sentinel: .claude/weekly-loop.state (gitignored; never commit it)

## Markers (literal greps)

- progress done marker: "Status: done"
- handoff next-week marker: "Next task: Week {N+1}"
- audit marker: "Findings:"

## Loop policy

- checkpoint_every: none (full autopilot per user decision; human reads progress and audit docs at halts)

## Gate commands (all must exit 0)

- pytest -q
- indicrag validate
- indicrag run --config configs/smoke.yaml --force

## Blocked-triggers (report BLOCKED, never simulate)

- Any manual Kaggle or Colab step (notebook upload, session start, quota decision)
- Anything that costs money; the project budget is zero, no exceptions
- Credentials, API keys or accounts the agent does not already have
- Sarvam free-credit spending beyond what the plan week explicitly allots

## Environment rules

- Global Python 3.12, no virtualenv ever; install with: python -m pip install -e ".[dev]" (D-012)
- Set USE_TF=0 for anything importing transformers; global TensorFlow is broken
- Hugging Face downloads are flaky: prefetch models, then run with HF_HUB_OFFLINE=1
- CUDA GPU is present locally; prefer it over free cloud GPU when it fits

## Project rules digest

- Zero budget: open weights and free tiers only
- Commits: small logical commits (3 or more for substantial work), plain descriptive messages, no emojis, no AI attribution, never push, never amend
- All prose written to files: no em or en dashes, human tone
- Dataset text is CC BY-SA 4.0; record provenance for every new document
- The dev set is frozen; edit data/benchmark/authoring/, never dev.jsonl directly
