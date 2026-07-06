# weekly-loop skill design

Status: approved with review amendments (gate layer reworked). Skill lives globally at ~/.claude/skills/weekly-loop/; this repo carries only its config at .claude/weekly-loop.md.

## Goal

Run the project plan one week per loop tick, unattended, with the same 9-step session workflow used manually in weeks 1-2. One fresh agent executes each week; the main session only supervises.

## Decisions

- Topology: thin supervisor in the main session, one fresh week-agent per week, fresh read-only auditor inside each week. Supervisor never implements.
- Autonomy: full autopilot. Halt states: PLAN-DONE, GATE-FAIL (after one fix-agent retry), BLOCKED-ON-USER, DIRTY-TREE.
- Scope: generic skill, per-repo config file supplies paths, gate commands, markers, rules digest and blocked-triggers.

## Gate layer (post-review)

All gates are mechanical: shell commands and literal greps, run by the supervisor itself after the agent finishes. Agent self-reports are never trusted.

1. Every gate command in config exits 0 (for this repo: pytest -q, indicrag validate, indicrag run --config configs/smoke.yaml --force).
2. git status --porcelain empty.
3. Diff vs tick-start commit non-empty.
4. docs/progress/week-NN.md exists and contains the done marker.
5. HANDOFF contains the literal next-week marker (grep, not judgment).
6. Changed files overlap the scope files the agent declared in its report.
7. Audit findings file (docs/audit/week-NN.md) exists and contains the "Findings:" marker. This gates audit occurrence, not just delivery; the limit is stated honestly: it proves an audit artifact exists, and fabricating one without running the auditor falls under the never-fake rule. Accepted residuals, both reviewer-flagged: the fix-agent's diff is re-gated mechanically but not re-audited (smallest diffs of the cycle, audit cost not justified), and full autopilot skips the between-week human read unless checkpoint_every is set in config (IndicRAG runs checkpoint_every: none by user decision).

Dropped from the earlier draft: the 3+ commit count gate (rewards padding; commit conventions stay as executor guidance). Honest limit, stated in the skill: gates prove integrity and regression, not approach correctness. The audit is a consistency check, not a correctness oracle; human correctness review happens by reading progress docs between weeks.

## Crash recovery

Gitignored sentinel file (.claude/weekly-loop.state) written at tick start with week number and tick-start commit, cleared only after gates pass. Pre-flight finding a sentinel means the previous tick died mid-week: spawn a recovery agent that continues week N from partial commits instead of respawning fresh. Gitignored files do not show in git status --porcelain, so the sentinel cannot trip the clean-tree gate.

## Executor hard rules (from review)

- Never fake a blocked step. Manual runs, paid decisions, credentials: hard stop, report BLOCKED with unblock steps. Fabricating or estimating an output a blocked step would have produced is the worst failure mode of autopilot.
- Parallel subagents may write to the repo only in isolated worktrees. Parallel without isolation is allowed only for read-only or disjoint-output-outside-repo work. Default sequential when in doubt.
- Inner fix loop capped at 3 attempts per failing test or gate, then step back and diagnose root cause; still failing at week end means an honest FAILED report, not thrash.
- Temp weekly tests: promote the ones that generalize into the global suite, delete only scaffolding.
- Fix-agent receives the gate output and the dead or failed week-agent's final report, not gate output alone.
- Audit prompt delivery is structural, not best-effort: the supervisor pastes the full audit prompt into the week-agent prompt as a required placeholder, exactly like the config. The week-agent never reads skill files, so step 6 cannot silently degrade when a subagent lacks skill-directory access (post-ship audit finding, fixed same day).

## Testing

Failure catalog sourced from the design review (11 points) and observed weeks 1-2 behavior rather than fresh baseline runs; a full RED baseline for a multi-hour orchestration loop is not affordable. Wording micro-tests with fresh subagents cover the two highest-risk rules (fake-a-blocked-step, parallel same-tree writes) before deployment. The real acceptance test is a supervised one-shot run of week 3 before handing the skill to /loop.
