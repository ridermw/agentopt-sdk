---
name: hammer
description: Run isolated 1-tool coding/ops tasks, cross-model benchmarks, task-suite evals, skill distillation/optimization, judge evolution, vision-assisted shell loops, or ACP sessions using the hammer CLI. Use when you want a budgeted headless subagent (hammer -p), skill/prompt evaluation (hammer eval/bench/optimize/distill/envgen/evalopt), multimodal screenshot loops (--view-media), or multi-account Copilot quota/auth control.
---

# Hammer

`hammer` is a minimal 1-tool agent runtime and AgentOpt optimization kernel on the GitHub Copilot SDK (`bash` on POSIX, `powershell` on Windows, editable `transcript.json`, per-turn resource meter, zero ambient discovery).

## When to use hammer vs. working directly

Use `hammer` from OpenCode or Copilot CLI when the task benefits from:
- **Isolated, budgeted headless execution:** `hammer -p` with `--max-turns`, `--max-tokens`, `--model`, `--account`, and `--json` or `--stream-json`.
- **Cross-model benchmarking & evaluation:** `hammer eval`, `hammer bench` (`models x skills` transfer + token efficiency), with automatic `*.meta.json` and `costs.csv` provenance.
- **Skill creation & self-improvement:** `hammer distill` (docs/code -> `SKILL.md`), `hammer optimize` (held-out dev-gated skill evolution), `hammer sleep` / `adopt` (harvest local sessions), `hammer envgen` (probed failure-mode task synthesis), `hammer mine` / `evalopt` (judge evolution).
- **Vision-assisted shell loops:** `hammer --view-media` for driving `emkay` (PiKVM) or `mockui` screenshot/mockup feedback loops.
- **1-tool MCP calls from the shell:** `hammer mcp list|tools|call` (pipes JSON into `jq`/Python without adding MCP schemas to a prompt).
- **ACP v1 server:** `hammer acp` for Zed or remote orchestrators (`flywheel`).

Skip `hammer` for ordinary single-repo edits you can do directly in your active session.

## Core Commands

```bash
# Verify auth, models, shell tool, and quota
hammer check
hammer accounts [--json]
hammer quota [--json] [--account <selector>]

# Headless 1-tool worker (auto permissions by default; --stream-json emits reasoning_delta, tool_start/done, text_delta, meter, result)
hammer -p "<task>" --model <id> --max-turns 20 --max-tokens 200000 --json
hammer -p "<task>" --stream-json

# Interactive REPL (pass --yolo or set HAMMER_PERMISSIONS=auto to auto-approve tools)
hammer --yolo --model claude-opus-5.5

# Vision loop (e.g. with emkay or mockui skill)
hammer --view-media --skill-file path/to/SKILL.md -p "<task>" --max-turns 15 --json

# Eval, benchmark, distill, optimize
hammer eval --suite tasks.jsonl --skills ./skills --workers 2 --out report.json
hammer bench --suite tasks.jsonl --models m1,m2 --skill-file path/to/SKILL.md --out bench.json
hammer distill --from docs/ --name my-skill --goal "<goal>" --out skills/my-skill
hammer optimize --suite tasks.jsonl --skill path/to/SKILL.md --executor auto --optimizer claude-opus-5.5 --out runs/opt
hammer envgen --from-report report.json --out synth.jsonl --count 6
hammer sleep --project . --skill ./skills/local/SKILL.md
hammer adopt

# 1-tool MCP bridge
hammer mcp list --json
hammer mcp tools <server> --json
hammer mcp call <server> <tool> '<json>'
```

## Key Flags & Environment Variables

- `--yolo` / `--permissions auto|interactive|deny` (default: `auto` for `-p`/`acp`/`eval`/`bench`/`optimize`, `interactive` for REPL; override default with `HAMMER_PERMISSIONS=auto`).
- `--copilot-home PATH` or `HAMMER_COPILOT_HOME`: isolate or reuse an authenticated Copilot SDK state directory.
- `--account SELECTOR` or `HAMMER_ACCOUNT`: select Copilot account by `accountId`, unique login, or `host:login`.
- `--shell auto|bash|pwsh|powershell` or `HAMMER_SHELL`: force shell backend.
- `--skills PATH` (repeatable) / `--skill-file FILE`: attach skills to a run.
- `--max-turns N` / `--max-tokens N`: hard per-prompt stopping budgets.
- `--turn-timeout SECONDS` / `HAMMER_TURN_TIMEOUT`: per-prompt timeout (`0` = unlimited for multi-hour jobs; default `3600`).
- `--heartbeat SECONDS` / `HAMMER_HEARTBEAT`: tool progress heartbeat interval across REPL, `-p`, `--stream-json`, and `acp` (`0` = off; default `30`).
- `--max-inline-images N` / `HAMMER_MAX_INLINE_IMAGES`: keep only the newest N screenshots inline in long `--view-media` loops, replacing older image blobs with on-disk file paths.
- `--sandbox off|os` / `HAMMER_SANDBOX`, `--sandbox-no-network`, `--sandbox-allow PATH`: opt-in zero-Docker OS sandbox (macOS Seatbelt / Linux `bwrap`, fail-closed) scoping child writes to `workdir` and blocking reads of `~/.ssh`, `~/.aws`, `~/.azure`, and `~/.hammer/copilot-sdk`.

## Operational Guardrails

- Run `hammer check` once if auth or runtime state is uncertain before starting a paid `bench` or `optimize` sweep.
- Prefer `--json` or `--stream-json` when invoking `hammer -p` from another agent so output and errors (`{"ok": false, ...}`) parse deterministically.
- Set `--max-turns` and `--max-tokens` on autonomous headless subagent calls to bound runaway loops.
- Inspect `*.meta.json` and `costs.csv` written beside `eval`/`bench`/`optimize` outputs when comparing runs.
- Run `hammer <subcommand> --help` for exact flags rather than guessing options.
