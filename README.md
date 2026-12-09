# agentopt-sdk

[![CI](https://github.com/ridermw/agentopt-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/ridermw/agentopt-sdk/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Platforms](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](#windows-and-powershell)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A minimal, single-tool coding agent harness and full [AgentOpt](https://microsoft.github.io/SkillOpt/agentopt/) optimization runtime built natively on the official **GitHub Copilot SDK** (`microsoft-copilot-sdk` 2.0+).

> **Core idea:** Give frontier models a minimal runtime (~200-word prompt, one shell tool, model-owned editable context, and a per-turn resource meter) and move domain knowledge, evaluation, and self-improvement out of the prompt into an evidence-gated outer loop.

---

## Architecture

Everything the model sees during a task stays minimal inside the **inner loop**. Distillation, evaluation, preference mining, task generation, and skill optimization run strictly in the **outer loop**.

```text
  [ Resource2Skill / Skill Store ] ──(Copilot SDK SkillProvider)──┐
     agentopt distill                                              ▼
                 ▲                                    [ Minimal 1-Tool Harness ]
         (gated SKILL.md)                              - ~200-word prompt (mode="replace")
                 │                                     - 1 shell tool (bash / powershell)
       [ SkillOpt Optimizer ]                          - editable transcript.json + meter
     agentopt optimize / sleep                         - policy-compliant Copilot SDK loop
                 ▲                                                 │
         (scores + failure map)                       (structured JSONL trajectories)
                 │                                                 ▼
                 ├──────── [ EvalOpt & Verifiers ] ◀── [ Trajectory & Eval Store ]
                 │          agentopt eval / mine / evalopt         │
                 └──────── [ EnvOpt-lite & SkillLens ] ◀───────────┘
                            agentopt envgen / bench
```

### Coverage of the AgentOpt Series

| AgentOpt Paper | Role | Subcommands in `agentopt-sdk` |
|---|---|---|
| **Freehand** | Minimal 1-tool harness with editable context and meter | `agentopt`, `agentopt -p`, `agentopt -c`, `agentopt check` |
| **Resource2Skill** | Distill docs/code into reusable skills + MCP tooling | `agentopt distill`, `agentopt mcp`, `--skills`, `--mcp-config` |
| **SkillOpt** | Text-space skill optimization with held-out validation gates | `agentopt optimize`, `agentopt sleep`, `agentopt adopt` |
| **SkillLens** | Cross-model transfer matrix + negative-transfer detection | `agentopt bench` (plus the 3-part SkillLens rubric in `optimize`/`distill`) |
| **EvalOpt** | Disagreement preference mining + depth-first judge evolution | `agentopt mine select`, `agentopt mine ingest`, `agentopt evalopt` |
| **EnvOpt** | Failure behavior maps + probed synthetic tasks/verifiers | `agentopt envgen` |

---

## Requirements

- **Python 3.11+**
- **OS:** Linux, macOS, or native Windows (PowerShell; no WSL required)
- **GitHub Copilot subscription:** works with individual and enterprise-managed Copilot accounts (runs inside `CopilotClient(mode="empty")` with `fetch_managed_settings=True` and a policy-compliant `permissions.on_request` handler)

---

## Installation

Install from a local checkout with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ridermw/agentopt-sdk.git
cd agentopt-sdk
uv tool install --python 3.12 .
```

Or set up a development environment:

```bash
uv sync --extra dev
uv run python -m copilot download-runtime --in-process
```

First use automatically downloads the pinned standalone Copilot SDK native runtime (`copilot-runtime` + in-process `runtime.node`).

---

## Quick Start

```bash
# 1. Authenticate via device-code OAuth and verify end-to-end connectivity
agentopt login
agentopt models
agentopt check

# 2. Run an interactive session or a headless single-task run
agentopt
agentopt -p "inspect this repo and summarize the test suite"
agentopt -c                                      # resume last session in cwd
```

For GitHub Enterprise or EMU, use `agentopt login --host example.ghe.com`. Login checks
`--host`, `AGENTOPT_GITHUB_HOST`, then `GH_HOST`, and defaults to `https://github.com`.

Run `agentopt accounts` to see the SDK's account IDs, hosts and logins (`--json` for scripts).
`agentopt accounts use <selector>` selects an account in a short-lived SDK session. Use an exact account ID,
unique login, or `host:login`. To select the account for each new session, pass `--account SELECTOR`
or set `AGENTOPT_ACCOUNT`. The flag also works on `check`, `quota`, `models`, `eval`, and `logout`.
For example, `agentopt quota --account example.ghe.com:example` checks only that account's quota.

### CLI Overview

| Command | Purpose |
|---|---|
| `agentopt` | Start an interactive REPL in the current directory |
| `agentopt -p "<task>"` | Run one task headlessly (activity on stderr, final reply on stdout; `--json` or `--stream-json` for structured output) |
| `agentopt login` / `logout` | Sign in or out using the isolated Copilot SDK runtime |
| `agentopt quota [--json] [--copilot-home PATH]` | Show remaining quota, usage, entitlement, and reset dates |
| `agentopt models` / `check` | List available Copilot models / run a live auth, shell, and meter check |
| `agentopt mcp list\|tools\|call` | Call configured stdio or HTTP MCP servers from the shell (1-tool mode) |
| `agentopt distill` | Distill local docs or source files into a `SKILL.md` under the SkillLens rubric |
| `agentopt eval` | Execute a JSONL/JSON task suite with deterministic verifiers and/or an `EvaluatorSpec` judge |
| `agentopt bench` | Run a `models x skills` transfer and token-efficiency matrix against a bare 1-tool baseline |
| `agentopt mine select\|ingest` | Select high-disagreement candidate pairs for blinded rating and adjudicate answers into `pairs.jsonl` |
| `agentopt evalopt` | Evolve a structured `EvaluatorSpec` (`final.json`) from pairwise human preferences |
| `agentopt optimize` | Run closed-loop SkillOpt optimization with bounded edits, rejected-edit buffer, and held-out dev gate |
| `agentopt envgen` | Cluster failures into `behavior_map.json` and synthesize probed tasks with verifiers |
| `agentopt sleep` / `adopt` | Harvest local sessions (with secret redaction), stage a skill proposal, and apply it with `.bak` backup |

---

## The Minimal 1-Tool Harness

By default, every session sends the model:

1. **A ~200-word descriptive prompt (`src/agentopt/prompt.md`):** describes only the loop, the single shell tool, `transcript.json`, and the meter. Ambient Copilot SDK discovery, repository hooks, memory, skills, and automatic compaction are disabled by default.
2. **One shell tool (`src/agentopt/bash.py`):**
   - Takes `command`, `description`, optional `timeout_s` (kills the full process tree on timeout), and optional `background_after_s`.
   - When `background_after_s` is set and the command outlives the cutoff, the process stays running in the background streaming to `log/outputs/tNNN_cK.log` and returns `[running in background pid=<pid> after <N>s; log=<path>]`.
   - Oversized outputs are middle-truncated with `skip_large_output_processing=True`, spilling full logs to `log/outputs/`.
3. **Hybrid SDK loop + model-editable `transcript.json` (`src/agentopt/harness.py`, `src/agentopt/transcript.py`):**
   - Normal turns stay inside a single continuous Copilot SDK session for high prompt-cache hit rates.
   - When the model edits `transcript.json` on disk (to prune stale output or attach an inline image), the harness adopts the edit into a fresh SDK session via `session.rpc.history.import_conversation` and rolls back to `.state/transcript.last_good.json` if validation fails.
4. **Per-turn meter (`src/agentopt/meter.py`):** appends turn count, context size, cumulative input/output/cached tokens, elapsed time, and transcript size (for example `transcript 6 items (4.2 KB)`) after each tool call, so long sessions can see when to prune `transcript.json`.
5. **Structured trajectories (`src/agentopt/trajectory.py`):** writes `log/journal.jsonl` per session under `$AGENTOPT_HOME/sessions/`.

### Windows and PowerShell

`agentopt` runs natively on Windows without WSL:
- On Windows, the single tool is named `powershell` (`available_tools=["custom:powershell"]`) and invokes `pwsh` if installed (falling back to `powershell.exe`) with `-NoLogo -NoProfile -NonInteractive -Command`, UTF-8 output encoding, and `$LASTEXITCODE` propagation.
- Timeouts terminate the entire process tree via `taskkill /T /F`, `background_after_s` detaches cleanly, `transcript.json` tolerates UTF-8 BOMs, and REPL Ctrl+C falls back cleanly from `loop.add_signal_handler`.
- Override shell selection anywhere with `--shell auto|bash|pwsh|powershell` or `AGENTOPT_SHELL`. Task suite shell verifiers support an optional `"command_powershell"` alongside `"command"` (see `examples/tasks.jsonl`).

### Optional Image Viewer (`--view-media`)

Default sessions expose only one tool (`bash` or `powershell`). Pass `--view-media` on `agentopt` or `agentopt eval` to add a compact `view_media(path, description?)` tool that validates PNG, JPEG, GIF, and WebP magic bytes (up to 4 MiB) and returns a native Copilot SDK `ToolBinaryResult`.

### Headless Workers (`--max-turns`, `--max-tokens`, `--stream-json`)

`agentopt -p` is designed to run as a scripted worker without adding any model-facing tools:

```bash
# Cap a run at 20 model turns or 200k tokens, whichever comes first (also accepted by `agentopt eval`)
agentopt -p "Fix the failing test" --max-turns 20 --max-tokens 200000 --json

# Stream newline-delimited JSON events as they happen
agentopt -p "Summarize the repo" --stream-json
```

- `--max-turns N` / `--max-tokens N` are per-prompt budgets. When one is reached the harness aborts the SDK session, answers any pending tool call with a "not run" result, records a `budget_exceeded` entry in `errors` and `log/journal.jsonl`, and returns cleanly.
- `--json` prints one object with `ok`, `reply`, `meter`, `session_dir`, `errors`, and `budget_exceeded`. If the run fails or is interrupted, it still prints valid JSON (`{"ok": false, "error": ..., "session_dir": ...}`) and exits non-zero.
- `--stream-json` emits one JSON object per line with a `type` of `text_delta`, `tool_start`, `tool_done`, `meter`, `transcript_edit`, or `error`, and always ends with a `result` event carrying `ok`, `reply`, `meter`, `session_dir`, and `errors`.
- Each session holds an advisory lock (`.state/session.lock`), so a second process that resumes the same session fails fast instead of corrupting it. State directories are created with `0700` permissions on POSIX, and model output is stripped of terminal escape sequences (except colors) before it is printed.

---

## Editor & Orchestrator Integration (`agentopt acp`)

`agentopt acp` serves Agent Client Protocol v1 over stdio. For example, add this custom agent to your Zed settings with `agentopt` on the editor's PATH:

```json
{
  "agent_servers": {
    "AgentOpt": { "type": "custom", "command": "agentopt", "args": ["acp"] }
  }
}
```

Clients can create or load sessions, stream replies and tool progress, and cancel a turn. ACP is an outer transport: the model still gets exactly one shell tool. Client-supplied MCP servers stay behind `agentopt mcp`, and `--skills` and `--skill-file` supply prompt text rather than tools. Use trusted clients and workspaces: shell commands run with automatic permission approval.

## Interactive REPL

Run `agentopt` with no arguments to start an interactive session in the current directory. Press **Ctrl+C** mid-turn to abort the active SDK turn, kill any running shell process tree, and return to the `>` prompt; press **Ctrl+D** or `/exit` to quit.

| Command | Action |
|---|---|
| `/account [selector]` | Pick an account by number or switch directly, keeping the transcript |
| `/model` | Open a numbered interactive model picker (current model marked `*`, `[reasoning_effort]` shown where supported) |
| `/model <id>` | Switch model directly |
| `/effort <low\|medium\|high\|off>` | Change reasoning effort while preserving conversation history |
| `/skills` | List skills attached via `--skills` or `--skill-file` |
| `/sessions` | List recent sessions for this directory (resume later with `agentopt --resume <id>`) |
| `/clear` | Start a new empty session |
| `/status`, `/transcript`, `/help`, `/exit` | Print meter/session info, show `transcript.json` path, show help, quit |

---

## MCP Servers: 1-Tool Shell Bridge vs. `--mcp-native`

Server configs are discovered from `--mcp-config PATH`, then `$AGENTOPT_MCP_CONFIG`, then `~/.agentopt/mcp.json` (accepting `{"mcpServers": {...}}` or a plain `{name: config}` mapping):

```json
{
  "mcpServers": {
    "docs":   { "command": "my-docs-mcp", "args": ["--stdio"] },
    "search": { "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer TOKEN" } }
  }
}
```

- **Default (`cli` mode, 1-tool Freehand design):** The model keeps **only one shell tool** (`custom:bash` or `custom:powershell`). No MCP tool schemas are injected into the model's tool catalog. The prompt adds one line listing available server names, and the model invokes MCP servers from the shell and pipes JSON through `jq` or Python in the same turn:
  ```bash
  agentopt mcp list [--json]
  agentopt mcp tools docs [--json] [--timeout 30]
  agentopt mcp call docs search '{"query": "retry"}' [--raw]
  agentopt mcp call docs search --args-file args.json   # or '-' to read JSON from stdin
  ```
  The built-in JSON-RPC 2.0 client (`src/agentopt/mcp_bridge.py`) supports stdio (newline and `Content-Length` framing, diagnostic stdout filtering) and Streamable HTTP/SSE (`Mcp-Session-Id` propagation).
- **Native SDK pass-through (`--mcp-native`):** Pass `--mcp-native` to `agentopt` or `agentopt eval` to forward servers directly to Copilot SDK `create_session(mcp={"servers": ...})` with `mcp:*` in `available_tools`.

---

## AgentOpt Workflows

### Distill Skills (`agentopt distill`)

Turn local docs, runbooks, or source directories into a portable `SKILL.md` with YAML frontmatter under the SkillLens rubric (failure mechanisms, actionable specificity, high-risk action blacklist):

```bash
agentopt distill --from README.md --from docs/ --name release-runbook \
  --goal "cut and verify a release" --out skills/release-runbook --model auto
```

### Evaluate Suites (`agentopt eval`) and Benchmark Transfer (`agentopt bench`)

Run task suites with deterministic verifiers (`exact`, `contains`, `regex`, `shell`, `tool_called`, `skill_used`, `composite`) and/or a structured `EvaluatorSpec` judge. Both `eval`, `optimize`, and `bench` support `--workers N` (bounded concurrency in isolated temp directories) and `--rollouts-k K` (averaged multi-sample rollouts).

```bash
agentopt eval --suite examples/tasks.jsonl --skills examples/skills --workers 2 --out report.json

agentopt bench --suite examples/tasks.jsonl \
  --models claude-opus-5.5,gpt-6.2-astra,gemini-4-carbon \
  --skill-file examples/skills/concise-coder/SKILL.md \
  --split dev --workers 2 --out bench.json
```

`agentopt bench` prints two tables:
1. **Skill transfer matrix:** mean hard score, delta vs. bare 1-tool baseline (flagging negative transfer when `delta_hard < 0`), per-model Target Evolvability, and per-skill Efficacy.
2. **Token efficiency:** `avg_tokens_per_task`, `token_ratio_vs_baseline`, `cache_hit_pct`, and `avg_turns_per_task`.

### Preference Mining (`agentopt mine`) and Judge Evolution (`agentopt evalopt`)

Select high-disagreement pairs (+ anchor pairs) from a candidate pool for blinded human annotation, adjudicate answers into `pairs.jsonl`, and evolve a reusable `EvaluatorSpec`:

```bash
agentopt mine select --pool pool.json --out runs/mine --max-pairs 20 --anchor-ratio 0.2
agentopt mine ingest --mining-dir runs/mine --answers answers.jsonl --out pairs.jsonl
agentopt evalopt --seed examples/seed_evaluator.json --pairs pairs.jsonl --out runs/evalopt --steps 4
```

### Closed-Loop Skill Optimization (`agentopt optimize`, `sleep`, `adopt`) and Task Generation (`agentopt envgen`)

```bash
# Synthesize and probe new benchmark tasks from prior failures
agentopt envgen --from-report report.json --out runs/envgen/tasks.jsonl --count 6

# Optimize a SKILL.md with separate executor/optimizer models and a held-out dev gate
agentopt optimize --suite examples/tasks.jsonl \
  --skill examples/skills/concise-coder/SKILL.md \
  --executor auto --optimizer claude-opus-5.5 \
  --epochs 3 --edit-budget 4 --no-regression --out runs/opt

# Harvest recent local sessions (secret-redacted), stage a proposal, and adopt with backup
agentopt sleep --project . --skill ./skills/local/SKILL.md
agentopt adopt
```

---

## Starter Kit (`examples/`)

| File | Description |
|---|---|
| `examples/tasks.jsonl` | 4 train/dev/test tasks with cross-platform (`command` + `command_powershell`) verifiers |
| `examples/seed_evaluator.json` | Sample `EvaluatorSpec` for `agentopt eval --judge` and `agentopt evalopt --seed` |
| `examples/pairs.jsonl` | 8 pairwise human preferences across distinct inputs for `agentopt evalopt` |
| `examples/skills/concise-coder/SKILL.md` | Sample skill for `--skills`, `--skill-file`, `bench`, and `optimize` |

---

## Environment Variables

| Variable | Description |
|---|---|
| `AGENTOPT_HOME` | Root directory for sessions, staged proposals, and default state (default: `~/.agentopt`) |
| `AGENTOPT_COPILOT_HOME` | Override the isolated Copilot SDK state directory (default: `$AGENTOPT_HOME/copilot-sdk`) |
| `AGENTOPT_MODEL` | Default Copilot model ID (default: `auto`) |
| `AGENTOPT_SHELL` | Default shell override: `auto`, `bash`, `pwsh`, or `powershell` (default: `auto`) |
| `AGENTOPT_MCP_CONFIG` | Path to MCP server configuration JSON (fallback: `~/.agentopt/mcp.json`) |

---

## Development

```bash
uv run pytest -v
uv run ruff check src tests
```

All unit tests run fully offline with simulated Copilot SDK clients and local loopback stdio/HTTP mock servers. GitHub Actions CI (`.github/workflows/ci.yml`) runs the full suite on both `ubuntu-latest` and `windows-latest` across Python 3.11 and 3.12 on every push and pull request.

---

## Credits & Citations

This project is an independent implementation built on the [GitHub Copilot SDK](https://github.com/github/copilot-sdk) and inspired by Microsoft Research's open-source [AgentOpt](https://microsoft.github.io/SkillOpt/agentopt/) series (MIT-licensed). The minimal runtime prompt in `src/agentopt/prompt.md` and the single-tool / editable-transcript / meter harness design are adapted from [Freehand](https://github.com/microsoft/FreeHand). This repository is not affiliated with or sponsored by Microsoft.

If you build on the underlying AgentOpt research, please cite the original papers:

```bibtex
@article{zeng2026freehand,
  title   = {Freehand: The Bitter Lesson Comes to Agent Harnesses},
  author  = {Zeng, Zezi and Zhao, Yuke and Tian, Muzhao and Yang, Yifan and Dai, Qi and Liu, Bei and Qiu, Kai
             and Zhao, Xinyi and Tian, Yurun and Li, Ji and Zhuang, Bohan and Zhu, Jihua and Luo, Chong},
  journal = {arXiv preprint arXiv:2612.02442},
  year    = {2026}
}

@article{yang2026skillopt,
  title   = {SkillOpt: Executive Strategy for Self-Evolving Agent Skills},
  author  = {Yang, Yifan and Gong, Ziyang and Huang, Weiquan and Yang, Qihao and Zhou, Ziwei and Huang, Zisu
             and Li, Yan and Gao, Xuemei and Dai, Qi and Liu, Bei and others},
  journal = {arXiv preprint arXiv:2605.23904},
  year    = {2026}
}

@article{huang2026skilllens,
  title         = {From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills},
  author        = {Zisu Huang and Jingwen Xu and Yifan Yang and Ziyang Gong and Qihao Yang and Muzhao Tian
                   and Xiaohua Wang and Changze Lv and Xuemei Gao and Qi Dai and Bei Liu and Kai Qiu
                   and Xue Yang and Dongdong Chen and Xiaoqing Zheng and Chong Luo},
  year          = {2026},
  eprint        = {2605.23899},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2605.23899}
}

@misc{fan2026resource2skill,
  title         = {{RESOURCE2SKILL}: Distilling Executable Agent Skills from Human-Created Multimodal Resources},
  author        = {Yijia Fan and Zonglin Di and Zimo Wen and Yifan Yang and Mingxi Cheng and Qi Dai and Bei Liu
                   and Kai Qiu and Yue Dong and Ji Li and Chong Luo},
  year          = {2026},
  eprint        = {2606.29538},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2606.29538}
}

@article{tian2026evalopt,
  title   = {EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback},
  author  = {Tian, Muzhao and Cheng, Anzhe and Zeng, Zezi and Yang, Yifan and Li, Yan and Gao, Xin
             and Huang, Zisu and Xu, Jingwen and Cheng, Mingxi and Liu, Bei and Qiu, Kai and Dai, Qi
             and Chen, Dong and Dong, Yue and Zheng, Xiaoqing and Luo, Chong},
  journal = {arXiv preprint arXiv:2612.02431},
  year    = {2026}
}

@article{huang2026envopt,
  title   = {EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training},
  author  = {Huang, Zisu and Zhang, Zicong and Xu, Jingwen and Wang, Rui and Yang, Yifan and Tian, Muzhao
             and Gao, Xuemei and Dai, Qi and Liu, Bei and Qiu, Kai and Chen, Dong and Zheng, Xiaoqing and Luo, Chong},
  journal = {arXiv preprint arXiv:2611.41901},
  year    = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
