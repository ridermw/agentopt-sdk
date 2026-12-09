# agentopt-sdk

A minimal, Freehand-style agent harness and AgentOpt runtime built natively on the official **GitHub Copilot SDK** (`microsoft-copilot-sdk` 2.0+).

## Motivation

Inspired by the [AgentOpt](https://microsoft.github.io/SkillOpt/agentopt/) research series (Freehand, SkillOpt, SkillLens, Resource2Skill, EvalOpt, EnvOpt):

- **Minimal harness (Freehand):** Give a frontier model a ~200-word descriptive prompt, one `bash` tool with model-chosen timeouts, an editable `transcript.json` for context self-management, and a per-turn resource meter.
- **Native Copilot SDK execution:** Unlike external single-turn shims, `agentopt-sdk` runs `bash` as a registered Copilot SDK tool handler inside `CopilotClient(mode="empty")` with `fetch_managed_settings=True` and a policy-compliant `permissions.on_request` callback. That lets it work cleanly on both individual and enterprise-managed Copilot accounts.
- **Built for the full AgentOpt loop:**
  - **Phase 1 (implemented):** Freehand-on-Copilot-SDK core CLI, editable `transcript.json` with on-edit session sync, per-turn meter, policy-compliant permissions, and structured JSONL trajectories.
  - **Phase 2 (implemented):** Pluggable Copilot SDK `SkillProvider` (`--skills`, `--skill-file`), deterministic verifiers + EvalOpt-style structured rubric judges (`agentopt eval`), and depth-first preference-driven evaluator evolution (`agentopt evalopt`).
  - **Phase 3 (implemented):** Closed-loop SkillOpt text-space skill optimizer (`agentopt optimize`) with the SkillLens meta-skill rubric, bounded edits, rejected-edit buffer, held-out validation gate, slow updates, plus local session harvesting and staged skill adoption (`agentopt sleep` / `agentopt adopt`).
  - **Resource2Skill-style distillation:** `agentopt distill` turns local docs and source files into a SKILL.md under the SkillLens rubric, and configured MCP servers are reachable from the single shell tool via the `agentopt mcp` bridge (or natively with `--mcp-native`).
  - **EnvOpt-lite (`agentopt envgen`):** builds a failure behavior map from eval reports or local sessions and synthesizes probed tasks with deterministic verifiers.
  - **SkillLens transfer (`agentopt bench`):** a models x skills matrix with deltas vs. a no-skill baseline, negative-transfer flags, Target Evolvability, and skill Efficacy.
  - **EvalOpt mining (`agentopt mine`):** selects high-disagreement candidate pairs for blinded human rating and turns answers into `evalopt` preference pairs.

## Requirements

- Python 3.11+
- Linux, macOS, or native Windows (PowerShell; no WSL required)
- GitHub Copilot subscription (authenticated via `agentopt login` or a supported GitHub Copilot token)

### Windows and PowerShell

`agentopt` runs natively on Windows. The agent still gets exactly one shell tool, but on Windows it is named `powershell` (session allowlist `custom:powershell`) and runs `pwsh` if installed, otherwise Windows PowerShell, as `-NoLogo -NoProfile -NonInteractive -Command`. Timeouts kill the whole process tree (`taskkill /T /F`), `background_after_s` works the same way, and Ctrl+C in the REPL interrupts the turn. On Linux and macOS nothing changes: the tool is `bash` (`bash -lc`).

Pick the shell explicitly with `--shell auto|bash|pwsh|powershell` on `agentopt`, `agentopt eval`, `agentopt bench`, and `agentopt optimize`, or set `AGENTOPT_SHELL` (default `auto`). Shell verifiers in task suites run through the same shell; add an optional `"command_powershell"` next to `"command"` (or pin `"shell": "bash"`) so one suite works on every OS, as `examples/tasks.jsonl` does.

## Install

```bash
uv sync --extra dev
uv run python -m copilot download-runtime --in-process
```

Or install globally as a `uv` tool:

```bash
uv tool install --python 3.12 .
```

## Quick Start

```bash
agentopt login                        # device-code sign-in via the official Copilot SDK runtime
agentopt models                       # list available Copilot models
agentopt check                        # live end-to-end check (models, shell tool, meter)
agentopt                              # interactive session in current directory
agentopt -p "inspect this repo"       # headless single-task run
agentopt -p "review" --skills ./skills  # attach skills via Copilot SDK SkillProvider
agentopt -c                           # resume the most recent session for this directory
agentopt eval --suite tasks.jsonl --skills ./skills --out report.json
agentopt evalopt --seed seed.json --pairs pairs.jsonl --out runs/evalopt
agentopt optimize --suite tasks.jsonl --out runs/opt --executor auto --optimizer auto
agentopt sleep --project . --skill ./skills/local/SKILL.md
agentopt adopt
agentopt distill --from ./docs --from ./src --name my-project --out ./skills/my-project
agentopt envgen --from-report report.json --out runs/envgen/tasks.jsonl --count 6
agentopt bench --suite tasks.jsonl --models gpt-5,claude-sonnet-4.5 --skill-file skills/a/SKILL.md --out bench.json
agentopt mine select --pool pool.json --out runs/mine --max-pairs 20
agentopt mine ingest --mining-dir runs/mine --answers answers.jsonl --out pairs.jsonl
```

### Interactive REPL

Run `agentopt` with no arguments to start a session in the current directory. Slash commands:

| Command | Description |
|---|---|
| `/model` | List available models (numbered, current marked with `*`, `[reasoning_effort]` shown where supported) and pick one by number or ID |
| `/model <id>` | Switch model directly |
| `/effort <low\|medium\|high\|off>` | Change reasoning effort; the SDK session is recreated and the conversation is kept |
| `/skills` | List loaded skills (`--skills`) and any pinned `--skill-file` |
| `/sessions` | List recent sessions for this directory (resume with `agentopt --resume <id>`) |
| `/clear` | Start a new, empty session |
| `/status`, `/transcript`, `/help`, `/exit` | Meter and session info, transcript path, help, quit |

Press **Ctrl+C** during a turn to interrupt it: the harness aborts the SDK turn, kills any running shell process tree, records the interrupt in `transcript.json`, and returns to the `>` prompt. Press **Ctrl+D** (or `/exit`) to quit.

### Distill Skills from Resources

`agentopt distill` reads local markdown, text, and source files or directories (skipping `.git`, `.venv`, `__pycache__`, `node_modules`, and binary files, bounded by `--max-chars` and `--max-file-chars`) and asks a Copilot model to write a single SKILL.md following the SkillLens rubric: concrete failure mechanisms, actionable specificity, and a high-risk action blacklist. The output always has valid YAML frontmatter (`name`, `description`). `--out` may be a `.md` file or a directory (SKILL.md is written inside it); pass `--force` to overwrite.

```bash
agentopt distill --from README.md --from docs/ --name release-runbook \
  --goal "cut and verify a release" --out skills/release-runbook --model auto
```

### Parallel and Repeated Rollouts

`agentopt eval`, `agentopt optimize`, and `agentopt bench` accept `--workers N` (bounded concurrency, each rollout in its own temp directory) and `--rollouts-k K` (run every task K times and average hard/soft scores; a task counts as passed only if every rollout passes). Defaults of `--workers 1 --rollouts-k 1` keep the original sequential behavior (`bench` defaults to `--workers 2`).

### MCP Servers

MCP servers are read from `--mcp-config PATH`, else `$AGENTOPT_MCP_CONFIG`, else `~/.agentopt/mcp.json` when it exists. The file may be `{"mcpServers": {...}}` or a direct `{name: config}` mapping: stdio servers use `command`/`args`/`env`/`cwd`, Streamable HTTP servers use `url`/`headers`. An optional `tools` list restricts which tools a server exposes.

```json
{"mcpServers": {
  "docs": {"command": "my-docs-mcp", "args": ["--stdio"]},
  "search": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer TOKEN"}}
}}
```

**Default: 1-tool shell bridge.** The session keeps exactly one tool (`custom:bash` or `custom:powershell`). The system prompt gains one line naming the servers, and the shell gets `AGENTOPT_MCP_CONFIG` pointing at the same config, so the model calls MCP tools from the shell and can pipe results into `jq` or Python in the same turn:

```bash
agentopt mcp list [--json]                                   # server names and transport (stdio/http)
agentopt mcp tools docs [--json] [--timeout 30]              # tool names, descriptions, parameter summaries
agentopt mcp call docs search '{"query": "retry"}' [--raw]   # clean text output (--raw: full JSON result)
agentopt mcp call docs search --args-file args.json          # or pass '-' to read the JSON from stdin
```

The bridge speaks MCP JSON-RPC 2.0 itself (Python stdlib plus httpx, no extra dependencies): stdio servers get the `initialize` / `notifications/initialized` handshake with newline or `Content-Length` framing (stray non-JSON stdout lines are ignored), and HTTP servers accept `application/json` or `text/event-stream` replies with `Mcp-Session-Id` forwarding. `call` exits 1 when the tool reports `isError`. It also runs as `python -m agentopt.mcp_bridge`.

**`--mcp-native`.** Pass `--mcp-native` to `agentopt` or `agentopt eval` to instead forward servers to the Copilot SDK as `create_session(mcp={"servers": ...})` and add `mcp:*` to the tool allowlist, exposing every MCP tool as a native tool.

### EnvOpt-lite Task Generation

`agentopt envgen` reads failures from an eval report (`--from-report report.json`, optionally `--suite` to attach tags) or harvested local sessions (`--from-sessions [--project PATH]`), clusters them into failure modes in `behavior_map.json`, and asks a model for `--count` targeted tasks with `setup_cmd`, a deterministic verifier (`shell`, `contains`, `regex`), and an optional `reference_solution_cmd`. Every task is probed in a fresh temp directory: setup must exit 0, the verifier must fail before any solution runs, and the reference solution (if any) must make it pass. Rejected tasks and reasons are recorded in `behavior_map.json`; accepted tasks go to `--out` (use `--append` to add to an existing suite without duplicate IDs).

### Skill Transfer Bench

`agentopt bench --suite tasks.jsonl --models M1,M2 [--skill-file SKILL.md ...] [--skills DIR ...] [--split dev]` evaluates a no-skill baseline plus each skill variant on every model and prints a matrix of mean hard scores with the delta vs. baseline. Cells with `delta_hard < 0` are flagged as negative transfer. The last column is each model's Target Evolvability (mean delta over skills) and the bottom row is each skill's Efficacy (mean delta over models). Full per-cell reports are written to `--out`.

A second table, `Token efficiency: tokens/task, vs baseline, cache %, turns/task`, follows the matrix. Each cell reports `avg_tokens_per_task` (input + output tokens per task run; each of the K rollouts counts as one run), `token_ratio_vs_baseline` (cell average divided by the same model's baseline average, `null` when the baseline used no tokens), `cache_hit_pct` (cache-read tokens as a share of input tokens), and `avg_turns_per_task`. The same fields appear on every cell in `bench.json`, and `agentopt eval --out` reports now include `cache_read_tokens` and `total_turns`.

### Preference Mining

`agentopt mine select --pool pool.json --out runs/mine` scores each candidate in a pool (`[{input_id, task, candidates: [{id, content}]}]`) with deterministic length, structure, and code-density signals plus any `--judge spec.json` evaluators, then picks the `--max-pairs` pairs whose signals disagree most, reserving `--anchor-ratio` for high-agreement anchor pairs that check rater quality. It writes `questions.jsonl` (blinded, A/B order randomized by `--seed`) for raters and a private `blind_key.json`. After rating, `agentopt mine ingest --mining-dir runs/mine --answers answers.jsonl --out pairs.jsonl` reads `{question_id, rater, answer: "A"|"B"|"tie"}` records, takes the majority winner with `human_share`, drops ties, reports anchor agreement per rater, and writes pairs ready for `agentopt evalopt --pairs`.

### Examples Starter Kit

The `examples/` directory contains small, ready-to-run inputs:

| File | Use with |
|---|---|
| `examples/tasks.jsonl` | 4 train/dev/test tasks with deterministic verifiers: `agentopt eval --suite examples/tasks.jsonl` or `agentopt optimize --suite examples/tasks.jsonl --out runs/opt` |
| `examples/seed_evaluator.json` | A valid `EvaluatorSpec`: `agentopt eval --suite examples/tasks.jsonl --judge examples/seed_evaluator.json` |
| `examples/pairs.jsonl` | 8 preference pairs across distinct inputs: `agentopt evalopt --seed examples/seed_evaluator.json --pairs examples/pairs.jsonl --out runs/evalopt` |
| `examples/skills/concise-coder/SKILL.md` | A sample skill: `agentopt --skills examples/skills` or `agentopt optimize --skill examples/skills/concise-coder/SKILL.md ...` |

### Optional Image Viewer

By default the agent has exactly one tool, `bash`. Pass `--view-media` to `agentopt` (REPL or `-p`) or `agentopt eval` (or set `RuntimeConfig(enable_view_media=True)`) to register one more tiny tool, `view_media(path, description?)`. It detects PNG, JPEG, GIF, and WebP by magic bytes, rejects other files and anything over 4 MiB, and returns the image as a native Copilot SDK `ToolBinaryResult` so the model sees it directly. The session allowlist becomes `custom:bash` plus `custom:view_media`.

### Environment Variables

| Variable | Description |
|---|---|
| `AGENTOPT_HOME` | Root directory for sessions and auth state (default: `~/.agentopt`) |
| `AGENTOPT_COPILOT_HOME` | Override the Copilot SDK state directory (default: `$AGENTOPT_HOME/copilot-sdk`) |
| `AGENTOPT_MODEL` | Default model ID (default: `auto`) |

## Architecture (Phase 1)

1. **System prompt (`src/agentopt/prompt.md`):** ~200 words describing only how the runtime works. All ambient Copilot SDK discovery, repository hooks, skills, and automatic compaction are disabled by default.
2. **Single shell tool (`src/agentopt/bash.py`):** Runs `bash -lc` (or PowerShell as the `powershell` tool on Windows, see `resolve_shell()`) with model-selected `timeout_s`, kills the whole process group on timeout, saves full outputs to `log/outputs/`, and middle-truncates oversized results with `skip_large_output_processing=True`. The model may also set an optional `background_after_s`: output then goes straight to a log file (`log/outputs/tNNN_cK.log`), and if the command is still running after that many seconds it is left running instead of killed. The result starts with `[running in background pid=<pid> after <N>s; log=<path>]` plus any output so far, and the trajectory `tool_call` event records `backgrounded=true` and the `pid`. Without `background_after_s`, `timeout_s` behaves exactly as before.
3. **Hybrid SDK loop + editable `transcript.json` (`src/agentopt/harness.py`, `src/agentopt/transcript.py`):** Normal turns stay inside one continuous Copilot SDK session for prompt-cache continuity. When the model edits `transcript.json` via `bash`, the harness adopts the edit into a fresh SDK session via `session.rpc.history.import_conversation` and rolls back automatically if validation fails.
4. **Per-turn meter (`src/agentopt/meter.py`):** Appends a one-line status summary (turn count, context size, token totals with cached share, elapsed time) after each tool call.
5. **Structured trajectories (`src/agentopt/trajectory.py`):** Writes `journal.jsonl` per session under `$AGENTOPT_HOME/sessions/` for offline inspection, evaluation, and skill optimization.

## Development

```bash
uv run pytest -q
```

Tests run fully offline with fake Copilot clients. CI (`.github/workflows/ci.yml`) runs `pytest` on Python 3.11 and 3.12 for every push and pull request.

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
