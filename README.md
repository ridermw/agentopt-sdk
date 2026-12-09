# agentopt-sdk

A minimal, Freehand-style agent harness and AgentOpt runtime built natively on the official **GitHub Copilot SDK** (`microsoft-copilot-sdk` 2.0+).

## Motivation

Inspired by the [AgentOpt](https://microsoft.github.io/SkillOpt/agentopt/) research series (Freehand, SkillOpt, SkillLens, Resource2Skill, EvalOpt, EnvOpt):

- **Minimal harness (Freehand):** Give a frontier model a ~200-word descriptive prompt, one `bash` tool with model-chosen timeouts, an editable `transcript.json` for context self-management, and a per-turn resource meter.
- **Native Copilot SDK execution:** Unlike external single-turn shims, `agentopt-sdk` runs `bash` as a registered Copilot SDK tool handler inside `CopilotClient(mode="empty")` with `fetch_managed_settings=True` and a policy-compliant `permissions.on_request` callback. That lets it work cleanly on both individual and enterprise-managed Copilot accounts.
- **Built for the full AgentOpt loop:**
  - **Phase 1 (implemented):** Freehand-on-Copilot-SDK core CLI, editable `transcript.json` with on-edit session sync, per-turn meter, policy-compliant permissions, and structured JSONL trajectories.
  - **Phase 2 (planned):** Pluggable Copilot SDK `SkillProvider` (Resource2Skill / `SKILL.md` loading) and EvalOpt-style trajectory evaluation.
  - **Phase 3 (planned):** Closed-loop SkillOpt text-space skill optimizer over the same Copilot SDK runtime.

## Requirements

- Python 3.11+
- GitHub Copilot subscription (authenticated via `agentopt login` or a supported GitHub Copilot token)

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
agentopt check                        # live end-to-end check (models, bash tool, meter)
agentopt                              # interactive session in current directory
agentopt -p "inspect this repo"       # headless single-task run
agentopt -c                           # resume the most recent session for this directory
```

### Environment Variables

| Variable | Description |
|---|---|
| `AGENTOPT_HOME` | Root directory for sessions and auth state (default: `~/.agentopt`) |
| `AGENTOPT_COPILOT_HOME` | Override the Copilot SDK state directory (default: `$AGENTOPT_HOME/copilot-sdk`) |
| `AGENTOPT_MODEL` | Default model ID (default: `auto`) |

## Architecture (Phase 1)

1. **System prompt (`src/agentopt/prompt.md`):** ~200 words describing only how the runtime works. All ambient Copilot SDK discovery, repository hooks, skills, and automatic compaction are disabled by default.
2. **Single `bash` tool (`src/agentopt/bash.py`):** Runs `bash -lc` with model-selected `timeout_s`, kills the whole process group on timeout, saves full outputs to `log/outputs/`, and middle-truncates oversized results with `skip_large_output_processing=True`.
3. **Hybrid SDK loop + editable `transcript.json` (`src/agentopt/harness.py`, `src/agentopt/transcript.py`):** Normal turns stay inside one continuous Copilot SDK session for prompt-cache continuity. When the model edits `transcript.json` via `bash`, the harness adopts the edit into a fresh SDK session via `session.rpc.history.import_conversation` and rolls back automatically if validation fails.
4. **Per-turn meter (`src/agentopt/meter.py`):** Appends a one-line status summary (turn count, context size, token totals with cached share, elapsed time) after each tool call.
5. **Structured trajectories (`src/agentopt/trajectory.py`):** Writes `journal.jsonl` per session under `$AGENTOPT_HOME/sessions/` for offline inspection, evaluation, and skill optimization.

## Development

```bash
uv run pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
