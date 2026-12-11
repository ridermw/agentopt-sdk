<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hammer-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hammer-logo-light.svg" />
    <img alt="hammer logo" src="docs/assets/hammer-logo-dark.svg" width="38" align="absmiddle" />
  </picture>
  hammer
</h1>

[![CI](https://github.com/ridermw/hammer/actions/workflows/ci.yml/badge.svg)](https://github.com/ridermw/hammer/actions/workflows/ci.yml)
[![Site](https://img.shields.io/badge/docs-ridermw.github.io%2Fhammer-ea580c.svg)](https://ridermw.github.io/hammer/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Platforms](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](#key-capabilities)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

*When all you have is a hammer...*

A minimal, 1-tool coding agent runtime and [AgentOpt](https://microsoft.github.io/SkillOpt/agentopt/) optimization kernel built natively on the official **GitHub Copilot SDK** (`microsoft-copilot-sdk` 2.0+).

> **Core design:** Keep the model's inner loop minimal (~200-word prompt, 1 shell tool, model-owned editable `transcript.json`, per-turn meter, zero ambient discovery) and move domain knowledge, evaluation, and skill evolution into an evidence-gated outer loop.

## Install

Requires Python 3.11+, Linux / macOS / Windows (native PowerShell; no WSL needed), and a GitHub Copilot subscription (individual, enterprise, or GHE/EMU).

```bash
git clone https://github.com/ridermw/hammer.git
cd hammer
uv tool install --python 3.12 .
```

For local development:

```bash
uv sync --extra dev
uv run python -m copilot download-runtime --in-process
```

## Quick Start

```bash
# Authenticate and verify live auth, models, shell tool, and meter
hammer login                              # add --host example.ghe.com for GHE/EMU
hammer check

# Interactive REPL or headless single-task worker
hammer
hammer -p "inspect this repo and summarize the test suite"
hammer -c                                 # resume last session in cwd
```

Multi-account selection works natively through the Copilot SDK: run `hammer accounts` to list accounts, `hammer accounts use <selector>` to validate/switch within a short-lived SDK session, or pass `--account <id|login|host:login>` / set `HAMMER_ACCOUNT` to select the account for each new session and command.

## Architecture

- **Inner loop (what the model sees):** `src/hammer/prompt.md` (~200 words, `mode="replace"`), one shell tool (`bash` on POSIX, `powershell` on Windows) with process-tree timeouts, `background_after_s`, and output spilling to `log/outputs/`, a continuous Copilot SDK session that reloads via `import_conversation` only when the model edits `transcript.json` (archiving pre-edit snapshots to `log/outputs/transcript-edit-NNN.json`), and a 1-line resource meter.
- **Outer loop (evidence-gated):** skill distillation (`distill`), deterministic + LLM rubric evaluation (`eval`), cross-model transfer benchmarking (`bench`), blinded preference mining and judge evolution (`mine`, `evalopt`), closed-loop skill optimization (`optimize`, `sleep`, `adopt`), failure-driven task synthesis (`envgen`), and reproducible provenance (`*.meta.json` + `costs.csv`).

## Commands

| Command | Purpose |
|---|---|
| `hammer` | Interactive REPL in cwd (`/model`, `/effort`, `/thinking`, `/yolo`, `/jobs`, `/account`, `/skills`, `/sessions`, `/clear`, Ctrl+C cancels turn) |
| `hammer -p "<task>"` | Headless worker (`--json`, `--stream-json`, `--max-turns N`, `--max-tokens N`) |
| `hammer acp` | Agent Client Protocol (ACP v1) stdio server for Zed and orchestrators |
| `hammer skill [--install]` | Print or install `hammer`'s bundled `SKILL.md` for OpenCode, Copilot CLI, and Claude Code |
| `hammer login` / `logout` / `accounts` | Device-code OAuth, GHE/EMU host support, and SDK-native multi-account selection |
| `hammer check` / `models` / `quota` | Live smoke check, model inventory, and remaining Copilot quota |
| `hammer sandbox install` / `status` | Install or inspect the Windows MXC sandbox executor |
| `hammer mcp list\|tools\|call` | 1-tool shell bridge to configured stdio or HTTP/SSE MCP servers |
| `hammer distill` | Distill docs or source trees into a portable `SKILL.md` |
| `hammer eval` / `bench` | Run task suites and `models x skills` transfer + token-efficiency matrices |
| `hammer mine select\|ingest` / `evalopt` | Mine high-disagreement pairs and evolve a structured `EvaluatorSpec` judge |
| `hammer optimize` / `envgen` / `sleep` / `adopt` | Closed-loop skill optimization, probed task synthesis, and secret-redacted session harvesting |

See **[docs/workflows.md](docs/workflows.md)** for full CLI examples, REPL commands, MCP config, and the `examples/` starter kit.

## Key Capabilities

- **Headless workers:** `--max-turns`, `--max-tokens`, `--json`, and `--stream-json` (NDJSON events ending with `result`), advisory `.state/session.lock` locking, `0700` POSIX session dirs, and terminal escape sanitization.
- **Editor & orchestrator integration (`hammer acp`):** Serves ACP v1 over stdio (`initialize`, `session/new`, `session/load`, `session/prompt`, `session/cancel`) while preserving the 1-tool inner loop. Use only with trusted clients and workspaces: shell commands run with automatic permission approval (`permission_mode="auto"`). In Zed:
  ```json
  { "agent_servers": { "Hammer": { "type": "custom", "command": "hammer", "args": ["acp"] } } }
  ```
- **MCP without tool bloat:** By default (`cli` mode), configured MCP servers (`--mcp-config`, `$HAMMER_MCP_CONFIG`, or `~/.hammer/mcp.json`) are called through the shell via `hammer mcp` so stdout pipes into `jq`/Python. Pass `--mcp-native` to forward servers directly to the Copilot SDK.
- **Opt-in vision (`--view-media`, `--max-inline-images N`):** Adds a single `view_media(path)` tool returning native SDK binary attachments (PNG, JPEG, GIF, WebP up to 4 MiB) for `emkay` / `mockui` / GUI loops. Set `--max-inline-images N` (or `HAMMER_MAX_INLINE_IMAGES`) to prune older inline screenshots to their on-disk paths, and attach visual artifacts to `CopilotJudge` via `task.metadata["judge_images"]`.
- **Native OS sandbox (`--sandbox os`, zero Docker):** Opt-in (default `off`) workspace confinement via macOS `sandbox-exec` (Seatbelt), Linux `bwrap` (bubblewrap), or Windows Microsoft Execution Containers (MXC) through the signed `wxc-exec.exe`. Windows requires Windows 11 with ProcessContainer support and PowerShell 7; install the executor with `hammer sandbox install` and inspect it with `hammer sandbox status`. The host process keeps Copilot auth and control plane. The sandbox restricts writes to `workdir`, `session_dir`, command temp dirs, and repeatable `--sandbox-allow PATH`; it blocks reads of credential dirs (`~/.ssh`, `~/.aws`, `~/.azure`, `~/.hammer/copilot-sdk`, etc.). Network egress is allowed by default; `--sandbox-no-network` blocks child outbound network. Hammer fails closed if no supported OS sandbox backend is available.
- **Windows and PowerShell:** Runs natively on Windows without WSL (`custom:powershell` via `pwsh`/`powershell.exe`, `taskkill /T /F` tree termination, UTF-8 output, optional `command_powershell` task verifiers). MXC release binaries send four required telemetry events; a request cannot disable them ([MXC telemetry details](https://github.com/microsoft/mxc/blob/main/docs/telemetry.md)). Override the shell with `--shell auto|bash|pwsh|powershell` or `HAMMER_SHELL`.

## Environment Variables

| Variable | Purpose |
|---|---|
| `HAMMER_HOME` | Root state directory for sessions and staged proposals (default: `~/.hammer`) |
| `HAMMER_COPILOT_HOME` | Isolated Copilot SDK state directory (default: `$HAMMER_HOME/copilot-sdk`) |
| `HAMMER_MODEL` | Default Copilot model ID (default: `auto`) |
| `HAMMER_ACCOUNT` | Default Copilot account selector (`accountId`, unique login, or `host:login`) |
| `HAMMER_GITHUB_HOST` | Default GitHub host for `hammer login` (fallback: `GH_HOST`, then `https://github.com`) |
| `HAMMER_SHELL` | Default shell override: `auto`, `bash`, `pwsh`, or `powershell` (default: `auto`) |
| `HAMMER_PERMISSIONS` | Default permission policy: `interactive`, `auto`, or `deny` (pass `--yolo` for `auto`) |
| `HAMMER_TURN_TIMEOUT` | Per-prompt timeout in seconds (`0` = unlimited, default: `3600`) |
| `HAMMER_HEARTBEAT` | Tool execution heartbeat interval in seconds (`0` = off, default: `30`) |
| `HAMMER_MAX_INLINE_IMAGES` | Max inline images kept in context before pruning older ones to paths (default: unlimited) |
| `HAMMER_SANDBOX` | Default Tier 1 OS sandbox mode: `off` (default) or `os` (Seatbelt/bwrap/MXC, fail-closed) |
| `HAMMER_MXC_EXEC` | Optional path to a verified Windows `wxc-exec.exe` executor |
| `HAMMER_MCP_CONFIG` | Path to MCP server configuration JSON (fallback: `~/.hammer/mcp.json`) |

## Development

```bash
uv run pytest -v
uv run ruff check src tests scripts
```

All tests run offline with simulated Copilot SDK clients and loopback mock servers. CI runs on `ubuntu-latest` and `windows-latest` across Python 3.11 and 3.12, plus CodeQL and a required PR SemVer bump check (`scripts/check_version_bump.py`).

## Credits & License

Independent MIT-licensed implementation built on the [GitHub Copilot SDK](https://github.com/github/copilot-sdk) and inspired by Microsoft Research's [AgentOpt](https://microsoft.github.io/SkillOpt/agentopt/) and [Freehand](https://github.com/microsoft/FreeHand) papers. Not affiliated with or sponsored by Microsoft. See **[docs/citations.md](docs/citations.md)** for full BibTeX citations and [LICENSE](LICENSE) for license terms.
