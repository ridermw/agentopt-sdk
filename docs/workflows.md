# Hammer Workflows & Reference

Detailed CLI recipes, REPL commands, MCP configuration, and outer-loop AgentOpt workflows for `hammer`.

## Interactive REPL Commands

Run `hammer` with no arguments to start an interactive session in the current directory. Press **Ctrl+C** mid-turn to abort the active SDK turn, kill any running shell process tree, and return to the `>` prompt; press **Ctrl+D** or `/exit` to quit.

| Command | Action |
|---|---|
| `/account [selector]` | Pick an account by number or switch directly, keeping the transcript |
| `/model` | Open a numbered interactive model picker (`*` marks active, `[reasoning_effort]` shown where supported) |
| `/model <id>` | Switch model live in-session (`session.set_model()`) |
| `/effort <low\|medium\|high\|off>` | Change reasoning effort while preserving conversation history |
| `/thinking [on\|off]` | Toggle dimmed chain-of-thought (`reasoning_delta`) streaming in the REPL |
| `/yolo` | Toggle auto-approval (`auto` vs. `interactive`) for tool calls in the current session |
| `/jobs [tail\|kill <pid>]` | List backgrounded (`background_after_s`) commands, tail their log, or terminate by PID |
| `/skills` | List skills attached via `--skills` or `--skill-file` |
| `/sessions` | List recent sessions for this directory (resume later with `hammer --resume <id>`) |
| `/clear` | Start a new empty session |
| `/status`, `/transcript`, `/help`, `/exit` | Print meter/session info, show `transcript.json` path, show help, quit |

## MCP Configuration (`cli` Bridge vs. `--mcp-native`)

Server configs are discovered from `--mcp-config PATH`, then `$HAMMER_MCP_CONFIG`, then `~/.hammer/mcp.json` (accepting `{"mcpServers": {...}}` or a plain `{name: config}` mapping):

```json
{
  "mcpServers": {
    "docs":   { "command": "my-docs-mcp", "args": ["--stdio"] },
    "search": { "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer TOKEN" } }
  }
}
```

- **Default (`cli` mode, 1-tool design):** No MCP schemas are injected into the model's tool list. The prompt appends one line naming configured servers, and the model invokes them through the shell:
  ```bash
  hammer mcp list [--json]
  hammer mcp tools docs [--json] [--timeout 30]
  hammer mcp call docs search '{"query": "retry"}' [--raw]
  hammer mcp call docs search --args-file args.json   # or '-' to read JSON from stdin
  ```
- **Native SDK pass-through (`--mcp-native`):** Pass `--mcp-native` to `hammer` or `hammer eval` to forward servers directly to Copilot SDK `create_session(mcp={"servers": ...})` with `mcp:*` in `available_tools`.

## AgentOpt Outer-Loop Workflows

| Paper | Role | Subcommands |
|---|---|---|
| **Freehand** | Minimal 1-tool harness with editable context and meter | `hammer`, `hammer -p`, `hammer -c`, `hammer check` |
| **Resource2Skill** | Distill docs/code into reusable skills + MCP tooling | `hammer distill`, `hammer mcp`, `--skills`, `--mcp-config` |
| **SkillOpt** | Text-space skill optimization with held-out validation gates | `hammer optimize`, `hammer sleep`, `hammer adopt` |
| **SkillLens** | Cross-model transfer matrix + negative-transfer detection | `hammer bench` (plus the 3-part SkillLens rubric in `optimize`/`distill`) |
| **EvalOpt** | Disagreement preference mining + depth-first judge evolution | `hammer mine select`, `hammer mine ingest`, `hammer evalopt` |
| **EnvOpt** | Failure behavior maps + probed synthetic tasks/verifiers | `hammer envgen` |

### 1. Distill Skills (`hammer distill`)

```bash
hammer distill --from README.md --from docs/ --name release-runbook \
  --goal "cut and verify a release" --out skills/release-runbook --model auto
```

### 2. Evaluate Suites (`hammer eval`) and Benchmark Transfer (`hammer bench`)

Supports deterministic verifiers (`exact`, `contains`, `regex`, `shell`, `tool_called`, `skill_used`, `composite`), structured `EvaluatorSpec` judges, `--workers N`, and `--rollouts-k K`. Every output writes reproducible provenance (`*.meta.json` with config/input fingerprints + append-only `costs.csv`).

```bash
hammer eval --suite examples/tasks.jsonl --skills examples/skills --workers 2 --out report.json

hammer bench --suite examples/tasks.jsonl \
  --models claude-opus-5.5,gpt-6.2-astra,gemini-4-carbon \
  --skill-file examples/skills/concise-coder/SKILL.md \
  --split dev --workers 2 --out bench.json
```

### 3. Preference Mining (`hammer mine`) and Judge Evolution (`hammer evalopt`)

```bash
hammer mine select --pool pool.json --out runs/mine --max-pairs 20 --anchor-ratio 0.2
hammer mine ingest --mining-dir runs/mine --answers answers.jsonl --out pairs.jsonl
hammer evalopt --seed examples/seed_evaluator.json --pairs pairs.jsonl --out runs/evalopt --steps 4
```

### 4. Closed-Loop Skill Optimization (`hammer optimize`, `envgen`, `sleep`, `adopt`)

```bash
# Synthesize and probe new benchmark tasks from prior failures
hammer envgen --from-report report.json --out runs/envgen/tasks.jsonl --count 6

# Optimize a SKILL.md with separate executor/optimizer models and a held-out dev gate
hammer optimize --suite examples/tasks.jsonl \
  --skill examples/skills/concise-coder/SKILL.md \
  --executor auto --optimizer claude-opus-5.5 \
  --epochs 3 --edit-budget 4 --no-regression --out runs/opt

# Harvest recent local sessions (secret-redacted), stage a proposal, and adopt with backup
hammer sleep --project . --skill ./skills/local/SKILL.md
hammer adopt
```

## Starter Kit (`examples/`)

| File | Description |
|---|---|
| `examples/tasks.jsonl` | 4 train/dev/test tasks with cross-platform (`command` + `command_powershell`) verifiers |
| `examples/seed_evaluator.json` | Sample `EvaluatorSpec` for `hammer eval --judge` and `hammer evalopt --seed` |
| `examples/pairs.jsonl` | 8 pairwise human preferences across distinct inputs for `hammer evalopt` |
| `examples/skills/concise-coder/SKILL.md` | Sample skill for `--skills`, `--skill-file`, `bench`, and `optimize` |
