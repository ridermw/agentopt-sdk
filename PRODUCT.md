# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Zero-build static HTML, CSS, and vanilla JavaScript deployed to GitHub Pages via GitHub Actions, reusing existing SVG/PNG/ICO brand assets from `docs/assets/`.

## Users

Software engineers, AI tooling builders, and platform/infra developers discovering `hammer` on GitHub. They already use interactive coding cockpits (OpenCode, GitHub Copilot CLI, Zed) and need a lean, policy-compliant, minimal-overhead 1-tool agent runtime and evaluation/optimization harness for bounded coding tasks, cross-model benchmarks, and skill evolution.

## Product Purpose

`hammer` is an open-source, MIT-licensed minimal 1-tool coding agent runtime and AgentOpt optimization kernel built natively on the official GitHub Copilot SDK (`microsoft-copilot-sdk` 2.0+). Its GitHub Pages site explains the 1-tool thesis, proves the efficiency win with reproducible vanilla benchmark measurements, shows how the inner loop and evidence-gated outer loop (`eval`, `bench`, `optimize`) fit together, and gets engineers from curiosity to `hammer check` in under a minute.

## Positioning

Unlike multi-tool coding harnesses that inject 12,000 to 44,000+ tokens of system prompts, tool schemas, MCP catalogs, and fixed-threshold compaction before the first turn, `hammer` sends ~569 tokens (a ~176-word descriptive prompt, one shell tool, model-editable `transcript.json`, and a 1-line resource meter) while running natively inside GitHub Copilot's SDK permission and enterprise managed-settings boundary, with zero-Docker Tier 1 OS sandboxing and a built-in `eval` / `bench` / `optimize` outer loop.

## Operating Context

- Runs on Linux, macOS, and Windows (native PowerShell, no WSL required).
- Pairs with interactive cockpits (OpenCode, Copilot CLI, Zed via `hammer acp`) through its bundled skill (`hammer skill --install`) and headless `--json` / `--stream-json` worker interface.
- Enterprise-friendly by construction: native Copilot SDK `permissions.on_request`, `fetch_managed_settings=True`, isolated `0700` state directories, and zero-Docker Tier 1 OS sandboxing (`--sandbox os`: macOS Seatbelt and Linux `bwrap`).

## Capabilities and Constraints

- Confirmed v0.5.2 capabilities: 1-tool shell loop (`bash` / `powershell`), model-owned editable `transcript.json` with pre-edit archiving (`log/outputs/transcript-edit-NNN.json`), per-turn resource meter, universal tool heartbeats + configurable/unlimited `--turn-timeout`, opt-in `--view-media` + `--max-inline-images N` pruning + multimodal `CopilotJudge`, 1-tool `hammer mcp` CLI bridge, `hammer acp` v1 stdio server, Tier 1 OS sandbox (`--sandbox os`, `--sandbox-no-network`, `--sandbox-allow PATH`, fail-closed), and full outer loop (`distill`, `eval`, `bench`, `mine`, `evalopt`, `optimize`, `envgen`, `sleep`, `adopt`) with `*.meta.json` and `costs.csv` provenance and shared warm `CopilotClient`.
- Strict public-safety constraint: zero internal URLs, private usernames, secrets, or proprietary references anywhere in the site or repo.
- Independent MIT-licensed project inspired by Microsoft Research's AgentOpt and Freehand papers; not affiliated with or sponsored by Microsoft.

## Brand Commitments

- Name: `hammer` (lowercase).
- Tagline: *When all you have is a hammer...*
- Existing logo mark: rotated claw hammer inside a copper-orange (`#EA580C`) feedback-loop arrow (`docs/assets/hammer-logo.svg`, `hammer-logo-dark.svg`, `hammer-logo-light.svg`, `hammer-logo.png`, `favicon.ico`).
- Prose constraint: never use em dashes in copy.

## Evidence on Hand

- Live reproducible 6-task truly vanilla shootout (`gpt-6.2-astra`, same GitHub Copilot seat, cold start per task, zero user plugins/MCPs/custom instructions):
  - `hammer 0.5.0`: 6/6 pass, 67.0s wall time, 18 turns, 16,197 total input tokens (13,875 uncached), 1,101 output tokens; Turn 1 baseline `"reply ok"` = 569 input tokens.
  - Vanilla `copilot` CLI (`--no-custom-instructions --disable-builtin-mcps`): 6/6 pass, 81.1s wall time, 24 turns, 369,138 total input tokens (31,443 uncached, 91.5% cache), 1,648 output tokens; Turn 1 baseline = 15,062 input tokens (26.5x `hammer`).
  - Vanilla `opencode` (`--standalone`, empty XDG config): 6/6 pass, 68.6s wall time, 17 turns, 395,179 reported input tokens (138,074 cache read; ~12,159 tokens/turn warm baseline = 21.4x `hammer`), 1,061 output tokens.
- Real configured-cockpit comparison (showing why cockpit + `hammer` worker split pays off): configured `copilot` CLI Turn 1 = 26,497 tokens / 27.9s; configured `opencode` Turn 1 = 44,325 tokens / 2.7s; `hammer` stays locked at 569 tokens.
- Real prompt-caching proof: on `batch-transform` and `benign-bio-docking`, once Turn 2 crosses the 1,024-token cache minimum (1,329 and 1,229 tokens), Turn 3 hits 81.1% and 81.5% cache read (99.8% of the prior turn's prefix).
- Automated test suite: 386 offline tests passing across Linux and Windows (Python 3.11 and 3.12).
- Absences not to fabricate: no third-party customer logos, no fabricated SWE-bench / Terminal-Bench 4 scores for `hammer` (clearly attribute Freehand's paper claims to Freehand and present `hammer`'s own measured 6-task vanilla shootout honestly as a small controlled slice).

## Product Principles

- Keep the inner loop radically minimal (~176 words, 1 shell tool, model-owned context, 1-line meter).
- Move domain knowledge, evaluation, and skill evolution into an evidence-gated outer loop.
- Stay enterprise-ready and policy-compliant without sacrificing developer speed (native Copilot SDK, zero Docker).
- Prove with measured, reproducible numbers and disclose test scope honestly.

## Accessibility & Inclusion

WCAG AA contrast (>= 4.5:1 body, >= 3:1 large text), full keyboard navigation, visible focus states, semantic HTML landmarks, `prefers-reduced-motion` support, and clean mobile reflow down to 390px without horizontal page overflow.
