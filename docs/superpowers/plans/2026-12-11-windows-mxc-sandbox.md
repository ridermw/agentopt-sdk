# Windows MXC Sandbox Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fail-closed Windows implementation of `--sandbox os` using the pinned, signed MXC ProcessContainer executor, plus Windows-only docs and site updates.

**Architecture:** Keep the existing macOS Seatbelt and Linux bubblewrap paths unchanged. On Windows, resolve and verify Microsoft's `wxc-exec.exe`, build a per-command MXC 1.0.0 policy, run the host support probe, and run only PowerShell 7 inside ProcessContainer. Deny Windows credential locations, host temp siblings, the policy directory, and the executor directory. Reject writable roots that overlap credentials or the executor. Put executor download, integrity verification, Authenticode validation, install, and status in a small `hammer.mxc` module; expose those operations under `hammer sandbox`.

**Tech Stack:** Python 3.11+, existing `httpx`, Python standard library `tarfile` / `hashlib`, Windows PowerShell Authenticode cmdlet, MXC `@microsoft/mxc-sdk` 1.1.0 `wxc-exec.exe`.

---

## File map

| File | Responsibility |
|---|---|
| `src/hammer/sandbox.py` | Pin MXC package integrity, resolve the Windows executor, build its request, and enforce fail-closed validation. |
| `src/hammer/mxc.py` | Download and verify the npm archive; extract and verify the executor; install atomically; report executor status. |
| `src/hammer/bash.py` | Wrap the selected Windows PowerShell 7 command in `wxc-exec`, keep existing timeout and process-tree behavior. |
| `src/hammer/cli.py` | Add `hammer sandbox install` and `hammer sandbox status` without changing other command routes. |
| `src/hammer/__init__.py` | Bump the package version to `0.6.0`. |
| `tests/test_sandbox_and_perf.py` | Cross-platform unit tests for Windows executor detection, policy shape, and fail-closed rules. |
| `tests/test_mxc.py` | Installer, integrity, signature, and command tests with network and Windows APIs stubbed. |
| `tests/test_bash.py` | Unit tests for command wrapping, policy probing, child error mode, and unchanged background / timeout behavior. |
| `tests/test_mxc_windows.py` | Integration tests that require Windows, `HAMMER_RUN_MXC_INTEGRATION=1`, a verified MXC executor, and PowerShell 7. |
| `README.md` | Document only the Windows sandbox, install/status commands, `HAMMER_MXC_EXEC`, requirements, and MXC telemetry. |
| `site/index.html` | Add Windows MXC to the sandbox section and boundary diagram. |
| `site/app.js` | Update the sandbox workbench example to mention Windows and its executor install command. |

`pyproject.toml` needs no dependency change: `httpx` is already a runtime dependency. Do not change the Seatbelt or bubblewrap builders, their tests, or the unsandboxed Windows shell path.

## Task 1: Build the MXC Windows policy

**Files:**
- Modify: `src/hammer/sandbox.py`
- Modify: `tests/test_sandbox_and_perf.py`

- [ ] **Step 1: Write a failing policy test**

Add a test that builds a policy using temporary `home`, `workdir`, session, Copilot-home, Windows system, LOCALAPPDATA, and PATH directories. Assert `version == "1.0.0"`, `containment == "processcontainer"`, `process.commandLine`, the write and read path lists, credential and policy-directory denials, `process.cwd`, environment entries encoded as `KEY=VALUE` strings with `SystemRoot` and `LOCALAPPDATA`, the UI settings, and ingress defaults.

Add a second test with `no_network=True` and one `allow_paths` entry. Assert egress is `"deny"` and the resolved extra path is writable. Assert ordinary policy uses egress `"allow"`.

Run:

```powershell
uv run pytest tests/test_sandbox_and_perf.py -q
```

Expected: the new tests fail because `build_mxc_policy()` is not defined.

- [ ] **Step 2: Implement the policy builder**

Add the pinned package constants and a typed `build_mxc_policy()` to `sandbox.py`. Reuse `sanitize_sandbox_env()`, `_collect_sensitive_paths()`, and `config.verify_allow_targets()`. Resolve `HAMMER_HOME` for the default Copilot path without adding a top-level `config` import, since `config.py` already imports `default_sandbox`.

The policy fields must follow the approved spec and MXC 1.0.0 request schema: `process.commandLine` is required; `readwritePaths` contains the resolved workdir, session directory, unique per-command temp directory outside all broadly writable roots, and verified allow paths; `readonlyPaths` contains the user profile, Windows system directory, PowerShell executable directory, and existing absolute PATH directories; `deniedPaths` contains sensitive Windows credential paths, the host temp root, the executor directory, and the complete session policy directory. The specific command temp grant must remain available below the denied host temp root. Reject writable roots that overlap protected credentials or the executor. Network egress is `"allow"` unless disabled; ingress and host loopback are `"deny"`; UI is `disable: false`, clipboard `"none"`, injection `false`; `process.env` is a list of `KEY=VALUE` strings with sensitive keys removed, `SystemRoot` preserved, and `LOCALAPPDATA`, `TEMP`, and `TMP` set to the per-command temp directory. The official MXC request contract uses this environment format and requires `SystemRoot` and `LOCALAPPDATA` for Windows ProcessContainer. Remove the command temp directory and policy file after foreground completion, including timeout; for background commands, clean them after the executor exits.

Pin `@microsoft/mxc-sdk` 1.1.0 with SHA512 integrity:

```text
sha512-tSOPZ14ddCiXHc4hVNQp5Yi22HSQEfXh58Z4O/tLzERi+23rfRmMrJoxVK5jZYhlll68u4eF/UlQSaXWyUMj4w==
```

- [ ] **Step 3: Add executor resolution and Windows validation**

Resolve the executable in this order: `HAMMER_MXC_EXEC`, then `hammer_home()/mxc/1.1.0/<x64-or-arm64>/wxc-exec.exe`. Check that the selected shell is `pwsh`, that the file has a valid Microsoft Authenticode signature, and that the host supports ProcessContainer. Report specific corrective errors. Keep platform injection in existing functions so the Windows path can be unit tested on any OS.

Add tests for environment override precedence, x64/ARM64 mapping, no executor, bad signature, unsupported shell, and failed host probe. The host probe is `wxc-exec.exe --probe` and does not accept a policy path. Each test must assert the error tells the user how to recover and that no unsandboxed command is returned.

- [ ] **Step 4: Run the focused tests**

Run:

```powershell
uv run pytest tests/test_sandbox_and_perf.py -q
```

Expected: all selected tests pass; existing Seatbelt and bubblewrap tests remain unchanged and pass.

- [ ] **Step 5: Review the task checkpoint**

Inspect the focused diff and leave all changes uncommitted for the required final Rubber Duck review.

## Task 2: Install and inspect the MXC executor

**Files:**
- Create: `src/hammer/mxc.py`
- Create: `tests/test_mxc.py`

- [ ] **Step 1: Write failing installer tests**

Test archive integrity validation, rejection of a mismatched SHA512, extraction of only `package/bin/<arch>/wxc-exec.exe`, rejection of a missing or path-traversing member, atomic destination replacement, and Authenticode failure. Use a generated small tar.gz fixture and stub `httpx` and the signature command; do not make a network request in unit tests.

Test the install destination at `hammer_home()/mxc/1.1.0/<arch>/wxc-exec.exe`, idempotent install when a valid executor already exists, and rejection of architectures other than `x64` and `arm64`.

- [ ] **Step 2: Run the installer tests to verify they fail**

Run:

```powershell
uv run pytest tests/test_mxc.py -q
```

Expected: collection fails because `hammer.mxc` does not exist.

- [ ] **Step 3: Implement the installer and status helpers**

Use the standard library to stream the fixed npm tarball, hash the exact downloaded bytes with SHA512, compare the pinned base64 digest, inspect the tar member name, and extract only the selected `wxc-exec.exe`. Do not unpack other package files. Verify `Get-AuthenticodeSignature` reports `Status == "Valid"` and signer `Microsoft Corporation` before atomically installing it. Use temporary files and clean them on every error. Do not add a Node dependency or a general package installer.

Implement a status result that includes executor path/source, pinned version, signature state, host-only `--probe` output, and PowerShell 7 availability. A failure remains a nonzero result; do not treat an unavailable probe as success.

- [ ] **Step 4: Run the installer tests**

Run:

```powershell
uv run pytest tests/test_mxc.py -q
```

Expected: all tests pass, including corrupt archive, bad hash, invalid signature, missing binary, and successful install.

- [ ] **Step 5: Review the task checkpoint**

Inspect the focused diff and leave all changes uncommitted for the required final Rubber Duck review.

## Task 3: Add the sandbox management commands

**Files:**
- Modify: `src/hammer/cli.py`
- Modify: `tests/test_cli_commands.py`
- Modify: `tests/test_mxc.py`

- [ ] **Step 1: Write failing parser and dispatch tests**

Assert these commands parse and dispatch to their dedicated functions:

```text
hammer sandbox install
hammer sandbox status
```

Assert both reject unknown subcommands and return a nonzero exit code when install or status fails. Assert install/status on non-Windows reports that the command is Windows-only.

- [ ] **Step 2: Run the selected tests to verify failure**

Run:

```powershell
uv run pytest tests/test_cli_commands.py tests/test_mxc.py -q
```

Expected: the parser rejects `sandbox` because the subcommand is not registered.

- [ ] **Step 3: Add the nested CLI commands**

Create one `sandbox` subparser with `install` and `status` subcommands. Route them from `main()` to `hammer.mxc` helpers. Print concise progress and errors to stderr; print the verified executor path and probe result for status. Keep all existing CLI argument parsing and command dispatch unchanged.

- [ ] **Step 4: Run the selected tests**

Run:

```powershell
uv run pytest tests/test_cli_commands.py tests/test_mxc.py -q
```

Expected: parser, output, dispatch, failure, and platform tests pass.

- [ ] **Step 5: Review the task checkpoint**

Inspect the focused diff and leave all changes uncommitted for the required final Rubber Duck review.

## Task 4: Run shell commands through ProcessContainer

**Files:**
- Modify: `src/hammer/bash.py`
- Modify: `src/hammer/sandbox.py`
- Modify: `tests/test_bash.py`

- [ ] **Step 1: Write failing execution tests**

Test that Windows sandbox mode invokes `wxc-exec.exe` with the policy path, runs the host-only `--probe` before the workload, and places the selected PowerShell 7 command in `process.commandLine`. Assert that failed signature, missing `pwsh`, or failed probe prevents workload creation. Test that the complete generated policy directory is denied to the contained shell.

Test that sandbox-off Windows commands produce exactly the existing argv and do not call MXC. Test that timeout and background handoff still use the existing process-tree and output-log behavior.

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```powershell
uv run pytest tests/test_bash.py tests/test_sandbox_and_perf.py -q
```

Expected: Windows sandbox execution does not invoke MXC yet.

- [ ] **Step 3: Add the MXC execution path**

In the Windows branch only, resolve PowerShell 7, build and serialize a unique policy for the command, run the host-only probe `wxc-exec.exe --probe`, then run:

```text
wxc-exec.exe <policy.json>
```

Set `process.commandLine` to the quoted `pwsh.exe` path plus `-NoProfile -NonInteractive -EncodedCommand` and the command encoded as UTF-16LE base64. Keep the policy in the session sandbox folder and deny that complete folder in `deniedPaths`; MXC reads the policy in the trusted executor before it creates the child container. Do not use `--config-base64`. Pass only the sanitized host environment to the executor, including `SystemRoot` and a unique per-command temp path for `LOCALAPPDATA`, `TEMP`, and `TMP`. Keep the existing timeout, output, and background mechanisms; clean the temp folder and policy file after foreground completion, including timeout, and after the executor exits for background commands. Use a narrow, locked Windows error-mode change around child creation and restore the host's prior error mode immediately after `Popen`, so a failed contained process cannot open a modal dialog.

- [ ] **Step 4: Run the focused shell tests**

Run:

```powershell
uv run pytest tests/test_bash.py tests/test_sandbox_and_perf.py -q
```

Expected: tests pass on Windows and POSIX; POSIX command argv remains unchanged.

- [ ] **Step 5: Review the task checkpoint**

Inspect the focused diff and leave all changes uncommitted for the required final Rubber Duck review.

## Task 5: Add Windows enforcement integration tests

**Files:**
- Create: `tests/test_mxc_windows.py`

- [ ] **Step 1: Write gated integration tests**

Skip unless running on Windows with `HAMMER_RUN_MXC_INTEGRATION=1`, a signature-valid `wxc-exec.exe`, and PowerShell 7. Use only a newly created temporary root and fake credential files. Never read or write real credential files.

Check that a shell can write under the workdir and its per-command temp folder; cannot write outside; cannot read a sibling temp path; can read an ordinary profile file but cannot read or enumerate fake credential paths or the policy directory; does not receive fake auth variables; and can reach a public endpoint by default but cannot with `--sandbox-no-network`. Verify a directory symlink cannot write outside the workdir, a command from `PATH` runs, and a timed-out contained process and its descendants are killed.

- [ ] **Step 2: Run the gated tests**

Run:

```powershell
$env:HAMMER_RUN_MXC_INTEGRATION='1'; uv run pytest tests/test_mxc_windows.py -q
```

Expected: without the explicit opt-in, tests skip. On an opted-in host, tests skip with the exact missing prerequisite when MXC or PowerShell 7 is unavailable; otherwise all enforcement assertions pass. Network denial must use a preflight connectivity check, and skip only when the host itself cannot reach the test endpoint.

- [ ] **Step 3: Review the task checkpoint**

Inspect the focused diff and leave all changes uncommitted for the required final Rubber Duck review.

## Task 6: Update the package, README, and GitHub Pages site

**Files:**
- Modify: `src/hammer/__init__.py`
- Modify: `README.md`
- Modify: `site/index.html`
- Modify: `site/app.js`

- [ ] **Step 1: Update version and user documentation**

Bump `__version__` from `0.5.4` to `0.6.0`. Update only Windows sandbox-related README content:

- Add `hammer sandbox install` and `hammer sandbox status` to the command list.
- State that Windows `--sandbox os` requires Windows 11 ProcessContainer support and PowerShell 7.
- Describe MXC, workdir-scoped writes, profile reads, credential-path denies, and network behavior.
- Add `HAMMER_MXC_EXEC`.
- Disclose that MXC Windows release binaries send required telemetry that a request cannot disable.

Do not edit other Windows, README, macOS, or Linux claims.

- [ ] **Step 2: Update the GitHub Pages site**

In `site/index.html`, update the existing `#sandbox` description and boundary diagram to include Windows `wxc-exec` / MXC ProcessContainer and the PowerShell 7 requirement. Keep existing Seatbelt and bubblewrap wording. Update the visible site version to `v0.6.0`. Update the meta description only as needed to make the three-platform sandbox claim accurate.

In `site/app.js`, update the existing sandbox workbench title/summary to include Windows, describe the Windows-specific install command and PowerShell 7 requirement, and update the ACP version example to `0.6.0`. Keep the existing command and output example valid on macOS and Linux. Do not change unrelated workbench examples or design.

- [ ] **Step 3: Run targeted documentation and version checks**

Run:

```powershell
python scripts/check_version_bump.py --base origin/main
git diff --check
```

Expected: the version check reports `0.5.4 -> 0.6.0`; `git diff --check` reports no whitespace errors.

- [ ] **Step 4: Review the task checkpoint**

Inspect the focused diff and leave all changes uncommitted for the required final Rubber Duck review.

## Task 7: Review, verify, and open the PR

**Files:**
- Review: all files changed by Tasks 1-6.

- [ ] **Step 1: Run the full validation**

Run:

```powershell
uv run ruff check src tests scripts
uv run pytest -q
uv run python -m copilot download-runtime --in-process
uv run hammer sandbox status
uv run hammer --sandbox os --permissions deny -p "Reply OK without tools."
```

Expected: Ruff and tests pass; status reports the verified Microsoft executor and host probe; the final command runs through ProcessContainer and returns the expected response. On Windows CI without an installed executor, integration tests skip; the live check is run on a configured Windows host.

- [x] **Step 2: Review the final diff**

Run `git diff --check origin/main...HEAD` and inspect the full changed-file list. Confirm every change is about Windows sandbox support, installation, tests, or its README/site documentation. Confirm the Seatbelt, bubblewrap, and unsandboxed shell code did not change.

- [x] **Step 3: Request the required independent review**

Run one Rubber Duck review of the final diff before committing or pushing. Resolve any in-scope finding with a regression test and rerun its targeted test. Do not add work outside the approved Windows sandbox scope.

- [ ] **Step 4: Push and create the PR**

After the review, commit the feature changes with the required Copilot co-author trailer. Push the feature branch and create a PR targeting `main`. The PR must include the verified MXC version, test results, Windows host/build details, limitations, and the telemetry disclosure. Do not merge the PR.

## Spec coverage review

- Windows backend and fail-closed behavior: Tasks 1 and 4.
- MXC policy fields and explicit profile-read policy: Tasks 1 and 4.
- Signature-checked install and status commands: Tasks 2 and 3.
- PowerShell 7-only sandbox use: Tasks 1, 3, 4, and 5.
- Network, filesystem, secret, process-tree integration coverage: Task 5.
- README and site updates: Task 6.
- Version bump and validation: Tasks 6 and 7.
- Existing macOS, Linux, and unsandboxed Windows behavior stays unchanged: Tasks 4 and 7.

## Current handoff

- The implementation adds the Windows MXC backend, installer and status commands, path and credential policy checks, timeout and background cleanup, and Windows documentation.
- Targeted validation passed: 73 tests passed, 5 skipped; Ruff and `git diff --check` passed. PowerShell 7.6.11 is available, and `hammer sandbox status` reports it.
- The live MXC enforcement tests did not run. The executor is not installed, and both `hammer sandbox install` and a curl download failed with TLS handshake errors. The earlier spike results above remain reported prior results, not current validation.
- The host command `python --version` returned Python 3.12.10. This does not identify which layer caused the reported `0xc0000142` dialog.
- Next: synchronize the feature branch without force pushing, commit and open the requested PR, then enable review monitoring without merge. Run the live enforcement suite when the pinned package can be downloaded.
