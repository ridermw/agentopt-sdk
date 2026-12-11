# Windows `--sandbox os` through Microsoft Execution Containers

Date: 2026-12-11
Status: Approved design; implementation pending live Windows validation

## Scope

This change adds a Windows backend for `--sandbox os`. It is limited to the Windows sandbox.

In scope:

- A Windows sandbox backend that runs each shell command in an MXC ProcessContainer.
- The `hammer sandbox install` and `hammer sandbox status` commands that install and report the Windows executor.
- Tests for the Windows backend.
- README and GitHub Pages site updates that describe the Windows sandbox.

Out of scope:

- Changes to the macOS Seatbelt backend or the Linux bubblewrap backend.
- Windows PowerShell 5.1 inside the sandbox.
- Other MXC backends (IsolationSession, WSLc, Windows Sandbox, MicroVM, Hyperlight).
- MXC learning mode, denial capture, and Intune managed policy.
- Changes to the unsandboxed Windows shell path.
- Site or README changes that are not about the Windows sandbox.

## Problem

`--sandbox os` works on macOS and Linux. On Windows, `validate_sandbox()` raises `SandboxError` and Hammer refuses to run. Windows users have no workspace confinement.

## Decision

Use Microsoft Execution Containers (MXC), the Windows supported containment layer for AI agent workloads. MXC has no Python SDK. Hammer calls the signed MXC executor `wxc-exec.exe` as a subprocess, the same way it calls `sandbox-exec` on macOS and `bwrap` on Linux. Hammer does not add a Node, Rust, or .NET helper.

Rejected alternatives:

- Python `ctypes` bindings to `mxc_ffi.dll`: the DLL interface is not a published API.
- The Node SDK: it adds a runtime dependency and a bridge script.
- WSL2 with bubblewrap: commands would run in Linux, not native PowerShell.
- A custom restricted token, job object, and ACL sandbox: a large security surface that MXC already covers.

## Evidence from the spike

The results below were reported from an earlier local enforcement spike on Windows 11 build 26300. This worktree has not independently rerun the spike. The implementation could not download the MXC package because the npm registry TLS handshake failed, so live enforcement tests remain unrun. The spike used the x64 `wxc-exec.exe` extracted from the `@microsoft/mxc-sdk` 1.1.0 npm archive (valid Microsoft Authenticode signature). `wxc-exec.exe --probe` reported the `base-container` tier with deny path and loopback support.

The reported checks with PowerShell 7.6 behaved as follows:

| Check | Result |
|---|---|
| PowerShell 7 starts in the container | Pass, about 1 second per command |
| Write in the workdir | Allowed |
| Write outside the workdir | Denied |
| Read an ungranted temp folder | Denied |
| Read a file in the read only user profile | Allowed |
| Write in the user profile | Denied |
| Read or list a denied credential folder inside a granted parent | Denied |
| Secret environment variables | Not present |
| Network with egress `deny` | Fails |
| Network with egress `allow` | Succeeds |
| `python` and `git` from `PATH` | Run |
| `kill_process_tree()` on `wxc-exec.exe` | Stops the contained PowerShell process |

Findings that drive the design:

- With the default `ui.disable: true`, PowerShell fails with `0xc0000142` because Win32k calls are blocked. The policy must set `ui.disable: false`.
- A failed contained process can show a system error dialog. Hammer must set the Windows error mode so that failures return an exit code.
- Windows PowerShell 5.1 gave inconsistent results. It is excluded.
- The published MXC request contract requires `process.commandLine`, and encodes `process.env` as a list of `KEY=VALUE` strings. Windows ProcessContainer rejects a supplied environment unless it contains `SystemRoot` and `LOCALAPPDATA`; Hammer sets `LOCALAPPDATA`, `TEMP`, and `TMP` to a unique per-command temp directory.
- `wxc-exec.exe --probe` is a host support probe. It does not accept or validate a request policy. Hammer must validate each policy by running it through the executor and fail closed on a nonzero result.
- These request and host-probe details follow Microsoft's [MXC quickstart](https://learn.microsoft.com/en-us/windows/apps/develop/mxc/quickstart) and [published 1.0.0 request schema](https://github.com/microsoft/mxc/blob/main/schemas/stable/mxc-config.schema.1.0.0.json).
- MXC release binaries collect four required telemetry events for the published contracts. The request cannot disable these events; see Microsoft's [MXC telemetry documentation](https://github.com/microsoft/mxc/blob/main/docs/telemetry.md).
- The GitHub release archive is 520 MB. The `@microsoft/mxc-sdk` 1.1.0 npm archive is 38.7 MB and contains `bin/x64/wxc-exec.exe` and `bin/arm64/wxc-exec.exe`. The x64 executor from this npm package passed the same 9 enforcement checks.
- The pinned npm archive SHA512 integrity is `sha512-tSOPZ14ddCiXHc4hVNQp5Yi22HSQEfXh58Z4O/tLzERi+23rfRmMrJoxVK5jZYhlll68u4eF/UlQSaXWyUMj4w==`.

## Design

### 1. Backend detection

`detect_sandbox_backend("win32")` returns `("mxc", <executor path>)`. It looks for the executor in this order:

1. `HAMMER_MXC_EXEC`.
2. `~/.hammer/mxc/<pinned version>/<arch>/wxc-exec.exe`, where `~/.hammer` follows `HAMMER_HOME`.

`validate_sandbox()` raises `SandboxError` with a corrective message when:

- No executor is found. The message tells the user to run `hammer sandbox install` or set `HAMMER_MXC_EXEC`.
- The executor does not have a valid Microsoft Authenticode signature.
- The resolved shell is not PowerShell 7 (`pwsh`). The message tells the user to run `winget install Microsoft.PowerShell`. `--shell powershell --sandbox os` is refused.
- The `pwsh.exe` found on PATH does not have a valid Microsoft Authenticode signature. Hammer verifies it with the System32 Windows PowerShell before it runs `pwsh.exe` on the host, because a PATH directory can be inside a sandbox-writable root.
- `wxc-exec.exe --probe` reports that ProcessContainer is unsupported. Without a request policy, the probe exits 0 even on an unsupported host, so Hammer parses its JSON diagnostics and requires no `error` and the `base-container` tier.

Hammer never falls back to an unsandboxed run.

### 2. Policy builder

`build_mxc_policy(*, workdir, config, session_dir, copilot_home, home, env)` returns the MXC 1.0.0 request as a `dict`. It is the Windows equivalent of `build_seatbelt_profile()`.

| Field | Value |
|---|---|
| `version` | `"1.0.0"` |
| `containment` | `"processcontainer"` |
| `filesystem.readwritePaths` | Workdir, session folder, one unique per-command temp folder outside both writable roots, and verified `--sandbox-allow` paths |
| `filesystem.readonlyPaths` | User profile, Windows system directory, PowerShell executable directory, and each absolute `PATH` entry that is an existing directory |
| `filesystem.deniedPaths` | Sensitive paths from `DEFAULT_DENY_HOME_RELATIVE`, Copilot home, Windows credential stores, the host temp root, the executor directory, and the complete session policy directory |
| `network.egress.default` | `"allow"`, or `"deny"` with `--sandbox-no-network` |
| `network.ingress` | `{"default": "deny", "hostLoopback": "deny"}` |
| `ui` | `{"disable": false, "clipboard": "none", "injection": false}` |
| `process.cwd` | Workdir |
| `process.env` | Sanitized environment encoded as `KEY=VALUE` strings; preserve `SystemRoot`, and set `LOCALAPPDATA`, `TEMP`, and `TMP` to the per-command temp folder |
| `process.timeout` | `0`. Hammer keeps its own timeout handling. |

Rules:

- All policy paths are absolute Windows paths. Relative `PATH` entries are skipped.
- The command temp folder is outside `workdir`, `session_dir`, and every `--sandbox-allow` root. It receives a specific read-write grant below the denied host temp root. Hammer removes it and the policy file after a foreground command exits, including timeout; for background commands, it waits for the executor to exit before cleanup.
- Hammer records the executor PID in an owner marker outside the command temp folder. A later sandboxed command removes marked temp folders only when their executor PID is no longer running. If Windows reuses a stale PID, cleanup is deferred rather than risking deletion of a live command temp folder.
- `--sandbox-allow` paths use `SandboxConfig.verify_allow_targets()`, so the existing symlink pinning applies.
- Workdir and session paths must not overlap a protected credential location. An allow path must not cover a protected credential location. Writable roots must not overlap the executor directory. These cases fail closed instead of relying on deny and grant precedence.
- Windows additionally denies GitHub CLI credentials, Git credentials, npm, PyPI, Docker, Cargo, and NuGet credentials.
- Windows BaseContainer gives a more specific read-write child grant precedence over a denied parent. The exact command temp grant therefore preserves command-local temp access while denying sibling temp paths; the policy directory itself remains denied.
- The policy matches the macOS read model: reads are broad, writes are narrow, and credential paths are denied.

### 3. Execution

In `bash.py`, a sandboxed command on Windows runs as:

```text
wxc-exec.exe <session_dir>\sandbox\policy-<n>.json
```

- `process.commandLine` is `"<pwsh.exe>" -NoProfile -NonInteractive -EncodedCommand <base64 UTF-16LE command>`.
- Hammer writes a per-invocation policy file under a private session sandbox directory and invokes `wxc-exec.exe <policy.json>`. It does not pass the policy with `--config-base64`, so the policy does not appear in the process list. Deny the whole policy directory to the contained child, so child code cannot read or modify a later invocation's policy. The per-command temp folder is outside the writable session root and is removed after the executor exits.
- Hammer runs the host-only `wxc-exec.exe --probe` before each contained workload. A successful probe does not validate the request policy; the executor's workload exit status is the policy validation result.
- Before it starts `wxc-exec.exe`, Hammer sets the error mode to `SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX` for the child.
- Hammer keeps process timeouts and tree termination. It bounds the post-kill output wait and preserves the latest captured output.

### 4. Installation commands

`hammer sandbox install`:

1. Rejects platforms other than Windows with a clear message.
2. Downloads the pinned `@microsoft/mxc-sdk` 1.1.0 npm archive from the npm registry with `httpx`.
3. Verifies the pinned SHA512 integrity value before extraction.
4. Extracts only `package/bin/<arch>/wxc-exec.exe`, where `<arch>` is `x64` or `arm64`.
5. Verifies the Microsoft Authenticode signature.
6. Writes the file atomically to `~/.hammer/mxc/<version>/<arch>/wxc-exec.exe`.

The command is idempotent. It downloads about 38.7 MB once.

`hammer sandbox status` prints the executor path and source, the pinned version, the signature result, the host `--probe` result, and whether PowerShell 7 is available. It exits nonzero if `--sandbox os` cannot run.

The pinned version and integrity value live in one constant in `sandbox.py`.

### 5. Tests

Offline tests that run on every platform:

- `build_mxc_policy()` output for each field in the table, including `--sandbox-no-network`, allow paths, and the deny list exceptions.
- Executor resolution order, including `HAMMER_MXC_EXEC`.
- Each fail closed case: no executor, invalid signature, Windows PowerShell 5.1, and a failed probe.
- Installation with a fake archive: integrity mismatch, missing architecture entry, and successful extraction.

Integration tests run only on Windows when `HAMMER_RUN_MXC_INTEGRATION=1`, a verified executor is installed, and PowerShell 7 is available. They skip by default to avoid running live containment tests without explicit opt-in.

- Write inside the workdir and command temp; deny writes outside the workdir and reads from a sibling temp path.
- Read a profile file; deny reads and enumeration of fake credential paths and the policy directory.
- Deny a write through a directory symlink that targets outside the workdir.
- Network with and without `--sandbox-no-network`.
- No secret environment variables.
- A tool from `PATH` runs.
- A timeout stops the contained process tree and cleans the command temp, including when Hammer uses a fake profile.
- An unexpected Hammer exit during a background command leaves enough state for a later run to clean the temp folder after its executor exits.

### 6. Documentation and version

README (`README.md`):

- Describe the Windows backend in the sandbox capability.
- Add `HAMMER_MXC_EXEC` to the environment variable table.
- Add `hammer sandbox install` and `hammer sandbox status` to the command table.
- State the requirements: Windows 11 with ProcessContainer support and PowerShell 7.
- Disclose that MXC Windows release builds send four required telemetry events that a request cannot turn off.

GitHub Pages site (`site/`):

- `site/index.html` `#sandbox` section: add Windows to the introduction and the requirements.
- `site/index.html` boundary diagram: add a `Windows wxc-exec (MXC ProcessContainer)` entry beside the macOS and Linux entries.
- `site/index.html` meta description: keep "zero-Docker OS sandboxing" accurate for all three platforms.
- `site/app.js` "OS Sandbox" workbench example: name Windows MXC beside macOS Seatbelt and Linux bubblewrap, and add `hammer sandbox install` for Windows.

Version: bump `__version__` to `0.6.0`.

## Risks

- MXC releases can change executor behavior. The pinned version and the integration tests limit this risk.
- Some tools need folders outside the profile and `PATH`, for example a second drive. Users add them with `--sandbox-allow`.
- The probe confirms host support. It does not prove that every control holds. The integration tests check the controls directly.
