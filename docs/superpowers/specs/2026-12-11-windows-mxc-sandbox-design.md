# Windows `--sandbox os` through Microsoft Execution Containers

Date: 2026-12-11
Status: Approved design, pending implementation plan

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

The spike ran on Windows 11 build 26300 with MXC v1.2.0 `wxc-exec.exe` (x64, valid Microsoft Authenticode signature). `wxc-exec.exe --probe` reported the `base-container` tier with deny path and loopback support.

With PowerShell 7.6, every check behaved as expected:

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
- The GitHub release archive is 520 MB. The `@microsoft/mxc-sdk` npm archive is 38.7 MB and contains `bin/x64/wxc-exec.exe` and `bin/arm64/wxc-exec.exe`.

## Design

### 1. Backend detection

`detect_sandbox_backend("win32")` returns `("mxc", <executor path>)`. It looks for the executor in this order:

1. `HAMMER_MXC_EXEC`.
2. `~/.hammer/mxc/<pinned version>/<arch>/wxc-exec.exe`, where `~/.hammer` follows `HAMMER_HOME`.

`validate_sandbox()` raises `SandboxError` with a corrective message when:

- No executor is found. The message tells the user to run `hammer sandbox install` or set `HAMMER_MXC_EXEC`.
- The executor does not have a valid Microsoft Authenticode signature.
- The resolved shell is not PowerShell 7 (`pwsh`). The message tells the user to run `winget install Microsoft.PowerShell`. `--shell powershell --sandbox os` is refused.
- `wxc-exec.exe --probe <policy>` fails for the session policy.

Hammer never falls back to an unsandboxed run.

### 2. Policy builder

`build_mxc_policy(*, workdir, config, session_dir, copilot_home, home, env)` returns the MXC 1.0.0 request as a `dict`. It is the Windows equivalent of `build_seatbelt_profile()`.

| Field | Value |
|---|---|
| `version` | `"1.0.0"` |
| `containment` | `"processcontainer"` |
| `filesystem.readwritePaths` | Workdir, session folder, the session temp folder, and verified `--sandbox-allow` paths |
| `filesystem.readonlyPaths` | User profile, and each absolute `PATH` entry that is an existing directory |
| `filesystem.deniedPaths` | Result of `_collect_sensitive_paths()`: `DEFAULT_DENY_HOME_RELATIVE` and the Copilot home, minus paths inside allowed roots |
| `network.egress.default` | `"allow"`, or `"deny"` with `--sandbox-no-network` |
| `network.ingress` | `{"default": "deny", "hostLoopback": "deny"}` |
| `ui` | `{"disable": false, "clipboard": "none", "injection": false}` |
| `process.cwd` | Workdir |
| `process.env` | `sanitize_sandbox_env()` output, with `TEMP` and `TMP` set to the session temp folder |
| `process.timeout` | `0`. Hammer keeps its own timeout handling. |

Rules:

- All policy paths are absolute Windows paths. Relative `PATH` entries are skipped.
- `--sandbox-allow` paths use `SandboxConfig.verify_allow_targets()`, so the existing symlink pinning applies.
- The policy matches the macOS read model: reads are broad, writes are narrow, and the credential folders are denied.

### 3. Execution

In `bash.py`, a sandboxed command on Windows runs as:

```text
wxc-exec.exe <session_dir>\sandbox\policy-<n>.json
```

- `process.commandLine` is `"<pwsh.exe>" -NoProfile -NonInteractive -EncodedCommand <base64 UTF-16LE command>`.
- Hammer writes the policy to the session folder and does not pass it with `--config-base64`, so the policy does not appear in the process list.
- Hammer runs `--probe` with the first policy of a session and caches the result for that session.
- Before it starts `wxc-exec.exe`, Hammer sets the error mode to `SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX` for the child.
- Timeouts, `background_after_s`, output spilling, cancel, and `kill_process_tree()` are unchanged.

### 4. Installation commands

`hammer sandbox install`:

1. Rejects platforms other than Windows with a clear message.
2. Downloads the pinned `@microsoft/mxc-sdk` npm archive from the npm registry with `httpx`.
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

Integration tests that run only on Windows when an executor is installed (otherwise skipped, as the Seatbelt tests are skipped outside macOS):

- Write inside and outside the workdir.
- Read a profile file, and read a denied credential folder.
- Network with and without `--sandbox-no-network`.
- No secret environment variables.
- A tool from `PATH` runs.
- A timeout stops the contained process.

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
