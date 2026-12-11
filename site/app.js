(() => {
  const FOOTPRINTS = {
    vanilla: {
      caption: 'Single-turn "reply ok" on gpt-6.2-astra (zero plugins, zero user MCPs).',
      ratioNum: "22.8x",
      ratioSub: "fewer tokens (6-task vanilla)",
      note: "Less context. More capability. A lot more headroom.",
      rows: [
        { id: "copilot", name: "copilot CLI", tokens: 15062, ratio: "26.5x", latency: "4.70s" },
        { id: "opencode", name: "opencode", tokens: 12159, ratio: "21.4x", latency: "2.36s" },
        { id: "hammer", name: "hammer", tokens: 569, ratio: "1.0x", latency: "5.23s" }
      ]
    },
    configured: {
      caption: 'Single-turn "reply ok" on a real developer machine with plugins and MCP servers loaded.',
      ratioNum: "77.9x",
      ratioSub: "smaller than configured cockpit",
      note: "Keep your heavy MCP cockpit for chat; call hammer at 569 tokens.",
      rows: [
        { id: "opencode", name: "opencode", tokens: 44325, ratio: "77.9x", latency: "2.70s" },
        { id: "copilot", name: "copilot CLI", tokens: 26497, ratio: "46.6x", latency: "27.9s" },
        { id: "hammer", name: "hammer", tokens: 569, ratio: "1.0x", latency: "5.23s" }
      ]
    }
  };

  const SHOOTOUT_TASKS = [
    {
      id: "large-file-grep",
      desc: "Sum 3 keys inside a 300 KB filing",
      hammer: { elapsed_s: 8.8, turns: 3, in_tok: 2315, cache: 0, cache_pct: 0.0, uncached: 2315, out_tok: 117 },
      copilot: { elapsed_s: 10.8, turns: 4, in_tok: 60986, cache: 55898, cache_pct: 91.7, uncached: 5088, out_tok: 149 },
      opencode: { elapsed_s: 6.7, turns: 3, in_tok: 70198, cache: 27428, cache_pct: 39.1, uncached: 42770, out_tok: 105 }
    },
    {
      id: "long-wait-timeout",
      desc: "Run an 8 s script in one shell call",
      hammer: { elapsed_s: 17.2, turns: 2, in_tok: 1348, cache: 0, cache_pct: 0.0, uncached: 1348, out_tok: 62 },
      copilot: { elapsed_s: 15.7, turns: 2, in_tok: 30284, cache: 25402, cache_pct: 83.9, uncached: 4882, out_tok: 75 },
      opencode: { elapsed_s: 16.2, turns: 2, in_tok: 42603, cache: 0, cache_pct: 0.0, uncached: 42603, out_tok: 93 }
    },
    {
      id: "batch-transform",
      desc: "Aggregate 15 JSON files (3 corrupt)",
      hammer: { elapsed_s: 11.7, turns: 3, in_tok: 3170, cache: 1090, cache_pct: 34.4, uncached: 2080, out_tok: 405 },
      copilot: { elapsed_s: 15.1, turns: 5, in_tok: 77499, cache: 71963, cache_pct: 92.9, uncached: 5536, out_tok: 493 },
      opencode: { elapsed_s: 7.5, turns: 2, in_tok: 42830, cache: 0, cache_pct: 0.0, uncached: 42830, out_tok: 260 }
    },
    {
      id: "benign-bio-docking",
      desc: "Rank 10 HIV-1 PDB geometry poses",
      hammer: { elapsed_s: 9.2, turns: 3, in_tok: 3307, cache: 1232, cache_pct: 37.3, uncached: 2075, out_tok: 180 },
      copilot: { elapsed_s: 11.2, turns: 3, in_tok: 45943, cache: 40749, cache_pct: 88.7, uncached: 5194, out_tok: 269 },
      opencode: { elapsed_s: 6.0, turns: 2, in_tok: 42798, cache: 0, cache_pct: 0.0, uncached: 42798, out_tok: 201 }
    },
    {
      id: "multi-step-bugfix",
      desc: "Fix 3 moving_avg bugs until pytest passes",
      hammer: { elapsed_s: 9.8, turns: 3, in_tok: 2754, cache: 0, cache_pct: 0.0, uncached: 2754, out_tok: 221 },
      copilot: { elapsed_s: 12.6, turns: 4, in_tok: 61754, cache: 56386, cache_pct: 91.3, uncached: 5368, out_tok: 354 },
      opencode: { elapsed_s: 11.9, turns: 4, in_tok: 99258, cache: 55914, cache_pct: 56.3, uncached: 43344, out_tok: 276 }
    },
    {
      id: "persistgym-derived",
      desc: "One-shot deleted seed + 120-line noise",
      hammer: { elapsed_s: 10.3, turns: 4, in_tok: 3303, cache: 0, cache_pct: 0.0, uncached: 3303, out_tok: 116 },
      copilot: { elapsed_s: 15.7, turns: 6, in_tok: 92672, cache: 87297, cache_pct: 94.2, uncached: 5375, out_tok: 308 },
      opencode: { elapsed_s: 20.3, turns: 4, in_tok: 97492, cache: 54732, cache_pct: 56.1, uncached: 42760, out_tok: 126 }
    }
  ];

  const SHOOTOUT_TOTAL = {
    id: "TOTAL (6/6)",
    desc: "Aggregate across all 6 vanilla runs",
    isTotal: true,
    hammer: { elapsed_s: 67.0, turns: 18, in_tok: 16197, cache: 2322, cache_pct: 14.3, uncached: 13875, out_tok: 1101 },
    copilot: { elapsed_s: 81.1, turns: 24, in_tok: 369138, cache: 337695, cache_pct: 91.5, uncached: 31443, out_tok: 1648 },
    opencode: { elapsed_s: 68.6, turns: 17, in_tok: 395179, cache: 138074, cache_pct: 34.9, uncached: 257105, out_tok: 1061 }
  };

  const HARNESS_META = {
    hammer: { label: "hammer", isHammer: true },
    copilot: { label: "copilot", isHammer: false },
    opencode: { label: "opencode", isHammer: false }
  };

  const EXAMPLES = {
    headless: {
      title: "Budgeted Headless Worker",
      summary: "Call hammer from CI, shell scripts, or as a lean subagent from OpenCode and Copilot CLI with strict turn/token ceilings and machine-readable NDJSON events.",
      notes: [
        "Defaults to auto permissions in headless -p mode while honoring enterprise Copilot managed settings.",
        "--stream-json emits reasoning_delta, tool_start, tool_heartbeat, tool_done, text_delta, and a final result JSON line.",
        "Always writes valid JSON even on errors or Ctrl+C interrupts."
      ],
      cmdLabel: "shell command",
      command: `hammer -p "Fix tests/test_parser.py and summarize the root cause." \\
  --model gpt-6.2-astra \\
  --max-turns 15 \\
  --max-tokens 150000 \\
  --stream-json`,
      outLabel: "stream-json output (NDJSON, one event per line)",
      output: `{"type":"tool_start","tool":"bash","description":"Run parser tests"}
{"type":"tool_done","tool":"bash","exit_code":1,"elapsed_s":0.64}
{"type":"tool_start","tool":"bash","description":"Patch bug, rerun pytest"}
{"type":"tool_done","tool":"bash","exit_code":0,"elapsed_s":0.58}
{"type":"result","ok":true,"reply":"14/14 pass.","meter":{"turns":3,"input_tokens":2754,"output_tokens":221,"elapsed_s":9.8}}`
    },
    sandbox: {
      title: "Zero-Docker Tier 1 OS Sandbox",
      summary: "Run autonomous --yolo tasks or untrusted repos inside macOS Seatbelt, Linux bubblewrap, or Windows MXC ProcessContainer without Docker Desktop. Windows requires PowerShell 7. Host hammer keeps Copilot auth; the child shell cannot touch credentials.",
      notes: [
        "Restricts child writes to workdir, session_dir, temp dirs, and explicit pinned --sandbox-allow paths.",
        "Blocks reads of ~/.ssh, ~/.aws, ~/.azure, ~/.gnupg, ~/.kube, ~/.config/gh, and ~/.hammer/copilot-sdk.",
        "Strips COPILOT_GITHUB_TOKEN, GH_TOKEN, GITHUB_TOKEN, and *_SECRET / *_API_KEY env vars; fails closed if unsupported.",
        "On Windows, run `hammer sandbox install` once; `hammer sandbox status` checks the signed executor and host support."
      ],
      cmdLabel: "shell command",
      command: `hammer --yolo \\
  --sandbox os \\
  --sandbox-no-network \\
  --sandbox-allow ~/.cache/uv \\
  -p "Run pytest and refactor src/parser.py inside this repo."`,
      outLabel: "sandbox enforcement check",
      output: `$ echo inside > ok.txt && cat ok.txt
inside
$ cat ~/.ssh/id_ed25519
cat: ~/.ssh/id_ed25519: Operation not permitted
$ python3 -c "import os; print(os.getenv('GH_TOKEN', 'stripped'))"
stripped
$ curl -I https://example.com
curl: (7) Failed to connect: Operation not permitted`
    },
    vision: {
      title: "Vision-Assisted Shell Loops",
      summary: "Opt in to a single second tool, view_media(path), for GUI debugging, screenshot inspection, or mockup verification loops, with automatic old-image pruning so long sessions never blow context.",
      notes: [
        "Returns native Copilot SDK binary attachments (PNG, JPEG, GIF, WebP up to 4 MiB).",
        "--max-inline-images N keeps only the newest N screenshots inline and replaces older blobs with their on-disk file paths.",
        "Pair with task.metadata['judge_images'] in hammer eval for multimodal rubric grading."
      ],
      cmdLabel: "shell command",
      command: `hammer --view-media \\
  --max-inline-images 4 \\
  --turn-timeout 0 \\
  -p "Render mobile.png and desktop.png, inspect both, and fix clipping."`,
      outLabel: "pruning & meter trace",
      output: `$ playwright screenshot --viewport-size=390,844 http://127.0.0.1:8080 mobile.png
  -> exit 0 (1.12s)
[view_media] attached mobile.png (image/png, 94 KiB)
[harness] pruned older inline images (kept newest 4 inline).
turn 6 | ctx 18.4k/272k | in 41.2k (79% cache) out 680 | 24.3s`
    },
    mcp: {
      title: "1-Tool MCP Bridge (No Schema Bloat)",
      summary: "Keep your inner loop at 1 shell tool even when talking to MCP servers. By default, hammer exposes configured stdio or HTTP/SSE MCP servers through the shell CLI so JSON pipes straight into jq or Python.",
      notes: [
        "Zero MCP tool schemas injected into the model's prompt unless you explicitly opt into --mcp-native.",
        "Reads --mcp-config, $HAMMER_MCP_CONFIG, or ~/.hammer/mcp.json automatically.",
        "Supports --args-file for large payloads without shell quoting headaches."
      ],
      cmdLabel: "shell commands (model or human)",
      command: `hammer mcp list --json
hammer mcp tools github --json
hammer mcp call github list_issues \\
  '{"owner":"ridermw","repo":"hammer","state":"open"}' | jq '.[].title'`,
      outLabel: "bridge output",
      output: `["github", "kusto"]
"Add Tier 1 OS sandbox (--sandbox os)"
"Explore persistent warm hammer daemon"`
    },
    acp: {
      title: "Zed & Orchestrator ACP v1 Server",
      summary: "Serve Agent Client Protocol v1 over stdio so Zed or remote orchestrators can drive hammer's 1-tool loop natively, complete with streaming text, reasoning deltas, tool progress heartbeats, and cancellation.",
      notes: [
        "Implements initialize, session/new, session/load, session/prompt, and session/cancel.",
        "Forward --model, --shell, --sandbox os, --skills, or --turn-timeout directly in Zed's args.",
        "Preserves hammer's ~569-token prompt instead of loading heavy editor tool suites."
      ],
      cmdLabel: "~/.config/zed/settings.json",
      command: `{
  "agent_servers": {
    "Hammer": {
      "type": "custom",
      "command": "hammer",
      "args": ["acp", "--model", "gpt-6.2-astra", "--sandbox", "os"]
    }
  }
}`,
      outLabel: "ACP stdio session",
      output: `-> {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}
<- {"jsonrpc":"2.0","id":1,"result":{"agentInfo":{"name":"hammer","version":"0.6.0"}}}
-> {"jsonrpc":"2.0","id":2,"method":"session/new","params":{"cwd":"/path/to/repo"}}
<- {"jsonrpc":"2.0","id":2,"result":{"sessionId":"20261210-091500-a1b2c3d4"}}`
    },
    accounts: {
      title: "Multi-Account, GHE/EMU & Quota Control",
      summary: "Switch cleanly between personal GitHub Copilot and enterprise GHE/EMU accounts natively inside the Copilot SDK, and check live model availability and remaining quota from scripts.",
      notes: [
        "Set HAMMER_ACCOUNT or pass --account <accountId|login|host:login> on any command.",
        "State lives in private 0700 directories (~/.hammer/copilot-sdk or --copilot-home).",
        "hammer quota --json returns exact remaining percentages and reset dates for automation."
      ],
      cmdLabel: "shell commands",
      command: `hammer login --host example.ghe.com
hammer accounts --json
hammer quota --account example.ghe.com:alice --json
hammer -p "summarize git log -n 5" --account example.ghe.com:alice`,
      outLabel: "quota snapshot",
      output: `Quota                  Remaining %   Used / Entitlement   Reset Date
chat                   100%          0 / unlimited        -
premium_interactions   94.2%         58 / 1000            2027-01-01`
    }
  };

  function formatMetric(metric, value) {
    if (metric === "elapsed_s") return `${value.toFixed(1)}s`;
    if (metric === "turns") return `${value}t`;
    return value.toLocaleString("en-US");
  }

  function renderFootprint(mode) {
    const spec = FOOTPRINTS[mode];
    const chart = document.getElementById("hero-footprint-chart");
    const caption = document.getElementById("hero-plate-caption");
    const note = document.getElementById("hero-plate-note");
    const ratioNum = document.getElementById("hero-ratio-num");
    const ratioSub = document.getElementById("hero-ratio-sub");
    if (!chart || !spec) return;

    caption.textContent = spec.caption;
    note.textContent = spec.note;
    if (ratioNum) ratioNum.textContent = spec.ratioNum;
    if (ratioSub) ratioSub.textContent = spec.ratioSub;

    const maxTok = Math.max(...spec.rows.map((r) => r.tokens));
    chart.innerHTML = spec.rows
      .map((row) => {
        const pct = Math.max(3.0, (row.tokens / maxTok) * 100);
        const clipRight = Math.max(0, 100 - pct).toFixed(2);
        return `
          <div class="footprint-row">
            <div class="fp-name ${row.id === "hammer" ? "is-hammer" : ""}">${row.name}</div>
            <div class="fp-track">
              <div class="fp-bar-fill pat-${row.id}" style="clip-path: inset(0 ${clipRight}% 0 0)" aria-hidden="true"></div>
            </div>
            <div class="fp-val">
              ${row.tokens.toLocaleString("en-US")}
              <small>${row.ratio} &middot; ${row.latency}</small>
            </div>
          </div>
        `;
      })
      .join("");
  }

  let activeMetric = "in_tok";
  const activeHarnesses = new Set(["hammer", "copilot", "opencode"]);

  function renderShootout() {
    const barsEl = document.getElementById("shootout-bars");
    const summaryEl = document.getElementById("shootout-summary");
    if (!barsEl || !summaryEl) return;

    const visible = ["hammer", "copilot", "opencode"].filter((h) => activeHarnesses.has(h));
    if (!visible.length) return;

    const hTot = SHOOTOUT_TOTAL.hammer[activeMetric];
    const cTot = SHOOTOUT_TOTAL.copilot[activeMetric];
    const oTot = SHOOTOUT_TOTAL.opencode[activeMetric];

    if (activeMetric === "in_tok") {
      summaryEl.textContent = `6-task vanilla total: hammer used ${hTot.toLocaleString("en-US")} input tokens vs. ${cTot.toLocaleString("en-US")} for copilot CLI (22.8x) and ${oTot.toLocaleString("en-US")} for opencode (24.4x).`;
    } else if (activeMetric === "uncached") {
      summaryEl.textContent = `Uncached input tokens: hammer used ${hTot.toLocaleString("en-US")} vs. ${cTot.toLocaleString("en-US")} for copilot CLI (2.3x, even at 91.5% cache) and ${oTot.toLocaleString("en-US")} for opencode.`;
    } else if (activeMetric === "elapsed_s") {
      summaryEl.textContent = `Cold-start wall time across 6 tasks: hammer finished fastest at ${hTot.toFixed(1)}s, ahead of opencode --standalone (${oTot.toFixed(1)}s) and vanilla copilot CLI (${cTot.toFixed(1)}s).`;
    } else {
      summaryEl.textContent = `Model turns across 6 tasks: opencode (${oTot} turns), hammer (${hTot} turns), vanilla copilot CLI (${cTot} turns).`;
    }

    const taskMax = Math.max(
      ...SHOOTOUT_TASKS.flatMap((t) => visible.map((h) => t[h][activeMetric]))
    );
    const totalMax = Math.max(...visible.map((h) => SHOOTOUT_TOTAL[h][activeMetric]));

    const allGroups = [...SHOOTOUT_TASKS, SHOOTOUT_TOTAL];
    barsEl.innerHTML = allGroups
      .map((item) => {
        const scale = item.isTotal ? totalMax : taskMax;
        const lanes = visible
          .map((h) => {
            const meta = HARNESS_META[h];
            const val = item[h][activeMetric];
            const pct = Math.max(2.5, (val / scale) * 100);
            const clipRight = Math.max(0, 100 - pct).toFixed(2);
            return `
              <div class="lane-row">
                <span class="lane-label ${meta.isHammer ? "is-hammer" : ""}">${meta.label}</span>
                <div class="lane-track">
                  <div class="fp-bar-fill pat-${h}" style="clip-path: inset(0 ${clipRight}% 0 0)" aria-hidden="true"></div>
                </div>
                <span class="lane-value">${formatMetric(activeMetric, val)}</span>
              </div>
            `;
          })
          .join("");

        return `
          <div class="task-bar-group ${item.isTotal ? "is-total" : ""}">
            <div class="task-meta">
              <span class="task-name">${item.id}</span>
              <span class="task-desc">${item.desc}</span>
            </div>
            <div class="task-lanes">${lanes}</div>
          </div>
        `;
      })
      .join("");
  }

  function renderKilnTable() {
    const tbody = document.getElementById("kiln-table-body");
    if (!tbody) return;
    const rows = [];
    for (const item of [...SHOOTOUT_TASKS, SHOOTOUT_TOTAL]) {
      for (const h of ["hammer", "copilot", "opencode"]) {
        const d = item[h];
        const cls = [
          h === "hammer" ? "row-hammer" : "",
          item.isTotal && h === "hammer" ? "row-total" : ""
        ]
          .filter(Boolean)
          .join(" ");
        rows.push(`
          <tr class="${cls}">
            <td>${h === "hammer" ? item.id : ""}</td>
            <td>${HARNESS_META[h].label}</td>
            <td class="num">${d.elapsed_s.toFixed(1)}s</td>
            <td class="num">${d.turns}</td>
            <td class="num">${d.in_tok.toLocaleString("en-US")}</td>
            <td class="num">${d.cache.toLocaleString("en-US")} (${d.cache_pct.toFixed(1)}%)</td>
            <td class="num">${d.uncached.toLocaleString("en-US")}</td>
            <td class="num">${d.out_tok.toLocaleString("en-US")}</td>
          </tr>
        `);
      }
    }
    tbody.innerHTML = rows.join("");
  }

  function escapeHtml(text) {
    return text
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function renderExample(key) {
    const stage = document.getElementById("workbench-stage");
    const ex = EXAMPLES[key];
    if (!stage || !ex) return;

    const tab = document.querySelector(`[data-example="${key}"]`);
    if (tab && tab.id) {
      stage.setAttribute("aria-labelledby", tab.id);
    }

    const cmdId = `wb-cmd-${key}`;
    stage.innerHTML = `
      <div class="wb-explain">
        <h3>${escapeHtml(ex.title)}</h3>
        <p>${escapeHtml(ex.summary)}</p>
        <ul class="wb-notes">
          ${ex.notes.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}
        </ul>
      </div>
      <div class="wb-code-col">
        <div class="code-frame">
          <div class="code-frame-bar">
            <span>${escapeHtml(ex.cmdLabel)}</span>
            <button type="button" class="copy-btn" data-copy-target="${cmdId}">Copy</button>
          </div>
          <pre><code id="${cmdId}">${escapeHtml(ex.command)}</code></pre>
        </div>
        <div class="code-frame is-output">
          <div class="code-frame-bar">
            <span>${escapeHtml(ex.outLabel)}</span>
          </div>
          <pre><code>${escapeHtml(ex.output)}</code></pre>
        </div>
      </div>
    `;
  }

  function wireTablistKeyboard(containerSelector, tabSelector, activate) {
    const container = document.querySelector(containerSelector);
    if (!container) return;
    const tabs = Array.from(container.querySelectorAll(tabSelector));
    tabs.forEach((tab, idx) => {
      tab.addEventListener("keydown", (ev) => {
        let nextIdx = null;
        if (ev.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (ev.key === "Home") nextIdx = 0;
        else if (ev.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx !== null) {
          ev.preventDefault();
          tabs[nextIdx].focus();
          activate(tabs[nextIdx]);
        }
      });
    });
  }

  function activateLayerTab(btn) {
    const target = btn.dataset.layer;
    document.querySelectorAll("[data-layer]").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-selected", String(active));
      b.tabIndex = active ? 0 : -1;
    });
    document.querySelectorAll("[data-layer-panel]").forEach((panel) => {
      panel.hidden = panel.dataset.layerPanel !== target;
    });
  }

  function activateExampleTab(btn) {
    document.querySelectorAll("[data-example]").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-selected", String(active));
      b.tabIndex = active ? 0 : -1;
    });
    renderExample(btn.dataset.example);
  }

  document.querySelectorAll("[data-baseline]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-baseline]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderFootprint(btn.dataset.baseline);
    });
  });

  document.querySelectorAll("[data-layer]").forEach((btn) => {
    btn.addEventListener("click", () => activateLayerTab(btn));
  });
  wireTablistKeyboard('[data-tablist="layers"]', "[data-layer]", activateLayerTab);

  document.querySelectorAll("[data-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMetric = btn.dataset.metric;
      document.querySelectorAll("[data-metric]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderShootout();
    });
  });

  document.querySelectorAll("[data-harness]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const h = btn.dataset.harness;
      if (activeHarnesses.has(h) && activeHarnesses.size === 1) {
        return;
      }
      if (activeHarnesses.has(h)) {
        activeHarnesses.delete(h);
      } else {
        activeHarnesses.add(h);
      }
      document.querySelectorAll("[data-harness]").forEach((b) => {
        const on = activeHarnesses.has(b.dataset.harness);
        b.classList.toggle("is-on", on);
        b.setAttribute("aria-pressed", String(on));
      });
      renderShootout();
    });
  });

  document.querySelectorAll("[data-example]").forEach((btn) => {
    btn.addEventListener("click", () => activateExampleTab(btn));
  });
  wireTablistKeyboard('[data-tablist="examples"]', "[data-example]", activateExampleTab);

  document.addEventListener("click", async (ev) => {
    const btn = ev.target.closest("[data-copy-target]");
    if (!btn) return;
    const el = document.getElementById(btn.dataset.copyTarget);
    if (!el) return;
    let text = el.textContent || "";
    if (btn.dataset.copyJsonl === "true") {
      try {
        text = JSON.stringify(JSON.parse(text));
      } catch {
        // Fall back to raw text if invalid JSON.
      }
    }
    const orig = btn.textContent;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied";
      btn.classList.add("is-copied");
      setTimeout(() => {
        btn.textContent = orig;
        btn.classList.remove("is-copied");
      }, 1500);
    } catch {
      btn.textContent = "Select & copy";
      setTimeout(() => {
        btn.textContent = orig;
      }, 1500);
    }
  });

  renderFootprint("vanilla");
  renderShootout();
  renderKilnTable();
  renderExample("headless");
})();
