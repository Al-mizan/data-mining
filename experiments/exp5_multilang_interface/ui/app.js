(() => {
  const state = {
    registry: null,
    datasets: [],
    selectedDataset: "data/processed/pgcb_lab_100.csv",
    selectedModuleId: null,
    paramsByModule: {},
    history: [],
    activeTab: "results",
  };

  const els = {
    statusPills: document.getElementById("status-pills"),
    datasetSelect: document.getElementById("dataset-select"),
    datasetCompatBadge: document.getElementById("dataset-compat-badge"),
    datasetMeta: document.getElementById("dataset-meta"),
    moduleList: document.getElementById("module-list"),
    paramsForm: document.getElementById("params-form"),
    cmdPreview: document.getElementById("cmd-preview"),
    btnRun: document.getElementById("btn-run"),
    btnCompile: document.getElementById("btn-compile"),
    lastRunMeta: document.getElementById("last-run-meta"),
    resultsEmpty: document.getElementById("results-empty"),
    resultsError: document.getElementById("results-error"),
    resultsContent: document.getElementById("results-content"),
    kpiGrid: document.getElementById("kpi-grid"),
    artifactsContainer: document.getElementById("artifacts-container"),
    traceEmpty: document.getElementById("trace-empty"),
    traceContent: document.getElementById("trace-content"),
    traceMetaGrid: document.getElementById("trace-meta-grid"),
    traceCompileBox: document.getElementById("trace-compile-box"),
    traceCompilePre: document.getElementById("trace-compile-pre"),
    traceStderrPre: document.getElementById("trace-stderr-pre"),
    traceStdoutPre: document.getElementById("trace-stdout-pre"),
    historyTableWrap: document.getElementById("history-table-wrap"),
    datasetSummary: document.getElementById("dataset-summary"),
    datasetTableWrap: document.getElementById("dataset-table-wrap"),
    contractPre: document.getElementById("contract-pre"),
    registryPre: document.getElementById("registry-pre"),
  };

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getSelectedModule() {
    if (!state.registry) return null;
    return state.registry.modules.find((m) => m.id === state.selectedModuleId) || null;
  }

  function ensureModuleParams(mod) {
    if (!state.paramsByModule[mod.id]) {
      const defaults = {};
      for (const p of mod.parameters || []) {
        defaults[p.name] = p.default;
      }
      state.paramsByModule[mod.id] = defaults;
    }
    return state.paramsByModule[mod.id];
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const active = panel.id === `tab-${tabName}`;
      panel.classList.toggle("is-active", active);
      panel.hidden = !active;
    });
  }

  function renderStatusPills() {
    const pills = [];
    const ds = state.datasets.find((d) => d.path === state.selectedDataset);
    if (ds) {
      pills.push(`<span class="pill">${escapeHtml(ds.name)} (${ds.rows} × ${ds.columns})</span>`);
    }
    for (const mod of state.registry?.modules || []) {
      const st = mod.status || {};
      if (!st.runtime_available) {
        pills.push(`<span class="pill pill-err">${escapeHtml(mod.language)} Missing</span>`);
      } else if (st.needs_compile && (!st.compiled || st.stale)) {
        pills.push(`<span class="pill pill-warn">${escapeHtml(mod.language)} Needs Compile</span>`);
      } else if (st.needs_compile) {
        pills.push(`<span class="pill pill-ok">${escapeHtml(mod.language)} Compiled</span>`);
      } else {
        pills.push(`<span class="pill pill-ok">${escapeHtml(mod.language)} Ready</span>`);
      }
    }
    els.statusPills.innerHTML = pills.join("");
  }

  function renderDatasets() {
    els.datasetSelect.innerHTML = state.datasets
      .map((ds) => {
        const tag = ds.compatible ? "✓ compatible" : "schema mismatch";
        return `<option value="${escapeHtml(ds.path)}">${escapeHtml(ds.path)} (${ds.rows}×${ds.columns}, ${tag})</option>`;
      })
      .join("");
    els.datasetSelect.value = state.selectedDataset;
    const current = state.datasets.find((d) => d.path === state.selectedDataset);
    if (current) {
      els.datasetCompatBadge.textContent = current.compatible ? "6-attr compatible" : "incompatible";
      els.datasetCompatBadge.className = `badge ${current.compatible ? "badge-ok" : "badge-neutral"}`;
      els.datasetMeta.textContent = `${current.rows} rows · ${current.columns} columns`;
    }
  }

  function renderModules() {
    const modules = state.registry?.modules || [];
    els.moduleList.innerHTML = modules
      .map((mod) => {
        const active = mod.id === state.selectedModuleId;
        const langClass = `badge-${mod.language.toLowerCase()}`;
        const st = mod.status || {};
        const buildTag = st.needs_compile
          ? st.compiled && !st.stale
            ? "compiled"
            : "needs compile"
          : "interpreted";
        return `
          <button type="button" class="mod-card ${active ? "is-active" : ""}" data-module-id="${escapeHtml(mod.id)}">
            <div class="mod-head">
              <span class="badge ${escapeHtml(langClass)}">${escapeHtml(mod.language)}</span>
              <span class="muted mono">${escapeHtml(mod.method)} · ${escapeHtml(buildTag)}</span>
            </div>
            <div class="mod-title">${escapeHtml(mod.name)}</div>
            <div class="mod-desc">${escapeHtml(mod.description)}</div>
          </button>`;
      })
      .join("");

    els.moduleList.querySelectorAll(".mod-card").forEach((card) => {
      card.addEventListener("click", () => {
        state.selectedModuleId = card.dataset.moduleId;
        renderModules();
        renderParams();
        renderCommandPreview();
      });
    });
  }

  function renderParams() {
    const mod = getSelectedModule();
    if (!mod) return;
    const values = ensureModuleParams(mod);
    els.btnCompile.hidden = !mod.compile_cmd;

    els.paramsForm.innerHTML = (mod.parameters || [])
      .map((p) => {
        const wide = p.type === "select" ? "is-wide" : "";
        const val = values[p.name];
        if (p.type === "select") {
          const opts = (p.options || [])
            .map((opt) => `<option value="${escapeHtml(opt)}" ${opt === val ? "selected" : ""}>${escapeHtml(opt)}</option>`)
            .join("");
          return `
            <div class="param-field ${wide}">
              <label class="field-label" for="param-${escapeHtml(p.name)}">${escapeHtml(p.label)}</label>
              <select id="param-${escapeHtml(p.name)}" name="${escapeHtml(p.name)}" class="input">${opts}</select>
            </div>`;
        }
        return `
          <div class="param-field ${wide}">
            <label class="field-label" for="param-${escapeHtml(p.name)}">${escapeHtml(p.label)}</label>
            <input id="param-${escapeHtml(p.name)}" name="${escapeHtml(p.name)}" type="number"
              class="input mono" min="${p.min}" max="${p.max}" step="${p.step}" value="${escapeHtml(val)}" />
          </div>`;
      })
      .join("");

    els.paramsForm.querySelectorAll("select, input").forEach((el) => {
      el.addEventListener("change", () => {
        const schema = (mod.parameters || []).find((p) => p.name === el.name);
        if (!schema) return;
        values[el.name] = schema.type === "number" ? Number(el.value) : el.value;
        renderCommandPreview();
      });
    });
  }

  function renderCommandPreview() {
    const mod = getSelectedModule();
    if (!mod) return;
    const params = ensureModuleParams(mod);
    const cmd = [...(mod.run_cmd || []), "--input", state.selectedDataset, "--params", `'${JSON.stringify(params)}'`].join(" ");
    els.cmdPreview.textContent = cmd;
  }

  function renderArtifact(artifact) {
    if (artifact.type === "confusion_matrix") {
      const labels = artifact.labels || [];
      const matrix = artifact.matrix || [];
      const headerCells = labels.map((l) => `<th class="cm-cell">${escapeHtml(l)}</th>`).join("");
      const bodyRows = labels
        .map((rowLbl, rIdx) => {
          const row = matrix[rIdx] || [];
          const rowSum = row.reduce((a, b) => a + b, 0);
          const cells = row
            .map((val, cIdx) => {
              const cls = rIdx === cIdx ? "cm-cell cm-diag" : "cm-cell";
              return `<td class="${cls}">${escapeHtml(val)}</td>`;
            })
            .join("");
          return `<tr><td>Actual: <strong>${escapeHtml(rowLbl)}</strong> (${rowSum})</td>${cells}</tr>`;
        })
        .join("");
      return `
        <div class="sub-box">
          <h4>${escapeHtml(artifact.title || "Confusion Matrix")}</h4>
          <table class="data-table">
            <thead><tr><th>Actual \\ Predicted</th>${headerCells}</tr></thead>
            <tbody>${bodyRows}</tbody>
          </table>
        </div>`;
    }

    if (artifact.type === "code_block") {
      return `
        <div class="sub-box">
          <h4>${escapeHtml(artifact.title || "Model Output")}</h4>
          <pre class="code-pre">${escapeHtml(artifact.content || "")}</pre>
        </div>`;
    }

    if (artifact.type === "bar_chart") {
      const bars = (artifact.bars || [])
        .map((b) => {
          const pct = Math.max(0, Math.min(100, Number(b.pct || 0)));
          const accent = b.tone === "accent" ? "is-accent" : "";
          return `
            <div>
              <div class="bar-row-head">
                <span class="mono">${escapeHtml(b.label)}</span>
                <strong class="mono">${escapeHtml(b.display_value)}</strong>
              </div>
              <div class="bar-track"><div class="bar-fill ${accent}" style="width:${pct}%"></div></div>
            </div>`;
        })
        .join("");
      return `
        <div class="sub-box">
          <h4>${escapeHtml(artifact.title || "Feature Chart")}</h4>
          ${artifact.subtitle ? `<p class="hint-text" style="margin:0 0 8px;">${escapeHtml(artifact.subtitle)}</p>` : ""}
          <div class="bar-list">${bars || '<p class="muted">No bars to display.</p>'}</div>
        </div>`;
    }

    if (artifact.type === "table") {
      const cols = artifact.columns || [];
      const rightCols = new Set(artifact.right_align_cols || []);
      const rows = artifact.rows || [];
      const wide = cols.length >= 5 || rows.length > 5 ? "is-full" : "";
      const ths = cols.map((c, idx) => `<th class="${rightCols.has(idx) ? "num" : ""}">${escapeHtml(c)}</th>`).join("");
      const trs = rows
        .map((row) => {
          const tds = row.map((cell, idx) => `<td class="${rightCols.has(idx) ? "num" : "mono"}">${escapeHtml(cell)}</td>`).join("");
          return `<tr>${tds}</tr>`;
        })
        .join("");
      return `
        <div class="sub-box ${wide}">
          <h4>${escapeHtml(artifact.title || "Table")}</h4>
          ${
            rows.length
              ? `<div class="table-scroll"><table class="data-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`
              : `<p class="muted">No rows matched the current thresholds.</p>`
          }
        </div>`;
    }

    return `
      <div class="sub-box is-full">
        <h4>${escapeHtml(artifact.title || artifact.type || "Artifact")}</h4>
        <pre class="code-pre">${escapeHtml(JSON.stringify(artifact, null, 2))}</pre>
      </div>`;
  }

  function renderRunOutcome(entry) {
    const trace = entry.ipc_trace || {};
    const statusLabel = entry.ok ? `exit ${trace.exit_code ?? 0}` : `failed (exit ${trace.exit_code ?? "?"})`;
    els.lastRunMeta.textContent = `Last run: ${trace.module_id || "?"} · ${trace.duration_ms ?? "?"} ms · ${statusLabel}`;

    els.resultsEmpty.hidden = true;
    if (!entry.ok || !entry.result) {
      els.resultsError.hidden = false;
      els.resultsError.textContent = `Execution failed: ${entry.error || "Unknown error"}. Inspect Execution Trace (IPC) for details.`;
      els.resultsContent.hidden = true;
    } else {
      els.resultsError.hidden = true;
      els.resultsContent.hidden = false;
      const metrics = entry.result.metrics || [];
      els.kpiGrid.innerHTML = metrics
        .map(
          (m) => `
          <div class="kpi ${m.tone === "accent" ? "is-accent" : ""}">
            <div class="kpi-label">${escapeHtml(m.label)}</div>
            <div class="kpi-val">${escapeHtml(m.value)}</div>
            ${m.sublabel ? `<div class="kpi-sub">${escapeHtml(m.sublabel)}</div>` : ""}
          </div>`
        )
        .join("");
      els.artifactsContainer.innerHTML = (entry.result.artifacts || []).map(renderArtifact).join("");
    }

    // IPC Trace tab
    els.traceEmpty.hidden = true;
    els.traceContent.hidden = false;
    els.traceMetaGrid.innerHTML = `
      <div class="kpi"><div class="kpi-label">Module / Language</div><div class="kpi-val" style="font-size:15px;">${escapeHtml(trace.module_id)} (${escapeHtml(trace.language)})</div></div>
      <div class="kpi"><div class="kpi-label">Exit Code</div><div class="kpi-val">${escapeHtml(trace.exit_code)}</div></div>
      <div class="kpi"><div class="kpi-label">Subprocess Latency</div><div class="kpi-val">${escapeHtml(trace.duration_ms)} ms</div></div>
      <div class="kpi"><div class="kpi-label">Working Directory</div><div class="kpi-val" style="font-size:12px;">${escapeHtml(trace.working_dir)}</div></div>
    `;
    if (trace.compile_step) {
      els.traceCompileBox.hidden = false;
      els.traceCompilePre.textContent = JSON.stringify(trace.compile_step, null, 2);
    } else {
      els.traceCompileBox.hidden = true;
    }
    els.traceStderrPre.textContent = trace.stderr?.trim() ? trace.stderr : "(empty stderr)";
    els.traceStdoutPre.textContent = `Command: ${trace.command_display || ""}\n\n${trace.stdout || "(empty stdout)"}`;

    renderHistory();
  }

  function renderHistory() {
    if (!state.history.length) {
      els.historyTableWrap.innerHTML = `<p class="muted">No runs recorded in this session.</p>`;
      return;
    }
    const rows = state.history
      .map((item, idx) => {
        const t = item.ipc_trace || {};
        return `
          <tr class="history-row" data-hist-idx="${idx}">
            <td class="mono">${escapeHtml(item.timestamp)}</td>
            <td class="mono">${escapeHtml(t.module_id)}</td>
            <td>${escapeHtml(t.language)}</td>
            <td class="num">${escapeHtml(t.duration_ms)} ms</td>
            <td class="num">${escapeHtml(t.exit_code)}</td>
            <td>${item.ok ? "OK" : "Error"}</td>
          </tr>`;
      })
      .join("");
    els.historyTableWrap.innerHTML = `
      <table class="data-table">
        <thead><tr><th>Time</th><th>Module</th><th>Language</th><th class="num">Latency</th><th class="num">Exit</th><th>Status</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;

    els.historyTableWrap.querySelectorAll(".history-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        const item = state.history[Number(tr.dataset.histIdx)];
        if (item) renderRunOutcome(item);
      });
    });
  }

  async function loadDatasetPreview(relPath) {
    const res = await fetch(`/api/dataset?path=${encodeURIComponent(relPath)}`);
    const data = await res.json();
    if (!res.ok) {
      els.datasetTableWrap.innerHTML = `<div class="alert-error">${escapeHtml(data.error || "Failed to load dataset")}</div>`;
      return;
    }
    const counts = Object.entries(data.class_counts || {})
      .map(([k, v]) => `${k}: ${v}`)
      .join(" · ") || "—";
    els.datasetSummary.innerHTML = `
      <div class="kpi is-accent"><div class="kpi-label">Active Dataset</div><div class="kpi-val" style="font-size:15px;">${escapeHtml(data.name)}</div></div>
      <div class="kpi"><div class="kpi-label">Total Rows</div><div class="kpi-val">${escapeHtml(data.total_rows)}</div></div>
      <div class="kpi"><div class="kpi-label">Attributes</div><div class="kpi-val">${escapeHtml((data.columns || []).length)}</div></div>
      <div class="kpi"><div class="kpi-label">Load-Shedding Balance</div><div class="kpi-val" style="font-size:15px;">${escapeHtml(counts)}</div></div>
    `;
    const cols = data.columns || [];
    const ths = cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
    const trs = (data.rows || [])
      .map((r) => `<tr>${cols.map((c) => `<td class="mono">${escapeHtml(r[c])}</td>`).join("")}</tr>`)
      .join("");
    els.datasetTableWrap.innerHTML = `
      <table class="data-table">
        <thead><tr>${ths}</tr></thead>
        <tbody>${trs}</tbody>
      </table>`;
  }

  async function refreshRegistry() {
    const res = await fetch("/api/registry");
    const reg = await res.json();
    state.registry = reg;
    if (!state.selectedModuleId && reg.modules?.length) {
      state.selectedModuleId = reg.modules[0].id;
    }
    els.contractPre.textContent = JSON.stringify(reg.contract || {}, null, 2);
    els.registryPre.textContent = JSON.stringify(reg, null, 2);
    renderStatusPills();
    renderModules();
    renderParams();
    renderCommandPreview();
  }

  async function runActiveModule() {
    const mod = getSelectedModule();
    if (!mod) return;
    els.btnRun.disabled = true;
    els.btnRun.textContent = "Executing…";
    try {
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          module_id: mod.id,
          dataset: state.selectedDataset,
          params: ensureModuleParams(mod),
        }),
      });
      const payload = await res.json();
      const entry = {
        ...payload,
        timestamp: new Date().toLocaleTimeString(),
      };
      state.history.unshift(entry);
      if (state.history.length > 15) state.history.pop();
      renderRunOutcome(entry);
      await refreshRegistry();
    } catch (err) {
      els.resultsEmpty.hidden = true;
      els.resultsError.hidden = false;
      els.resultsError.textContent = `Request failed: ${err.message}`;
    } finally {
      els.btnRun.disabled = false;
      els.btnRun.textContent = "Execute Module";
    }
  }

  async function compileActiveModule() {
    const mod = getSelectedModule();
    if (!mod) return;
    els.btnCompile.disabled = true;
    els.btnCompile.textContent = "Compiling…";
    try {
      const res = await fetch("/api/compile", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ module_id: mod.id }),
      });
      const payload = await res.json();
      const entry = {
        ok: payload.ok,
        error: payload.ok ? null : payload.stderr || "Compilation failed",
        result: null,
        ipc_trace: {
          module_id: mod.id,
          language: mod.language,
          command_display: payload.command_display,
          working_dir: payload.working_dir,
          exit_code: payload.exit_code,
          duration_ms: payload.duration_ms,
          compile_step: payload,
          stdout: payload.stdout || "",
          stderr: payload.stderr || "",
        },
        timestamp: new Date().toLocaleTimeString(),
      };
      state.history.unshift(entry);
      renderRunOutcome(entry);
      if (payload.ok) {
        els.resultsError.hidden = true;
        els.resultsEmpty.hidden = false;
        els.resultsEmpty.innerHTML = `<h3>Compilation succeeded (${payload.duration_ms} ms)</h3><p>Click <strong>Execute Module</strong> to run ${escapeHtml(mod.name)}.</p>`;
      }
      await refreshRegistry();
    } finally {
      els.btnCompile.disabled = false;
      els.btnCompile.textContent = "Compile";
    }
  }

  async function init() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    els.datasetSelect.addEventListener("change", async () => {
      state.selectedDataset = els.datasetSelect.value;
      renderDatasets();
      renderStatusPills();
      renderCommandPreview();
      await loadDatasetPreview(state.selectedDataset);
    });
    els.btnRun.addEventListener("click", runActiveModule);
    els.btnCompile.addEventListener("click", compileActiveModule);

    const dsRes = await fetch("/api/datasets");
    const dsData = await dsRes.json();
    state.datasets = dsData.datasets || [];
    const defaultDs = state.datasets.find((d) => d.is_default);
    if (defaultDs) state.selectedDataset = defaultDs.path;
    renderDatasets();

    await refreshRegistry();
    await loadDatasetPreview(state.selectedDataset);
  }

  init().catch((err) => {
    els.statusPills.innerHTML = `<span class="pill pill-err">Init error: ${escapeHtml(err.message)}</span>`;
  });
})();
