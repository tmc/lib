package main

const indexHTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OTR + chDB Trace Explorer</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #161a23;
    --border: #262c3a;
    --text: #e6e9ef;
    --muted: #8b94a8;
    --accent: #4c9aff;
    --ok: #3fb950;
    --err: #f85149;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    height: 100vh;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    gap: 12px;
  }
  header h1 {
    margin: 0;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.2px;
  }
  .badges {
    display: flex;
    gap: 8px;
    align-items: center;
    font-size: 12px;
  }
  .badge {
    padding: 3px 8px;
    border-radius: 4px;
    background: #1f2533;
    border: 1px solid var(--border);
    color: var(--muted);
    font-family: var(--mono);
  }
  .badge strong { color: var(--text); }
  a.btn {
    color: var(--accent);
    text-decoration: none;
    font-size: 12px;
    padding: 4px 10px;
    border: 1px solid var(--accent);
    border-radius: 4px;
  }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    min-height: 0;
  }
  .pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    border-right: 1px solid var(--border);
  }
  .pane:last-child { border-right: none; }
  .pane-head {
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
    background: #131720;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }
  iframe {
    flex: 1;
    width: 100%;
    border: none;
    background: #fff;
  }
  .sql-panel {
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }
  .presets {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .presets button, .run-btn {
    background: #1f2533;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 11px;
    cursor: pointer;
  }
  .presets button:hover { border-color: var(--accent); color: var(--accent); }
  .presets button.preset-highlight {
    border-color: var(--ok);
    color: var(--ok);
  }
  .presets button.preset-highlight:hover {
    background: #172a20;
    color: #56d364;
  }
  .run-btn {
    background: var(--accent);
    border-color: var(--accent);
    color: #0b0e14;
    font-weight: 600;
    padding: 6px 14px;
    font-size: 12px;
  }
  textarea {
    width: 100%;
    height: 92px;
    background: #0b0e14;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 8px;
    font-family: var(--mono);
    font-size: 12px;
    resize: vertical;
  }
  .toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .status {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }
  .status.err { color: var(--err); }
  .status.ok { color: var(--ok); }
  .results {
    flex: 1;
    overflow: auto;
    border: 1px solid var(--border);
    border-radius: 4px;
    background: #0b0e14;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 11px;
  }
  th, td {
    text-align: left;
    padding: 5px 8px;
    border-bottom: 1px solid #1c2130;
    white-space: nowrap;
  }
  th {
    position: sticky;
    top: 0;
    background: #161a23;
    color: var(--muted);
  }
  .tables-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    font-family: var(--mono);
    font-size: 11px;
  }
  .tbl-chip {
    padding: 2px 6px;
    border-radius: 3px;
    background: #181d29;
    border: 1px solid var(--border);
    color: var(--muted);
    cursor: pointer;
  }
  .tbl-chip:hover { color: var(--text); border-color: var(--accent); }
</style>
</head>
<body>
<header>
  <h1>OTR + chDB GPU Trace &amp; Session Explorer</h1>
  <div class="badges">
    <span class="badge">backend: <strong>__BACKEND__</strong></span>
    <span class="badge">db: <strong>__DATABASE__</strong></span>
    <span class="badge">policy: <strong>readonly</strong></span>
    <a class="btn" href="/otr/" target="_blank" rel="noopener">Open Full OTR UI &rarr;</a>
  </div>
</header>
<main>
  <section class="pane">
    <div class="pane-head">
      <span>OTR Interactive Trace Waterfall (<code>/otr/</code>)</span>
      <span>DuckDB Span Store + OTLP Receiver</span>
    </div>
    <iframe src="/otr/" title="OTR Trace Visualizer"></iframe>
  </section>
  <section class="pane">
    <div class="pane-head">
      <span>chDB Read-Only SQL Explorer (<code>/api/query</code>)</span>
      <span>SELECT / DESCRIBE / EXPLAIN ESTIMATE</span>
    </div>
    <div class="sql-panel">
      <div id="tables" class="tables-strip">Loading tables...</div>
      <div class="presets">
        <button data-sql="SELECT SpanName, ServiceName, Duration, event_id FROM otel_traces ORDER BY Duration DESC LIMIT 12">Top GPU Spans</button>
        <button data-sql="SELECT SpanName, Duration, event_id FROM otel_traces WHERE SpanName LIKE 'nccl.%' ORDER BY Duration DESC">NCCL Collectives</button>
        <button data-sql="SELECT run_id, generation_id, serving_generation_id, eligible, sample_count, binary_sha256, stage_wall_start_ns FROM receipts">Receipts &amp; Generations</button>
        <button data-sql="SELECT hypothesis_id, status, confidence, title FROM hypotheses ORDER BY confidence DESC">Hypotheses</button>
        <button data-sql="SELECT run_id, generation_id, attempt_index, run_kind, eligible, status, duration_ms, throughput_tok_s FROM attempts ORDER BY attempt_index ASC">Attempts</button>
        <button data-sql="SELECT cell_id, batch_size, seq_len, tp_size, ttft_ms, tpot_ms, nccl_fraction_pct FROM probe_cells">Probe Cells</button>
        <button class="preset-highlight" data-sql="SELECT rule_id, rule_version, device, kernel_class, outcome, verified_gain, attempt_id, receipt_id FROM advise_outcomes WHERE outcome = 'helped' ORDER BY verified_gain DESC LIMIT 20">Advice That Worked</button>
        <button data-sql="SELECT rule_id, rule_version, device, kernel_class, COUNT(*) AS n, AVG(verified_gain) AS avg_gain FROM advise_outcomes WHERE outcome = 'helped' GROUP BY rule_id, rule_version, device, kernel_class ORDER BY avg_gain DESC LIMIT 20">Advice Wins (n)</button>
        <button data-sql="SELECT finding_id, rule_id, kernel, source_loc, device, kernel_class, bound_class FROM advise_findings ORDER BY surfaced_at_ns DESC LIMIT 20">Advise Findings</button>
        <button data-sql="SELECT feedback_id, finding_id, rule_id, kind, note, evidence, actor FROM advise_feedback ORDER BY recorded_at_ns DESC LIMIT 20">Advise Review Queue</button>
        <button data-sql="DESCRIBE otel_traces">DESCRIBE</button>
        <button data-sql="EXPLAIN ESTIMATE SELECT * FROM otel_traces">EXPLAIN ESTIMATE</button>
      </div>
      <textarea id="sql">SELECT SpanName, ServiceName, Duration, event_id FROM otel_traces ORDER BY Duration DESC LIMIT 12</textarea>
      <div class="toolbar">
        <button id="run" class="run-btn">Run Read-Only Query</button>
        <span id="status" class="status">Ready</span>
      </div>
      <div class="results" id="results"></div>
    </div>
  </section>
</main>
<script>
async function loadTables() {
  const el = document.getElementById('tables');
  try {
    const res = await fetch('/api/tables?include_detailed_columns=false');
    const data = await res.json();
    el.innerHTML = '';
    for (const t of data.tables || []) {
      const chip = document.createElement('span');
      chip.className = 'tbl-chip';
      chip.textContent = t.name + ' (' + t.row_count + ')';
      chip.onclick = () => {
        const ref = t.name.includes('.') ? '` + "`" + `' + t.name + '` + "`" + `' : t.name;
        document.getElementById('sql').value = 'SELECT * FROM ' + ref + ' LIMIT 20';
        runQuery();
      };
      el.appendChild(chip);
    }
  } catch (e) {
    el.textContent = 'Failed to load tables: ' + e;
  }
}

async function runQuery() {
  const sql = document.getElementById('sql').value;
  const status = document.getElementById('status');
  const results = document.getElementById('results');
  status.className = 'status';
  status.textContent = 'Running...';
  try {
    const res = await fetch('/api/query', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({sql})
    });
    const data = await res.json();
    if (!res.ok) {
      status.className = 'status err';
      status.textContent = data.error || ('HTTP ' + res.status);
      results.innerHTML = '';
      return;
    }
    status.className = 'status ok';
    status.textContent = data.row_count + ' rows in ' + data.elapsed_ms.toFixed(2) + ' ms (' + data.backend + ')';
    renderTable(results, data.columns || [], data.rows || []);
  } catch (e) {
    status.className = 'status err';
    status.textContent = String(e);
  }
}

function renderTable(container, cols, rows) {
  const tbl = document.createElement('table');
  const thead = document.createElement('thead');
  const hr = document.createElement('tr');
  for (const c of cols) {
    const th = document.createElement('th');
    th.textContent = c.name + (c.type ? ' : ' + c.type : '');
    hr.appendChild(th);
  }
  thead.appendChild(hr);
  tbl.appendChild(thead);

  const tbody = document.createElement('tbody');
  for (const r of rows) {
    const tr = document.createElement('tr');
    for (const c of cols) {
      const td = document.createElement('td');
      const v = r[c.name];
      td.textContent = typeof v === 'object' && v !== null ? JSON.stringify(v) : String(v ?? '');
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  tbl.appendChild(tbody);
  container.innerHTML = '';
  container.appendChild(tbl);
}

document.getElementById('run').onclick = runQuery;
for (const btn of document.querySelectorAll('.presets button')) {
  btn.onclick = () => {
    document.getElementById('sql').value = btn.dataset.sql;
    runQuery();
  };
}
loadTables();
runQuery();
</script>
</body>
</html>
`
