// Package cudareport defines the common presentation of offline CUDA reports.
package cudareport

// CSS is included inline so reports need no server or external resources.
const CSS = `
body {
  font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
  color: var(--text, var(--fg, #202124));
  background: var(--bg, white);
}
body:not(.listing) {
  box-sizing: border-box;
  max-width: 1440px;
  margin: 0 auto;
  padding: 0 20px 32px;
}
.report-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 16px;
  background: #f1f3f4;
  color: #202124;
  border-bottom: 1px solid #c8cdd1;
  padding: 9px 20px;
  margin: 0 -20px 16px;
}
.report-head strong, .report-head h1 {
  margin: 0;
  font-size: 21px;
  font-weight: 700;
  line-height: 26px;
  letter-spacing: -.6px;
}
.report-head > span, .header-title > span:first-of-type {
  color: #006d85;
  font-size: 14px;
  font-weight: 600;
}
h1 { font-size: 20px; line-height: 1.3; margin: 0 0 6px; }
h2, .section h2 {
  margin: 20px 0 8px;
  font-size: 16px;
  font-weight: 600;
  line-height: 1.35;
  letter-spacing: normal;
}
.section { min-width: 0; margin: 20px 0; }
.section > h2:first-child, .tl-controls h2 { margin-top: 0; }
.banner-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}
.notice {
  margin: 8px 0;
  padding: 8px 12px;
  background: #fff5dd;
  color: #673900;
  border-left: 3px solid #d18a12;
}
.kpi-grid, .kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 180px), 1fr));
  margin-bottom: 14px;
  border-block: 1px solid var(--border, #d3d9dd);
}
.kpi { padding: 10px 12px 10px 0; }
.kpi-label, .kpi-sub { color: var(--muted, #53636d); font-size: 13px; }
.kpi-val { font-size: 18px; font-weight: 600; }
.kpi-sub { font-size: 12px; }
body .card, body .table-wrap, body .badge, body .pill, body .tl-pill,
body .tl-wrap, body .dual-wrap, body .tl-canvas, body .fusion-chip,
body .btn, body input, body select, body details { border-radius: 2px; box-shadow: none; }
button.btn, .tl-btn, .tl-select {
  font: inherit;
  font-size: 13px;
  padding: 4px 9px;
  border: 1px solid var(--border, #c8cdd1);
  border-radius: 2px;
  background: var(--bg, white);
  color: inherit;
}
button.btn:hover:not(:disabled), .tl-btn:hover:not(:disabled) { background: var(--surface-2, #edf3f6); }
body table { font-size: 13px; border-collapse: collapse; }
body th, body td {
  padding: 7px 9px;
  border: 0;
  border-bottom: 1px solid var(--border, #dce2e6);
}
body th {
  background: var(--surface-2, var(--card, #edf3f6));
  color: var(--text, var(--fg, #34434b));
  font-size: 12px;
  font-weight: 600;
  letter-spacing: normal;
  text-transform: none;
}
tr:hover > td { background-color: rgba(0, 119, 150, .07); }
summary, button { cursor: pointer; }
:focus-visible { outline: 2px solid #007d9c; outline-offset: -2px; }
@media (max-width: 680px) {
  body:not(.listing) { padding: 0 12px 24px; }
  .report-head { padding: 8px 12px; margin-inline: -12px; }
}
`
