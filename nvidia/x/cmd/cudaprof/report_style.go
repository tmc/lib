package main

import "github.com/tmc/lib/nvidia/internal/cudareport"

// Keep exported reports self-contained, including keyboard sorting.
const reportSortJS = `
  function makeSortable(tableId) {
    const table = document.getElementById(tableId);
    if (!table || !table.tHead || !table.tBodies.length) return;
    const body = table.tBodies[0];
    const headers = table.tHead.querySelectorAll('th[data-sortable]');
    for (const th of headers) {
      th.tabIndex = 0;
      th.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          th.click();
        }
      });
      th.addEventListener('click', () => {
        const asc = th.getAttribute('aria-sort') !== 'ascending';
        for (const h of headers) h.removeAttribute('aria-sort');
        th.setAttribute('aria-sort', asc ? 'ascending' : 'descending');
        const numeric = th.dataset.type === 'num';
        const rows = Array.from(body.rows, row => {
          const text = row.cells[th.cellIndex].dataset.sort || '';
          return {row, value: numeric ? parseFloat(text) : text};
        });
        rows.sort((a, b) => {
          // Keep unavailable observations last in either direction.
          const x = a.value, y = b.value;
          if (numeric && (Number.isNaN(x) || Number.isNaN(y))) return Number.isNaN(x) - Number.isNaN(y);
          const order = numeric ? x - y : x.localeCompare(y);
          return asc ? order : -order;
        });
        for (const item of rows) body.appendChild(item.row);
      });
    }
  }
`

const reportCSS = cudareport.CSS + `
th[aria-sort="ascending"]::after { content: " ▲"; }
th[aria-sort="descending"]::after { content: " ▼"; }
th[data-sortable] { user-select: none; }
tr:hover > td { background-color: rgba(66,145,225,.09); }
.table-wrap, .report-table { overflow-x: auto; }
.report-table table { min-width: 42rem; }
.report-table th { background: #edf3f9; color: #34485e; }
.report-table td, .report-table th { padding: .55rem .7rem; border: 0; border-bottom: 1px solid #dbe3ec; }
@media (max-width: 680px) {

  .section, .kpi-grid > *, .metrics-grid > * { min-width: 0; }
  .filter-row { flex-wrap: wrap; }
  .filter-input { min-width: 0; width: 100%; }
  .findings li { flex-wrap: wrap; }
  input, select, svg { max-width: 100%; }
}
`
