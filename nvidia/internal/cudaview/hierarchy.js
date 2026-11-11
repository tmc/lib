// renderHierarchy draws the memory-hierarchy record of kernel: one row per
// level with a capacity bar, the share one CTA declares, and the bytes the
// kernel moved. A value read from a run, the CUBIN or a probed device is
// drawn solid; a planned or datasheet value is hatched, and an unavailable
// one is grey and says why. A record may be absent: the panel then says so.
function renderHierarchy(kernel) {
  const panel = document.getElementById('hierarchyPanel');
  if (!panel) return;
  const body = document.getElementById('hierarchyBody');
  const rec = (activeData.hierarchy || {})[kernel];
  document.getElementById('hierarchyKernel').textContent = kernel || '(no kernel selected)';
  body.replaceChildren();
  if (!rec) {
    body.append(hierEl('div', 'hier-note', kernel ? 'No hierarchy record for this kernel: the capture holds no CUBIN or SASS for it.' : 'Select a kernel to see how it uses each memory level.'));
    return;
  }
  const solid = b => b === 'measured' || b === 'compiled' || b === 'probed';
  const fmt = c => {
    if (!c || c.basis === 'unavailable') return 'unavailable';
    const v = Number.isInteger(c.value) ? c.value.toLocaleString('en-US') : c.value.toFixed(2);
    return v + ' ' + (c.unit || '');
  };
  const cellSpan = (label, c) => {
    const s = hierEl('span', 'hier-cell ' + (c.basis === 'unavailable' ? 'hier-unavail' : solid(c.basis) ? 'hier-solid' : 'hier-soft'));
    s.append(hierEl('span', 'hier-label', label + ' '), hierEl('span', 'hier-value', fmt(c)), hierEl('span', 'hier-basis', c.basis));
    s.title = c.basis === 'unavailable' ? c.reason : c.source;
    if (c.basis === 'unavailable') s.append(hierEl('span', 'hier-why', c.reason));
    else if (!solid(c.basis)) s.append(hierEl('span', 'hier-why', c.basis === 'table' ? 'datasheet value no device confirmed' : 'from a plan or launch configuration, not the binary'));
    return s;
  };
  body.append(hierEl('div', 'hier-note', 'Arch ' + rec.arch + '. Solid: measured, compiled or probed. Hatched: planned or datasheet. Grey: unavailable, with the reason.'));
  for (const l of rec.levels) {
    const row = hierEl('div', 'hier-row');
    row.append(hierEl('div', 'hier-name', l.level));
    const bar = hierEl('div', 'hier-bar');
    const cap = l.capacity, dec = l.declared;
    if (cap.basis === 'unavailable') bar.classList.add('hier-bar-unknown');
    else if (!solid(cap.basis)) bar.classList.add('hier-bar-soft');
    if (cap.basis !== 'unavailable' && dec.basis !== 'unavailable' && cap.unit === dec.unit && cap.value > 0) {
      const fill = hierEl('div', 'hier-fill' + (solid(dec.basis) ? '' : ' hier-fill-soft'));
      fill.style.width = Math.min(100, dec.value / cap.value * 100) + '%';
      fill.title = 'declared ' + fmt(dec) + ' of ' + fmt(cap) + ' (' + (dec.value / cap.value * 100).toFixed(1) + '%)';
      bar.append(fill);
      for (const r of l.regions || []) {
        if (r.unit !== cap.unit) continue;
        const m = hierEl('div', 'hier-region');
        m.style.left = Math.min(100, r.offset / cap.value * 100) + '%';
        m.style.width = Math.max(0.3, Math.min(100, r.size / cap.value * 100)) + '%';
        m.title = r.name + ': ' + r.size + ' ' + r.unit + ' at ' + r.offset + (r.first_stage || r.last_stage ? ', stages ' + r.first_stage + '-' + r.last_stage : '') + ' (' + r.basis + ')';
        bar.append(m);
      }
    } else if (cap.basis !== 'unavailable' && cap.value === 0) {
      bar.append(hierEl('span', 'hier-bar-text', 'none on this device'));
    }
    row.append(bar);
    const cells = hierEl('div', 'hier-cells');
    cells.append(cellSpan('capacity', cap), cellSpan('declared', dec), cellSpan('moved', l.moved));
    if (l.use) cells.append(hierEl('span', 'hier-cell hier-solid', 'use: ' + l.use + (l.use === 'used' && dec.basis === 'unavailable' ? ' (size unavailable)' : '')));
    for (const d of l.details || []) cells.append(cellSpan(d.name, d));
    row.append(cells);
    if ((l.regions || []).length) {
      const t = hierEl('table', 'hier-regions');
      t.append(hierTr('th', ['region', 'offset', 'size', 'stages', 'basis']));
      for (const r of l.regions) t.append(hierTr('td', [r.name + (r.dynamic ? ' (dynamic)' : ''), r.offset + ' ' + r.unit, r.size + ' ' + r.unit, (r.first_stage || r.last_stage) ? r.first_stage + '-' + r.last_stage : '', r.basis]));
      row.append(t);
    }
    body.append(row);
  }
}
function hierEl(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function hierTr(cell, values) { const r = document.createElement('tr'); for (const v of values) r.append(hierEl(cell, '', String(v))); return r; }
