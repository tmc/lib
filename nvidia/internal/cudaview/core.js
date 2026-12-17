const listings = [];
let syncScroll = true, frame = 0, scrollSource = null, hoverLine = null;
function scheduleListings() {
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    if (scrollSource && syncScroll) {
      // Listings align on the source line at the top of the one scrolled;
      // where it names none, they keep the same relative position.
      const s = scrollSource, ratio = s.element.scrollTop / Math.max(1, s.element.scrollHeight - s.element.clientHeight), key = s.topSourceKey();
      for (const v of listings) if (v !== s && v.group === s.group) {
        const max = Math.max(0, v.element.scrollHeight - v.element.clientHeight), hit = key && v.indexes?.source.get(key);
        v.expectedScroll = Math.min(max, hit ? hit.values().next().value * 18 : ratio * max);
        v.element.scrollTop = v.expectedScroll;
      }
    }
    scrollSource = null;
    listings.forEach(v => v.render());
  });
}
function sourceKey(l) { return l.source_file && l.source_line ? l.source_file + ':' + l.source_line : ''; }
function spillTraceText(trace) {
  const lines=[];
  if(trace.sass_line) lines.push('SASS line '+trace.sass_line);
  if(trace.ptx_lines?.length) lines.push('PTX lines '+trace.ptx_lines.join(', '));
  for(const op of trace.origins||[]) {
    lines.push('Raw MLIR '+op.raw_line+' / Clean MLIR '+op.clean_line+'  '+op.operation);
    for(const p of op.source||[]) lines.push('  '+p.file+':'+p.line+(p.col?':'+p.col:''));
  }
  if(!trace.origins?.length) lines.push('No retained MLIR origin');
  else if(trace.origins.length>1) lines.push('Multiple operations share these source locations');
  return lines;
}
function traceIndexFor(views) {
  const index=new Map();
  for (const view of views) view.lines.forEach((line,position)=>{
    for (const key of line.trace_keys||[]) {
      if (!index.has(key)) index.set(key,[]);
      index.get(key).push({view,line,position});
    }
  });
  return index;
}

function followTrace(source,line,views,index) {
  const seen=new Set(), matches=new Map(), queue=[...(line.trace_keys||[])];
  for (let i=0;i<queue.length;i++) {
    const key=queue[i];
    if (seen.has(key)) continue;
    seen.add(key);
    for (const {view,line,position} of index.get(key)||[]) {
      if (!matches.has(view)) matches.set(view,new Map());
      const lines=matches.get(view);
      if (lines.has(line)) continue;
      lines.set(line,position);
      // Sample keys already connect every frame of that PC. Following
      // other keys on a shared IR line would link unrelated instructions.
      if (!key.startsWith('sample:')) queue.push(...(line.trace_keys||[]));
    }
  }
  for (const view of views) {
    const hits=matches.get(view);
    view.traceMatches=hits?new Set(hits.keys()):null;
    if (view!==source&&hits?.size) {
      view.expectedScroll=Math.min(Math.max(0,view.element.scrollHeight-view.element.clientHeight),hits.values().next().value*18);
      view.element.scrollTop=view.expectedScroll;
    }
  }
  return matches;
}

function traceBreadcrumb(line,tier,matches) {
  const crumb=document.getElementById('trace-breadcrumb'), parts=[], seen=new Set();
  if (!crumb) return;
  const frame=p=>p.file+':'+p.line+(p.col?':'+p.col:'');
  const add=text=>{if(!seen.has(text)){parts.push(text);seen.add(text);}};
  const frames=line.locations?.length?line.locations:line.spill_trace?.frames||[];
  for (const p of frames) {
    const text=frame(p);
    parts.push(text);
    seen.add(text);
  }
  for (const origin of line.spill_trace?.origins||[]) for (const p of origin.source||[]) add(frame(p));
  for (const [view,hits] of matches) {
    if (parts.length===0 && view.tier.language.startsWith('mlir')) {
      for (const match of hits.keys()) for (const p of match.locations||[]) add(frame(p));
    }
  }
  if (tier.language==='ptx') add('PTX:'+line.num);
  for (const n of line.spill_trace?.ptx_lines||[]) add('PTX:'+n);
  if (tier.language==='sass' && line.offset) add('SASS:'+formatPC(line.offset));
  for (const [view,hits] of matches) {
    const first=hits.keys().next().value;
    if (view.tier.language==='ptx' && !parts.some(x=>x.startsWith('PTX:'))) add('PTX:'+first.num);
    if (view.tier.language==='sass' && first.offset && !parts.some(x=>x.startsWith('SASS:'))) add('SASS:'+formatPC(first.offset));
  }
  crumb.textContent=parts.join(' → ');
}
function formatPC(offset) {return '0x'+offset.replace(/^0x/,'').padStart(4,'0');}

function installSpillBar(viewFor,isSpill,refresh) {
  const filter=document.getElementById('spill-filter'), prev=document.getElementById('prev-spill'), next=document.getElementById('next-spill');
  let filtered=false;
  function jump(step) {
    const view=viewFor();
    if (!view) return;
    const indexes=view.lines.flatMap((line,i)=>isSpill(line)?[i]:[]);
    if (!indexes.length) return;
    const before=indexes.filter(i=>i<view.selected).length;
    const after=indexes.findIndex(i=>i>view.selected);
    const i=step<0?(before?indexes[before-1]:indexes.at(-1)):(after<0?indexes[0]:indexes[after]);
    view.reveal?.();
    view.go(i);
  }
  filter.onclick=()=>{filtered=!filtered;filter.setAttribute('aria-pressed',filtered);refresh();};
  prev.onclick=()=>jump(-1);
  next.onclick=()=>jump(1);
  document.addEventListener('keydown',event=>{
    if (event.defaultPrevented || event.ctrlKey || event.altKey || event.metaKey ||
        event.target.closest?.('input, textarea, select, [contenteditable]')) return;
    if (event.key==='['||event.key===']') {event.preventDefault();jump(event.key==='['?-1:1);}
  });
  return {
    filtered:()=>filtered,
    update(count) {
      filter.textContent='Spills ('+count+')';
      filter.disabled=prev.disabled=next.disabled=count===0;
    }
  };
}

class Listing {
  constructor(element, group) {
    this.element = element; this.group = group; this.lines = []; this.selected = -1;
    element.tabIndex = 0; element.setAttribute('role','listbox');
    element.addEventListener('pointerleave',()=>{hoverLine=null;scheduleListings();});
    this.table = document.createElement('div'); this.table.className = 'code-table'; element.replaceChildren(this.table);
    element.addEventListener('scroll', () => {
      if (this.expectedScroll == null || Math.abs(element.scrollTop - this.expectedScroll) > 1) scrollSource = this;
      this.expectedScroll = null; scheduleListings();
    });
    element.addEventListener('keydown', e => {
      if (!['ArrowDown','ArrowUp'].includes(e.key)) return;
      e.preventDefault(); this.go(Math.max(0, Math.min(this.lines.length-1, this.selected + (e.key === 'ArrowDown' ? 1 : -1))));
    });
    this.observer = new ResizeObserver(scheduleListings); this.observer.observe(element); listings.push(this);
  }
  destroy() {
    this.observer.disconnect();
    listings.splice(listings.indexOf(this),1);
    if (scrollSource === this) scrollSource = null;
  }
  set(tier) {
    hoverLine = null;
    this.element.setAttribute('aria-label', [tier.name, tier.file_name].filter(Boolean).join(' · ') || 'Instructions');
    this.tier = tier; this.lines = tier.lines || []; this.selected = -1; this.traceMatches = null; this.indexes = {};
    let width = 0;
    for (const k of ['opcode','semantic_tag','offset','source']) this.indexes[k] = new Map();
    this.lines.forEach((l,i) => {
      width = Math.max(width,l.text.length);
      for (const k of Object.keys(this.indexes)) {
        const value = k === 'source' ? sourceKey(l) : l[k]; if (!value) continue;
        if (!this.indexes[k].has(value)) this.indexes[k].set(value,new Set());
        this.indexes[k].get(value).add(i);
      }
    });
    this.table.style.height = this.lines.length * 18 + 'px';
    this.table.style.width = Math.max(100,width*7+260) + 'px';
    this.element.scrollTop = 0; scheduleListings();
  }
  topSourceKey() {
    const top = Math.floor(this.element.scrollTop / 18);
    for (let i = top; i < Math.min(this.lines.length, top + 200); i++) { const k = sourceKey(this.lines[i]); if (k) return k; }
    return '';
  }
  go(i) {
    if (i < 0 || i >= this.lines.length) return;
    this.selected = i;
    if (this.onSelect) this.expectedScroll=Math.min(Math.max(0,this.element.scrollHeight-this.element.clientHeight),i*18);
    this.element.scrollTop = i*18;
    this.onSelect?.(this.lines[i]); inspectLine(this.lines[i],this.tier); scheduleListings();
  }
  render() {
    const start = Math.max(0,Math.floor(this.element.scrollTop/18)-50);
    const end = Math.min(this.lines.length,Math.ceil((this.element.scrollTop+this.element.clientHeight)/18)+50);
    const fragment = document.createDocumentFragment();
    for (let i=start;i<end;i++) {
      const l=this.lines[i], row=document.createElement('div'); row.className='code-row'; if(l.diff_type)row.classList.add('row-'+l.diff_type); row.style.top=i*18+'px';
      row.setAttribute('aria-posinset',i+1);
      row.setAttribute('aria-setsize',this.lines.length);
      row.setAttribute('role','option'); row.setAttribute('aria-selected',i===this.selected);
      if (i===this.selected) row.classList.add('selected');
      if (this.traceMatches?.has(l)) row.classList.add('highlight-srcline');
      if (hoverLine) for (const [k,cls] of [['opcode','highlight-match'],['semantic_tag','highlight-semtag'],['source','highlight-srcline']]) {
        const value=k==='source'?sourceKey(hoverLine):hoverLine[k];
        if (value && this.indexes[k].get(value)?.has(i)) row.classList.add(cls);
      }
      const number=document.createElement('div'); number.className='line-num'; number.textContent=l.num;
      const content=document.createElement('div'); content.className='line-content'; content.textContent=l.text;
      if (l.launch_kernel) {const launch=document.createElement('button');launch.className='badge-launch';launch.textContent='Launch: '+l.launch_kernel;launch.addEventListener('click',e=>{e.stopPropagation();onKernelChange(l.launch_kernel);});content.prepend(launch);}
      if (l.rollup?.sass || l.added_spills) {
        const badge=document.createElement('span');
        badge.className='badge-reg spill-rollup';
        const r=l.rollup||{};
        badge.textContent=l.added_spills?'+'+l.added_spills+' spills':
          [r.sass+' SASS',r.stl&&r.stl+' STL',r.ldl&&r.ldl+' LDL'].filter(Boolean).join(' · ');
        content.prepend(badge);
      }
      if (l.new_spill) {
        const badge=document.createElement('span');
        badge.className='badge-reg';
        badge.textContent='+'+l.local_memory_type;
        content.prepend(badge);
      }
      if (Number.isFinite(l.stall_pct) && l.stall_pct > 0) {
        const heat=document.createElement('span');
        heat.className='badge-reg stall-sample-badge';
        heat.textContent=(l.stall_pct<0.01?'<0.01':l.stall_pct.toFixed(2))+'% stall';
        heat.title=l.stall_tooltip||'Share of kernel PC samples';
        heat.style.setProperty('--stall-heat',Math.min(l.stall_pct,100)+'%');
        content.prepend(heat);
      }
      if (Number.isFinite(l.stall_delta)) {
        const delta=document.createElement('span');
        delta.className='badge-reg stall-delta-badge';
        delta.textContent=(l.stall_delta>0?'+':'')+l.stall_delta.toFixed(2)+' pp';
        delta.title='Candidate minus baseline share of kernel PC samples';
        content.prepend(delta);
      }
      if (l.pressure) {const badge=document.createElement('span');badge.className='badge-reg';badge.textContent=l.pressure;content.prepend(badge);}
      content.title=[l.hover_doc,l.pressure_tooltip,l.stall_tooltip,l.remark_tooltip].filter(Boolean).join('\n');
      row.append(number,content);
      row.addEventListener('click',()=>{this.selected=i;this.onSelect?.(l);inspectLine(l,this.tier);scheduleListings();});
      row.addEventListener('pointerenter',()=>{if(hoverLine!==l){hoverLine=l;scheduleListings();}});
      fragment.append(row);
    }
    this.table.replaceChildren(fragment);
  }
}
