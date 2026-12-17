function hydrate(data) {
 for (const line of data.lines || []) {
  const t=data.sources;
  line.spill_trace=line.spill_ref?JSON.parse(t[line.spill_ref]):null;
  line.trace_keys=line.trace_ref?JSON.parse(t[line.trace_ref]):[];
  line.locations=line.location_ref?JSON.parse(t[line.location_ref]):[];line.text=t[line.source||0];line.kernel=t[line.kernel_ref||0];line.source_file=t[line.file_ref||0];line.hover_doc=t[line.doc||0];line.pressure_tooltip=t[line.pressure_doc||0];line.stall_tooltip=t[line.stall_doc||0];line.remark_tooltip=t[line.remark_doc||0];
 }
 for (const tiers of [data.tiers,...Object.values(data.kernel_tiers||{})])
  for (const tier of tiers||[]) tier.lines=(tier.ranges||[]).flatMap(([start,end])=>data.lines.slice(start,end));
}
hydrate(viewData);
let activeData=viewData;
let searchMatches=[],searchPosition=-1;
let mainListings=[], traceIndex=new Map();
let currentKernel='';
const spillBar=installSpillBar(()=>mainListings.find(v=>v.tier.language==='sass'),l=>!!l.spill_kind,
  ()=>onKernelChange(currentKernel));
function onModuleChange(i) {
 activeData=i===0?viewData:viewData.modules[i].data;
 if (!activeData.tiers[0]?.lines) hydrate(activeData);
 const select=document.getElementById('kernelSelect');select.replaceChildren(new Option('All kernels',''));
 Object.keys(activeData.kernel_tiers||{}).forEach(k=>select.add(new Option(k,k)));
 document.getElementById('analysisStatus').textContent=(activeData.diagnostics||[]).join(' ');
 buildListings(activeData.tiers);
 onKernelChange('');
}
function inspectLine(l,t) { document.getElementById('inspector').textContent=t.file_name+':'+l.num+'\n'+l.text+'\n'+[l.kernel, l.opcode, l.predicate, l.operands, l.encoding, l.source_file ? l.source_file+':'+l.source_line : '',l.raw_line && l.raw_line!==l.num ? 'Raw MLIR line '+l.raw_line : '',...(l.locations||[]).map(p=>p.file+':'+p.line+(p.col?':'+p.col:'')),l.hover_doc,l.pressure_tooltip,l.stall_tooltip,l.remark_tooltip,...(l.spill_trace?spillTraceText(l.spill_trace):[])].filter(Boolean).join('\n'); }
function toggleSyncScroll() {syncScroll=!syncScroll;document.getElementById('syncScrollBtn').textContent='Sync scroll: '+(syncScroll?'on':'off');}
function showTab(i) {
 document.querySelectorAll('.tier-column').forEach((c,j)=>c.classList.toggle('tab-active',i===j));
 document.querySelectorAll('#tabBar button').forEach((button,j)=>{
   button.classList.toggle('active',i===j);
   button.setAttribute('aria-pressed',String(i===j));
 });
 document.getElementById('listingSelect').selectedIndex=i;
 scheduleListings();
}
document.getElementById('search').addEventListener('keydown',event=>{
 if(event.key==='Enter') searchListings();
});
document.getElementById('location').addEventListener('keydown',event=>{
 if(event.key==='Enter') goToLine();
});
function renderLimiterBanner(kernel) {
  const banner=document.getElementById('limiter-banner');
  const verdict=activeData.limiter;
  banner.hidden=!verdict || !!(kernel && verdict.kernel!==kernel);
  if (banner.hidden) return;
  const label=document.createElement('strong');
  label.textContent='Limiter verdict';
  const summary=document.createElement('span');
  summary.textContent=verdict.kernel+' · '+verdict.limiter+' · confidence '+verdict.confidence.toFixed(2);
  banner.replaceChildren(label,summary);
  for (const action of (verdict.actions||[]).slice(0,3)) {
    const item=document.createElement('span');
    item.className='limiter-actions';
    item.textContent=action.id;
    item.title=action.text;
    banner.append(item);
  }
}
function onKernelChange(name) {
  currentKernel=name;
  renderLimiterBanner(name);
  document.getElementById('kernelSelect').value=name;
  const tiers=activeData.kernel_tiers?.[name]||activeData.tiers;
  tiers.forEach((t,i)=>{mainListings[i].set(spillBar.filtered()&&t.language==='sass'?{...t,lines:t.lines.filter(l=>l.spill_kind)}:t);document.querySelector('#tier-col-'+i+' .tier-filename').textContent=t.file_name||'not in capture';});
  document.body.classList.toggle('no-code', !tiers.some(t=>t.lines.length));
  const spills=tiers.flatMap(t=>(t.lines||[]).filter(l=>l.spill_kind));
  const related=spills.filter(l=>l.spill_trace?.origins?.length).length;
  document.getElementById('spill-summary').textContent=spills.length?
    spills.length+' local-memory instructions · '+related+' linked to MLIR':'';
  spillBar.update(spills.length);
  traceIndex=traceIndexFor(mainListings);
  document.getElementById('trace-breadcrumb').textContent='';
  showTab(Math.max(0,tiers.findIndex(t=>t.lines.length)));
  document.getElementById('inspector').textContent='Select an instruction';
  searchMatches=[];searchPosition=-1;
  document.getElementById('searchStatus').textContent='';
  renderHierarchy(name);
}

function searchListings() {
 const q=document.getElementById('search').value;searchMatches=[];searchPosition=-1;
 for(const view of mainListings) view.lines.forEach((line,i)=>{if(q&&line.text.includes(q))searchMatches.push({view,i});});
 nextSearch(1);
}
function nextSearch(direction) {
 if(searchMatches.length){searchPosition=(searchPosition+direction+searchMatches.length)%searchMatches.length;const hit=searchMatches[searchPosition];showTab(mainListings.indexOf(hit.view));hit.view.go(hit.i);}
 document.getElementById('searchStatus').textContent=searchMatches.length?(searchPosition+1)+' of '+searchMatches.length+' matches':'0 matches';
}
function goToLine() {
  const value=document.getElementById('location').value.trim(),v=mainListings[Number(document.getElementById('listingSelect').value)];
  const i=value.startsWith('0x')?v.lines.findIndex(l=>l.offset&&parseInt(l.offset,16)===Number(value)):v.lines.findIndex(l=>l.num===Number(value));
  if(i>=0){showTab(mainListings.indexOf(v));v.go(i);}
  document.getElementById('searchStatus').textContent=i<0?'Location not found':'Line '+v.lines[i].num;
}
async function copyRange() {
  const v=mainListings[Number(document.getElementById('listingSelect').value)],from=Number(document.getElementById('rangeFrom').value),to=Number(document.getElementById('rangeTo').value);
  const text=v.lines.filter(l=>l.num>=from&&l.num<=to).map(l=>l.text).join('\n');
  try{await navigator.clipboard.writeText(text);document.getElementById('searchStatus').textContent='Copied';}
  catch{document.getElementById('inspector').textContent=text;document.getElementById('searchStatus').textContent='Clipboard unavailable; copy inspector text';}
}
// Walk the connected trace graph so an explicit SASS→PTX link and a
// PTX→MLIR source link also work when starting from either end.
function selectTrace(source,line) {
  const matches=followTrace(source,line,mainListings,traceIndex);
  traceBreadcrumb(line,source.tier,matches);
  const crumb=document.getElementById('trace-breadcrumb');
  for(const [view,hits] of matches) {
    if(view===source)continue;
    const first=hits.keys().next().value;
    const a=document.createElement('a');
    a.textContent=view.tier.name+' '+first.num+(hits.size>1?' ('+hits.size+' matches)':'');
    a.href=lineURL(mainListings.indexOf(view),first.num);
    crumb.append(a);
  }
  const link=document.createElement('a');
  if(!matches.size && source.tier.language==='sass')crumb.append(' · No recorded source mapping');
  link.textContent='Link to line '+line.num;
  link.href=lineURL(mainListings.indexOf(source),line.num);
  crumb.append(link);
}

function lineURL(tier,line) {
  return '#'+new URLSearchParams({
    module: document.getElementById('moduleSelect')?.selectedIndex || 0,
    kernel: currentKernel, tier, line
  });
}

// Index only retained sample links. The URL uses the full module listing.
let sampleIndex;
function sampleLinks(row) {
  if(!sampleIndex) {
    sampleIndex=new Map();
    const modules=[viewData,...(viewData.modules||[]).slice(1).map(m=>m.data)];
    modules.forEach((data,module)=>data.tiers.forEach((t,tier)=>{
      for(const [start,end] of t.ranges||[])for(let i=start;i<end;i++){
        const line=data.lines[i];
        if(!line.trace_ref)continue;
        for(const key of JSON.parse(data.sources[line.trace_ref])){
          if(!key.startsWith('sample:'))continue;
          if(!sampleIndex.has(key))sampleIndex.set(key,[]);
          sampleIndex.get(key).push({label:t.name+' '+line.num,href:'#'+new URLSearchParams({module,tier,line:line.num})});
        }
      }
    }));
  }
  return sampleIndex.get('sample:'+row.Module+':'+row.Name+':'+row.PC)||[];
}

function revealLocation() {
  const params=new URLSearchParams(window.location.hash.slice(1));
  if (!params.has('line') || !params.has('tier')) return;
  const moduleSelect=document.getElementById('moduleSelect');
  const moduleIndex=Number(params.get('module'));
  if (moduleSelect && moduleSelect.options[moduleIndex] && moduleSelect.selectedIndex!==moduleIndex) {
    moduleSelect.selectedIndex=moduleIndex;
    onModuleChange(moduleIndex);
  }
  const kernel=params.get('kernel') || '';
  const tier=Number(params.get('tier'));
  if ((moduleSelect?.selectedIndex || 0)!==moduleIndex || !mainListings[tier] ||
      (kernel && !Object.hasOwn(activeData.kernel_tiers || {},kernel))) {
    document.getElementById('searchStatus').textContent='Location not found';
    return;
  }
  if (spillBar.filtered()) document.getElementById('spill-filter').click();
  if (kernel!==currentKernel) onKernelChange(kernel);
  document.getElementById('listingSelect').selectedIndex=tier;
  document.getElementById('location').value=params.get('line');
  for(const details of document.querySelectorAll('details.samples')) details.open=false;
  goToLine();
  mainListings[tier].element.scrollIntoView({block:'nearest'});
}

function buildListings(tiers) {
  for (const view of mainListings) view.destroy();
  const grid=document.getElementById('pipelineGrid'), tabs=document.getElementById('tabBar');
  const select=document.getElementById('listingSelect');
  grid.replaceChildren(); tabs.replaceChildren(); select.replaceChildren();
  mainListings=tiers.map((tier,i)=>{
    const column=document.createElement('div'); column.id='tier-col-'+i; column.className='tier-column';
    const header=document.createElement('div'); header.className='tier-header';
    const name=document.createElement('div'); name.className='tier-name'; const dot=document.createElement('span');
    const color={go:'go',cuda:'cuda',ptx:'ptx',sass:'sass'}[tier.language]||'tile';
    dot.className='dot dot-'+color;
    name.append(dot,document.createTextNode(tier.name));
    const file=document.createElement('div'); file.className='tier-filename';
    const scroll=document.createElement('div'); scroll.className='code-container'; scroll.id='code-scroll-'+i;
    header.append(name,file); column.append(header,scroll); grid.append(column);
    const tab=document.createElement('button'); tab.className='btn'; tab.textContent=tier.name;
    tab.onclick=()=>showTab(i); tabs.append(tab); select.add(new Option(tier.name,i));
    const view=new Listing(scroll,'main'); view.reveal=()=>showTab(i); view.onSelect=line=>selectTrace(view,line);
    return view;
  });
}
buildListings(viewData.tiers);
const initialKernel=viewData.active_kernel||'';
if(initialKernel && !Object.hasOwn(viewData.kernel_tiers||{},initialKernel)){
 const matches=(viewData.modules||[]).map((m,i)=>[m,i]).filter(([m])=>Object.hasOwn(m.data?.kernel_tiers||{},initialKernel));
 if(matches.length===1){
  const i=matches[0][1];
  document.getElementById('moduleSelect').selectedIndex=i;
  onModuleChange(i);
 }
}
onKernelChange(initialKernel);
window.addEventListener('hashchange',revealLocation);
document.addEventListener('click',event=>{
 const a=event.target.closest('a');
 if(a?.hash && a.hash===location.hash && a.hash.startsWith('#module='))revealLocation();
});
revealLocation();
requestAnimationFrame(()=>requestAnimationFrame(()=>{document.documentElement.dataset.initialized='true';}));
