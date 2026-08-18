/* JacobianODE Observatory — dependency-free, local-first dashboard. */
'use strict';

const COLORS = ['#2f735f', '#e36b4f', '#d5a23b', '#497b8a', '#8d6e9c', '#7f9860'];
const SYSTEM_LABELS = {
  van_der_pol: 'Van der Pol', lorenz: 'Lorenz', lorenz96_12: 'Lorenz–96 · 12D',
  lorenz96_32: 'Lorenz–96 · 32D', lorenz96_64: 'Lorenz–96 · 64D', custom: 'Custom data'
};
const METRIC_LABELS = {
  trajectoryValLoss: 'Trajectory val loss', trajectoryValR2: 'Trajectory val R²',
  jacobianR2: 'Jacobian R²', loopClosureLoss: 'Loop closure', runtime: 'Runtime (s)'
};

const state = {
  data: { schema: 'jacobianode-visualizer.v1', generatedAt: null, runs: [], trajectories: [], jacobianSamples: [], spectra: [] },
  source: 'Bundled demonstration', page: 'overview', system: 'all', noise: 'all', status: 'all',
  search: '', sort: { key: 'trajectoryValLoss', direction: 1 }, compareMetric: 'trajectoryValLoss',
  selectedRunId: null, trajectoryDim: 0, trajectoryWindow: 0, animation: null, eigThreshold: .001
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const finite = (value) => Number.isFinite(Number(value)) ? Number(value) : null;
const median = (values) => {
  const clean = values.map(finite).filter(v => v !== null).sort((a,b) => a-b);
  if (!clean.length) return null;
  const m = Math.floor(clean.length / 2);
  return clean.length % 2 ? clean[m] : (clean[m-1] + clean[m]) / 2;
};
const mean = (values) => {
  const clean = values.map(finite).filter(v => v !== null);
  return clean.length ? clean.reduce((a,b) => a+b, 0) / clean.length : null;
};
const quantile = (values, q) => {
  const clean = values.map(finite).filter(v => v !== null).sort((a,b) => a-b);
  if (!clean.length) return null;
  return clean[Math.min(clean.length - 1, Math.max(0, Math.floor((clean.length - 1) * q)))];
};
const format = (value, kind = 'number') => {
  const v = finite(value);
  if (v === null) return '—';
  if (kind === 'percent') return `${(v * 100).toFixed(v < .01 ? 2 : 1)}%`;
  if (kind === 'runtime') return v >= 3600 ? `${(v/3600).toFixed(1)}h` : v >= 60 ? `${Math.round(v/60)}m` : `${Math.round(v)}s`;
  if (kind === 'r2') return v.toFixed(3);
  if (kind === 'lambda') return v === 0 ? '0' : v.toExponential(0).replace('+','');
  if (Math.abs(v) >= 1000) return v.toLocaleString(undefined,{maximumFractionDigits:1});
  if (Math.abs(v) >= 10) return v.toFixed(1);
  if (Math.abs(v) >= .1) return v.toFixed(3);
  if (v === 0) return '0';
  return v.toExponential(2).replace('+','');
};
const escapeHtml = (text) => String(text ?? '').replace(/[&<>'"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));
const systemLabel = id => SYSTEM_LABELS[id] || String(id || 'unknown').replaceAll('_',' ');
const metric = (run, key) => key === 'runtime' ? finite(run.runtime) : finite(run.metrics?.[key] ?? run[key]);
const notify = (message) => {
  const notice = $('#notice'); notice.textContent = message; notice.classList.add('show');
  clearTimeout(notify.timer); notify.timer = setTimeout(() => notice.classList.remove('show'), 2600);
};

function sampleRuns() {
  const systems = [
    ['van_der_pol',2,.001], ['lorenz',3,.002], ['lorenz96_12',12,.045],
    ['lorenz96_32',32,.11], ['lorenz96_64',64,.19]
  ];
  const noises = [.01,.05,.10];
  const loopWeights = {
    van_der_pol:[1e-3,1e-4,1e-2], lorenz:[1e-3,1e-2,1e-2],
    lorenz96_12:[1e-3,1e-3,1e-2], lorenz96_32:[1e-2,1e-3,1e-4], lorenz96_64:[1e-3,1e-4,1e-3]
  };
  const runs = [];
  systems.forEach(([system,dims,base], si) => noises.forEach((noise, ni) => {
    for (let seed=0; seed<5; seed++) {
      const wave = 1 + .13*Math.sin(seed*1.7+si) + .06*Math.cos(ni+seed);
      const loss = base * (1 + ni*ni*4.8 + ni*.8) * wave;
      const r2 = Math.max(-.2, 1 - loss * (dims < 4 ? .55 : .14));
      runs.push({
        id:`demo-${system}-${noise}-${seed}`, system, displaySystem:systemLabel(system), noise, seed,
        model:'JacobianODE · MLP', loopWeight:loopWeights[system][ni], status:'complete', dimensions:dims,
        epoch: 5 + ((seed*3+ni+si)%14), runtime: 580 + dims*15 + ni*130 + seed*23,
        startedAt:new Date(Date.now() - (si*15+ni*5+seed)*7200000).toISOString(),
        metrics:{ trajectoryValLoss:loss, trajectoryValR2:r2, jacobianR2:Math.max(-.4, .997-loss*.7),
          loopClosureLoss:loss*(dims+2), trajectoryValMase:.1+loss*.9, jacobianLoss:loss*.8,
          oneStepError:loss*.18, persistenceBaseline:loss*.25, fastEigenvalueFraction: Math.max(0,(noise-.04)*.007*(si/4)),
          lyapunovMae:.025+loss*.12 }
      });
    }
  }));
  return runs;
}

function normalizeRun(run, index = 0) {
  const rawMetrics = run.metrics || {};
  const system = String(run.system || run.dataSystem || 'custom').toLowerCase().replace(/[^a-z0-9]+/g,'_').replace(/^_|_$/g,'');
  return {
    id: String(run.id || run.runId || `imported-${index}`), system, displaySystem: run.displaySystem || systemLabel(system),
    noise: finite(run.noise ?? run.obsNoise) ?? 0, seed: finite(run.seed ?? run.runNumber) ?? 0,
    model: run.model || 'JacobianODE · MLP', loopWeight: finite(run.loopWeight ?? run.lambda) ?? 0,
    status: ['complete','running','failed'].includes(run.status) ? run.status : 'complete',
    dimensions: finite(run.dimensions ?? run.nDims) ?? (system === 'lorenz' ? 3 : system === 'van_der_pol' ? 2 : finite(system.match(/(\d+)/)?.[1]) ?? 3),
    epoch: finite(run.epoch), runtime: finite(run.runtime ?? rawMetrics.runtime), startedAt: run.startedAt || run.timestamp || null,
    sourcePath: run.sourcePath || null,
    metrics: {
      trajectoryValLoss: finite(rawMetrics.trajectoryValLoss ?? rawMetrics['trajectory val_loss'] ?? run.trajectoryValLoss),
      trajectoryValR2: finite(rawMetrics.trajectoryValR2 ?? rawMetrics['trajectory val r2_score'] ?? run.trajectoryValR2),
      trajectoryValMase: finite(rawMetrics.trajectoryValMase ?? rawMetrics['trajectory val mase']),
      jacobianR2: finite(rawMetrics.jacobianR2 ?? rawMetrics['val jac r2_score'] ?? run.jacobianR2),
      jacobianLoss: finite(rawMetrics.jacobianLoss ?? rawMetrics['val jac loss']),
      loopClosureLoss: finite(rawMetrics.loopClosureLoss ?? rawMetrics['val loop closure loss'] ?? run.loopClosureLoss),
      oneStepError: finite(rawMetrics.oneStepError ?? run.oneStepError),
      persistenceBaseline: finite(rawMetrics.persistenceBaseline ?? run.persistenceBaseline),
      fastEigenvalueFraction: finite(rawMetrics.fastEigenvalueFraction ?? run.fastEigenvalueFraction),
      lyapunovMae: finite(rawMetrics.lyapunovMae ?? run.lyapunovMae)
    }
  };
}

function setData(payload, source) {
  const shaped = Array.isArray(payload) ? { runs: payload } : payload;
  if (!shaped || !Array.isArray(shaped.runs)) throw new Error('Expected a run array or a visualizer bundle with runs[].');
  state.data = {
    schema: shaped.schema || 'jacobianode-visualizer.v1', generatedAt: shaped.generatedAt || new Date().toISOString(),
    runs: shaped.runs.map(normalizeRun), trajectories: shaped.trajectories || [],
    jacobianSamples: shaped.jacobianSamples || [], spectra: shaped.spectra || [], history: shaped.history || []
  };
  state.source = source;
  state.selectedRunId = state.data.runs[0]?.id || null;
  populateControls();
  renderAll();
  const count = state.data.runs.length;
  $('#side-run-count').textContent = `${count} run${count === 1 ? '' : 's'} indexed`;
  $('#side-data-source').textContent = source;
  try { localStorage.setItem('jacobianode-observatory-data', JSON.stringify(state.data)); } catch (_) {}
}

async function loadInitialData() {
  try {
    const response = await fetch('data/job-runs.json', { cache:'no-store' });
    if (response.ok) {
      const payload = await response.json();
      if (payload.runs?.length) { setData(payload, 'Workspace job outputs'); return; }
    }
  } catch (_) {}
  try {
    const saved = JSON.parse(localStorage.getItem('jacobianode-observatory-data'));
    if (saved?.runs?.length) { setData(saved, 'Saved browser snapshot'); return; }
  } catch (_) {}
  setData({ runs:sampleRuns() }, 'Bundled demonstration');
}

function populateControls() {
  const systems = [...new Set(state.data.runs.map(r => r.system))].sort();
  const systemOptions = `<option value="all">All systems</option>` + systems.map(s => `<option value="${escapeHtml(s)}">${escapeHtml(systemLabel(s))}</option>`).join('');
  $('#global-system').innerHTML = systemOptions;
  $('#global-system').value = systems.includes(state.system) ? state.system : 'all';
  if (!systems.includes(state.system)) state.system = 'all';

  const noises = [...new Set(state.data.runs.map(r => r.noise))].sort((a,b)=>a-b);
  $('#noise-filter').innerHTML = `<option value="all">All noise</option>` + noises.map(n => `<option value="${n}">${format(n,'percent')}</option>`).join('');
  const runOptions = state.data.runs.map(r => `<option value="${escapeHtml(r.id)}">${escapeHtml(r.displaySystem)} · ${format(r.noise,'percent')} · seed ${r.seed}</option>`).join('');
  $('#trajectory-run').innerHTML = runOptions; $('#dynamics-run').innerHTML = runOptions;
  const selected = state.data.runs.some(r=>r.id===state.selectedRunId) ? state.selectedRunId : state.data.runs[0]?.id;
  state.selectedRunId = selected;
  if (selected) { $('#trajectory-run').value = selected; $('#dynamics-run').value = selected; }
  updateDimensionOptions();
}

function filteredRuns(includeNoise = true) {
  return state.data.runs.filter(run => {
    if (state.system !== 'all' && run.system !== state.system) return false;
    if (includeNoise && state.noise !== 'all' && run.noise !== Number(state.noise)) return false;
    if (state.status !== 'all' && run.status !== state.status) return false;
    const haystack = `${run.system} ${run.displaySystem} ${run.id} ${run.seed} ${run.model}`.toLowerCase();
    return !state.search || haystack.includes(state.search.toLowerCase());
  });
}

function selectedRun() { return state.data.runs.find(r => r.id === state.selectedRunId) || state.data.runs[0]; }

function renderAll() {
  renderOverview(); renderCompare(); renderTable(); renderTrajectory(); renderDynamics();
}

function renderOverview() {
  const runs = filteredRuns(false);
  const complete = runs.filter(r=>r.status==='complete');
  const valLosses = complete.map(r=>metric(r,'trajectoryValLoss')).filter(v=>v!==null);
  const jac = complete.map(r=>metric(r,'jacobianR2')).filter(v=>v!==null);
  const systems = new Set(runs.map(r=>r.system));
  const expected = Math.max(1, systems.size * new Set(runs.map(r=>r.noise)).size * 5);
  const kpis = [
    ['Runs indexed', runs.length, `${complete.length} complete`, ''],
    ['Median val loss', format(median(valLosses)), `${valLosses.length} measured`, 'accent'],
    ['Median Jacobian R²', format(median(jac),'r2'), jac.length ? `${jac.filter(v=>v>=.9).length} above 0.90` : 'awaiting evaluation', ''],
    ['Matrix coverage', format(Math.min(1,runs.length/expected),'percent'), `${systems.size} systems represented`, runs.length/expected<.8?'warn':'']
  ];
  $('#overview-kpis').innerHTML = kpis.map(([label,value,note,cls]) => `<div class="kpi-card ${cls}"><span>${label}</span><strong>${value}</strong><small>${note}</small></div>`).join('');
  renderOverviewChart(runs); renderSignal(runs); renderCoverage(runs); renderRecent(runs);
}

function renderOverviewChart(runs) {
  const systems = [...new Set(runs.map(r=>r.system))];
  const noises = [...new Set(runs.map(r=>r.noise))].sort((a,b)=>a-b);
  const series = systems.map((system,i) => ({
    label:systemLabel(system), color:COLORS[i%COLORS.length], points:noises.map(noise => ({
      x:noise, y:median(runs.filter(r=>r.system===system && r.noise===noise).map(r=>metric(r,'trajectoryValLoss'))),
      meta:`${systemLabel(system)} · ${format(noise,'percent')}`
    })).filter(p=>p.y!==null)
  }));
  $('#overview-legend').innerHTML = series.map(s=>`<span><i style="background:${s.color}"></i>${escapeHtml(s.label)}</span>`).join('');
  drawLineChart($('#overview-loss-chart'), series, { xLabels:noises.map(n=>format(n,'percent')), logY:true, tooltip:$('#overview-tooltip') });
}

function renderSignal(runs) {
  const completed = runs.filter(r=>r.status==='complete');
  const failed = runs.filter(r=>r.status==='failed').length;
  const r2 = completed.map(r=>metric(r,'jacobianR2')).filter(v=>v!==null);
  const highLossCut = quantile(completed.map(r=>metric(r,'trajectoryValLoss')), .75);
  const unstable = highLossCut === null ? 0 : completed.filter(r=>(metric(r,'trajectoryValLoss')??-Infinity)>highLossCut).length;
  const coverage = completed.length ? completed.filter(r=>metric(r,'trajectoryValLoss')!==null).length/completed.length : 0;
  const score = Math.max(0, Math.round(100*(.45*coverage + .35*(1-failed/Math.max(1,runs.length)) + .2*Math.max(0,median(r2)??.5))));
  $('#signal-card').innerHTML = `<span class="kicker">Quality signal</span><h2>${score >= 85 ? 'Benchmark looks healthy.' : score >= 65 ? 'A few regimes need attention.' : 'Evaluation coverage is thin.'}</h2><p>Composite signal from completion, metric coverage, and learned-Jacobian agreement.</p><div class="signal-score"><strong>${score}</strong><span>/ 100<br>readiness</span></div><div class="signal-list"><div><b>Completed jobs</b><em>${completed.length}/${runs.length}</em></div><div><b>Upper-quartile loss runs</b><em>${unstable}</em></div><div><b>Median Jacobian R²</b><em>${format(median(r2),'r2')}</em></div></div>`;
}

function renderCoverage(runs) {
  const systems = [...new Set(runs.map(r=>r.system))];
  const noises = [...new Set(state.data.runs.map(r=>r.noise))].sort((a,b)=>a-b);
  const losses = runs.map(r=>metric(r,'trajectoryValLoss')).filter(v=>v!==null);
  const low = quantile(losses,.4), high = quantile(losses,.75);
  let html = `<span></span>${noises.map(n=>`<span class="heat-label">${format(n,'percent')}</span>`).join('')}`;
  systems.forEach(system => {
    html += `<span class="heat-label" title="${escapeHtml(systemLabel(system))}">${escapeHtml(systemLabel(system))}</span>`;
    noises.forEach(noise => {
      const cellRuns = runs.filter(r=>r.system===system && r.noise===noise);
      const value = median(cellRuns.map(r=>metric(r,'trajectoryValLoss')));
      const cls = value===null?'empty':value<=(low??value)?'good':value<=(high??value)?'watch':'poor';
      html += `<button class="heat-cell ${cls}" data-system="${system}" data-noise="${noise}" title="${escapeHtml(systemLabel(system))}, ${format(noise,'percent')}: ${format(value)}">${value===null?'—':format(value)}</button>`;
    });
  });
  const el = $('#coverage-heatmap'); el.style.gridTemplateColumns = `minmax(92px,1.4fr) repeat(${noises.length}, minmax(55px,1fr))`; el.innerHTML = html;
  $('#coverage-caption').textContent = `${runs.length} runs · median val loss`;
  $$('.heat-cell',el).forEach(cell=>cell.addEventListener('click',()=>{ state.system=cell.dataset.system; state.noise=cell.dataset.noise; $('#global-system').value=state.system; $('#noise-filter').value=state.noise; navigate('compare'); renderAll(); }));
}

function renderRecent(runs) {
  const recent = [...runs].sort((a,b)=>String(b.startedAt||b.id).localeCompare(String(a.startedAt||a.id))).slice(0,5);
  $('#recent-list').innerHTML = recent.map(r=>`<div class="recent-item" data-run="${escapeHtml(r.id)}"><span class="status-dot ${r.status==='complete'?'good':r.status}"></span><div><b>${escapeHtml(r.displaySystem)}</b><small>${format(r.noise,'percent')} noise · seed ${r.seed}</small></div><strong>${format(metric(r,'trajectoryValLoss'))}</strong></div>`).join('') || '<p class="quiet">No runs match this filter.</p>';
  $$('.recent-item').forEach(el=>el.addEventListener('click',()=>openDrawer(el.dataset.run)));
}

function evaluateRun(run) {
  const checks = {};
  const one = metric(run,'oneStepError'), baseline=metric(run,'persistenceBaseline');
  checks.C1 = one===null || baseline===null ? null : one <= baseline;
  const loop = metric(run,'loopClosureLoss'); checks.C2 = loop===null ? null : loop <= Math.sqrt(run.dimensions);
  const fast = metric(run,'fastEigenvalueFraction'); checks.C3 = fast===null ? null : fast <= state.eigThreshold;
  const enabled = {C1:$('#criterion-c1').checked,C2:$('#criterion-c2').checked,C3:$('#criterion-c3').checked};
  const pass = Object.keys(checks).every(key => !enabled[key] || checks[key] !== false);
  return {checks,enabled,pass};
}

function renderCompare() {
  const runs = filteredRuns();
  renderCompareChart(runs);
  const eligible = runs.filter(r=>evaluateRun(r).pass && metric(r,'trajectoryValLoss')!==null).sort((a,b)=>metric(a,'trajectoryValLoss')-metric(b,'trajectoryValLoss'));
  const best = eligible[0] || runs[0];
  if (!best) { $('#selection-card').innerHTML='<p>No runs match these filters.</p>'; return; }
  const evaluation = evaluateRun(best);
  const checkRow = (key,label) => { const v=evaluation.checks[key]; return `<div><span>${key} · ${label}</span><em class="${v===false?'fail':''}">${v===null?'not exported':v?'pass':'excluded'}</em></div>`; };
  $('#selection-card').innerHTML = `<span class="kicker">Leading eligible run</span><h2>${escapeHtml(best.displaySystem)}</h2><span class="best-id">seed ${best.seed} · ${format(best.noise,'percent')} noise · ${escapeHtml(best.id)}</span><div class="selection-metric"><span>Trajectory val loss</span><strong>${format(metric(best,'trajectoryValLoss'))}</strong></div><div class="pass-list">${checkRow('C1','prediction')}${checkRow('C2','loop closure')}${checkRow('C3','eigenvalues')}</div><button class="button primary" data-best-run="${escapeHtml(best.id)}" style="margin-top:17px">Inspect this run</button>`;
  $('[data-best-run]')?.addEventListener('click',e=>openDrawer(e.currentTarget.dataset.bestRun));
}

function renderCompareChart(runs) {
  const metricKey = state.compareMetric;
  const systems = [...new Set(runs.map(r=>r.system))];
  const points = runs.map((run,i)=>({
    x: systems.indexOf(run.system) + ((run.seed%5)-2)*.055 + (run.noise-.05)*.5,
    y: metric(run,metricKey), color:COLORS[systems.indexOf(run.system)%COLORS.length],
    meta:`${run.displaySystem}<br>${format(run.noise,'percent')} · seed ${run.seed}<br>${METRIC_LABELS[metricKey]}: ${format(metric(run,metricKey), metricKey.includes('R2')?'r2':metricKey==='runtime'?'runtime':'number')}`,
    run
  })).filter(p=>p.y!==null);
  drawScatterChart($('#compare-chart'), points, { xLabels:systems.map(systemLabel), logY:metricKey==='trajectoryValLoss'||metricKey==='loopClosureLoss', tooltip:$('#compare-tooltip'), zeroLine:metricKey.includes('R2') });
}

function renderTable() {
  const runs = filteredRuns();
  const {key,direction} = state.sort;
  runs.sort((a,b)=>{
    const av = ['system','noise','seed','loopWeight','runtime','status'].includes(key) ? a[key] : metric(a,key);
    const bv = ['system','noise','seed','loopWeight','runtime','status'].includes(key) ? b[key] : metric(b,key);
    if (av===null||av===undefined) return 1; if (bv===null||bv===undefined) return -1;
    return (typeof av==='string' ? av.localeCompare(bv) : av-bv)*direction;
  });
  $('#table-title').textContent = `${runs.length} indexed run${runs.length===1?'':'s'}`;
  $('#runs-table').innerHTML = runs.map(r=>`<tr data-run="${escapeHtml(r.id)}"><td class="system">${escapeHtml(r.displaySystem)}</td><td>${format(r.noise,'percent')}</td><td>${r.seed}</td><td>${format(r.loopWeight,'lambda')}</td><td>${format(metric(r,'trajectoryValLoss'))}</td><td>${format(metric(r,'trajectoryValR2'),'r2')}</td><td>${format(metric(r,'jacobianR2'),'r2')}</td><td>${format(r.runtime,'runtime')}</td><td><span class="status-badge ${r.status}"><i class="status-dot ${r.status==='complete'?'good':r.status}"></i>${r.status}</span></td></tr>`).join('') || `<tr><td colspan="9">No runs match the current filters.</td></tr>`;
  $$('#runs-table tr[data-run]').forEach(row=>row.addEventListener('click',()=>openDrawer(row.dataset.run)));
}

function getTrajectoryData(run) {
  const imported = state.data.trajectories.find(t=>String(t.runId)===run.id && (finite(t.trial)??0)===($('#trajectory-trial').selectedIndex));
  if (imported?.reference && imported?.predicted) return imported;
  const n=260, dims=Math.min(Math.max(run.dimensions,2),6), reference=[], predicted=[], time=[];
  const loss=Math.max(.0001,metric(run,'trajectoryValLoss')??.02), seed=run.seed+run.dimensions*.17;
  for(let i=0;i<n;i++){
    const t=i*.065; time.push(t);
    const ref=[], pred=[];
    for(let d=0;d<dims;d++){
      let value;
      if(run.system==='lorenz') value=(d===0?10:d===1?12:18)*Math.sin(t*(.76+d*.09)+seed+d)+4*Math.sin(t*1.8+d*.8);
      else if(run.system==='van_der_pol') value=(d===0?2.2:2.7)*Math.sin(t*(.62+d*.03)+seed+d*1.2)*(1+.18*Math.sin(t*.18));
      else value=3.2*Math.sin(t*(.35+d*.047)+d*.8+seed)+1.1*Math.sin(t*(1.12+d*.02)+seed*.3);
      const drift=Math.min(3.5,.05+Math.sqrt(loss)*.8)*(i/n)**1.7*(Math.sin(t*(.9+d*.03)+seed*2)+.3*Math.cos(t*1.7+d));
      ref.push(value); pred.push(value+drift*(run.system.startsWith('lorenz96')?2.1:1));
    }
    reference.push(ref); predicted.push(pred);
  }
  return {runId:run.id,time,reference,predicted,dt:.065,synthetic:true};
}

function updateDimensionOptions() {
  const run = selectedRun(); if(!run) return;
  const dims = Math.min(Math.max(run.dimensions,2),10);
  $('#trajectory-dim').innerHTML = Array.from({length:dims},(_,i)=>`<option value="${i}">x${i+1}</option>`).join('');
  if(state.trajectoryDim>=dims) state.trajectoryDim=0;
  $('#trajectory-dim').value=String(state.trajectoryDim);
}

function renderTrajectory() {
  const run=selectedRun(); if(!run) return;
  const data=getTrajectoryData(run), dim=Math.min(state.trajectoryDim,data.reference[0].length-1);
  const start=Math.floor((state.trajectoryWindow/100)*Math.max(0,data.time.length-120)), end=Math.min(data.time.length,start+120);
  const pointsRef=[], pointsPred=[];
  for(let i=start;i<end;i++){ pointsRef.push({x:data.time[i],y:data.reference[i][dim],meta:`t ${data.time[i].toFixed(2)}<br>reference ${format(data.reference[i][dim])}`}); pointsPred.push({x:data.time[i],y:data.predicted[i][dim],meta:`t ${data.time[i].toFixed(2)}<br>prediction ${format(data.predicted[i][dim])}`}); }
  drawLineChart($('#trajectory-chart'),[{label:'Reference',color:COLORS[0],points:pointsRef},{label:'Prediction',color:COLORS[1],points:pointsPred}],{tooltip:$('#trajectory-tooltip'),band:$('#show-residual').checked, xValueLabels:true});
  $('#window-start').textContent=data.time[start].toFixed(1); $('#window-end').textContent=`${data.time[end-1].toFixed(1)} s`;
  $('#trajectory-chart-title').textContent=`${run.displaySystem} · x${dim+1}`;
  const errors=data.reference.map((row,i)=>Math.abs(row[dim]-data.predicted[i][dim]));
  const rmse=Math.sqrt(mean(data.reference.map((row,i)=>(row[dim]-data.predicted[i][dim])**2))??0);
  const maxErr=Math.max(...errors), maxI=errors.indexOf(maxErr), scale=Math.sqrt(mean(data.reference.map(row=>row[dim]**2))??1);
  $('#trajectory-metrics').innerHTML=`<div class="stack-head"><span class="kicker">Selected run</span><h2>${escapeHtml(run.displaySystem)}</h2></div><div class="stack-metric"><span>Trajectory val loss</span><strong>${format(metric(run,'trajectoryValLoss'))}</strong><small>Free-running validation objective</small></div><div class="stack-metric"><span>Window RMSE</span><strong>${format(rmse)}</strong><small>${format(rmse/Math.max(scale,1e-9),'percent')} of RMS state amplitude</small></div><div class="stack-metric"><span>Peak absolute error</span><strong>${format(maxErr)}</strong><small>at t = ${data.time[maxI].toFixed(2)} s</small></div><div class="stack-metric"><span>Data mode</span><strong>${data.synthetic?'preview':'exported'}</strong><small>${data.synthetic?'Add trajectories[] for evaluated arrays':'Loaded from local evaluation bundle'}</small></div>`;
  drawPhaseChart(data,run,start,end);
  const early=mean(errors.slice(0,Math.floor(errors.length/3))), middle=mean(errors.slice(Math.floor(errors.length/3),Math.floor(2*errors.length/3))), late=mean(errors.slice(Math.floor(2*errors.length/3)));
  const vals=[['Early horizon',early],['Middle horizon',middle],['Late horizon',late],['Worst instant',maxErr]]; const max=Math.max(...vals.map(v=>v[1]||0),1e-9);
  $('#error-summary').innerHTML=vals.map(([label,v])=>`<div class="error-row"><span>${label}</span><div class="error-bar"><i style="width:${100*(v||0)/max}%"></i></div><strong>${format(v)}</strong></div>`).join('');
}

function drawPhaseChart(data,run,start,end){
  const points=[]; for(let i=start;i<end;i++){points.push({x:data.reference[i][0],y:data.reference[i][1],color:COLORS[0],kind:'Reference'});points.push({x:data.predicted[i][0],y:data.predicted[i][1],color:COLORS[1],kind:'Prediction'});}
  drawScatterChart($('#phase-chart'),points,{hideAxes:false,pointRadius:1.6,alpha:.65,xAxis:'x₁',yAxis:'x₂'});
}

function getDynamicsData(run) {
  const samples=state.data.jacobianSamples.filter(s=>String(s.runId)===run.id), spectrum=state.data.spectra.filter(s=>String(s.runId)===run.id);
  if(samples.length&&spectrum.length) return {samples,spectrum,synthetic:false};
  const n=680,dims=Math.min(Math.max(run.dimensions,3),6), out=[], loss=Math.max(.0001,metric(run,'jacobianLoss')??metric(run,'trajectoryValLoss')??.01);
  for(let i=0;i<n;i++){
    const t=i/n*Math.PI*12+run.seed*.21, coords=[];
    for(let d=0;d<dims;d++) coords.push((4+d*1.6)*Math.sin(t*(.45+d*.028)+d*1.1)+(d?1.4:3)*Math.sin(t*1.09+d));
    out.push({runId:run.id,coords,error:Math.abs(Math.sin(t*.43+run.seed))*Math.sqrt(loss)*.75+.01,stability:-.6+1.2*Math.sin(t*.31),density:.5+.5*Math.cos(t*.17)});
  }
  const k=Math.min(run.dimensions,16), lyap=[];
  for(let i=0;i<k;i++){ const truth=run.system==='lorenz'?(.9-i*.78):(run.system==='van_der_pol'?.02-i*.55:1.25-i*.23); const err=(.02+Math.sqrt(loss)*.08)*Math.sin(i*1.8+run.seed); lyap.push({runId:run.id,index:i+1,reference:truth,predicted:truth+err,referenceSem:.03+Math.abs(truth)*.015,predictedSem:.04+Math.abs(err)*.2}); }
  return {samples:out,spectrum:lyap,synthetic:true};
}

function renderDynamics() {
  const run=selectedRun(); if(!run)return; const data=getDynamicsData(run), xDim=Number($('#dynamics-x').value), yDim=Number($('#dynamics-y').value), colorKey=$('#dynamics-color').value;
  const points=data.samples.map(sample=>({x:sample.coords?.[xDim]??sample.x??0,y:sample.coords?.[yDim]??sample.y??0,value:finite(sample[colorKey])??0,meta:`x${xDim+1} ${format(sample.coords?.[xDim]??sample.x)}<br>x${yDim+1} ${format(sample.coords?.[yDim]??sample.y)}<br>${colorKey} ${format(sample[colorKey])}`}));
  drawColoredScatter($('#jacobian-chart'),points,{tooltip:$('#jacobian-tooltip'),xAxis:`x${xDim+1}`,yAxis:`x${yDim+1}`});
  drawSpectrum($('#lyapunov-chart'),data.spectrum,$('#lyapunov-tooltip'));
  const jacR2=metric(run,'jacobianR2'), lyapMae=metric(run,'lyapunovMae')??mean(data.spectrum.map(s=>Math.abs((s.reference??s.true)-(s.predicted??s.pred))));
  $('#jac-r2-pill').textContent=`R² ${format(jacR2,'r2')}`; $('#lyap-pill').textContent=`MAE ${format(lyapMae)}`;
  const fast=metric(run,'fastEigenvalueFraction'), loop=metric(run,'loopClosureLoss');
  const cards=[['Jacobian R²',format(jacR2,'r2'),jacR2===null?'not exported':jacR2>.9?'Strong local agreement':'Review local error map'],['Mean |ΔJ|',format(mean(points.map(p=>p.value))),data.synthetic?'Preview estimate':'Across exported samples'],['Fast eigenvalues',format(fast,'percent'),fast===null?'Requires diagnostic export':fast<=state.eigThreshold?'Within C3 limit':'Above C3 limit'],['Loop closure',format(loop),loop===null?'Not exported':loop<=Math.sqrt(run.dimensions)?'Within √D limit':'Above √D limit']];
  $('#diagnostic-cards').innerHTML=cards.map(([l,v,n])=>`<div class="diagnostic"><span>${l}</span><strong>${v}</strong><small>${n}</small></div>`).join('');
}

function setupCanvas(canvas) {
  const rect=canvas.getBoundingClientRect(), dpr=Math.min(window.devicePixelRatio||1,2);
  const width=Math.max(240,rect.width),height=Math.max(160,rect.height); canvas.width=width*dpr;canvas.height=height*dpr;
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);return{ctx,width,height};
}

function drawAxes(ctx,width,height,bounds,options={}) {
  const {left,top,right,bottom,minY,maxY}=bounds; ctx.strokeStyle='#d9d8cf';ctx.lineWidth=1;ctx.fillStyle='#71827e';ctx.font='8px "DM Mono", monospace';ctx.textAlign='right';
  for(let i=0;i<=4;i++){const y=top+(bottom-top)*i/4;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();const raw=maxY-(maxY-minY)*i/4;ctx.fillText(options.logY?format(10**raw):format(raw),left-8,y+3);}
  if(options.zeroLine && minY<0&&maxY>0){const y=bottom-(0-minY)/(maxY-minY)*(bottom-top);ctx.strokeStyle='#9aa7a2';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();}
  if(options.xLabels?.length){ctx.textAlign='center';options.xLabels.forEach((label,i)=>{const x=options.xLabels.length===1?(left+right)/2:left+(right-left)*i/(options.xLabels.length-1);ctx.fillText(label,x,bottom+18);});}
  if(options.xAxis){ctx.textAlign='center';ctx.fillText(options.xAxis,(left+right)/2,height-3);}
  if(options.yAxis){ctx.save();ctx.translate(8,(top+bottom)/2);ctx.rotate(-Math.PI/2);ctx.textAlign='center';ctx.fillText(options.yAxis,0,0);ctx.restore();}
}

function extent(values,pad=.08) {
  const clean=values.filter(Number.isFinite); if(!clean.length)return[0,1];let min=Math.min(...clean),max=Math.max(...clean);if(min===max){min-=1;max+=1;}const p=(max-min)*pad;return[min-p,max+p];
}

function bindTooltip(canvas,tooltip,hitPoints) {
  if(!tooltip)return;
  canvas.onmousemove=e=>{const rect=canvas.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;let best=null,dist=Infinity;hitPoints.forEach(p=>{const d=(p.x-x)**2+(p.y-y)**2;if(d<dist){dist=d;best=p;}});if(best&&dist<225){tooltip.innerHTML=best.meta||'';tooltip.style.left=`${best.x}px`;tooltip.style.top=`${best.y}px`;tooltip.classList.add('visible');}else tooltip.classList.remove('visible');};
  canvas.onmouseleave=()=>tooltip.classList.remove('visible');
}

function drawLineChart(canvas,series,options={}) {
  const {ctx,width,height}=setupCanvas(canvas),bounds={left:48,top:12,right:width-15,bottom:height-28};
  const all=series.flatMap(s=>s.points).filter(p=>p.y!==null&&Number.isFinite(p.y)); if(!all.length){drawEmpty(ctx,width,height);return;}
  const xValues=[...new Set(all.map(p=>p.x))].sort((a,b)=>a-b), xExtent=extent(all.map(p=>p.x),0), transformed=all.map(p=>options.logY?Math.log10(Math.max(p.y,1e-12)):p.y),[minY,maxY]=extent(transformed,.12);
  Object.assign(bounds,{minY,maxY}); drawAxes(ctx,width,height,bounds,{...options,xLabels:options.xLabels||(options.xValueLabels?[format(xValues[0]),format(xValues[Math.floor(xValues.length/2)]),format(xValues.at(-1))]:null)});
  const px=x=>bounds.left+(x-xExtent[0])/(xExtent[1]-xExtent[0])*(bounds.right-bounds.left), py=y=>bounds.bottom-((options.logY?Math.log10(Math.max(y,1e-12)):y)-minY)/(maxY-minY)*(bounds.bottom-bounds.top);
  if(options.band&&series.length>=2){ctx.fillStyle='rgba(227,107,79,.09)';ctx.beginPath();series[0].points.forEach((p,i)=>{const x=px(p.x),y=py(p.y);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});[...series[1].points].reverse().forEach(p=>ctx.lineTo(px(p.x),py(p.y)));ctx.closePath();ctx.fill();}
  const hits=[];series.forEach(s=>{ctx.strokeStyle=s.color;ctx.lineWidth=1.8;ctx.beginPath();s.points.forEach((p,i)=>{const x=px(p.x),y=py(p.y);i?ctx.lineTo(x,y):ctx.moveTo(x,y);hits.push({x,y,meta:p.meta||`${s.label}<br>${format(p.y)}`});});ctx.stroke();s.points.forEach(p=>{const x=px(p.x),y=py(p.y);ctx.fillStyle=s.color;ctx.beginPath();ctx.arc(x,y,2.3,0,Math.PI*2);ctx.fill();});});bindTooltip(canvas,options.tooltip,hits);
}

function drawScatterChart(canvas,points,options={}) {
  const {ctx,width,height}=setupCanvas(canvas);if(!points.length){drawEmpty(ctx,width,height);return;}const bounds={left:48,top:12,right:width-16,bottom:height-35},[minX,maxX]=extent(points.map(p=>p.x),.08),rawY=points.map(p=>options.logY?Math.log10(Math.max(p.y,1e-12)):p.y),[minY,maxY]=extent(rawY,.12);Object.assign(bounds,{minY,maxY});
  drawAxes(ctx,width,height,bounds,{...options,xLabels:options.xLabels});const px=x=>bounds.left+(x-minX)/(maxX-minX)*(bounds.right-bounds.left),py=y=>bounds.bottom-((options.logY?Math.log10(Math.max(y,1e-12)):y)-minY)/(maxY-minY)*(bounds.bottom-bounds.top);const hits=[];
  points.forEach(p=>{const x=px(p.x),y=py(p.y);ctx.globalAlpha=options.alpha??.8;ctx.fillStyle=p.color||COLORS[0];ctx.beginPath();ctx.arc(x,y,options.pointRadius??3.4,0,Math.PI*2);ctx.fill();ctx.globalAlpha=1;hits.push({x,y,meta:p.meta||`${p.kind||''}<br>${format(p.x)}, ${format(p.y)}`});});bindTooltip(canvas,options.tooltip,hits);
}

function colorScale(t){const stops=[[216,233,225],[95,153,126],[226,181,73],[227,107,79]],s=Math.max(0,Math.min(.999,t))*(stops.length-1),i=Math.floor(s),f=s-i,a=stops[i],b=stops[Math.min(i+1,stops.length-1)];return`rgb(${a.map((v,k)=>Math.round(v+(b[k]-v)*f)).join(',')})`;}
function drawColoredScatter(canvas,points,options={}){
  const {ctx,width,height}=setupCanvas(canvas);if(!points.length){drawEmpty(ctx,width,height);return;}const bounds={left:45,top:12,right:width-30,bottom:height-34},[minX,maxX]=extent(points.map(p=>p.x)),[minY,maxY]=extent(points.map(p=>p.y)),[minV,maxV]=extent(points.map(p=>p.value),0);Object.assign(bounds,{minY,maxY});drawAxes(ctx,width,height,bounds,{xAxis:options.xAxis,yAxis:options.yAxis});const px=x=>bounds.left+(x-minX)/(maxX-minX)*(bounds.right-bounds.left),py=y=>bounds.bottom-(y-minY)/(maxY-minY)*(bounds.bottom-bounds.top),hits=[];
  points.forEach(p=>{const x=px(p.x),y=py(p.y),t=(p.value-minV)/(maxV-minV);ctx.fillStyle=colorScale(t);ctx.globalAlpha=.78;ctx.beginPath();ctx.arc(x,y,2.2,0,Math.PI*2);ctx.fill();hits.push({x,y,meta:p.meta});});ctx.globalAlpha=1;bindTooltip(canvas,options.tooltip,hits);
}

function drawSpectrum(canvas,spectrum,tooltip){
  const {ctx,width,height}=setupCanvas(canvas);if(!spectrum.length){drawEmpty(ctx,width,height);return;}const vals=spectrum.flatMap(s=>[finite(s.reference??s.true),finite(s.predicted??s.pred)]).filter(v=>v!==null),[minY,maxY]=extent([...vals,0],.13),bounds={left:48,top:12,right:width-17,bottom:height-36,minY,maxY};drawAxes(ctx,width,height,bounds,{zeroLine:true,xLabels:spectrum.map((_,i)=>String(i+1)).filter((_,i)=>spectrum.length<=10||i%2===0)});const px=i=>spectrum.length===1?(bounds.left+bounds.right)/2:bounds.left+(bounds.right-bounds.left)*i/(spectrum.length-1),py=y=>bounds.bottom-(y-minY)/(maxY-minY)*(bounds.bottom-bounds.top),hits=[];
  spectrum.forEach((s,i)=>[['reference','referenceSem',COLORS[0]],['predicted','predictedSem',COLORS[1]]].forEach(([key,semKey,color],j)=>{const value=finite(s[key]??s[key==='reference'?'true':'pred']);if(value===null)return;const sem=finite(s[semKey])??0,x=px(i)+(j?3:-3),y=py(value);ctx.strokeStyle=color;ctx.lineWidth=1.3;ctx.beginPath();ctx.moveTo(x,py(value-sem));ctx.lineTo(x,py(value+sem));ctx.stroke();ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,3.2,0,Math.PI*2);ctx.fill();hits.push({x,y,meta:`λ${i+1} · ${key}<br>${format(value)} ± ${format(sem)}`});}));bindTooltip(canvas,tooltip,hits);
}

function drawEmpty(ctx,width,height){ctx.fillStyle='#71827e';ctx.font='10px Manrope, sans-serif';ctx.textAlign='center';ctx.fillText('No numeric data for this view',width/2,height/2);}

function openDrawer(id){const run=state.data.runs.find(r=>r.id===id);if(!run)return;state.selectedRunId=run.id;$('#trajectory-run').value=run.id;$('#dynamics-run').value=run.id;updateDimensionOptions();const ev=evaluateRun(run);const fields=[['Trajectory val loss',format(metric(run,'trajectoryValLoss'))],['Trajectory val R²',format(metric(run,'trajectoryValR2'),'r2')],['Jacobian R²',format(metric(run,'jacobianR2'),'r2')],['Loop closure',format(metric(run,'loopClosureLoss'))]];
  $('#drawer-content').innerHTML=`<div class="drawer-title"><span class="kicker">Run detail</span><h2>${escapeHtml(run.displaySystem)}</h2><p>${escapeHtml(run.id)}</p></div><span class="status-badge ${run.status}"><i class="status-dot ${run.status==='complete'?'good':run.status}"></i>${run.status}</span><div class="drawer-grid">${fields.map(([l,v])=>`<div class="drawer-metric"><span>${l}</span><strong>${v}</strong></div>`).join('')}</div><div class="drawer-section"><h3>Condition</h3><dl><dt>Observation noise</dt><dd>${format(run.noise,'percent')}</dd><dt>Seed</dt><dd>${run.seed}</dd><dt>Loop λ</dt><dd>${format(run.loopWeight,'lambda')}</dd><dt>Dimensions</dt><dd>${run.dimensions}</dd><dt>Runtime</dt><dd>${format(run.runtime,'runtime')}</dd><dt>Epoch</dt><dd>${format(run.epoch)}</dd></dl></div><div class="drawer-section"><h3>Selection criteria</h3><dl>${Object.entries(ev.checks).map(([key,value])=>`<dt>${key}</dt><dd>${value===null?'not exported':value?'pass':'excluded'}</dd>`).join('')}</dl></div><div class="drawer-actions"><button class="button secondary" data-drawer-page="trajectory">Open trajectory</button><button class="button primary" data-drawer-page="dynamics">Inspect dynamics</button></div>`;
  $('#run-drawer').classList.add('open');$('#drawer-backdrop').classList.add('open');$('#run-drawer').setAttribute('aria-hidden','false');$$('[data-drawer-page]').forEach(btn=>btn.addEventListener('click',()=>{closeDrawer();navigate(btn.dataset.drawerPage);renderTrajectory();renderDynamics();}));
}
function closeDrawer(){$('#run-drawer').classList.remove('open');$('#drawer-backdrop').classList.remove('open');$('#run-drawer').setAttribute('aria-hidden','true');}

function navigate(page){state.page=page;$$('.page').forEach(el=>el.classList.toggle('active',el.id===`page-${page}`));$$('.nav-item').forEach(el=>el.classList.toggle('active',el.dataset.page===page));$('#breadcrumb-page').textContent={overview:'Overview',compare:'Compare runs',trajectory:'Trajectories',dynamics:'Dynamics',data:'Data & schema'}[page]||page;location.hash=page;$('.sidebar').classList.remove('open');requestAnimationFrame(()=>{if(page==='overview')renderOverview();if(page==='compare')renderCompare();if(page==='trajectory')renderTrajectory();if(page==='dynamics')renderDynamics();});}

async function importFiles(fileList){const files=[...fileList].filter(f=>f.name.endsWith('.json'));if(!files.length){notify('No JSON files found');return;}const bundles=[],summaryRuns=[];for(const file of files){try{const json=JSON.parse(await file.text());if(Array.isArray(json.runs)||Array.isArray(json)){bundles.push(json);continue;}if(file.name==='wandb-summary.json'||json['trajectory val_loss']!==undefined){const path=file.webkitRelativePath||file.name,parts=path.split('/'),noisePart=parts.find(p=>p.startsWith('noise_')),seedPart=parts.find(p=>p.startsWith('seed_')),system=noisePart?parts[Math.max(0,parts.indexOf(noisePart)-1)]:'custom';summaryRuns.push({id:json.run_id||`local-${system}-${noisePart||0}-${seedPart||summaryRuns.length}`,system,noise:finite(noisePart?.slice(6))??0,seed:finite(seedPart?.slice(5))??0,status:'complete',runtime:json._runtime,epoch:json.epoch,metrics:json});}}catch(error){console.warn(`Could not parse ${file.name}`,error);}}
  let payload;if(bundles.length){const objects=bundles.map(b=>Array.isArray(b)?{runs:b}:b);payload={schema:'jacobianode-visualizer.v1',runs:objects.flatMap(b=>b.runs||[]),trajectories:objects.flatMap(b=>b.trajectories||[]),jacobianSamples:objects.flatMap(b=>b.jacobianSamples||[]),spectra:objects.flatMap(b=>b.spectra||[])};}else payload={runs:summaryRuns};if(!payload.runs.length){notify('No compatible run records found');return;}setData(payload,`${files.length} imported file${files.length===1?'':'s'}`);$('#import-log').innerHTML=`<span class="status-dot good"></span><div><b>Imported ${payload.runs.length} runs</b><small>Parsed locally from ${files.length} JSON file${files.length===1?'':'s'}.</small></div>`;notify(`Loaded ${payload.runs.length} runs`);}

function exportSnapshot(){const blob=new Blob([JSON.stringify(state.data,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`jacobianode-visualizer-${new Date().toISOString().slice(0,10)}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);notify('Snapshot downloaded');}

function bindEvents(){
  $$('.nav-item').forEach(link=>link.addEventListener('click',e=>{e.preventDefault();navigate(link.dataset.page);}));
  $('#mobile-menu').addEventListener('click',()=>$('.sidebar').classList.toggle('open'));
  $('#global-system').addEventListener('change',e=>{state.system=e.target.value;renderAll();});
  $('#noise-filter').addEventListener('change',e=>{state.noise=e.target.value;renderCompare();renderTable();});
  $('#status-filter').addEventListener('change',e=>{state.status=e.target.value;renderCompare();renderTable();});
  $('#run-search').addEventListener('input',e=>{state.search=e.target.value;renderTable();renderCompare();});
  $('#compare-metric').addEventListener('change',e=>{state.compareMetric=e.target.value;renderCompareChart(filteredRuns());});
  ['criterion-c1','criterion-c2','criterion-c3'].forEach(id=>$('#'+id).addEventListener('change',renderCompare));
  $('#eig-threshold').addEventListener('input',e=>{state.eigThreshold=Number(e.target.value);$('#eig-output').textContent=format(state.eigThreshold,'percent');renderCompare();});
  $$('th[data-sort]').forEach(th=>th.addEventListener('click',()=>{const key=th.dataset.sort;if(state.sort.key===key)state.sort.direction*=-1;else state.sort={key,direction:1};renderTable();}));
  $('#trajectory-run').addEventListener('change',e=>{state.selectedRunId=e.target.value;$('#dynamics-run').value=e.target.value;updateDimensionOptions();renderTrajectory();});
  $('#dynamics-run').addEventListener('change',e=>{state.selectedRunId=e.target.value;$('#trajectory-run').value=e.target.value;updateDimensionOptions();renderDynamics();});
  $('#trajectory-dim').addEventListener('change',e=>{state.trajectoryDim=Number(e.target.value);renderTrajectory();});
  $('#trajectory-trial').addEventListener('change',renderTrajectory);$('#show-residual').addEventListener('change',renderTrajectory);
  $('#trajectory-window').addEventListener('input',e=>{state.trajectoryWindow=Number(e.target.value);renderTrajectory();});
  $('#play-trajectory').addEventListener('click',()=>{if(state.animation){clearInterval(state.animation);state.animation=null;$('#play-trajectory').textContent='Play window';return;}$('#play-trajectory').textContent='Pause';state.animation=setInterval(()=>{state.trajectoryWindow=(state.trajectoryWindow+1.2)%71;$('#trajectory-window').value=state.trajectoryWindow;renderTrajectory();},80);});
  ['dynamics-color','dynamics-x','dynamics-y'].forEach(id=>$('#'+id).addEventListener('change',renderDynamics));
  $('#file-button').addEventListener('click',()=>$('#file-input').click());$('#data-import-button').addEventListener('click',()=>$('#file-input').click());$('#drop-browse').addEventListener('click',()=>$('#file-input').click());
  $('#folder-button').addEventListener('click',()=>$('#folder-input').click());$('#file-input').addEventListener('change',e=>importFiles(e.target.files));$('#folder-input').addEventListener('change',e=>importFiles(e.target.files));
  const drop=$('#drop-zone');['dragenter','dragover'].forEach(type=>drop.addEventListener(type,e=>{e.preventDefault();drop.classList.add('drag');}));['dragleave','drop'].forEach(type=>drop.addEventListener(type,e=>{e.preventDefault();drop.classList.remove('drag');}));drop.addEventListener('drop',e=>importFiles(e.dataTransfer.files));
  $('#export-snapshot').addEventListener('click',exportSnapshot);$('#copy-schema').addEventListener('click',async()=>{await navigator.clipboard.writeText($('#schema-preview').innerText);notify('Schema copied');});
  $('#reset-demo').addEventListener('click',()=>{try{localStorage.removeItem('jacobianode-observatory-data');}catch(_){}setData({runs:sampleRuns()},'Bundled demonstration');notify('Demo data restored');});
  $('#drawer-close').addEventListener('click',closeDrawer);$('#drawer-backdrop').addEventListener('click',closeDrawer);document.addEventListener('keydown',e=>{if(e.key==='Escape')closeDrawer();});
  window.addEventListener('resize',()=>{clearTimeout(bindEvents.resize);bindEvents.resize=setTimeout(()=>{if(state.page==='overview')renderOverview();if(state.page==='compare')renderCompare();if(state.page==='trajectory')renderTrajectory();if(state.page==='dynamics')renderDynamics();},120);});
}

document.addEventListener('DOMContentLoaded',async()=>{bindEvents();const page=location.hash.slice(1);if(['overview','compare','trajectory','dynamics','data'].includes(page))navigate(page);await loadInitialData();});
