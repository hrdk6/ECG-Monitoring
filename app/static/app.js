/* CardioGuard Clinical 12-Lead ECG Paper Viewer & Live Phase-Sensitivity Workstation */

const state = {
  cohorts: [],
  cases: [],
  currentCohort: 'ptbxl_test',
  currentCaseIdx: 0,
  currentProbe: 'clean',
  customGdMs: 0,
  explainClass: null,
  showGradcam: true,
  showGhost: true,
  lastResult: null,
  uploadedMode: false,
  uploadedFiles: [],
  uploadedFs: '100',
  benchmarkLoaded: false,
};

const els = {
  cohortSelect: document.getElementById('cohort-select'),
  pathologyFilter: document.getElementById('pathology-filter'),
  caseSelect: document.getElementById('case-select'),
  prevCase: document.getElementById('prev-case'),
  nextCase: document.getElementById('next-case'),
  toggleGradcam: document.getElementById('toggle-gradcam'),
  toggleGhost: document.getElementById('toggle-ghost'),
  patientStrip: document.getElementById('patient-strip'),
  canvas: document.getElementById('ecg-canvas'),
  probeButtons: document.getElementById('probe-buttons'),
  gdSlider: document.getElementById('gd-slider'),
  gdReadout: document.getElementById('gd-readout'),
  triageBanner: document.getElementById('triage-banner'),
  triageTier: document.getElementById('triage-tier'),
  hrReadout: document.getElementById('hr-readout'),
  triageAction: document.getElementById('triage-action'),
  gtBadge: document.getElementById('gt-badge'),
  uncertaintyReadout: document.getElementById('uncertainty-readout'),
  probBars: document.getElementById('prob-bars'),
  leadBars: document.getElementById('lead-bars'),
  explainedLabel: document.getElementById('explained-label'),
  benchmarkTableBody: document.querySelector('#benchmark-table tbody'),
  benchKpiStrip: document.getElementById('bench-kpi-strip'),
  uploadForm: document.getElementById('upload-form'),
  fileInput: document.getElementById('file-input'),
  uploadFileList: document.getElementById('upload-file-list'),
  uploadFs: document.getElementById('upload-fs'),
  uploadError: document.getElementById('upload-error'),
};

function switchTab(tabId) {
  document.querySelectorAll('.nav-tab').forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-panel').forEach((sec) => {
    sec.classList.toggle('active', sec.id === `tab-${tabId}`);
  });
  if (tabId === 'benchmark' && !state.benchmarkLoaded) {
    loadBenchmark();
  }
}

document.querySelectorAll('.nav-tab').forEach((btn) => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

async function init() {
  const res = await fetch('/api/cohorts');
  const data = await res.json();
  state.cohorts = data.cohorts;

  els.cohortSelect.innerHTML = state.cohorts
    .map((c) => `<option value="${c.id}">${c.name}</option>`)
    .join('');

  if (state.cohorts.length > 0) {
    state.currentCohort = state.cohorts[0].id;
    els.cohortSelect.value = state.currentCohort;
    await loadCases();
  }
}

async function loadCases() {
  const patho = els.pathologyFilter.value;
  const res = await fetch(
    `/api/cases?cohort=${encodeURIComponent(state.currentCohort)}&pathology=${encodeURIComponent(patho)}&limit=36`
  );
  const data = await res.json();
  state.cases = data.cases || [];
  state.uploadedMode = false;

  els.caseSelect.innerHTML = state.cases
    .map((c, idx) => {
      const ageStr = c.age === null ? '?y' : (c.age >= 200 ? '>89y' : `${c.age}y`);
      const dxStr = (c.ground_truth || []).join('+');
      return `<option value="${idx}">#${c.record_id} (${ageStr}, ${c.sex}) — Dx: ${dxStr}</option>`;
    })
    .join('');

  if (state.cases.length > 0) {
    state.currentCaseIdx = 0;
    state.explainClass = null;
    els.caseSelect.value = '0';
    await runScreening();
  }
}

async function runScreening() {
  if (state.uploadedMode && state.uploadedFiles.length > 0) {
    const fd = new FormData();
    state.uploadedFiles.forEach((f) => fd.append('files', f));
    fd.append('sampling_rate', state.uploadedFs || '100');
    fd.append('filter_probe', state.currentProbe);
    if (state.customGdMs > 0) fd.append('custom_gd_ms', String(state.customGdMs));
    if (state.explainClass) fd.append('explain_class', state.explainClass);
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    if (res.ok) {
      const payload = await res.json();
      state.lastResult = payload;
      renderScreeningResult(payload);
    }
    return;
  }
  const c = state.cases[state.currentCaseIdx];
  if (!c) return;

  const params = new URLSearchParams({
    cohort: state.currentCohort,
    index: String(c.index),
    filter_probe: state.currentProbe,
  });
  if (state.customGdMs > 0) {
    params.set('custom_gd_ms', String(state.customGdMs));
  }
  if (state.explainClass) {
    params.set('explain_class', state.explainClass);
  }

  const res = await fetch(`/api/screen?${params.toString()}`);
  const result = await res.json();
  state.lastResult = result;
  renderScreeningResult(result);
}

function renderScreeningResult(data) {
  const md = data.metadata || {};
  const ageTxt = md.age !== null && md.age !== undefined ? (md.age >= 200 ? '>89y' : `${md.age}y`) : 'Age N/A';
  els.patientStrip.textContent =
    `${md.cohort_name || md.cohort}  |  ID ${md.record_id || '—'}  |  ${ageTxt} ${md.sex || ''}  |  ${md.device || ''}  |  Filter: ${data.filter_applied.label}`;

  // Triage Banner
  const tr = data.triage;
  els.triageBanner.className = `triage-banner ${tr.color}`;
  els.triageTier.textContent = `${tr.tier} PRIORITY`;
  els.hrReadout.textContent = data.estimated_hr_bpm ? `HR ${data.estimated_hr_bpm} bpm` : 'HR — bpm';
  els.triageAction.textContent = tr.action;
  els.gtBadge.textContent = data.ground_truth
    ? `Verified Hospital Dx: ${data.ground_truth.join(', ')}`
    : 'Uploaded ECG (No Ground Truth)';
  els.uncertaintyReadout.textContent = `Entropy ${tr.uncertainty_bits.toFixed(3)} bits`;

  // Probability Comparison Bars (CardioGuard AP-Aug Ensemble vs Standard Baseline)
  const mc = data.model_comparison;
  const explained = data.explainability.explained_class;
  els.explainedLabel.textContent = `Explaining: ${explained}`;

  // Order pathologies with critical emergencies first, NORM last
  const displayOrder = ['MI', 'AFIB', 'STTC', 'CD', 'HYP', 'NORM'];
  els.probBars.innerHTML = displayOrder
    .map((code) => {
      const i = mc.classes.indexOf(code);
      const pAp = mc.ensemble_ap_aug[i];
      const pBase = mc.xresnet1d_baseline[i];
      const thr = mc.screening_thresholds[i];
      const urg = mc.urgency[code];

      let barClass = '';
      if (code !== 'NORM' && pAp >= thr) {
        barClass = urg === 'STAT' ? 'alert-stat' : 'alert-urgent';
      }
      const isSelected = code === explained ? 'selected' : '';
      return `
        <div class="prob-item ${isSelected}" data-class="${code}">
          <div class="prob-row-top">
            <div>
              <span class="prob-name">${code}</span>
              <span class="prob-sub">${mc.descriptions[code].split('(')[0].trim()}</span>
            </div>
            <div class="prob-nums">
              <span>${(pAp * 100).toFixed(1)}%</span>
              <span class="base-num">Base ${(pBase * 100).toFixed(1)}%</span>
            </div>
          </div>
          <div class="bar-stack">
            <div class="bar-track">
              <div class="bar-fill-ap ${barClass}" style="width:${Math.min(100, pAp * 100)}%"></div>
              <div class="thr-tick" style="left:${Math.min(99, thr * 100)}%" title="Screening threshold ${(thr * 100).toFixed(0)}%"></div>
            </div>
            <div class="bar-track" style="height:5px">
              <div class="bar-fill-base" style="width:${Math.min(100, pBase * 100)}%"></div>
            </div>
          </div>
        </div>`;
    })
    .join('');

  els.probBars.querySelectorAll('.prob-item').forEach((item) => {
    item.addEventListener('click', () => {
      state.explainClass = item.dataset.class;
      runScreening();
    });
  });

  // 12-Lead Anatomical Attribution Grid
  const leadImp = data.explainability.lead_importance;
  const maxImp = Math.max(...Object.values(leadImp), 0.01);
  els.leadBars.innerHTML = data.leads
    .map((lead) => {
      const val = leadImp[lead] || 0;
      const pct = (val * 100).toFixed(1);
      const isTop = val >= maxImp * 0.88;
      return `
        <div class="lead-cell ${isTop ? 'top-lead' : ''}">
          <div class="lead-cell-top">
            <span>${lead}</span>
            <span class="mono">${pct}%</span>
          </div>
          <div class="lead-mini-track">
            <div class="lead-mini-fill" style="width:${(val / maxImp) * 100}%"></div>
          </div>
        </div>`;
    })
    .join('');

  drawECGPaper(data);
}

/* AUTHENTIC HOSPITAL 12-LEAD ECG PAPER PLOTTER (3x4 + FULL 10s RHYTHM LEAD II) */
function drawECGPaper(data) {
  const canvas = els.canvas;
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  // 1) Thermal pink ECG graph paper background
  ctx.fillStyle = '#FFF9F9';
  ctx.fillRect(0, 0, W, H);

  // Calibrated millimeter grid: 10 seconds across W => 50 large boxes (0.2s each), 250 small boxes (0.04s each)
  const smallStep = W / 250;
  const largeStep = smallStep * 5;

  ctx.lineWidth = 0.6;
  ctx.strokeStyle = '#FCE4E4';
  ctx.beginPath();
  for (let x = 0; x <= W; x += smallStep) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
  }
  for (let y = 0; y <= H; y += smallStep) {
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
  }
  ctx.stroke();

  ctx.lineWidth = 1.1;
  ctx.strokeStyle = '#F3B8B8';
  ctx.beginPath();
  for (let x = 0; x <= W; x += largeStep) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
  }
  for (let y = 0; y <= H; y += largeStep) {
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
  }
  ctx.stroke();

  const sigFilt = data.signal_filtered_mv;
  const sigClean = data.signal_clean_mv;
  const cam = data.explainability.temporal_cam;
  const leadImp = data.explainability.lead_importance;
  const maxImp = Math.max(...Object.values(leadImp), 0.01);
  const isFiltered =
    data.filter_applied.probe !== 'clean' || (data.filter_applied.custom_gd_ms || 0) > 0.5;

  // Clinical 3x4 standard layout:
  // Col 0 (0.0-2.5s): I, II, III | Col 1 (2.5-5.0s): aVR, aVL, aVF | Col 2 (5.0-7.5s): V1, V2, V3 | Col 3 (7.5-10.0s): V4, V5, V6
  // Row 3 (bottom, full 0.0-10.0s): Lead II Rhythm Strip!
  const layout = [
    [0, 3, 6, 9],   // Row 0: I, aVR, V1, V4
    [1, 4, 7, 10],  // Row 1: II, aVL, V2, V5
    [2, 5, 8, 11],  // Row 2: III, aVF, V3, V6
  ];
  const padLeft = 36;
  const plotW = W - padLeft - 12;
  const rowH = H / 4;
  // Standard scale: 1 mV = 2 large boxes (10 mm)
  const pxPerMv = largeStep * 2.15;

  function drawCalibrationPulse(baselineY) {
    ctx.strokeStyle = '#102030';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(8, baselineY);
    ctx.lineTo(13, baselineY);
    ctx.lineTo(13, baselineY - pxPerMv);
    ctx.lineTo(25, baselineY - pxPerMv);
    ctx.lineTo(25, baselineY);
    ctx.lineTo(30, baselineY);
    ctx.stroke();
  }

  function drawStrip(leadIdx, startSample, endSample, x0, stripW, baselineY, label) {
    const nPts = endSample - startSample;
    const dx = stripW / (nPts - 1);

    // Optional Grad-CAM salience wash weighted by anatomical lead relevance
    if (state.showGradcam) {
      const leadScale = 0.35 + 0.65 * ((leadImp[data.leads[leadIdx]] || 0) / maxImp);
      for (let i = 0; i < nPts - 1; i += 2) {
        const w = cam[startSample + i] * leadScale;
        if (w > 0.12) {
          ctx.fillStyle = `rgba(220, 38, 38, ${(w * 0.32).toFixed(3)})`;
          ctx.fillRect(x0 + i * dx, baselineY - rowH * 0.44, dx * 2.2, rowH * 0.88);
        }
      }
    }

    // Optional Ghost Clean trace when a hardware filter / all-pass probe is active
    if (state.showGhost && isFiltered) {
      ctx.strokeStyle = 'rgba(37, 99, 235, 0.36)';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      for (let i = 0; i < nPts; i++) {
        const x = x0 + i * dx;
        const y = baselineY - sigClean[leadIdx][startSample + i] * pxPerMv;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Active ECG trace (crisp thermal ink)
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1.65;
    ctx.beginPath();
    for (let i = 0; i < nPts; i++) {
      const x = x0 + i * dx;
      const y = baselineY - sigFilt[leadIdx][startSample + i] * pxPerMv;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Lead label
    ctx.fillStyle = '#0F172A';
    ctx.font = '700 13px "IBM Plex Mono", monospace';
    ctx.fillText(label, x0 + 6, baselineY - rowH * 0.30);
  }

  // Draw 3x4 standard leads
  const colW = plotW / 4;
  for (let r = 0; r < 3; r++) {
    const baseY = rowH * (r + 0.56);
    drawCalibrationPulse(baseY);
    for (let c = 0; c < 4; c++) {
      const leadIdx = layout[r][c];
      const s0 = c * 250;
      const s1 = s0 + 250;
      drawStrip(leadIdx, s0, s1, padLeft + c * colW, colW - 4, baseY, data.leads[leadIdx]);
      if (c > 0) {
        // Vertical 2.5s lead separator mark
        ctx.strokeStyle = 'rgba(16, 32, 48, 0.25)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padLeft + c * colW - 2, baseY - 12);
        ctx.lineTo(padLeft + c * colW - 2, baseY + 12);
        ctx.stroke();
      }
    }
  }

  // Draw full 10-second Lead II Rhythm Strip along bottom row
  const rhythmBaseY = rowH * 3.56;
  drawCalibrationPulse(rhythmBaseY);
  drawStrip(1, 0, 1000, padLeft, plotW, rhythmBaseY, 'II (Rhythm — 10.0 s)');
}

/* EVENT HANDLERS */
els.cohortSelect.addEventListener('change', () => {
  state.currentCohort = els.cohortSelect.value;
  loadCases();
});

els.pathologyFilter.addEventListener('change', () => loadCases());

els.caseSelect.addEventListener('change', () => {
  state.currentCaseIdx = Number(els.caseSelect.value);
  state.explainClass = null;
  state.uploadedMode = false;
  runScreening();
});

els.prevCase.addEventListener('click', () => {
  if (state.cases.length === 0) return;
  state.currentCaseIdx = (state.currentCaseIdx - 1 + state.cases.length) % state.cases.length;
  els.caseSelect.value = String(state.currentCaseIdx);
  state.explainClass = null;
  runScreening();
});

els.nextCase.addEventListener('click', () => {
  if (state.cases.length === 0) return;
  state.currentCaseIdx = (state.currentCaseIdx + 1) % state.cases.length;
  els.caseSelect.value = String(state.currentCaseIdx);
  state.explainClass = null;
  runScreening();
});

els.toggleGradcam.addEventListener('change', () => {
  state.showGradcam = els.toggleGradcam.checked;
  if (state.lastResult) drawECGPaper(state.lastResult);
});

els.toggleGhost.addEventListener('change', () => {
  state.showGhost = els.toggleGhost.checked;
  if (state.lastResult) drawECGPaper(state.lastResult);
});

els.probeButtons.querySelectorAll('.probe-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    els.probeButtons.querySelectorAll('.probe-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.currentProbe = btn.dataset.probe;
    state.customGdMs = 0;
    els.gdSlider.value = '0';
    els.gdReadout.textContent = '0 ms (Off)';
    runScreening();
  });
});

let sliderTimer = null;
els.gdSlider.addEventListener('input', () => {
  const val = Number(els.gdSlider.value);
  state.customGdMs = val;
  els.gdReadout.textContent = val > 0 ? `${val} ms (|H|=1)` : '0 ms (Off)';
  els.probeButtons.querySelectorAll('.probe-btn').forEach((b) => b.classList.remove('active'));
  if (val === 0) {
    state.currentProbe = 'clean';
    els.probeButtons.querySelector('[data-probe="clean"]').classList.add('active');
  }
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => runScreening(), 120);
});

/* CROSS-COUNTRY BENCHMARK TAB */
async function loadBenchmark() {
  const res = await fetch('/api/benchmark');
  const bench = await res.json();
  if (!bench || !bench.cohorts) return;
  state.benchmarkLoaded = true;

  const order = ['ptbxl_test', 'cpsc2018', 'cpsc2018_plus_extra', 'georgia', 'chapman_shaoxing'];
  const names = {
    ptbxl_test: 'Germany — PTB-XL Fold 10 (Internal)',
    cpsc2018: 'China — CPSC 2018 (11 Hospitals, Cold)',
    cpsc2018_plus_extra: 'China — CPSC + Extra w/ MI (Cold)',
    georgia: 'USA — Georgia G12EC (Emory Univ., Cold)',
    chapman_shaoxing: 'China — Chapman-Shaoxing (Cold)',
  };

  let totalEval = 0;
  const recs = [];
  const rowsHtml = [];

  for (const key of order) {
    const c = bench.cohorts[key];
    if (!c) continue;
    if (key !== 'cpsc2018_plus_extra') totalEval += c.n_samples;
    const pClean = c.probes.clean;
    const p135 = c.probes.allpass_135ms;
    const rec = bench.recovery_summary?.[key]?.allpass_135ms?.xresnet_ablation_macro;
    const ci = bench.statistical_tests?.[key]?.clean?.ci_ensemble;
    const pt = bench.statistical_tests?.[key]?.allpass_135ms?.paired_test_ap_vs_base;
    const lgb = c.lightgbm_clean?.macro_auroc;

    if (rec && rec.recovery_pct !== null && rec.recovery_pct !== undefined) {
      recs.push(rec.recovery_pct);
    }

    rowsHtml.push(`
      <tr>
        <td><strong>${names[key] || key}</strong></td>
        <td class="num">${c.n_samples.toLocaleString()}</td>
        <td class="num">${lgb ? lgb.toFixed(4) : '—'}</td>
        <td class="num">${pClean.xresnet1d_baseline.macro_auroc.toFixed(4)}</td>
        <td class="num"><strong>${pClean.ensemble_ap_aug.macro_auroc.toFixed(4)}</strong> ${ci ? `(${ci.ci_low.toFixed(3)}–${ci.ci_high.toFixed(3)})` : ''}</td>
        <td class="num">${p135 ? p135.xresnet1d_baseline.macro_auroc.toFixed(4) : '—'}</td>
        <td class="num">${p135 ? p135.xresnet1d_ap_aug.macro_auroc.toFixed(4) : '—'}</td>
        <td>${rec && rec.recovery_pct !== null ? `<span class="rec-pill">${rec.recovery_pct.toFixed(1)}%</span>` : '—'}</td>
        <td class="num">${pt ? `p=${pt.p_value.toFixed(4)}` : '—'}</td>
      </tr>
    `);
  }

  els.benchmarkTableBody.innerHTML = rowsHtml.join('');

  const gerAuc = bench.cohorts.ptbxl_test?.probes?.clean?.ensemble_ap_aug?.macro_auroc;
  const avgRec = recs.length ? recs.reduce((a, b) => a + b, 0) / recs.length : null;
  const gerEce = bench.cohorts.ptbxl_test?.probes?.clean?.ensemble_ap_aug?.macro_ece;

  els.benchKpiStrip.innerHTML = `
    <div class="kpi-box"><span class="kpi-val">${totalEval.toLocaleString()}</span><span class="kpi-lbl">Held-Out Test ECGs (3 Countries)</span></div>
    <div class="kpi-box"><span class="kpi-val">${gerAuc ? gerAuc.toFixed(4) : '—'}</span><span class="kpi-lbl">Germany Fold 10 Macro-AUROC</span></div>
    <div class="kpi-box"><span class="kpi-val teal">${avgRec ? avgRec.toFixed(1) + '%' : '—'}</span><span class="kpi-lbl">Mean Phase-Drop Recovery</span></div>
    <div class="kpi-box"><span class="kpi-val">${gerEce ? gerEce.toFixed(4) : '—'}</span><span class="kpi-lbl">Calibrated ECE (Fold 10)</span></div>
  `;
}

/* UPLOAD REAL ECG TAB */
els.fileInput.addEventListener('change', () => {
  const files = Array.from(els.fileInput.files || []);
  els.uploadFileList.textContent = files.length
    ? `Selected: ${files.map((f) => f.name).join(', ')}`
    : 'Accepts .csv, .npy, or paired .hea + .dat/.mat WFDB records';
});

els.uploadForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  els.uploadError.classList.add('hidden');
  const files = Array.from(els.fileInput.files || []);
  if (!files.length) {
    els.uploadError.textContent = 'Select at least one 12-lead ECG file before running screening.';
    els.uploadError.classList.remove('hidden');
    return;
  }

  const fd = new FormData();
  files.forEach((f) => fd.append('files', f));
  fd.append('sampling_rate', els.uploadFs.value || '100');
  fd.append('filter_probe', state.currentProbe);

  try {
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.detail || 'Upload screening failed');
    }
    state.uploadedMode = true;
    state.uploadedFiles = files;
    state.uploadedFs = els.uploadFs.value || '100';
    state.lastResult = payload;
    switchTab('screening');
    renderScreeningResult(payload);
  } catch (err) {
    els.uploadError.textContent = err.message;
    els.uploadError.classList.remove('hidden');
  }
});

init();
