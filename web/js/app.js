/**
 * AKIRA Rehabilitation System - Frontend Controller
 * Connects to Python REST Backend, renders charts, handles live inference playground,
 * and controls stratified batch verification.
 */

const API_BASE = window.location.origin;

let appState = {
  currentTab: 'overview',
  activeModel: 'xgboost_opt',
  modelsData: null,
  overviewData: null,
  presetSamples: {},
  featureRanges: {},
  currentFeatures: {},
  currentTrueLabel: null,
  activeConfusionMatrix: 'xgboost',
  chartInstances: {}
};

const ACTIVITY_META = {
  'Walking': { icon: '🚶', color: '#38bdf8' },
  'Heel-Toe Gait': { icon: '👟', color: '#10b981' },
  'Hip Abduction': { icon: '🦵', color: '#818cf8' },
  'Knee Flexion': { icon: '🦿', color: '#f59e0b' },
  'Squat': { icon: '🏋️', color: '#a855f7' },
  'Abnormal Gait': { icon: '⚠️', color: '#f43f5e' }
};

const CM_DESCRIPTIONS = {
  'xgboost': {
    title: 'XGBoost (Optimized & Balanced)',
    img: '/results/confusion_matrix_xgboost.png',
    desc: 'Gradient-boosted decision trees tuned via StratifiedGroupKFold with balanced sample weights across all 30 PHYTMO subjects.'
  },
  'random_forest': {
    title: 'Random Forest (Baseline / Balanced)',
    img: '/results/confusion_matrix_random_forest_(baseline).png',
    desc: 'Class-balanced Random Forest evaluated on strictly unseen test subjects using 88 time, Welch AC-PSD, and orientation-invariant magnitude features.'
  },
  '1d_cnn': {
    title: '1D Convolutional Neural Network',
    img: '/results/confusion_matrix_1d_cnn.png',
    desc: 'Evaluated on standardized 6x200 raw IMU sequence windows with AdaptiveAvgPool1d and class-weighted loss.'
  },
  'lstm': {
    title: 'Long Short-Term Memory (LSTM)',
    img: '/results/confusion_matrix_lstm.png',
    desc: '2-layer recurrent sequence network trained with validation checkpointing and class-weighted CrossEntropyLoss.'
  },
  'cnn_lstm': {
    title: 'CNN + LSTM Hybrid Network',
    img: '/results/confusion_matrix_cnn_lstm.png',
    desc: 'Combines Conv1D + BatchNorm spatial filters with a 2-layer LSTM temporal aggregator.'
  },
  'transformer': {
    title: 'Time-Series Transformer (Attention)',
    img: '/results/confusion_matrix_transformer.png',
    desc: 'Multi-head self-attention encoder with learnable positional embeddings over 200-sample windows.'
  }
};

document.addEventListener('DOMContentLoaded', async () => {
  setupNavigation();
  setupEventListeners();
  await loadInitialData();
  renderTimelineStages();
  renderDatasetTable();
  renderTaskModelsTable();
  initCharts();
  loadDefaultPreset('Walking');
});

function setupNavigation() {
  const tabs = document.querySelectorAll('.tab-btn');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => switchTab(tab.dataset.tab));
  });
  const hash = window.location.hash.replace('#', '');
  if (['overview', 'benchmarks', 'ble-stream', 'testing', 'batch', 'science'].includes(hash)) {
    switchTab(hash);
  }
}

function switchTab(tabId) {
  appState.currentTab = tabId;
  window.location.hash = tabId;
  document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.toggle('active', btn.dataset.tab === tabId));
  document.querySelectorAll('.tab-pane').forEach(pane => pane.classList.toggle('active', pane.id === `tab-${tabId}`));

  if (tabId === 'benchmarks') {
    setTimeout(() => Object.values(appState.chartInstances).forEach(chart => chart && chart.resize()), 100);
  }
  if (tabId === 'ble-stream') {
    setTimeout(() => {
      const canvas = document.getElementById('canvas-oscilloscope');
      if (canvas && canvas.parentElement) {
        canvas.width = canvas.parentElement.clientWidth;
        canvas.height = canvas.parentElement.clientHeight || 220;
      }
    }, 100);
  }
}

function setupEventListeners() {
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', () => loadDefaultPreset(btn.dataset.activity));
  });

  const randomBtn = document.getElementById('btn-random-sample');
  if (randomBtn) randomBtn.addEventListener('click', fetchRandomSample);

  const runBtn = document.getElementById('btn-run-inference');
  if (runBtn) runBtn.addEventListener('click', runLiveInference);

  const modelSelect = document.getElementById('playground-model-select');
  if (modelSelect) {
    modelSelect.addEventListener('change', (e) => {
      appState.activeModel = e.target.value;
      runLiveInference();
    });
  }

  document.querySelectorAll('.range-slider').forEach(slider => {
    slider.addEventListener('input', (e) => {
      const feature = slider.dataset.feature;
      const val = parseFloat(slider.value);
      const valDisplay = document.getElementById(`val-${feature}`);
      if (valDisplay) valDisplay.textContent = formatFeatureVal(val);
      appState.currentFeatures[feature] = val;
    });
  });

  document.querySelectorAll('.cm-select-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.cm-select-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderConfusionMatrix(btn.dataset.model);
    });
  });

  const batchRunBtn = document.getElementById('btn-run-batch');
  if (batchRunBtn) batchRunBtn.addEventListener('click', runBatchTest);
}

function formatFeatureVal(val) {
  const num = parseFloat(val);
  if (Math.abs(num) >= 100) return num.toFixed(0);
  if (Math.abs(num) >= 10) return num.toFixed(1);
  return num.toFixed(2);
}

async function loadInitialData() {
  try {
    const [statusRes, overviewRes, modelsRes, samplesRes] = await Promise.all([
      fetch(`${API_BASE}/api/status`).then(r => r.json()),
      fetch(`${API_BASE}/api/overview`).then(r => r.json()),
      fetch(`${API_BASE}/api/models`).then(r => r.json()),
      fetch(`${API_BASE}/api/samples`).then(r => r.json())
    ]);

    appState.overviewData = overviewRes;
    appState.modelsData = modelsRes;
    appState.presetSamples = samplesRes.samples || {};
    appState.featureRanges = samplesRes.feature_ranges || {};

    applyDynamicSliderRanges();
    updateHeroKpis(statusRes, modelsRes);

    const statusPill = document.getElementById('server-status-pill');
    if (statusPill) {
      statusPill.innerHTML = `<span class="status-indicator"></span> AI Online (${statusRes.active_models.length} Models • ${statusRes.feature_count} Feats)`;
    }

    renderBenchmarkTable(modelsRes.summary_table);
    renderStabilityRegressors(modelsRes.stability_regressors);
  } catch (err) {
    console.error('Error loading initial data:', err);
  }
}

function applyDynamicSliderRanges() {
  Object.entries(appState.featureRanges).forEach(([feat, range]) => {
    const slider = document.querySelector(`.range-slider[data-feature="${feat}"]`);
    if (slider) {
      slider.min = range.min;
      slider.max = range.max;
      slider.step = range.step;
    }
  });
}

function updateHeroKpis(statusRes, modelsRes) {
  const summary = modelsRes.summary_table || [];
  const audit = modelsRes.audit_summary || {};
  const stabList = modelsRes.stability_regressors || [];

  const bestF1Row = summary.reduce((best, r) => (!best || r.macro_f1 > best.macro_f1 ? r : best), null);
  const bestAccRow = summary.reduce((best, r) => (!best || r.accuracy > best.accuracy ? r : best), null);

  const kpiFeatPill = document.getElementById('hero-pill-features');
  if (kpiFeatPill && statusRes.feature_count) {
    kpiFeatPill.textContent = `${statusRes.feature_count} Kinematic Features`;
  }

  const kpiF1 = document.getElementById('hero-stat-f1');
  const kpiF1Sub = document.getElementById('hero-stat-f1-sub');
  if (kpiF1 && bestF1Row) {
    kpiF1.textContent = `${bestF1Row.macro_f1.toFixed(2)}%`;
    if (kpiF1Sub) kpiF1Sub.textContent = bestF1Row.name;
  }

  const kpiAcc = document.getElementById('hero-stat-acc');
  const kpiAccSub = document.getElementById('hero-stat-acc-sub');
  if (kpiAcc && bestAccRow) {
    kpiAcc.textContent = `${bestAccRow.accuracy.toFixed(2)}%`;
    if (kpiAccSub) kpiAccSub.textContent = bestAccRow.name;
  }

  const kpiLat = document.getElementById('hero-stat-lat');
  if (kpiLat && audit.avg_latency_ms !== undefined) {
    kpiLat.textContent = `${audit.avg_latency_ms.toFixed(3)} ms`;
  }

  const kpiStab = document.getElementById('hero-stat-stab');
  const kpiStabSub = document.getElementById('hero-stat-stab-sub');
  if (kpiStab && stabList.length > 0) {
    const bestReg = stabList[0];
    kpiStab.textContent = `R² ${bestReg.r2.toFixed(2)}`;
    if (kpiStabSub) kpiStabSub.textContent = `MM-Motion (RMSE ${bestReg.rmse.toFixed(2)})`;
  }

  const champRow = bestF1Row || summary.find(r => r.name.includes('CNN + LSTM Hybrid')) || summary[0];
  const champTitle = document.getElementById('champion-title');
  const champF1 = document.getElementById('champion-f1');
  const champLat = document.getElementById('champion-lat');
  if (champRow) {
    if (champTitle) champTitle.textContent = champRow.name;
    if (champF1) champF1.textContent = `${champRow.macro_f1.toFixed(2)}%`;
    if (champLat) champLat.textContent = `${champRow.inference_time_sec.toFixed(3)}s`;
  }
}

function renderTimelineStages() {
  const container = document.getElementById('timeline-container');
  if (!container || !appState.overviewData) return;
  const stages = appState.overviewData.stages || [];
  container.innerHTML = stages.map((st, idx) => `
    <div class="stage-card">
      <div class="stage-header">
        <div class="stage-title-wrap">
          <div class="stage-number">${idx + 1}</div>
          <div>
            <h4>${st.title}</h4>
            <span class="stage-meta">${st.stage} • ${st.phase}</span>
          </div>
        </div>
        <span class="stage-badge">${st.badge}</span>
      </div>
      <p class="stage-desc">${st.description}</p>
      <ul class="stage-bullets">
        ${st.highlights.map(h => `<li>${h}</li>`).join('')}
      </ul>
    </div>
  `).join('');
}

function renderDatasetTable() {
  const tbody = document.getElementById('dataset-table-body');
  if (!tbody || !appState.overviewData) return;
  const datasets = appState.overviewData.dataset_roles || [];
  tbody.innerHTML = datasets.map(d => `
    <tr>
      <td><strong>${d.dataset}</strong></td>
      <td><span class="table-tag">${d.type}</span></td>
      <td><strong>${d.role}</strong></td>
      <td>${d.use_case}</td>
    </tr>
  `).join('');
}

function renderTaskModelsTable() {
  const tbody = document.getElementById('task-models-body');
  if (!tbody || !appState.overviewData) return;
  const tasks = appState.overviewData.task_models || [];
  tbody.innerHTML = tasks.map(t => `
    <tr>
      <td>
        <strong>${t.task}</strong><br>
        <span style="font-size:0.75rem; color:var(--text-dim);">${t.question}</span>
      </td>
      <td><strong style="color:var(--emerald-primary);">${t.primary_model}</strong></td>
      <td style="font-size:0.82rem; color:var(--text-muted);">${t.supporting_models}</td>
      <td style="font-size:0.82rem;">${t.inputs_outputs}</td>
    </tr>
  `).join('');
}

function renderBenchmarkTable(models) {
  const tbody = document.getElementById('benchmark-table-body');
  if (!tbody || !models) return;
  tbody.innerHTML = models.map(m => `
    <tr>
      <td>
        <strong>${m.name}</strong><br>
        <span style="font-size:0.75rem; color:var(--text-dim);">${m.type}</span>
      </td>
      <td><span class="table-tag">${m.track}</span></td>
      <td><strong style="color:var(--emerald-primary);">${m.accuracy.toFixed(2)}%</strong></td>
      <td><strong style="color:var(--cyan-primary);">${m.macro_f1.toFixed(2)}%</strong></td>
      <td>${m.train_time_sec}s</td>
      <td><span style="font-family:var(--font-mono);">${m.inference_latency_ms} ms</span></td>
      <td><span class="status-badge" style="font-size:0.72rem;">${m.badge}</span></td>
    </tr>
  `).join('');
}

function renderStabilityRegressors(regressors) {
  const container = document.getElementById('stability-regressors-list');
  if (!container || !regressors) return;
  container.innerHTML = regressors.map(r => `
    <div style="display:flex; justify-content:space-between; align-items:center; padding:12px; background:rgba(255,255,255,0.02); border-radius:var(--radius-sm); margin-bottom:8px; border:1px solid rgba(255,255,255,0.05);">
      <div>
        <strong style="font-size:0.9rem;">${r.model}</strong><br>
        <span style="font-size:0.75rem; color:var(--text-dim);">${r.status}</span>
      </div>
      <div style="text-align:right;">
        <span style="font-family:var(--font-mono); font-weight:700; color:var(--emerald-primary);">R² = ${r.r2.toFixed(3)}</span><br>
        <span style="font-size:0.72rem; color:var(--text-muted);">RMSE = ${r.rmse.toFixed(2)} | MAE = ${(r.mae ?? 0).toFixed(2)}</span>
      </div>
    </div>
  `).join('');
}

function renderConfusionMatrix(modelKey) {
  appState.activeConfusionMatrix = modelKey;
  const data = CM_DESCRIPTIONS[modelKey];
  if (!data) return;
  const imgEl = document.getElementById('cm-image');
  const titleEl = document.getElementById('cm-title');
  const descEl = document.getElementById('cm-description');
  if (imgEl) imgEl.src = `${data.img}?t=${Date.now()}`;
  if (titleEl) titleEl.textContent = data.title;
  if (descEl) descEl.textContent = data.desc;
}

function initCharts() {
  if (typeof Chart === 'undefined') return;
  const accCtx = document.getElementById('chart-accuracy-comparison');
  if (accCtx && appState.modelsData) {
    const models = appState.modelsData.summary_table || [];
    const shortChartName = (n) => n
      .replace('Random Forest (Baseline)', 'RF (Base)')
      .replace('Random Forest (Optimized)', 'RF (Opt)')
      .replace('Logistic Regression (Scaled)', 'LogReg')
      .replace('XGBoost (Optimized)', 'XGB (Opt)')
      .replace('CNN + LSTM Hybrid', 'CNN+LSTM');
    appState.chartInstances.accuracy = new Chart(accCtx, {
      type: 'bar',
      data: {
        labels: models.map(m => shortChartName(m.name)),
        datasets: [
          { label: 'Accuracy (%)', data: models.map(m => m.accuracy), backgroundColor: 'rgba(56, 189, 248, 0.8)', borderRadius: 6 },
          { label: 'Macro F1 (%)', data: models.map(m => m.macro_f1), backgroundColor: 'rgba(99, 102, 241, 0.8)', borderRadius: 6 }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#94a3b8', font: { family: 'Inter' } } } },
        scales: {
          x: { ticks: { color: '#94a3b8', font: { size: 10 } }, grid: { display: false } },
          y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.05)' }, max: 100 }
        }
      }
    });
  }

  fetch(`${API_BASE}/api/feature-importance`)
    .then(r => r.json())
    .then(data => {
      const topFeatCtx = document.getElementById('chart-feature-importance');
      if (topFeatCtx && data.xgboost && data.xgboost.length > 0) {
        const feats = data.xgboost.slice(0, 8);
        appState.chartInstances.features = new Chart(topFeatCtx, {
          type: 'bar',
          data: {
            labels: feats.map(f => f.feature),
            datasets: [{ label: 'XGBoost Importance', data: feats.map(f => f.importance), backgroundColor: 'rgba(56, 189, 248, 0.7)', borderRadius: 6 }]
          },
          options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
              x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.05)' } },
              y: { ticks: { color: '#94a3b8', font: { family: 'JetBrains Mono', size: 11 } }, grid: { display: false } }
            }
          }
        });
      }
    });
}

function loadDefaultPreset(activityName) {
  document.querySelectorAll('.preset-btn').forEach(btn => btn.classList.toggle('active', btn.dataset.activity === activityName));
  const samplesList = appState.presetSamples[activityName] || [];
  if (samplesList.length > 0) {
    const sample = samplesList[0];
    appState.currentFeatures = { ...sample.features };
    appState.currentTrueLabel = sample.label;
    updateSlidersFromFeatures(sample.key_features);
    runLiveInference();
  }
}

function updateSlidersFromFeatures(keyFeatures) {
  if (!keyFeatures) return;
  for (const [key, val] of Object.entries(keyFeatures)) {
    const slider = document.querySelector(`.range-slider[data-feature="${key}"]`);
    const valDisplay = document.getElementById(`val-${key}`);
    if (slider) {
      if (val > parseFloat(slider.max)) slider.max = val * 1.1;
      slider.value = val;
    }
    if (valDisplay) valDisplay.textContent = formatFeatureVal(val);
    appState.currentFeatures[key] = val;
  }
}

async function fetchRandomSample() {
  try {
    const res = await fetch(`${API_BASE}/api/random-sample`).then(r => r.json());
    if (res && res.features) {
      appState.currentFeatures = { ...res.features };
      appState.currentTrueLabel = res.true_label;
      document.querySelectorAll('.preset-btn').forEach(btn => btn.classList.toggle('active', btn.dataset.activity === res.true_label));
      updateSlidersFromFeatures(res.key_features);
      runLiveInference();
    }
  } catch (err) {
    console.error('Error fetching random sample:', err);
  }
}

async function runLiveInference() {
  const model = appState.activeModel || 'xgboost_opt';
  const features = appState.currentFeatures;
  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, features })
    }).then(r => r.json());
    if (!res.error) renderPredictionOutput(res);
  } catch (err) {
    console.error('Prediction failed:', err);
  }
}

function renderPredictionOutput(data) {
  const meta = ACTIVITY_META[data.predicted_class] || { icon: '🏃', color: '#38bdf8' };
  const iconEl = document.getElementById('pred-icon');
  const nameEl = document.getElementById('pred-name');
  const confEl = document.getElementById('pred-conf');
  const badgeEl = document.getElementById('pred-ground-truth-badge');
  const latencyEl = document.getElementById('pred-latency');

  if (iconEl) iconEl.textContent = meta.icon;
  if (nameEl) nameEl.textContent = data.predicted_class;
  if (confEl) confEl.innerHTML = `Confidence: <b>${data.confidence}%</b>`;
  if (latencyEl) latencyEl.textContent = `${data.latency_ms} ms`;

  if (badgeEl) {
    if (appState.currentTrueLabel) {
      const isMatch = appState.currentTrueLabel === data.predicted_class;
      badgeEl.className = `ground-truth-badge ${isMatch ? 'match' : 'mismatch'}`;
      badgeEl.textContent = isMatch
        ? `✓ Matches Ground Truth (${appState.currentTrueLabel})`
        : `✗ Ground Truth: ${appState.currentTrueLabel}`;
      badgeEl.style.display = 'inline-block';
    } else {
      badgeEl.style.display = 'none';
    }
  }

  const probasList = document.getElementById('pred-probas-list');
  if (probasList && data.probabilities) {
    probasList.innerHTML = Object.entries(data.probabilities).map(([cName, pVal]) => `
      <div class="proba-item">
        <div class="proba-labels"><span class="name">${cName}</span><span class="percent">${pVal.toFixed(1)}%</span></div>
        <div class="proba-bar-bg"><div class="proba-bar-fill" style="width: ${pVal}%;"></div></div>
      </div>
    `).join('');
  }

  const stabScoreEl = document.getElementById('pred-stability-score');
  const stabCatEl = document.getElementById('pred-stability-category');
  const stabDescEl = document.getElementById('pred-stability-desc');
  if (stabScoreEl) stabScoreEl.textContent = `${data.stability_score}%`;
  if (stabCatEl) {
    stabCatEl.textContent = data.stability_category;
    let colClass = 'status-green';
    if (data.stability_score < 70) colClass = 'status-amber';
    if (data.stability_score < 50) colClass = 'status-red';
    stabCatEl.className = `metric-sm-status ${colClass}`;
  }
  if (stabDescEl) stabDescEl.textContent = data.stability_description;

  const jerkEl = document.getElementById('pred-jerk-val');
  const smoothStatusEl = document.getElementById('pred-smoothness-status');
  if (jerkEl) jerkEl.textContent = `${data.smoothness.rms_jerk} m/s³`;
  if (smoothStatusEl) {
    smoothStatusEl.textContent = data.smoothness.status;
    let colClass = 'status-green';
    if (data.smoothness.rms_jerk > 20) colClass = 'status-amber';
    if (data.smoothness.rms_jerk > 45) colClass = 'status-red';
    smoothStatusEl.className = `metric-sm-status ${colClass}`;
  }

  const clinicalNotesEl = document.getElementById('pred-clinical-notes');
  const rehabRecEl = document.getElementById('pred-rehab-rec');
  if (clinicalNotesEl) clinicalNotesEl.textContent = data.clinical_notes;
  if (rehabRecEl) rehabRecEl.textContent = data.recommendation;
}

async function runBatchTest() {
  const model = document.getElementById('batch-model-select').value;
  const sampleVal = document.getElementById('batch-sample-count').value;
  const sampleCount = sampleVal === 'all' ? 'all' : parseInt(sampleVal, 10);
  const btn = document.getElementById('btn-run-batch');

  if (btn) {
    btn.disabled = true;
    btn.textContent = '⏳ Evaluating...';
  }
  try {
    const res = await fetch(`${API_BASE}/api/batch-test`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, sample_count: sampleCount })
    }).then(r => r.json());
    if (res.error) alert(res.error);
    else renderBatchResults(res);
  } catch (err) {
    console.error('Batch test error:', err);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Run Live Evaluation';
    }
  }
}

function renderBatchResults(data) {
  const container = document.getElementById('batch-results-container');
  if (!container) return;
  container.style.display = 'grid';

  document.getElementById('batch-acc-val').textContent = `${data.accuracy}% (F1: ${data.macro_f1 ?? 0}%)`;
  document.getElementById('batch-correct-val').textContent = `${data.correct_predictions} / ${data.sample_count}`;
  document.getElementById('batch-latency-val').textContent = `${data.avg_latency_per_window_ms} ms / window`;

  const table = document.getElementById('batch-matrix-table');
  if (table && data.confusion_matrix) {
    let html = '<thead><tr><th>True \\ Pred</th>';
    data.classes.forEach(c => { html += `<th>${c.split(' ')[0]}</th>`; });
    html += '</tr></thead><tbody>';
    data.confusion_matrix.forEach((row, rIdx) => {
      html += `<tr><th>${data.classes[rIdx]}</th>`;
      row.forEach((cellVal, cIdx) => {
        const isDiag = rIdx === cIdx;
        const cellClass = isDiag && cellVal > 0 ? 'correct' : (cellVal > 0 ? 'mismatch' : '');
        html += `<td class="${cellClass}">${cellVal}</td>`;
      });
      html += '</tr>';
    });
    html += '</tbody>';
    table.innerHTML = html;
  }

  const classTbody = document.getElementById('batch-class-stats-body');
  if (classTbody && data.class_stats) {
    classTbody.innerHTML = Object.entries(data.class_stats).map(([cName, stats]) => `
      <tr>
        <td><strong>${cName}</strong></td>
        <td>${stats.support}</td>
        <td>${stats.correct}</td>
        <td style="color:var(--cyan-primary); font-weight:600;">${stats.precision}%</td>
        <td style="color:var(--indigo-primary); font-weight:600;">${stats.recall}%</td>
        <td style="color:var(--emerald-primary); font-weight:700;">${stats.f1}%</td>
      </tr>
    `).join('');
  }
}
