/**
 * AKIRA Rehabilitation System - Live Web Bluetooth (BLE) Dual-IMU Controller & Real-Time Model Checker
 *
 * Supports:
 * - Dual ESP32-C3 devices: `ESP32-REHAB-A` (Tibia / Proximal) & `ESP32-REHAB-B` (Foot / Distal)
 *   streaming 28-byte `ImuBlePacket` (uint32 timestampMs + 6 floats @ 100 Hz).
 * - Legacy single-hub 52-byte `DualImuPacket` (uint32 timestampMs + 12 floats @ 100 Hz).
 * - Complementary-filter ankle ROM with neutral zero-calibration.
 * - Real-time 200-sample windowing -> `/api/predict-raw-window`.
 * - Standardized AkiraDatasetLoader-compatible CSV export.
 */

const BLE_CONFIG = {
  SERVICE_UUID: '6e400001-b5a3-f393-e0a9-e50e24dcca9e',
  DATA_CHAR_UUID: '6e400002-b5a3-f393-e0a9-e50e24dcca9e',
  STATUS_CHAR_UUID: '6e400003-b5a3-f393-e0a9-e50e24dcca9e',
  DEVICE_NAME_PREFIX: 'ESP32-REHAB',
  DUAL_PACKET_SIZE_BYTES: 28,
  LEGACY_PACKET_SIZE_BYTES: 52,
  SAMPLE_RATE_HZ: 100
};

const EXERCISE_ICONS = {
  'Walking': '🚶',
  'Heel-Toe Gait': '👟',
  'Squat': '🏋️',
  'Knee Flexion': '🦿',
  'Hip Abduction': '🦵',
  'Abnormal Gait': '⚠️'
};

const bleState = {
  // Dual-device slot connections
  slots: {
    A: { device: null, server: null, char: null, connected: false, name: 'ESP32-REHAB-A', packets: 0, latest: null, clockOffsetMs: null },
    B: { device: null, server: null, char: null, connected: false, name: 'ESP32-REHAB-B', packets: 0, latest: null, clockOffsetMs: null }
  },
  lastMergedTimestampMs: 0,
  get isConnected() {
    return this.slots.A.connected || this.slots.B.connected;
  },

  // Simulation
  isSimulating: false,
  simTimer: null,
  simActivity: 'Walking',
  simPhase: 0,

  // Stream Buffers & Telemetry
  rollingBuffer: [],
  waveformBuffer: [],
  packetCount: 0,
  rateCount: 0,
  rateHz: 0.0,
  lastRateCalcTime: performance.now(),
  lastInferenceTime: 0,
  inferenceIntervalMs: 800,
  isInferencePending: false,

  // Kinematics & Complementary-Filtered Ankle ROM
  selectedChannel: 's1',
  romOffsetDeg: null,
  baselineSamples: [],
  fusedRelAngle: 0.0,
  lastRomTimestampMs: null,
  currentAnkleAngle: 0.0,
  maxDorsiflexion: 0.0,
  maxPlantarflexion: 0.0,
  repCount: 0,
  lastZeroCrossTime: 0,
  repStatePos: null,
  repCadence: 0,

  // Live Ground Truth & Model Accuracy Verification
  activeGroundTruth: 'Walking',
  sessionStats: {
    totalWindows: 0,
    matchedWindows: 0,
    perModelHits: {
      'cnn_lstm': { total: 0, hits: 0 },
      'xgboost_opt': { total: 0, hits: 0 },
      'random_forest_opt': { total: 0, hits: 0 },
      'xgboost_transfer': { total: 0, hits: 0 }
    }
  },

  // Trial Session Recording
  recording: {
    isRecording: false,
    records: [],
    startTime: 0,
    participantId: 'P01'
  }
};

document.addEventListener('DOMContentLoaded', () => {
  initBleControls();
  initOscilloscope();
});

function initBleControls() {
  const btnConnectA = document.getElementById('btn-ble-connect-a');
  const btnConnectB = document.getElementById('btn-ble-connect-b');
  const btnDisconnect = document.getElementById('btn-ble-disconnect');
  const btnSimulate = document.getElementById('btn-ble-simulate');
  const btnZeroRom = document.getElementById('btn-rom-calibrate');
  const btnResetStats = document.getElementById('btn-reset-live-stats');
  const channelSelect = document.getElementById('sensor-channel-select');
  const btnRecord = document.getElementById('btn-toggle-record');
  const btnExport = document.getElementById('btn-export-csv');

  if (btnConnectA) btnConnectA.addEventListener('click', () => connectWebBluetooth('A'));
  if (btnConnectB) btnConnectB.addEventListener('click', () => connectWebBluetooth('B'));
  if (btnDisconnect) btnDisconnect.addEventListener('click', disconnectAllWebBluetooth);
  if (btnSimulate) btnSimulate.addEventListener('click', toggleHardwareSimulation);
  if (btnZeroRom) btnZeroRom.addEventListener('click', calibrateRomZero);
  if (btnResetStats) btnResetStats.addEventListener('click', resetLiveSessionStats);

  if (channelSelect) {
    channelSelect.addEventListener('change', (e) => {
      bleState.selectedChannel = e.target.value;
      const lbl = document.getElementById('scope-channel-label');
      if (lbl) {
        lbl.textContent = e.target.value === 's1'
          ? 'Device A / Tibia (Proximal)'
          : 'Device B / Foot (Distal)';
      }
    });
  }

  document.querySelectorAll('.sim-act-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.sim-act-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      bleState.simActivity = btn.dataset.act;
      selectGroundTruth(btn.dataset.act);
      resetRomAndStatsForNewExercise();
    });
  });

  document.querySelectorAll('.gt-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      selectGroundTruth(btn.dataset.gt);
    });
  });

  if (btnRecord) btnRecord.addEventListener('click', toggleTrialRecording);
  if (btnExport) btnExport.addEventListener('click', exportSessionCSV);
}

function selectGroundTruth(activity) {
  bleState.activeGroundTruth = activity;
  document.querySelectorAll('.gt-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.gt === activity);
  });
  const bannerDesc = document.getElementById('live-match-reason');
  if (bannerDesc && !bleState.isConnected && !bleState.isSimulating) {
    bannerDesc.textContent = `Ground Truth target set to ${activity}. Connect sensor(s) or start simulation to evaluate.`;
  }
}

function resetRomAndStatsForNewExercise() {
  bleState.maxDorsiflexion = 0.0;
  bleState.maxPlantarflexion = 0.0;
  bleState.repCount = 0;
  bleState.repCadence = 0;
  bleState.romOffsetDeg = null;
  bleState.baselineSamples = [];
  bleState.lastRomTimestampMs = null;
  const maxDfEl = document.getElementById('rom-max-df');
  const maxPfEl = document.getElementById('rom-max-pf');
  const totalArcEl = document.getElementById('rom-total-arc');
  const repEl = document.getElementById('live-rep-count');
  const cadEl = document.getElementById('live-cadence');
  if (maxDfEl) maxDfEl.textContent = '0.0°';
  if (maxPfEl) maxPfEl.textContent = '0.0°';
  if (totalArcEl) totalArcEl.textContent = '0.0°';
  if (repEl) repEl.textContent = '0';
  if (cadEl) cadEl.textContent = '0 reps/min';
}

function resetLiveSessionStats() {
  resetRomAndStatsForNewExercise();
  bleState.sessionStats = {
    totalWindows: 0,
    matchedWindows: 0,
    perModelHits: {
      'cnn_lstm': { total: 0, hits: 0 },
      'xgboost_opt': { total: 0, hits: 0 },
      'random_forest_opt': { total: 0, hits: 0 },
      'xgboost_transfer': { total: 0, hits: 0 }
    }
  };
  const accPctEl = document.getElementById('live-acc-percentage');
  const accTallyEl = document.getElementById('live-acc-tally');
  if (accPctEl) accPctEl.textContent = '--%';
  if (accTallyEl) accTallyEl.textContent = '0 / 0 Windows Matched';
  ['cnnlstm', 'xgb', 'rf', 'tl'].forEach(p => {
    const el = document.getElementById(`${p}-session-acc`);
    if (el) el.textContent = '--%';
  });
}

function calibrateRomZero() {
  bleState.romOffsetDeg = null;
  bleState.baselineSamples = [];
  bleState.maxDorsiflexion = 0.0;
  bleState.maxPlantarflexion = 0.0;
  bleState.fusedRelAngle = 0.0;
}

/**
 * Connect to ESP32-REHAB-A (Proximal) or ESP32-REHAB-B (Distal) via Web Bluetooth
 */
async function connectWebBluetooth(slotKey = 'A') {
  if (!navigator.bluetooth) {
    alert("Web Bluetooth API is not supported in this browser. Use Google Chrome or Microsoft Edge, or click 'Simulate Real BLE Stream'.");
    return;
  }

  try {
    updateBleStatusUI('connecting', `Searching for Device ${slotKey} (${BLE_CONFIG.DEVICE_NAME_PREFIX}-${slotKey})...`);

    let device;
    try {
      device = await navigator.bluetooth.requestDevice({
        filters: [
          { namePrefix: `${BLE_CONFIG.DEVICE_NAME_PREFIX}-${slotKey}` },
          { namePrefix: BLE_CONFIG.DEVICE_NAME_PREFIX },
          { services: [BLE_CONFIG.SERVICE_UUID] }
        ],
        optionalServices: [BLE_CONFIG.SERVICE_UUID]
      });
    } catch (filterErr) {
      console.warn('[BLE] Filtered scan cancelled/failed, trying open picker...', filterErr);
      device = await navigator.bluetooth.requestDevice({
        acceptAllDevices: true,
        optionalServices: [BLE_CONFIG.SERVICE_UUID]
      });
    }

    if (!device) {
      refreshConnectionBanner();
      return;
    }

    // Auto-route slot if name clearly ends in -A or -B
    let targetSlot = slotKey;
    const dName = (device.name || '').toUpperCase();
    if (dName.endsWith('-B') || dName.endsWith('_B')) targetSlot = 'B';
    else if (dName.endsWith('-A') || dName.endsWith('_A')) targetSlot = 'A';

    const slot = bleState.slots[targetSlot];
    if (slot.device && slot.device.gatt && slot.device.gatt.connected) {
      slot.device.gatt.disconnect();
    }

    slot.device = device;
    slot.name = device.name || `${BLE_CONFIG.DEVICE_NAME_PREFIX}-${targetSlot}`;
    slot.packets = 0;
    slot.latest = null;
    slot.clockOffsetMs = null;

    device.addEventListener('gattserverdisconnected', () => onBLESlotDisconnected(targetSlot));

    updateBleStatusUI('connecting', `Connecting Slot ${targetSlot}: ${slot.name}...`);
    const server = await device.gatt.connect();
    slot.server = server;

    const service = await server.getPrimaryService(BLE_CONFIG.SERVICE_UUID);
    const characteristic = await service.getCharacteristic(BLE_CONFIG.DATA_CHAR_UUID);
    slot.char = characteristic;

    await characteristic.startNotifications();
    characteristic.addEventListener('characteristicvaluechanged', (ev) => handleBLEPacketNotification(targetSlot, ev));

    slot.connected = true;
    if (bleState.isSimulating) stopSimulation();
    refreshConnectionBanner();

  } catch (err) {
    console.error(`[BLE Slot ${slotKey}] Connection failed:`, err);
    refreshConnectionBanner(`Error: ${err.message || 'Connection failed'}`);
    alert(`Bluetooth Connection Error (Slot ${slotKey}): ${err.message}`);
  }
}

function onBLESlotDisconnected(slotKey) {
  const slot = bleState.slots[slotKey];
  slot.connected = false;
  slot.char = null;
  slot.server = null;
  slot.latest = null;
  slot.clockOffsetMs = null;
  refreshConnectionBanner();
}

function disconnectAllWebBluetooth() {
  ['A', 'B'].forEach(k => {
    const slot = bleState.slots[k];
    if (slot.device && slot.device.gatt && slot.device.gatt.connected) {
      slot.device.gatt.disconnect();
    }
    onBLESlotDisconnected(k);
  });
}

function refreshConnectionBanner(errMsg = null) {
  const aUp = bleState.slots.A.connected;
  const bUp = bleState.slots.B.connected;
  if (aUp && bUp) {
    updateBleStatusUI('connected', `Dual-IMU Connected @ 100Hz (${bleState.slots.A.name} + ${bleState.slots.B.name})`);
  } else if (aUp) {
    updateBleStatusUI('connected', `Device A Connected (${bleState.slots.A.name}) — Ready for Device B`);
  } else if (bUp) {
    updateBleStatusUI('connected', `Device B Connected (${bleState.slots.B.name}) — Ready for Device A`);
  } else if (bleState.isSimulating) {
    updateBleStatusUI('simulating', `Simulating Real 100Hz Dual-IMU Stream (${bleState.simActivity})`);
  } else {
    updateBleStatusUI('disconnected', errMsg || 'Disconnected (Pair Device A Tibia & Device B Foot)');
  }
}

/**
 * Decode either:
 * - 28-byte single-ESP32 ImuBlePacket: uint32 timestampMs + 6 floats (ax, ay, az, gx, gy, gz)
 * - 52-byte legacy DualImuPacket: uint32 timestampMs + 12 floats (s1_*, s2_*)
 */
function handleBLEPacketNotification(slotKey, event) {
  const dv = event.target.value;
  if (!dv) return;

  if (dv.byteLength >= BLE_CONFIG.LEGACY_PACKET_SIZE_BYTES) {
    const sample = {
      timestamp: dv.getUint32(0, true),
      s1_ax: dv.getFloat32(4, true),
      s1_ay: dv.getFloat32(8, true),
      s1_az: dv.getFloat32(12, true),
      s1_gx: dv.getFloat32(16, true),
      s1_gy: dv.getFloat32(20, true),
      s1_gz: dv.getFloat32(24, true),
      s2_ax: dv.getFloat32(28, true),
      s2_ay: dv.getFloat32(32, true),
      s2_az: dv.getFloat32(36, true),
      s2_gx: dv.getFloat32(40, true),
      s2_gy: dv.getFloat32(44, true),
      s2_gz: dv.getFloat32(48, true)
    };
    bleState.slots[slotKey].packets++;
    processIncomingSample(sample);
    return;
  }

  if (dv.byteLength >= BLE_CONFIG.DUAL_PACKET_SIZE_BYTES) {
    const pkt = {
      timestamp: dv.getUint32(0, true),
      ax: dv.getFloat32(4, true),
      ay: dv.getFloat32(8, true),
      az: dv.getFloat32(12, true),
      gx: dv.getFloat32(16, true),
      gy: dv.getFloat32(20, true),
      gz: dv.getFloat32(24, true)
    };
    bleState.slots[slotKey].packets++;
    bleState.slots[slotKey].latest = pkt;

    const aUp = bleState.slots.A.connected;
    const bUp = bleState.slots.B.connected;

    // Emit at 100Hz: if both connected, clock on primary slot A; if single connected, emit immediately
    if (aUp && bUp && slotKey !== 'A') {
      return;
    }

    const pA = bleState.slots.A.latest;
    const pB = bleState.slots.B.latest;
    const slotObj = bleState.slots[slotKey];
    if (slotObj.clockOffsetMs === null) {
      slotObj.clockOffsetMs = Date.now() - pkt.timestamp;
    }
    const alignedTs = Math.max(slotObj.clockOffsetMs + pkt.timestamp, bleState.lastMergedTimestampMs + 1);
    bleState.lastMergedTimestampMs = alignedTs;
    const merged = {
      timestamp: alignedTs,
      s1_ax: pA ? pA.ax : 0.0,
      s1_ay: pA ? pA.ay : 0.0,
      s1_az: pA ? pA.az : 0.0,
      s1_gx: pA ? pA.gx : 0.0,
      s1_gy: pA ? pA.gy : 0.0,
      s1_gz: pA ? pA.gz : 0.0,
      s2_ax: pB ? pB.ax : 0.0,
      s2_ay: pB ? pB.ay : 0.0,
      s2_az: pB ? pB.az : 0.0,
      s2_gx: pB ? pB.gx : 0.0,
      s2_gy: pB ? pB.gy : 0.0,
      s2_gz: pB ? pB.gz : 0.0
    };
    processIncomingSample(merged);
  }
}

function toggleHardwareSimulation() {
  if (bleState.isSimulating) stopSimulation();
  else startSimulation();
}

function startSimulation() {
  if (bleState.isConnected) disconnectAllWebBluetooth();

  bleState.isSimulating = true;
  bleState.simPhase = 0;
  resetRomAndStatsForNewExercise();

  const simPanel = document.getElementById('sim-controls-panel');
  if (simPanel) simPanel.style.display = 'block';

  const btnSim = document.getElementById('btn-ble-simulate');
  if (btnSim) {
    btnSim.classList.add('active');
    document.getElementById('sim-btn-text').textContent = 'Stop Simulation';
  }

  refreshConnectionBanner();

  const dt = 0.01;
  bleState.simTimer = setInterval(() => {
    bleState.simPhase += dt;
    const sample = generateSimulatedSample(bleState.simActivity, bleState.simPhase);
    processIncomingSample(sample);
  }, 10);
}

function stopSimulation() {
  bleState.isSimulating = false;
  if (bleState.simTimer) clearInterval(bleState.simTimer);
  bleState.simTimer = null;

  const simPanel = document.getElementById('sim-controls-panel');
  if (simPanel) simPanel.style.display = 'none';

  const btnSim = document.getElementById('btn-ble-simulate');
  if (btnSim) {
    btnSim.classList.remove('active');
    document.getElementById('sim-btn-text').textContent = 'Simulate Real BLE Stream';
  }

  refreshConnectionBanner();
}

/**
 * Generates 100 Hz 12-channel sample matching PHYTMO upright sensor frame (+X vertical up)
 */
function evalFourier(t, dc, terms) {
  let v = dc;
  for (let i = 0; i < terms.length; i++) {
    v += terms[i][1] * Math.cos(2 * Math.PI * terms[i][0] * t + terms[i][2]);
  }
  return v;
}

function generateSimulatedSample(activity, t) {
  let s1_ax = 0.96, s1_ay = 0.0, s1_az = -0.20, s1_gx = 0.0, s1_gy = 0.0, s1_gz = 0.0;
  const act = activity.toLowerCase();

  if (act.includes('abnormal')) {
    s1_ax = evalFourier(t, 0.937, [[3.0, 0.056, 1.83], [2.5, 0.055, 2.28], [1.0, 0.048, 1.55], [5.0, 0.038, 2.65]]);
    s1_ay = evalFourier(t, 0.122, [[1.0, 0.090, -0.50], [0.5, 0.082, -0.87], [2.0, 0.063, -1.10], [5.0, 0.058, -2.58]]);
    s1_az = evalFourier(t, -0.395, [[0.5, 0.116, 0.63], [2.5, 0.089, 1.90], [2.0, 0.062, 2.74], [12.0, 0.049, 1.85]]);
    s1_gx = evalFourier(t, 32.683, [[0.5, 46.198, -2.74], [1.0, 41.879, -1.67], [1.5, 34.044, 2.31], [2.5, 17.157, -0.19]]);
    s1_gy = evalFourier(t, 12.454, [[1.0, 50.764, -1.55], [1.5, 36.597, -2.71], [0.5, 23.465, 0.13], [2.0, 16.318, 2.32]]);
    s1_gz = evalFourier(t, -7.291, [[1.5, 22.340, -1.21], [0.5, 20.602, -0.60], [2.5, 10.332, -2.52], [2.0, 8.634, -1.06]]);
  } else if (act.includes('heel-toe')) {
    s1_ax = evalFourier(t, 0.902, [[1.5, 0.179, 1.22], [3.0, 0.157, 1.87], [1.0, 0.150, -1.22], [2.5, 0.147, 1.79]]);
    s1_ay = evalFourier(t, -0.074, [[10.5, 0.093, 2.72], [11.0, 0.090, 2.38], [0.5, 0.088, -0.02], [8.0, 0.086, 1.71]]);
    s1_az = evalFourier(t, -0.354, [[0.5, 0.349, 0.86], [2.0, 0.134, 1.45], [1.0, 0.116, 1.74], [4.5, 0.113, -3.02]]);
    s1_gx = evalFourier(t, 16.045, [[0.5, 23.359, -2.96], [2.5, 22.252, 0.63], [1.0, 17.676, 1.48], [1.5, 16.959, 0.46]]);
    s1_gy = evalFourier(t, 11.692, [[0.5, 80.737, 2.36], [1.0, 39.323, -1.24], [1.5, 13.814, -3.05], [2.0, 10.291, 0.84]]);
    s1_gz = evalFourier(t, -14.219, [[0.5, 19.990, -0.66], [1.5, 7.523, 2.32], [2.5, 7.498, 3.12], [2.0, 6.687, 0.85]]);
  } else if (act.includes('squat')) {
    s1_ax = evalFourier(t, 0.844, [[0.5, 0.215, -2.28], [1.0, 0.117, -1.77], [1.5, 0.073, -1.63], [3.0, 0.048, -1.48]]);
    s1_ay = evalFourier(t, 0.107, [[5.0, 0.028, -0.45], [3.5, 0.024, 1.84], [2.0, 0.021, 2.25], [9.5, 0.021, -0.58]]);
    s1_az = evalFourier(t, 0.245, [[0.5, 0.528, 1.08], [1.0, 0.144, 1.24], [1.5, 0.097, 1.36], [2.5, 0.068, 1.19]]);
    s1_gx = evalFourier(t, -3.508, [[0.5, 6.340, -2.87], [1.0, 5.173, -0.28], [1.5, 3.767, 1.22], [6.5, 3.485, 0.06]]);
    s1_gy = evalFourier(t, 26.486, [[0.5, 67.957, 2.26], [1.0, 20.920, 2.00], [1.5, 12.515, 2.28], [2.0, 6.977, 1.76]]);
    s1_gz = evalFourier(t, -1.006, [[0.5, 3.819, -0.76], [2.0, 3.206, -1.85], [1.0, 2.392, 0.90], [4.0, 2.301, -0.76]]);
  } else if (act.includes('knee')) {
    const f = 0.70;
    s1_ax = 0.920 + 0.46 * Math.sin(2 * Math.PI * f * t);
    s1_ay = 0.047 + 0.10 * Math.cos(2 * Math.PI * f * t);
    s1_az = 0.269 - 0.33 * Math.sin(2 * Math.PI * f * t);
    s1_gx = 29.0 * Math.sin(2 * Math.PI * f * t);
    s1_gy = 158.0 * Math.cos(2 * Math.PI * f * t);
    s1_gz = 28.0 * Math.sin(2 * Math.PI * f * t);
  } else if (act.includes('hip')) {
    const f = 0.65;
    s1_ax = 0.992 + 0.36 * Math.cos(2 * Math.PI * f * t);
    s1_ay = -0.199 + 0.31 * Math.sin(2 * Math.PI * f * t);
    s1_az = -0.077 + 0.19 * Math.cos(2 * Math.PI * f * t);
    s1_gx = 65.0 * Math.cos(2 * Math.PI * f * t);
    s1_gy = 60.0 * Math.sin(2 * Math.PI * f * t);
    s1_gz = 84.0 * Math.sin(2 * Math.PI * f * t);
  } else { // Walking
    s1_ax = evalFourier(t, 1.133, [[3.0, 0.325, -1.25], [2.0, 0.301, -0.52], [4.0, 0.293, -2.65], [6.0, 0.269, -2.82]]);
    s1_ay = evalFourier(t, -0.051, [[1.0, 0.255, 1.79], [2.0, 0.183, -0.19], [8.0, 0.123, -2.49], [10.0, 0.120, 2.29]]);
    s1_az = evalFourier(t, -0.404, [[1.0, 0.439, 0.23], [6.0, 0.211, -2.21], [2.0, 0.197, -2.41], [4.0, 0.175, -1.15]]);
    s1_gx = evalFourier(t, 42.747, [[1.0, 39.172, -2.41], [5.0, 23.212, 0.68], [7.0, 23.168, -0.33], [4.0, 21.499, 2.53]]);
    s1_gy = evalFourier(t, 14.686, [[2.0, 180.470, 1.85], [1.0, 176.905, -2.37], [3.0, 51.821, -0.69], [4.0, 41.872, 1.58]]);
    s1_gz = evalFourier(t, -23.137, [[1.0, 60.275, 2.55], [2.0, 44.186, 0.98], [3.0, 16.858, -1.35], [4.0, 13.373, 1.52]]);
  }

  const s2_ax = s1_ax * 1.05 + 0.08 * Math.sin(2 * Math.PI * 1.2 * t + 0.25);
  const s2_ay = s1_ay * 1.15;
  const s2_az = s1_az + 0.15 * Math.sin(2 * Math.PI * 1.2 * t + 0.25);
  const s2_gx = s1_gx * 1.2;
  const s2_gy = s1_gy * 1.35;
  const s2_gz = s1_gz * 1.2;

  const noiseA = () => (Math.random() - 0.5) * 0.025;
  const noiseG = () => (Math.random() - 0.5) * 1.4;
  return {
    timestamp: Date.now(),
    s1_ax: s1_ax + noiseA(),
    s1_ay: s1_ay + noiseA(),
    s1_az: s1_az + noiseA(),
    s1_gx: s1_gx + noiseG(),
    s1_gy: s1_gy + noiseG(),
    s1_gz: s1_gz + noiseG(),
    s2_ax: s2_ax + noiseA(),
    s2_ay: s2_ay + noiseA(),
    s2_az: s2_az + noiseA(),
    s2_gx: s2_gx + noiseG(),
    s2_gy: s2_gy + noiseG(),
    s2_gz: s2_gz + noiseG()
  };
}

function processIncomingSample(sample) {
  bleState.packetCount++;
  bleState.rateCount++;

  const now = performance.now();
  if (now - bleState.lastRateCalcTime >= 500) {
    const elapsedSec = (now - bleState.lastRateCalcTime) / 1000.0;
    bleState.rateHz = (bleState.rateCount / elapsedSec).toFixed(1);
    bleState.rateCount = 0;
    bleState.lastRateCalcTime = now;

    const rateEl = document.getElementById('tel-rate');
    const packetEl = document.getElementById('tel-packets');
    const bufEl = document.getElementById('tel-buffer');
    if (rateEl) rateEl.textContent = `${bleState.rateHz} Hz`;
    if (packetEl) packetEl.textContent = bleState.packetCount.toLocaleString();
    if (bufEl) bufEl.textContent = `${bleState.rollingBuffer.length} / 200`;
  }

  calculateAnkleKinematics(sample);

  bleState.rollingBuffer.push(sample);
  if (bleState.rollingBuffer.length > 200) bleState.rollingBuffer.shift();

  bleState.waveformBuffer.push(sample);
  if (bleState.waveformBuffer.length > 300) bleState.waveformBuffer.shift();

  if (bleState.recording.isRecording) {
    bleState.recording.records.push({
      timestamp_ms: sample.timestamp,
      exercise: bleState.activeGroundTruth,
      ...sample
    });
  }

  const ch = bleState.selectedChannel;
  const fields = ['ax', 'ay', 'az', 'gx', 'gy', 'gz'];
  fields.forEach((f, idx) => {
    const el = document.getElementById(`tel-${f}`);
    const val = sample[`${ch}_${f}`];
    if (el) el.textContent = val !== undefined ? val.toFixed(idx < 3 ? 2 : 1) : '0.0';
  });

  if (bleState.rollingBuffer.length === 200 && !bleState.isInferencePending) {
    if (now - bleState.lastInferenceTime >= bleState.inferenceIntervalMs) {
      bleState.lastInferenceTime = now;
      dispatchWindowInference();
    }
  }
}

/**
 * Complementary-Filtered Ankle Joint ROM with Neutral Zero-Calibration
 */
function calculateAnkleKinematics(sample) {
  const s1_pitch = Math.atan2(-sample.s1_ax, Math.sqrt(sample.s1_ay * sample.s1_ay + sample.s1_az * sample.s1_az)) * (180.0 / Math.PI);
  const s2_pitch = Math.atan2(-sample.s2_ax, Math.sqrt(sample.s2_ay * sample.s2_ay + sample.s2_az * sample.s2_az)) * (180.0 / Math.PI);
  const rawRel = s2_pitch - s1_pitch;

  // Auto-calibrate zero baseline over initial 20 samples
  if (bleState.romOffsetDeg === null) {
    bleState.baselineSamples.push(rawRel);
    if (bleState.baselineSamples.length >= 20) {
      const sum = bleState.baselineSamples.reduce((a, b) => a + b, 0);
      bleState.romOffsetDeg = sum / bleState.baselineSamples.length;
      bleState.fusedRelAngle = 0.0;
    }
  }

  const zeroedAccelAngle = rawRel - (bleState.romOffsetDeg || 0.0);
  const dt = bleState.lastRomTimestampMs !== null
    ? Math.max(0.002, Math.min(0.1, (sample.timestamp - bleState.lastRomTimestampMs) / 1000.0))
    : 0.01;
  bleState.lastRomTimestampMs = sample.timestamp;

  const relGyroRate = (sample.s2_gy || 0) - (sample.s1_gy || 0);
  // Complementary fusion (96% gyro integration, 4% accelerometer correction)
  bleState.fusedRelAngle = 0.96 * (bleState.fusedRelAngle + relGyroRate * dt) + 0.04 * zeroedAccelAngle;

  const relAngle = bleState.fusedRelAngle;
  bleState.currentAnkleAngle = relAngle;

  if (relAngle > bleState.maxDorsiflexion) bleState.maxDorsiflexion = relAngle;
  if (relAngle < -bleState.maxPlantarflexion) bleState.maxPlantarflexion = Math.abs(relAngle);
  const totalArc = bleState.maxDorsiflexion + bleState.maxPlantarflexion;

  const angleEl = document.getElementById('rom-angle-val');
  const motionEl = document.getElementById('rom-motion-type');
  const maxDfEl = document.getElementById('rom-max-df');
  const maxPfEl = document.getElementById('rom-max-pf');
  const totalArcEl = document.getElementById('rom-total-arc');
  const normBadgeEl = document.getElementById('rom-norm-badge');
  const dialArc = document.getElementById('rom-dial-arc');

  if (angleEl) angleEl.textContent = `${relAngle > 0 ? '+' : ''}${relAngle.toFixed(1)}°`;
  if (motionEl) {
    if (Math.abs(relAngle) < 3.0) motionEl.textContent = 'Neutral Stance (0°)';
    else if (relAngle > 0) motionEl.textContent = 'Dorsiflexion (Up)';
    else motionEl.textContent = 'Plantarflexion (Down)';
  }
  if (maxDfEl) maxDfEl.textContent = `${bleState.maxDorsiflexion.toFixed(1)}°`;
  if (maxPfEl) maxPfEl.textContent = `${bleState.maxPlantarflexion.toFixed(1)}°`;
  if (totalArcEl) totalArcEl.textContent = `${totalArc.toFixed(1)}°`;
  if (normBadgeEl) {
    normBadgeEl.textContent = totalArc >= 30.0 ? 'Normal Functional Range' : 'Restricted Mobility';
  }

  if (dialArc) {
    const clampedRatio = Math.max(-1, Math.min(1, relAngle / 45.0));
    dialArc.style.strokeDashoffset = 150 - (clampedRatio * 100);
  }

  const activeGy = sample[`${bleState.selectedChannel}_gy`] ?? sample.s1_gy;
  detectExerciseRepetition(activeGy);
}

/**
 * Hysteresis peak detector for repetitions on the active channel's sagittal gyro
 */
function detectExerciseRepetition(gy) {
  const now = Date.now();
  if (bleState.repStatePos === null && gy > 30.0) {
    bleState.repStatePos = true;
  } else if (bleState.repStatePos === true && gy < -30.0) {
    if (now - bleState.lastZeroCrossTime > 500) {
      bleState.repCount++;
      if (bleState.lastZeroCrossTime > 0) {
        const cycleSec = (now - bleState.lastZeroCrossTime) / 1000.0;
        bleState.repCadence = Math.round(60.0 / cycleSec);
      }
      bleState.lastZeroCrossTime = now;
      bleState.repStatePos = false;

      const repEl = document.getElementById('live-rep-count');
      const cadEl = document.getElementById('live-cadence');
      if (repEl) repEl.textContent = bleState.repCount;
      if (cadEl) cadEl.textContent = `${bleState.repCadence} reps/min`;
    }
  } else if (bleState.repStatePos === false && gy > 30.0) {
    bleState.repStatePos = true;
  }
}

async function dispatchWindowInference() {
  bleState.isInferencePending = true;
  try {
    const payload = {
      window: bleState.rollingBuffer,
      fs: BLE_CONFIG.SAMPLE_RATE_HZ,
      sensor_channel: bleState.selectedChannel,
      ground_truth: bleState.activeGroundTruth,
      apply_filter: true
    };
    const res = await fetch(`${API_BASE}/api/predict-raw-window`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!res.ok) throw new Error(`HTTP Error ${res.status}`);
    const data = await res.json();
    if (!data.error) renderRealTimeModelResults(data);
  } catch (err) {
    console.error('[Inference] Error during live model prediction:', err);
  } finally {
    bleState.isInferencePending = false;
  }
}

function renderRealTimeModelResults(data) {
  const models = data.models || {};
  const consensus = data.consensus || {};
  const verification = data.verification || {};
  const stability = data.stability || {};
  const smoothness = data.smoothness || {};

  bleState.sessionStats.totalWindows++;
  const isConsensusMatch = verification.consensus_matches;
  if (isConsensusMatch) bleState.sessionStats.matchedWindows++;

  Object.keys(bleState.sessionStats.perModelHits).forEach(mKey => {
    const modelMatched = verification.per_model_match ? verification.per_model_match[mKey] : false;
    bleState.sessionStats.perModelHits[mKey].total++;
    if (modelMatched) bleState.sessionStats.perModelHits[mKey].hits++;
  });

  const overallAcc = ((bleState.sessionStats.matchedWindows / bleState.sessionStats.totalWindows) * 100).toFixed(1);
  const accPctEl = document.getElementById('live-acc-percentage');
  const accTallyEl = document.getElementById('live-acc-tally');
  if (accPctEl) accPctEl.textContent = `${overallAcc}%`;
  if (accTallyEl) accTallyEl.textContent = `${bleState.sessionStats.matchedWindows} / ${bleState.sessionStats.totalWindows} Windows Matched`;

  const banner = document.getElementById('live-match-banner');
  const matchIcon = document.getElementById('live-match-icon');
  const matchStatus = document.getElementById('live-match-status');
  const matchReason = document.getElementById('live-match-reason');

  if (banner) {
    banner.classList.remove('is-match', 'is-mismatch');
    if (isConsensusMatch) {
      banner.classList.add('is-match');
      if (matchIcon) matchIcon.textContent = '✅';
      if (matchStatus) matchStatus.textContent = `Accurate Match: ${consensus.class}`;
      if (matchReason) matchReason.textContent = `Models recognized ${consensus.class} agreeing with ground-truth exercise.`;
    } else {
      banner.classList.add('is-mismatch');
      if (matchIcon) matchIcon.textContent = '⚠️';
      if (matchStatus) matchStatus.textContent = `Predicted: ${consensus.class} (Expected: ${verification.ground_truth})`;
      if (matchReason) matchReason.textContent = `Sensor harmonics matched ${consensus.class} (cross-sensor/orientation shift may affect PHYTMO baseline).`;
    }
  }

  const consensusPctEl = document.getElementById('live-consensus-pct');
  const consensusDescEl = document.getElementById('live-consensus-desc');
  if (consensusPctEl) consensusPctEl.textContent = `${consensus.agreement_pct}%`;
  if (consensusDescEl) consensusDescEl.textContent = `${consensus.class} (${consensus.total_models} models evaluated)`;

  renderModelCard('cnnlstm', models['cnn_lstm'], verification.per_model_match?.['cnn_lstm'] ?? false, 'cnn_lstm');
  renderModelCard('xgb', models['xgboost_opt'], verification.per_model_match?.['xgboost_opt'] ?? false, 'xgboost_opt');
  renderModelCard('rf', models['random_forest_opt'], verification.per_model_match?.['random_forest_opt'] ?? false, 'random_forest_opt');
  renderModelCard('tl', models['xgboost_transfer'], verification.per_model_match?.['xgboost_transfer'] ?? false, 'xgboost_transfer');

  const stabScoreEl = document.getElementById('live-stab-score');
  const stabCatEl = document.getElementById('live-stab-category');
  const jerkEl = document.getElementById('live-jerk-val');
  const smoothEl = document.getElementById('live-smooth-status');
  const clinNotesEl = document.getElementById('live-clinical-notes');

  if (stabScoreEl) stabScoreEl.textContent = `${stability.score.toFixed(1)}%`;
  if (stabCatEl) stabCatEl.textContent = stability.category;
  if (jerkEl) jerkEl.textContent = `${smoothness.rms_jerk} m/s³`;
  if (smoothEl) smoothEl.textContent = smoothness.status;
  if (clinNotesEl) clinNotesEl.textContent = data.clinical_notes || data.recommendation;
}

function renderModelCard(prefix, modelData, isMatch, modelKey) {
  if (!modelData) return;
  const iconEl = document.getElementById(`${prefix}-pred-icon`);
  const classEl = document.getElementById(`${prefix}-pred-class`);
  const confEl = document.getElementById(`${prefix}-pred-conf`);
  const matchEl = document.getElementById(`${prefix}-match-indicator`);
  const probasEl = document.getElementById(`${prefix}-probas-mini`);
  const sessionAccEl = document.getElementById(`${prefix}-session-acc`);

  const pClass = modelData.predicted_class || 'Unknown';
  if (iconEl) iconEl.textContent = EXERCISE_ICONS[pClass] || '⚡';
  if (classEl) classEl.textContent = pClass;
  if (confEl) confEl.textContent = `Confidence: ${modelData.confidence}%`;

  if (matchEl) {
    matchEl.className = `eval-match-indicator ${isMatch ? 'match' : 'mismatch'}`;
    matchEl.textContent = isMatch ? '✓ Matches Ground Truth' : 'Mismatch';
  }

  if (probasEl && modelData.probabilities) {
    const sortedProbas = Object.entries(modelData.probabilities).sort((a, b) => b[1] - a[1]).slice(0, 3);
    probasEl.innerHTML = sortedProbas.map(([cName, pVal]) => `
      <div class="proba-mini-row">
        <span class="proba-mini-name">${cName}</span>
        <div class="proba-mini-bar-wrap">
          <div class="proba-mini-bar-fill" style="width:${pVal}%; background:${cName === pClass ? 'var(--cyan-primary)' : 'rgba(255,255,255,0.2)'};"></div>
        </div>
        <span class="proba-mini-val">${pVal}%</span>
      </div>
    `).join('');
  }

  if (sessionAccEl && bleState.sessionStats.perModelHits[modelKey]) {
    const stats = bleState.sessionStats.perModelHits[modelKey];
    const acc = stats.total > 0 ? ((stats.hits / stats.total) * 100).toFixed(1) : '--';
    sessionAccEl.textContent = `${acc}% (${stats.hits}/${stats.total})`;
  }
}

function initOscilloscope() {
  const canvas = document.getElementById('canvas-oscilloscope');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  function resizeCanvas() {
    if (canvas.parentElement) {
      canvas.width = canvas.parentElement.clientWidth;
      canvas.height = canvas.parentElement.clientHeight || 220;
    }
  }
  window.addEventListener('resize', resizeCanvas);
  resizeCanvas();

  function drawScope() {
    requestAnimationFrame(drawScope);
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 40) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = 0; y < h; y += 25) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }

    const midY = h / 2;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.2)';
    ctx.beginPath(); ctx.moveTo(0, midY); ctx.lineTo(w, midY); ctx.stroke();

    const buffer = bleState.waveformBuffer;
    if (buffer.length < 2) return;

    const ch = bleState.selectedChannel;
    const channels = [
      { key: `${ch}_ax`, color: '#f43f5e', scale: 35.0, enabled: document.getElementById('chk-ax')?.checked ?? true },
      { key: `${ch}_ay`, color: '#10b981', scale: 35.0, enabled: document.getElementById('chk-ay')?.checked ?? true },
      { key: `${ch}_az`, color: '#38bdf8', scale: 35.0, enabled: document.getElementById('chk-az')?.checked ?? true },
      { key: `${ch}_gx`, color: '#f59e0b', scale: 0.35, enabled: document.getElementById('chk-gx')?.checked ?? true },
      { key: `${ch}_gy`, color: '#a855f7', scale: 0.35, enabled: document.getElementById('chk-gy')?.checked ?? true },
      { key: `${ch}_gz`, color: '#06b6d4', scale: 0.35, enabled: document.getElementById('chk-gz')?.checked ?? true }
    ];

    const dx = w / (buffer.length - 1);
    channels.forEach(channel => {
      if (!channel.enabled) return;
      ctx.strokeStyle = channel.color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i < buffer.length; i++) {
        const x = i * dx;
        const val = buffer[i][channel.key] || 0.0;
        const y = midY - (val * channel.scale);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });
  }
  requestAnimationFrame(drawScope);
}

function toggleTrialRecording() {
  const btnRec = document.getElementById('btn-toggle-record');
  const btnExport = document.getElementById('btn-export-csv');
  const recDot = document.getElementById('rec-dot');
  const recTitle = document.getElementById('rec-status-title');
  const recDesc = document.getElementById('rec-status-desc');
  const participantInput = document.getElementById('rec-participant-id');

  if (!bleState.recording.isRecording) {
    bleState.recording.isRecording = true;
    bleState.recording.records = [];
    bleState.recording.startTime = Date.now();
    bleState.recording.participantId = participantInput ? participantInput.value.trim() || 'P01' : 'P01';
    if (btnRec) {
      btnRec.classList.add('recording');
      document.getElementById('rec-btn-text').textContent = 'Stop Recording';
    }
    if (recDot) recDot.classList.add('active');
    if (recTitle) recTitle.textContent = `Recording Trial: ${bleState.recording.participantId} - ${bleState.activeGroundTruth}`;
    if (recDesc) recDesc.textContent = 'Buffering 100Hz 12-channel IMU samples with standardized AKIRA metadata...';
    if (btnExport) btnExport.style.display = 'none';
  } else {
    bleState.recording.isRecording = false;
    if (btnRec) {
      btnRec.classList.remove('recording');
      document.getElementById('rec-btn-text').textContent = 'Start Recording Trial';
    }
    if (recDot) recDot.classList.remove('active');
    if (recTitle) recTitle.textContent = `Recording Complete (${bleState.recording.records.length} Samples Captured)`;
    if (recDesc) recDesc.textContent = 'Trial recorded successfully. Click "Export CSV" to save AkiraDatasetLoader-ready data.';
    if (btnExport) btnExport.style.display = 'inline-flex';
  }
}

/**
 * Exports CSV with full AkiraDatasetLoader schema columns (timestamp_ms, participant_id, session_id, trial_id, component, exercise, s1_*, s2_*)
 */
async function exportSessionCSV() {
  if (bleState.recording.records.length === 0) {
    alert("No recorded samples to export. Start and stop a trial first.");
    return;
  }

  const pId = bleState.recording.participantId;
  const act = bleState.activeGroundTruth;
  const sessionId = `WEB_${bleState.recording.startTime}`;
  const trialId = 'Trial_1';

  try {
    const res = await fetch(`${API_BASE}/api/export-session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        participant_id: pId,
        component: 'ANKLE',
        activity: act,
        session_id: sessionId,
        trial_id: trialId,
        records: bleState.recording.records
      })
    });
    const data = await res.json();
    if (data.success) {
      alert(`Trial CSV saved to server:\n${data.saved_path}\nTotal Samples: ${data.row_count}`);
    }
  } catch (err) {
    console.warn('[Export] Server export failed, falling back to browser CSV download...', err);
  }

  const headers = [
    'timestamp_ms', 'participant_id', 'session_id', 'trial_id', 'component', 'exercise',
    's1_ax', 's1_ay', 's1_az', 's1_gx', 's1_gy', 's1_gz',
    's2_ax', 's2_ay', 's2_az', 's2_gx', 's2_gy', 's2_gz'
  ];
  let csvContent = headers.join(',') + '\n';
  bleState.recording.records.forEach(row => {
    const fullRow = {
      timestamp_ms: row.timestamp_ms ?? row.timestamp ?? 0,
      participant_id: pId,
      session_id: sessionId,
      trial_id: trialId,
      component: 'ANKLE',
      exercise: row.exercise ?? act,
      ...row
    };
    csvContent += headers.map(h => fullRow[h] !== undefined ? fullRow[h] : 0).join(',') + '\n';
  });

  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.setAttribute('href', url);
  link.setAttribute('download', `${pId}_ANKLE_${act.replace(/\s+/g, '_')}_${Date.now()}.csv`);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

function updateBleStatusUI(status, message) {
  const dot = document.getElementById('ble-connection-dot');
  const title = document.getElementById('ble-status-text');
  const btnDisconnect = document.getElementById('btn-ble-disconnect');

  if (dot) {
    dot.className = 'ble-status-dot';
    if (status === 'connected') dot.classList.add('connected');
    else if (status === 'simulating') dot.classList.add('simulating');
  }
  if (title) title.textContent = message;
  if (btnDisconnect) {
    btnDisconnect.style.display = bleState.isConnected ? 'inline-flex' : 'none';
  }
}
