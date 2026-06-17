/**
 * CrutchGuard - Frontend Application with WebSocket Integration
 */

// ========================================
// Configuration
// ========================================

const API_BASE = '';  // Same origin
let socket = null;

// ========================================
// State Management
// ========================================

const state = {
  currentStep: 1,
  unitSystem: 'imperial',

  // User measurements (stored in metric internally)
  height_cm: null,
  weight_kg: null,

  // Crutch specifications (stored in metric)
  grip_min_cm: null,
  grip_max_cm: null,
  grip_positions: null,
  overall_min_cm: null,
  overall_max_cm: null,
  overall_positions: null,

  // Current settings
  current_grip_position: 1,
  current_grip_cm: 0,
  current_overall_position: 1,
  current_overall_cm: 0,

  // Recommendation
  recommendation: null,

  // Calibration
  calibrationComplete: false,

  // Trial tracking
  trialNumber: 1,
  hasIssues: false,

};

// ========================================
// Unit Conversion
// ========================================

const convert = {
  inToCm: (inches) => inches * 2.54,
  cmToIn: (cm) => cm / 2.54,
  lbsToKg: (lbs) => lbs * 0.453592,
  kgToLbs: (kg) => kg / 0.453592
};

// ========================================
// DOM Helpers
// ========================================

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ========================================
// WebSocket Connection
// ========================================

function connectSocket() {
  if (socket && socket.connected) return Promise.resolve();

  // Socket exists but not yet connected — wait for the existing connection
  if (socket) {
    return new Promise((resolve) => socket.once('connect', resolve));
  }

  return new Promise((resolve) => {
    socket = io(window.location.origin, {
      transports: ['websocket', 'polling']
    });

    socket.on('connect', () => {
      console.log('Connected to server');
      resolve();
      // Re-emit start_stream on reconnect if we're already on step 3 or 4
      if (state.currentStep === 3 || state.currentStep === 4) {
        socket.emit('start_stream');
      }
    });

    socket.on('disconnect', () => {
      console.log('Disconnected from server');
    });

    socket.on('video_frame', handleVideoFrame);
    socket.on('calibration_update', handleCalibrationUpdate);
    socket.on('analysis_update', handleAnalysisUpdate);
    socket.on('stream_started', () => console.log('Stream started'));
    socket.on('stream_stopped', () => console.log('Stream stopped'));
    socket.on('camera_error', (data) => {
      const msgEl = $('#calibration-message');
      if (msgEl) msgEl.textContent = data.message || 'Camera error. Check permissions.';
    });
  });
}

function handleVideoFrame(data) {
  const img3 = $('#camera-feed-3');
  const img4 = $('#camera-feed-4');

  if (state.currentStep === 3 && img3) {
    img3.src = 'data:image/jpeg;base64,' + data.image;
    img3.style.display = 'block';
  } else if (state.currentStep === 4 && img4) {
    img4.src = 'data:image/jpeg;base64,' + data.image;
  }
}

function handleCalibrationUpdate(data) {
  // Update visibility indicators
  const vis = data.visibility || {};
  updateVisibilityDot('vis-head', vis.head);
  updateVisibilityDot('vis-arms', vis.arms);
  updateVisibilityDot('vis-legs', vis.legs);
  updateVisibilityDot('vis-distance', vis.distance);

  // Update message
  const msgEl = $('#calibration-message');
  if (msgEl) msgEl.textContent = data.message || 'Position yourself...';

  // Update progress bar
  const progressContainer = $('#calibration-progress');
  const progressBar = $('#calibration-progress-bar');

  if (data.phase === 'calibrating' && data.progress > 0) {
    if (progressContainer) progressContainer.style.display = 'block';
    if (progressBar) progressBar.style.width = `${(data.progress / 30) * 100}%`;
  } else {
    if (progressContainer) progressContainer.style.display = 'none';
  }

  // Auto-advance to step 4 when calibration complete
  if (data.phase === 'complete') {
    state.calibrationComplete = true;
    setTimeout(async () => {
      // Tell backend to start analysis first (resets issue tracking)
      await fetch('/api/start_analysis', { method: 'POST' });
      goToStep(4);
    }, 1000);
  }
}

function handleAnalysisUpdate(data) {
  // Update measurements
  const m = data.measurements || {};
  const e = data.evaluations || {};

  updateMetric('val-elbow-r', m.elbow_r, 'deg', e.elbow_r);
  updateMetric('val-elbow-l', m.elbow_l, 'deg', e.elbow_l);
  updateMetric('val-knee-r', m.knee_r, 'deg', e.knee_r);
  updateMetric('val-knee-l', m.knee_l, 'deg', e.knee_l);
  updateMetric('val-trunk', m.trunk_lean, 'deg', e.trunk);
  updateMetric('val-step', m.step_length, 'cm', e.step);

  // Update phase
  const phaseEl = $('#current-phase');
  if (phaseEl) {
    const phaseLabels = {
      'STANDING': 'Standing',
      'WEIGHT_BEARING_LEFT': 'Weight: Left',
      'WEIGHT_BEARING_RIGHT': 'Weight: Right',
      'DOUBLE_SUPPORT': 'Double Support',
      'SWING_PHASE': 'Swing Phase'
    };
    phaseEl.textContent = phaseLabels[data.phase] || data.phase;
  }

  // Update trial number
  const trialEl = $('#trial-number');
  if (trialEl) trialEl.textContent = data.trial || state.trialNumber;

  // Update current settings
  if (data.current_settings) {
    const s = data.current_settings;
    const gripEl = $('#current-grip');
    const gripCmEl = $('#current-grip-cm');
    const overallEl = $('#current-overall');
    const overallCmEl = $('#current-overall-cm');

    if (gripEl) gripEl.textContent = `Grip #${s.grip_position}`;
    if (gripCmEl) gripCmEl.textContent = `${s.grip_cm.toFixed(1)} cm`;
    if (overallEl) overallEl.textContent = `Overall #${s.overall_position}`;
    if (overallCmEl) overallCmEl.textContent = `${s.overall_cm.toFixed(1)} cm`;
  }

  // Update feedback
  const feedbackPanel = $('#feedback-panel');
  const feedbackList = $('#feedback-list');

  if (data.feedback && data.feedback.length > 0) {
    state.hasIssues = true;
    if (feedbackPanel) feedbackPanel.style.display = 'block';
    if (feedbackList) {
      feedbackList.innerHTML = data.feedback
        .map(msg => `<div class="feedback-item">! ${msg}</div>`)
        .join('');
    }
  } else {
    if (feedbackPanel) feedbackPanel.style.display = 'none';
  }
}

function updateVisibilityDot(id, visible) {
  const dot = $(`#${id}`);
  if (dot) {
    dot.classList.toggle('visible', visible === true);
  }
}

function updateMetric(id, value, unit, evaluation) {
  const el = $(`#${id}`);
  if (!el) return;

  if (value === null || value === undefined) {
    el.textContent = 'N/A';
    el.className = 'value unknown';
  } else {
    el.textContent = `${value}${unit}`;
    el.className = 'value ' + (evaluation?.status || 'good');
  }
}

// ========================================
// Step Navigation
// ========================================

function goToStep(stepNumber) {
  state.currentStep = stepNumber;

  // Update progress indicators
  $$('.progress-step').forEach((step, index) => {
    const num = index + 1;
    step.classList.remove('active', 'completed', 'inactive');

    if (num < stepNumber) {
      step.classList.add('completed');
      step.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"></polyline></svg>';
    } else if (num === stepNumber) {
      step.classList.add('active');
      step.textContent = num;
    } else {
      step.classList.add('inactive');
      step.textContent = num;
    }
  });

  // Update progress lines
  $$('.progress-line').forEach((line, index) => {
    line.classList.toggle('completed', index + 1 < stepNumber);
  });

  // Show/hide step containers
  for (let i = 1; i <= 5; i++) {
    const container = $(`#step-${i}`);
    if (container) container.style.display = i === stepNumber ? '' : 'none';
  }

  // Start video stream for steps 3 and 4
  if (stepNumber === 3 || stepNumber === 4) {
    if (socket && socket.connected) {
      socket.emit('start_stream');
    }
  } else {
    if (socket && socket.connected) {
      socket.emit('stop_stream');
    }
  }

  // Initialize step 5 feedback form
  if (stepNumber === 5) {
    initFeedbackStep();
  }
}

// ========================================
// Unit System Toggle
// ========================================

function setUnitSystem(unit) {
  state.unitSystem = unit;

  $$('.unit-toggle-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.unit === unit);
  });

  const heightUnit = $('#height-unit');
  const weightUnit = $('#weight-unit');
  const crutchUnits = $$('.crutch-unit');

  if (unit === 'imperial') {
    if (heightUnit) heightUnit.textContent = 'in';
    if (weightUnit) weightUnit.textContent = 'lbs';
  } else {
    if (heightUnit) heightUnit.textContent = 'cm';
    if (weightUnit) weightUnit.textContent = 'kg';
  }
  // Crutch range measurements always come from the device in cm — never converted
  crutchUnits.forEach(el => el.textContent = 'cm');
}

// ========================================
// Form Handlers
// ========================================

async function handleMeasurementsSubmit(e) {
  e.preventDefault();

  const height = parseFloat($('#height').value);
  const weight = parseFloat($('#weight').value);

  // Convert to metric
  if (state.unitSystem === 'imperial') {
    state.height_cm = convert.inToCm(height);
    state.weight_kg = convert.lbsToKg(weight);
  } else {
    state.height_cm = height;
    state.weight_kg = weight;
  }

  console.log('Height:', state.height_cm, 'cm');
  console.log('Weight:', state.weight_kg, 'kg');

  goToStep(2);
}

async function handleCrutchSubmit(e) {
  e.preventDefault();

  const gripMin = parseFloat($('#grip-min').value);
  const gripMax = parseFloat($('#grip-max').value);
  const gripPositions = parseInt($('#grip-positions').value);
  const overallMin = parseFloat($('#overall-min').value);
  const overallMax = parseFloat($('#overall-max').value);
  const overallPositions = parseInt($('#overall-positions').value);

  // Crutch range measurements are always entered in cm (device output is always metric)
  state.grip_min_cm = gripMin;
  state.grip_max_cm = gripMax;
  state.overall_min_cm = overallMin;
  state.overall_max_cm = overallMax;
  state.grip_positions = gripPositions;
  state.overall_positions = overallPositions;

  // Send config to backend
  try {
    await fetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        height_cm: state.height_cm,
        weight_kg: state.weight_kg,
        grip_min_cm: state.grip_min_cm,
        grip_max_cm: state.grip_max_cm,
        grip_positions: state.grip_positions,
        overall_min_cm: state.overall_min_cm,
        overall_max_cm: state.overall_max_cm,
        overall_positions: state.overall_positions
      })
    });

    // Get recommendation
    const recResponse = await fetch('/api/recommend');
    const rec = await recResponse.json();

    state.recommendation = rec;
    state.current_grip_position = rec.grip_position;
    state.current_grip_cm = rec.grip_cm;
    state.current_overall_position = rec.overall_position;
    state.current_overall_cm = rec.overall_cm;

    // Display recommendation
    $('#rec-grip-pos').textContent = `#${rec.grip_position}`;
    $('#rec-grip-cm').textContent = `${rec.grip_cm.toFixed(1)} cm`;
    $('#rec-overall-pos').textContent = `#${rec.overall_position}`;
    $('#rec-overall-cm').textContent = `${rec.overall_cm.toFixed(1)} cm`;

    const avgConf = ((rec.grip_confidence || 0.85) + (rec.overall_confidence || 0.85)) / 2;
    const confPct = Math.round(avgConf * 100);
    let confLevel = 'High';
    if (confPct < 80) confLevel = 'Medium';
    if (confPct < 60) confLevel = 'Low';

    $('#rec-confidence').innerHTML = `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:16px;height:16px">
        <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
        <polyline points="22 4 12 14.01 9 11.01"></polyline>
      </svg>
      ${confLevel} Confidence (${confPct}%)
    `;

    // Show recommendation section, hide form
    $('#crutch-form').style.display = 'none';
    $('#recommendation-section').style.display = 'block';

  } catch (error) {
    console.error('Error:', error);
    alert('Error connecting to server. Make sure the backend is running.');
  }
}

async function handleStartCalibration() {
  // Connect socket and wait for connection before proceeding
  await connectSocket();

  // Tell backend to start calibration
  try {
    await fetch('/api/start_calibration', { method: 'POST' });
    goToStep(3);
  } catch (error) {
    console.error('Error:', error);
  }
}

async function handleAdjustSettings() {
  // Go back to step 2 with new trial settings
  state.trialNumber++;
  goToStep(2);

  // Show the form again
  $('#crutch-form').style.display = 'block';
  $('#recommendation-section').style.display = 'none';
}

function handleFinishAssessment() {
  // Stop stream
  if (socket && socket.connected) {
    socket.emit('stop_stream');
  }

  // Go to step 5 for feedback
  goToStep(5);
}

// ========================================
// Step 5: Feedback & Recommendations
// ========================================

function initFeedbackStep() {
  // Update trial number
  const trialNumEl = $('#feedback-trial-num');
  if (trialNumEl) trialNumEl.textContent = state.trialNumber;

  // Update summary with current settings
  const summaryGrip = $('#summary-grip');
  const summaryOverall = $('#summary-overall');
  if (summaryGrip) summaryGrip.textContent = state.current_grip_position;
  if (summaryOverall) summaryOverall.textContent = state.current_overall_position;

  // Fetch session summary from backend (includes body map data)
  fetchSessionSummary();

  // Reset form state
  state.selectedRating = null;
  $$('.rating-btn').forEach(btn => btn.classList.remove('selected'));
  $$('.issue-checkbox input').forEach(cb => cb.checked = false);

  // Show submit button, hide post-feedback actions
  $('#feedback-actions').style.display = '';
  $('#post-feedback-actions').style.display = 'none';
  $('#new-recommendation').style.display = 'none';
}

async function fetchSessionSummary() {
  try {
    const response = await fetch('/api/session_summary');
    const data = await response.json();

    // Update summary display
    const elbowEl = $('#summary-elbow');
    const trunkEl = $('#summary-trunk');
    const scoreEl = $('#summary-score');

    if (data.avg_elbow !== null) {
      if (elbowEl) elbowEl.textContent = `${data.avg_elbow.toFixed(1)}°`;
    } else {
      if (elbowEl) elbowEl.textContent = '--';
    }

    if (data.avg_trunk !== null) {
      if (trunkEl) trunkEl.textContent = `${data.avg_trunk.toFixed(1)}°`;
    } else {
      if (trunkEl) trunkEl.textContent = '--';
    }

    if (data.fit_score !== null) {
      if (scoreEl) {
        const score = data.fit_score;
        let label = 'Excellent';
        if (score > 5) label = 'Good';
        if (score > 10) label = 'Fair';
        if (score > 20) label = 'Poor';
        scoreEl.textContent = `${score.toFixed(1)} (${label})`;
      }
    } else {
      if (scoreEl) scoreEl.textContent = '--';
    }

    // Store for later use
    state.sessionSummary = data;

    // Render body map and issues
    renderBodyMap(data.body_map || {});
    renderIssuesList(data.issues || []);

  } catch (error) {
    console.error('Error fetching session summary:', error);
  }
}

// ========================================
// Body Map Visualization
// ========================================

const BODY_MAP_COLORS = {
  good: '#22c55e',
  warning: '#f59e0b',
  critical: '#ef4444',
  unknown: '#6b7280'
};

function renderBodyMap(bodyMap) {
  // Map body part names to SVG element IDs
  const jointMappings = {
    'left_shoulder': 'joint-left-shoulder',
    'right_shoulder': 'joint-right-shoulder',
    'left_elbow': 'joint-left-elbow',
    'right_elbow': 'joint-right-elbow',
    'left_wrist': 'joint-left-wrist',
    'right_wrist': 'joint-right-wrist',
    'left_hip': 'joint-left-hip',
    'right_hip': 'joint-right-hip',
    'left_knee': 'joint-left-knee',
    'right_knee': 'joint-right-knee',
    'left_ankle': 'joint-left-ankle',
    'right_ankle': 'joint-right-ankle'
  };

  const limbMappings = {
    'shoulders': 'limb-shoulders',
    'left_elbow': ['limb-left-upper-arm', 'limb-left-forearm'],
    'right_elbow': ['limb-right-upper-arm', 'limb-right-forearm'],
    'trunk': 'limb-trunk',
    'hips': 'limb-hips',
    'left_knee': ['limb-left-thigh', 'limb-left-shin'],
    'right_knee': ['limb-right-thigh', 'limb-right-shin']
  };

  // Update joints
  for (const [part, elementId] of Object.entries(jointMappings)) {
    const element = $(`#${elementId}`);
    if (element) {
      const status = bodyMap[part] || 'good';
      element.setAttribute('fill', BODY_MAP_COLORS[status] || BODY_MAP_COLORS.good);
    }
  }

  // Update limbs
  for (const [part, elementIds] of Object.entries(limbMappings)) {
    const status = bodyMap[part] || 'good';
    const color = BODY_MAP_COLORS[status] || BODY_MAP_COLORS.good;

    const ids = Array.isArray(elementIds) ? elementIds : [elementIds];
    for (const id of ids) {
      const element = $(`#${id}`);
      if (element) {
        element.setAttribute('stroke', color);
      }
    }
  }
}

function renderIssuesList(issues) {
  const issuesList = $('#issues-list');
  const noIssuesMsg = $('#no-issues-msg');

  if (!issuesList) return;

  // Clear existing issues (except the template)
  const existingIssues = issuesList.querySelectorAll('.issue-item:not(#no-issues-msg)');
  existingIssues.forEach(el => el.remove());

  if (issues.length === 0) {
    // Show no issues message
    if (noIssuesMsg) noIssuesMsg.style.display = 'flex';
    return;
  }

  // Hide no issues message
  if (noIssuesMsg) noIssuesMsg.style.display = 'none';

  // Render each issue
  issues.forEach(issue => {
    const issueEl = document.createElement('div');
    issueEl.className = `issue-item ${issue.severity}`;

    const iconSvg = issue.severity === 'critical'
      ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>'
      : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>';

    issueEl.innerHTML = `
      <div class="issue-icon">${iconSvg}</div>
      <div class="issue-content">
        <span class="issue-title">${issue.title}</span>
        <span class="issue-desc">${issue.description}</span>
      </div>
    `;

    issuesList.appendChild(issueEl);
  });
}

async function handleSubmitFeedback() {
  // Collect feedback
  const issues = [];
  $$('.issue-checkbox input:checked').forEach(cb => {
    issues.push(cb.value);
  });

  const feedback = {
    trial_number: state.trialNumber,
    rating: state.selectedRating || 3,
    issues: issues,
    current_grip_position: state.current_grip_position,
    current_overall_position: state.current_overall_position,
    current_grip_cm: state.current_grip_cm,
    current_overall_cm: state.current_overall_cm
  };

  try {
    const response = await fetch('/api/submit_feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(feedback)
    });

    const result = await response.json();

    // Show recommendation
    $('#new-recommendation').style.display = 'block';
    $('#feedback-actions').style.display = 'none';
    $('#post-feedback-actions').style.display = '';

    if (result.optimal) {
      // Settings are optimal
      $('#rec-result-optimal').style.display = 'block';
      $('#rec-result-adjust').style.display = 'none';
      $('#optimal-message').textContent = result.message || 'Your current settings are working well!';
    } else {
      // Adjustment suggested
      $('#rec-result-optimal').style.display = 'none';
      $('#rec-result-adjust').style.display = 'block';
      $('#adjust-reason').textContent = result.reason || 'Based on your feedback, we suggest an adjustment.';

      // Update new settings
      $('#new-grip-pos').textContent = `#${result.new_grip_position}`;
      $('#new-overall-pos').textContent = `#${result.new_overall_position}`;

      // Show change indicators
      const gripChange = result.new_grip_position - state.current_grip_position;
      const overallChange = result.new_overall_position - state.current_overall_position;

      updateChangeIndicator('#new-grip-change', gripChange);
      updateChangeIndicator('#new-overall-change', overallChange);

      // Store new settings for next trial
      state.pending_grip_position = result.new_grip_position;
      state.pending_grip_cm = result.new_grip_cm;
      state.pending_overall_position = result.new_overall_position;
      state.pending_overall_cm = result.new_overall_cm;
    }
  } catch (error) {
    console.error('Error submitting feedback:', error);
    alert('Error submitting feedback. Please try again.');
  }
}

function updateChangeIndicator(selector, change) {
  const el = $(selector);
  if (!el) return;

  if (change > 0) {
    el.textContent = `+${change} position`;
    el.className = 'setting-change increase';
  } else if (change < 0) {
    el.textContent = `${change} position`;
    el.className = 'setting-change decrease';
  } else {
    el.textContent = 'No change';
    el.className = 'setting-change same';
  }
}

async function handleTryNewTrial() {
  // Apply pending settings if any
  if (state.pending_grip_position !== undefined) {
    state.current_grip_position = state.pending_grip_position;
    state.current_grip_cm = state.pending_grip_cm;
    state.current_overall_position = state.pending_overall_position;
    state.current_overall_cm = state.pending_overall_cm;

    // Clear pending
    delete state.pending_grip_position;
    delete state.pending_grip_cm;
    delete state.pending_overall_position;
    delete state.pending_overall_cm;
  }

  // Increment trial
  state.trialNumber++;
  state.hasIssues = false;

  // Notify backend of new trial and wait for it to complete
  await fetch('/api/new_trial', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      grip_position: state.current_grip_position,
      overall_position: state.current_overall_position
    })
  });

  // Go back to calibration (step 3)
  state.calibrationComplete = false;
  state.calibration_frames = [];
  goToStep(3);
}

function handleFinishSession() {
  // Show final summary
  const summary = `
Session Complete!

Total Trials: ${state.trialNumber}
Final Settings:
  - Grip: #${state.current_grip_position} (${state.current_grip_cm?.toFixed(1) || '--'} cm)
  - Overall: #${state.current_overall_position} (${state.current_overall_cm?.toFixed(1) || '--'} cm)

Thank you for using CrutchGuard!
  `.trim();

  alert(summary);

  // Redirect to home
  window.location.href = 'index.html';
}

// ========================================
// Event Listeners
// ========================================

function initEventListeners() {
  // Unit toggle
  $$('.unit-toggle-btn').forEach(btn => {
    btn.addEventListener('click', () => setUnitSystem(btn.dataset.unit));
  });

  // Step 1 form
  const measurementsForm = $('#measurements-form');
  if (measurementsForm) {
    measurementsForm.addEventListener('submit', handleMeasurementsSubmit);
  }

  // Step 2 form
  const crutchForm = $('#crutch-form');
  if (crutchForm) {
    crutchForm.addEventListener('submit', handleCrutchSubmit);
  }

  // Back buttons
  const backToStep1 = $('#back-to-step-1');
  if (backToStep1) {
    backToStep1.addEventListener('click', () => goToStep(1));
  }

  // Start calibration button
  const startCalibrationBtn = $('#start-calibration-btn');
  if (startCalibrationBtn) {
    startCalibrationBtn.addEventListener('click', handleStartCalibration);
  }

  // Adjust settings button (go back to step 2)
  const adjustBtn = $('#adjust-settings-btn');
  if (adjustBtn) {
    adjustBtn.addEventListener('click', handleAdjustSettings);
  }

  // Finish button (go to step 5)
  const finishBtn = $('#finish-btn');
  if (finishBtn) {
    finishBtn.addEventListener('click', handleFinishAssessment);
  }

  // Step 5: Rating buttons
  $$('.rating-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      $$('.rating-btn').forEach(b => b.classList.remove('selected'));
      btn.classList.add('selected');
      state.selectedRating = parseInt(btn.dataset.rating);
    });
  });

  // Step 5: "No issues" checkbox unchecks others
  const noIssuesCheckbox = $('#issue-none');
  if (noIssuesCheckbox) {
    noIssuesCheckbox.addEventListener('change', () => {
      if (noIssuesCheckbox.checked) {
        $$('.issue-checkbox input').forEach(cb => {
          if (cb.id !== 'issue-none') cb.checked = false;
        });
      }
    });

    // Other checkboxes uncheck "no issues"
    $$('.issue-checkbox input').forEach(cb => {
      if (cb.id !== 'issue-none') {
        cb.addEventListener('change', () => {
          if (cb.checked) {
            noIssuesCheckbox.checked = false;
          }
        });
      }
    });
  }

  // Step 5: Submit feedback button
  const submitFeedbackBtn = $('#submit-feedback-btn');
  if (submitFeedbackBtn) {
    submitFeedbackBtn.addEventListener('click', handleSubmitFeedback);
  }

  // Step 5: Try new trial button
  const tryNewTrialBtn = $('#try-new-trial-btn');
  if (tryNewTrialBtn) {
    tryNewTrialBtn.addEventListener('click', handleTryNewTrial);
  }

  // Step 5: Finish session button
  const finishSessionBtn = $('#finish-session-btn');
  if (finishSessionBtn) {
    finishSessionBtn.addEventListener('click', handleFinishSession);
  }

}

// ========================================
// Initialization
// ========================================

function init() {
  console.log('CrutchGuard initialized');

  // Check if we're on assessment page
  if ($('#step-1')) {
    initEventListeners();
    setUnitSystem('imperial');
    goToStep(1);

    // Connect socket on load
    connectSocket();
  }
}

// Run when DOM ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
