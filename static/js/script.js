const videoFeed         = document.getElementById('videoFeed');
const overlayCanvas     = document.getElementById('overlayCanvas');
const startBtn          = document.getElementById('startBtn');
const stopBtn           = document.getElementById('stopBtn');
const cameraPlaceholder = document.getElementById('cameraPlaceholder');
const systemStatus      = document.getElementById('systemStatus');
const badgeDot          = document.getElementById('badgeDotEl');
const alertBanner       = document.getElementById('alertBanner');
const alertText         = document.getElementById('alertText');

const faceStatus    = document.getElementById('faceStatus');
const faceText      = document.getElementById('faceText');
const fatigueStatus = document.getElementById('fatigueStatus');
const fatigueText   = document.getElementById('fatigueText');
const earScore      = document.getElementById('earScore');
const emotionStatus = document.getElementById('emotionStatus');
const emotionText   = document.getElementById('emotionText');
const maskStatus    = document.getElementById('maskStatus');
const maskText      = document.getElementById('maskText');

const ctx = overlayCanvas.getContext('2d');


const state = {
    mediaStream:      null,
    isStreaming:      false,
    analysisInterval: null,
    facingMode:       'user',
    frameRate:        2,
};

function toggleTheme() {
    const isLight = document.body.classList.toggle('light');
    const btn     = document.getElementById('themeToggle');
    btn.textContent = isLight ? '☀️' : '🌙';
    localStorage.setItem('mediscan-theme', isLight ? 'light' : 'dark');
}

(function loadTheme() {
    const saved = localStorage.getItem('mediscan-theme');
    if (saved === 'light') {
        document.body.classList.add('light');
        document.addEventListener('DOMContentLoaded', () => {
            const btn = document.getElementById('themeToggle');
            if (btn) btn.textContent = '☀️';
        });
    }
})();
window.addEventListener('DOMContentLoaded', () => {
    checkServerHealth();
    showPlaceholder();

    if ('ontouchstart' in window) {
        const flipBtn = document.getElementById('flipBtn');
        if (flipBtn) flipBtn.classList.remove('hidden');
    }
});

async function checkServerHealth() {
    try {
        const res  = await fetch('/health');
        const data = await res.json();

        if (data.status === 'ok') {
            systemStatus.textContent = 'System Ready';
            badgeDot.classList.add('ready');
        } else {
            systemStatus.textContent = 'Server Error';
        }
    } catch {
        systemStatus.textContent = 'Server Offline';
        showAlert('Cannot connect to MediScan AI server. Make sure Flask is running.', 'warn');
    }
}

async function startCamera() {
    if (state.isStreaming) return;

    const constraints = {
        video: {
            facingMode: state.facingMode,
            width:      { ideal: 1280 },
            height:     { ideal: 720 },
            frameRate:  { ideal: 30 },
        },
        audio: false,
    };

    try {
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        state.mediaStream = stream;

        videoFeed.srcObject = stream;

        await new Promise((resolve) => {
            videoFeed.onloadedmetadata = () => {
                videoFeed.play();
                resolve();
            };
        });

        syncCanvasSize();

        state.isStreaming = true;
        hidePlaceholder();
        startBtn.classList.add('hidden');
        stopBtn.classList.remove('hidden');
        updateSystemBadge('Recording', true);
        startFrameAnalysis();

        console.log('Camera started:', stream.getVideoTracks()[0].label);

    } catch (err) {
        handleCameraError(err);
    }
}

function stopCamera() {
    if (!state.isStreaming) return;

    stopFrameAnalysis();

    if (state.mediaStream) {
        state.mediaStream.getTracks().forEach((track) => track.stop());
        state.mediaStream = null;
    }

    videoFeed.srcObject = null;
    clearCanvas();

    state.isStreaming = false;
    showPlaceholder();
    stopBtn.classList.add('hidden');
    startBtn.classList.remove('hidden');
    updateSystemBadge('System Ready', true);
    resetStatusPanel();

    console.log('Camera stopped.');
}

async function flipCamera() {
    state.facingMode = state.facingMode === 'user' ? 'environment' : 'user';
    if (state.isStreaming) {
        stopCamera();
        await startCamera();
    }
}

function startFrameAnalysis() {
    const intervalMs = Math.round(1000 / state.frameRate);

    state.analysisInterval = setInterval(async () => {
        if (!state.isStreaming || videoFeed.readyState < 2) return;

        try {
            const captureCanvas  = document.createElement('canvas');
            captureCanvas.width  = videoFeed.videoWidth;
            captureCanvas.height = videoFeed.videoHeight;
            const captureCtx     = captureCanvas.getContext('2d');

            captureCtx.drawImage(videoFeed, 0, 0);

            const base64Image = captureCanvas.toDataURL('image/jpeg', 0.8);

            const res = await fetch('/api/analyze', {
                method:  'POST',
                headers: { 'Content-Type': 'application/json' },
                body:    JSON.stringify({ image: base64Image }),
            });

            if (!res.ok) return;
            const result = await res.json();
            handleAnalysisResult(result);

        } catch (err) {
            // silent fail per frame
        }

    }, intervalMs);

    console.log('Frame analysis started at', state.frameRate, 'fps');
}

function stopFrameAnalysis() {
    if (state.analysisInterval) {
        clearInterval(state.analysisInterval);
        state.analysisInterval = null;
    }
}

function handleAnalysisResult(result) {
    if (!result) return;

    updateFaceStatus(result.face);
    updateFatigueStatus(result.fatigue);
    updateEmotionStatus(result.emotion);
    updateMaskStatus(result.mask);

    if (result.face && result.face.bbox) {
        drawBoundingBox(result.face.bbox, result.face.confidence);
    } else {
        clearCanvas();
    }
}

function updateFaceStatus(face) {
    if (!face) return;

    if (face.detected) {
        const conf = (face.confidence * 100).toFixed(1);
        faceStatus.className = 'status-value ok';
        faceText.innerHTML   = `✦ Face Detected &nbsp;<span style="font-family:var(--mono);font-size:.8rem;opacity:.8">${conf}%</span>`;
    } else {
        faceStatus.className = 'status-value';
        faceText.innerHTML   = '<span style="opacity:.5">No face in frame</span>';
    }
}

function updateFatigueStatus(fatigue) {
    if (!fatigue || fatigue.level === 'Unknown') return;

    const level = fatigue.level;

    if (level === 'Normal') {
        fatigueStatus.className = 'status-value ok';
        fatigueText.innerHTML   = '● Normal';
    } else if (level === 'Drowsy') {
        fatigueStatus.className = 'status-value warn';
        fatigueText.innerHTML   = '▲ Drowsy';
        showAlert('⚠️ Fatigue Detected – Please take a rest!', 'warn');
    } else if (level === 'Very Drowsy') {
        fatigueStatus.className = 'status-value danger';
        fatigueText.innerHTML   = '■ Very Drowsy';
        showAlert('🔴 Severe Fatigue – Stop activity immediately!', 'danger');
    }

    if (fatigue.ear_score !== null && fatigue.ear_score !== undefined) {
        const ear   = fatigue.ear_score.toFixed(3);
        const color = level === 'Normal' ? 'var(--green)'
                    : level === 'Drowsy' ? 'var(--yellow)'
                    : 'var(--red)';
        earScore.innerHTML = `<span style="font-family:var(--mono);color:${color};font-size:.88rem">${ear}</span>`;
    } else {
        earScore.textContent = '—';
    }
}

function updateEmotionStatus(emotion) {
    if (!emotion || emotion.label === 'Unknown') return;

    const EMOJI = {
        happy: '😊', sad: '😢', angry: '😠',
        fear: '😨', disgust: '🤢', surprise: '😲', neutral: '😐',
    };
    const label = emotion.label.toLowerCase();
    const emoji = EMOJI[label] || '🙂';
    const conf  = emotion.confidence
        ? `<span style="font-family:var(--mono);font-size:.78rem;opacity:.7">${emotion.confidence.toFixed(0)}%</span>`
        : '';

    emotionStatus.className = 'status-value ok';
    emotionText.innerHTML   = `${emoji} ${emotion.label} &nbsp;${conf}`;
}

function updateMaskStatus(mask) {
    if (!mask || mask.label === 'Unknown') return;

    const conf = mask.confidence
        ? `<span style="font-family:var(--mono);font-size:.78rem;opacity:.7">${mask.confidence.toFixed(0)}%</span>`
        : '';

    if (mask.label === 'Mask') {
        maskStatus.className = 'status-value ok';
        maskText.innerHTML   = `😷 Mask Worn &nbsp;${conf}`;
    } else {
        maskStatus.className = 'status-value warn';
        maskText.innerHTML   = `🚫 No Mask &nbsp;${conf}`;
    }
}

function drawBoundingBox(bbox, confidence) {
    syncCanvasSize();
    clearCanvas();

    const scaleX = overlayCanvas.width  / videoFeed.videoWidth;
    const scaleY = overlayCanvas.height / videoFeed.videoHeight;

    const w = bbox.w * scaleX;
    const h = bbox.h * scaleY;
    const x = overlayCanvas.width - (bbox.x * scaleX + w); 
    const y = bbox.y * scaleY;

    ctx.strokeStyle = '#00ff41';
    ctx.lineWidth   = 2;
    ctx.shadowColor = '#00ff41';
    ctx.shadowBlur  = 12;
    ctx.strokeRect(x, y, w, h);

    const cl = Math.min(w, h) * 0.15;
    ctx.lineWidth = 4;

    ctx.beginPath(); ctx.moveTo(x, y + cl);   ctx.lineTo(x, y);     ctx.lineTo(x + cl, y);   ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x+w-cl, y);   ctx.lineTo(x+w, y);   ctx.lineTo(x+w, y + cl); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x, y+h-cl);   ctx.lineTo(x, y+h);   ctx.lineTo(x+cl, y+h);   ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x+w-cl, y+h); ctx.lineTo(x+w, y+h); ctx.lineTo(x+w, y+h-cl); ctx.stroke();

    const label    = (confidence * 100).toFixed(1) + '%';
    const fontSize = Math.max(13, Math.round(w * 0.09));
    ctx.font       = `bold ${fontSize}px monospace`;
    ctx.fillStyle  = '#00ff41';
    ctx.shadowColor = '#00ff41';
    ctx.shadowBlur  = 8;
    ctx.fillText(label, x + 4, y - 8);

    ctx.shadowBlur = 0;
}

function syncCanvasSize() {
    overlayCanvas.width  = videoFeed.videoWidth  || overlayCanvas.offsetWidth;
    overlayCanvas.height = videoFeed.videoHeight || overlayCanvas.offsetHeight;
}

function clearCanvas() {
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

window.addEventListener('resize', () => {
    if (state.isStreaming) syncCanvasSize();
});

let alertTimeout = null;

function showAlert(message, type = 'warn') {
    alertText.textContent = message;
    alertBanner.className = `panel-alert alert-${type}`;

    clearTimeout(alertTimeout);
    alertTimeout = setTimeout(dismissAlert, 5000);
}

function dismissAlert() {
    alertBanner.classList.add('hidden');
}

function showPlaceholder() {
    cameraPlaceholder.classList.remove('hidden');
    videoFeed.classList.add('hidden');
    overlayCanvas.classList.add('hidden');
}

function hidePlaceholder() {
    cameraPlaceholder.classList.add('hidden');
    videoFeed.classList.remove('hidden');
    overlayCanvas.classList.remove('hidden');
}

function updateSystemBadge(text, isReady) {
    systemStatus.textContent = text;
    if (isReady) {
        badgeDot.classList.add('ready');
    } else {
        badgeDot.classList.remove('ready');
    }
}

function resetStatusPanel() {
    faceStatus.className    = 'status-value';
    faceText.textContent    = 'Waiting…';
    fatigueStatus.className = 'status-value';
    fatigueText.textContent = '—';
    earScore.textContent    = '—';
    emotionStatus.className = 'status-value';
    emotionText.textContent = '—';
    maskStatus.className    = 'status-value';
    maskText.textContent    = '—';
}

function handleCameraError(err) {
    let message = 'Camera error. ';

    switch (err.name) {
        case 'NotAllowedError':
        case 'PermissionDeniedError':
            message += 'Camera permission denied. Please allow camera access in your browser settings.';
            break;
        case 'NotFoundError':
        case 'DevicesNotFoundError':
            message += 'No camera device found. Please connect a camera and try again.';
            break;
        case 'NotReadableError':
        case 'TrackStartError':
            message += 'Camera is already in use by another application.';
            break;
        case 'OverconstrainedError':
            message += 'Camera constraints not supported. Retrying with default settings...';
            retryWithDefaultConstraints();
            return;
        case 'NotSupportedError':
            message += 'Your browser does not support camera access. Please use Chrome, Edge, or Firefox.';
            break;
        default:
            message += err.message || 'Unknown error occurred.';
    }

    showAlert(message, 'danger');
    console.error('Camera error:', err.name, err.message);
}

async function retryWithDefaultConstraints() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        state.mediaStream = stream;
        videoFeed.srcObject = stream;

        await new Promise((resolve) => {
            videoFeed.onloadedmetadata = () => { videoFeed.play(); resolve(); };
        });

        syncCanvasSize();
        state.isStreaming = true;
        hidePlaceholder();
        startBtn.classList.add('hidden');
        stopBtn.classList.remove('hidden');
        updateSystemBadge('Recording', true);
        startFrameAnalysis();

    } catch (fallbackErr) {
        showAlert('Could not access any camera device.', 'danger');
        console.error('Fallback camera error:', fallbackErr);
    }
}