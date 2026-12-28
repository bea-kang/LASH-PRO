/**
 * live.js — Camera + MediaPipe Face Mesh + Live lash rendering + API integration
 * Connects the Figma Make client prototype to the real lash try-on backend.
 *
 * Usage: server.py on localhost:8787, open client-app/index.html in browser.
 * Set window.LASH_API before this module loads to override the server URL.
 */
import { FaceLandmarker, FilesetResolver } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// Derive API URL from current page (so it works from any device, not just localhost)
const API = window.LASH_API || window.location.origin.replace(/:\d+$/, ':8787');

// Read booking URL from query param (set by business app's share link)
const _params = new URLSearchParams(window.location.search);
if (_params.get('booking')) window.LASH_BOOKING_URL = _params.get('booking');

// ---- Session + attribution tracking ----
const fromSource = _params.get('from') || 'direct';
const sessionId = sessionStorage.getItem('lash_sid')
  || ('s' + Math.random().toString(36).slice(2, 9) + Date.now().toString(36));
sessionStorage.setItem('lash_sid', sessionId);

// ---- MediaPipe landmark indices ----
const R_UPPER = [33, 246, 161, 160, 159, 158, 157, 173, 133];
const R_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133];
const L_UPPER = [362, 398, 384, 385, 386, 387, 388, 466, 263];
const L_LOWER = [362, 382, 381, 380, 374, 373, 390, 249, 263];
const R_BROW = [46, 53, 52, 65, 55];
const L_BROW = [276, 283, 282, 295, 285];

// ---- Parametric lash style presets ----
const STYLES = {
  natural: { zones: [8, 9, 10, 10, 9],  curl: 'C', volume: 'natural', texture: 'even' },
  cat:     { zones: [8, 9, 10, 11, 12], curl: 'C', volume: 'natural', texture: 'even' },
  wispy:   { zones: [9, 10, 12, 10, 9], curl: 'D', volume: 'natural', texture: 'wispy' },
  volume:  { zones: [9, 10, 11, 10, 9], curl: 'C', volume: 'volume', texture: 'even' },
};
const CURL_RAD = { J: 0.35, C: 0.75, D: 1.15 };
const VOL = { natural: [40, 1], volume: [42, 2], mega: [44, 3] };

// ---- i18n (local to module, synced with document lang) ----
const L = {
  ko: { noFace: '얼굴을 찾고 있어요...', cameraOff: '카메라를 사용할 수 없어요', bookingSoon: '예약 기능을 준비하고 있어요' },
  en: { noFace: 'Looking for your face...', cameraOff: 'Camera not available', bookingSoon: 'Booking is coming soon' },
};
const t = (key) => (L[document.documentElement.lang] || L.en)[key];

// ---- State ----
let lm = null;                       // face landmarker
let videoEl = null;                  // shared <video>
let cameraCanvas, cameraCtx;        // screen 2 canvas
let liveCanvas, liveCtx;            // screen 3 canvas
let currentScreen = 0;
let style = 'natural';
let strengthVal = 88 / 120;         // from slider
let strands = null;                  // cached strand data
let animId = null;
let lastLandmarks = null;            // most recent face landmarks
let lastVideoTime = -1;
let capturedBefore = null;           // data URL of bare frame
let capturedAfter = null;            // data URL of frame with lashes
let cameraReady = false;
let faceDetectedOnce = false;        // track first face detection
const openMax = { R: 0.2, L: 0.2 };

// ---- Vector math ----
const v2 = (x, y) => ({ x, y });
const sub = (a, b) => v2(a.x - b.x, a.y - b.y);
const add = (a, b) => v2(a.x + b.x, a.y + b.y);
const mul = (a, s) => v2(a.x * s, a.y * s);
const vlen = a => Math.hypot(a.x, a.y);
const norm = a => { const l = vlen(a) || 1; return v2(a.x / l, a.y / l); };
const rot = (a, r) => v2(a.x * Math.cos(r) - a.y * Math.sin(r), a.x * Math.sin(r) + a.y * Math.cos(r));
const lerp = (a, b, t) => a + (b - a) * t;
function bez(p0, p1, p2, p3, t) {
  const m = 1 - t;
  return v2(
    m*m*m*p0.x + 3*m*m*t*p1.x + 3*m*t*t*p2.x + t*t*t*p3.x,
    m*m*m*p0.y + 3*m*m*t*p1.y + 3*m*t*t*p2.y + t*t*t*p3.y,
  );
}

const vlen2 = vlen; // alias used below
const len = vlen;   // alias matching spike code

// ---- Polyline interpolation ----
function alongPolyline(pts, t) {
  const segs = []; let total = 0;
  for (let i = 0; i < pts.length - 1; i++) { const l = vlen(sub(pts[i + 1], pts[i])); segs.push(l); total += l; }
  let d = t * total;
  for (let i = 0; i < segs.length; i++) {
    if (d <= segs[i] || i === segs.length - 1) {
      const u = segs[i] ? Math.min(1, d / segs[i]) : 0;
      const p = add(pts[i], mul(sub(pts[i + 1], pts[i]), u));
      return { p, tan: norm(sub(pts[i + 1], pts[i])) };
    }
    d -= segs[i];
  }
}

function zoneLength(zones, t) {
  const x = t * (zones.length - 1), i = Math.min(zones.length - 2, Math.floor(x));
  return lerp(zones[i], zones[i + 1], x - i);
}

// ---- Strand generation (runs once per style change) ----
function makeStrands(preset) {
  const [n, perRoot] = VOL[preset.volume];
  const wispy = preset.texture === 'wispy';
  const mk = () => {
    const out = [];
    const spikeEvery = 5 + Math.floor(Math.random() * 2);
    const spikes = [];
    if (wispy) for (let i = 2 + Math.floor(Math.random() * 3); i < n; i += spikeEvery) spikes.push((i + 0.5) / n);
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / n + (Math.random() - 0.5) * 0.6 / n;
      if (t < 0.05 || t > 0.99) continue;
      let lenMul = 1, conv = 0;
      if (wispy) {
        const sp = spikes.reduce((a, b) => Math.abs(b - t) < Math.abs(a - t) ? b : a, spikes[0] ?? t);
        const d = (sp - t) * n;
        if (Math.abs(d) <= 1.2) { lenMul = 1.28; conv = d * 0.22; }
        else lenMul = 0.78;
      }
      for (let k = 0; k < perRoot; k++) {
        out.push({
          t, lenJit: (0.9 + Math.random() * 0.2) * (t < 0.12 ? 0.7 : 1) * lenMul,
          fan: (k - (perRoot - 1) / 2) * 0.16 * (conv ? 0.3 : 1) + (Math.random() - 0.5) * 0.12 + conv,
          curlJit: 0.85 + Math.random() * 0.3,
          w: (0.75 + Math.random() * 0.4) * (lenMul > 1 ? 1.15 : 1),
        });
      }
    }
    return out;
  };
  return { R: mk(), L: mk() };
}

// ---- Sprite warp rendering (ported from spikes/a-live-ar) ----

// Strip boundaries: denser at inner corner, wider at outer extensions
const STRIP_EDGES = [-0.20, -0.08, 0, ...Array.from({ length: 12 }, (_, j) => (j + 1) / 12), 1.15, 1.30];
const LASH_H = 0.65; // strip height: 65% of eye width above root

// Loaded sprite data per design key
const spriteCache = {}; // key → { img, lid: {inner,outer,top,up}, w, refLash }

// 3-point correspondence → affine transform [a,b,c,d,e,f]
function affineFrom(src, dst) {
  const [s0, s1, s2] = src, [d0, d1, d2] = dst;
  const det = (s0.x - s2.x) * (s1.y - s2.y) - (s1.x - s2.x) * (s0.y - s2.y);
  if (Math.abs(det) < 1e-6) return null;
  const a = ((d0.x - d2.x) * (s1.y - s2.y) - (d1.x - d2.x) * (s0.y - s2.y)) / det;
  const c = ((d1.x - d2.x) * (s0.x - s2.x) - (d0.x - d2.x) * (s1.x - s2.x)) / det;
  const b = ((d0.y - d2.y) * (s1.y - s2.y) - (d1.y - d2.y) * (s0.y - s2.y)) / det;
  const d = ((d1.y - d2.y) * (s0.x - s2.x) - (d0.y - d2.y) * (s1.x - s2.x)) / det;
  const e = d2.x - a * s2.x - c * s2.y, f = d2.y - b * s2.x - d * s2.y;
  return [a, b, c, d, e, f];
}

// Reference lid curve point at t (0=inner, 1=outer). Quadratic Bezier through inner→top→outer.
function refLidAt(lid, t) {
  const { inner, outer, top } = lid, m = 1 - t;
  const cpt = sub(mul(top, 2), mul(add(inner, outer), 0.5));
  return v2(m * m * inner.x + 2 * m * t * cpt.x + t * t * outer.x,
            m * m * inner.y + 2 * m * t * cpt.y + t * t * outer.y);
}

// User's upper eyelid polyline from MediaPipe landmarks
function userLidFromLandmarks(landmarks, side, W, H) {
  const idx = side === 'R' ? R_UPPER.slice().reverse() : L_UPPER;
  let pts = idx.map(j => v2(landmarks[j].x * W, landmarks[j].y * H));
  const nose = v2(landmarks[168].x * W, landmarks[168].y * H);
  if (vlen(sub(pts[0], nose)) > vlen(sub(pts[pts.length - 1], nose))) pts = pts.slice().reverse();
  const inner = pts[0], outer = pts[pts.length - 1];
  const axis = sub(outer, inner), w = vlen(axis) || 1;
  const bot = side === 'R' ? v2(landmarks[145].x * W, landmarks[145].y * H)
                           : v2(landmarks[374].x * W, landmarks[374].y * H);
  let up = norm(v2(-axis.y, axis.x));
  const mid = pts[Math.floor(pts.length / 2)];
  if ((up.x * (mid.x - bot.x) + up.y * (mid.y - bot.y)) < 0) up = mul(up, -1);
  const at = t => {
    if (t < 0) { const d = norm(sub(pts[0], pts[1])); return add(pts[0], mul(d, -t * w)); }
    if (t > 1) { const d = norm(sub(pts[pts.length - 1], pts[pts.length - 2])); return add(pts[pts.length - 1], mul(d, (t - 1) * w)); }
    return alongPolyline(pts, t).p;
  };
  return { pts, w, up, at };
}

// Local normal at t on the lid curve, biased toward globalUp. Outside range mixes more global.
function localNormal(at, t, globalUp) {
  const a = at(t - 0.04), b = at(t + 0.04), tan = norm(sub(b, a));
  let nrm = v2(-tan.y, tan.x);
  if (nrm.x * globalUp.x + nrm.y * globalUp.y < 0) nrm = mul(nrm, -1);
  const mix = (t < 0 || t > 1) ? 0.4 : 0.85;
  return norm(add(mul(nrm, mix), mul(globalUp, 1 - mix)));
}

// Measure user's natural lash brightness for tone-matching the sprite
let spriteTone = 1, toneTick = 0;
function measureSpriteTone(ctx, U, refLash) {
  try {
    const T = ctx.getTransform(); const lums = [];
    for (let t = 0.2; t <= 0.8; t += 0.1) {
      const p = add(U.at(t), mul(U.up, U.w * 0.04));
      const sx = T.a * p.x + T.c * p.y + T.e, sy = T.b * p.x + T.d * p.y + T.f;
      const d = ctx.getImageData(Math.round(sx) - 3, Math.round(sy) - 3, 6, 6).data;
      for (let i = 0; i < d.length; i += 4) lums.push(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
    }
    lums.sort((a, b) => a - b);
    const userLash = lums[Math.floor(lums.length * 0.15)] || 40;
    const ratio = (userLash + 12) / ((refLash || 40) + 12);
    const target = Math.max(0.7, Math.min(1.2, ratio));
    spriteTone = spriteTone * 0.8 + target * 0.2;
  } catch { /* cross-origin / empty canvas */ }
}

// Draw sprite strips warped from reference lid to user's lid
function drawLidStrips(ctx, U, R, rw, sprite, k, rootOff) {
  const refAt = t => refLidAt(R, t);
  for (let sIdx = 0; sIdx < STRIP_EDGES.length - 1; sIdx++) {
    const t0 = STRIP_EDGES[sIdx], t1 = STRIP_EDGES[sIdx + 1], tm = (t0 + t1) / 2;
    const nR = localNormal(refAt, tm, R.up), nU = localNormal(U.at, tm, U.up);
    const r0 = refAt(t0), r1 = refAt(t1);
    const u0 = add(U.at(t0), mul(nU, U.w * rootOff)), u1 = add(U.at(t1), mul(nU, U.w * rootOff));
    const src = [r0, r1, add(r0, mul(nR, rw))];
    const dst = [u0, u1, add(u0, mul(nU, U.w * k))];
    const M = affineFrom(src, dst); if (!M) continue;
    const ov = 0.004;
    const q0 = refAt(t0 - ov), q1 = refAt(t1 + ov);
    ctx.save(); ctx.transform(...M);
    ctx.beginPath();
    const lo = -0.06 * rw, hi = LASH_H * rw;
    ctx.moveTo(q0.x + nR.x * lo, q0.y + nR.y * lo);
    ctx.lineTo(q1.x + nR.x * lo, q1.y + nR.y * lo);
    ctx.lineTo(q1.x + nR.x * hi, q1.y + nR.y * hi);
    ctx.lineTo(q0.x + nR.x * hi, q0.y + nR.y * hi);
    ctx.closePath(); ctx.clip();
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.globalCompositeOperation = 'multiply';
    ctx.filter = `brightness(${(spriteTone * 1.4).toFixed(2)})`;
    ctx.globalAlpha = strengthVal * 0.85;
    ctx.drawImage(sprite, 0, 0);
    ctx.restore();
  }
}

// Clip rendering region to below the eyebrow (prevents lash sprites overlapping brow)
function clipBelowBrow(ctx, landmarks, side, W, H, eyeW) {
  const idx = side === 'R' ? R_BROW : L_BROW;
  const pts = idx.map(j => v2(landmarks[j].x * W, landmarks[j].y * H));
  const off = eyeW * 0.02, m = eyeW * 0.5;
  ctx.beginPath();
  ctx.moveTo(pts[0].x - m, pts[0].y + off);
  pts.forEach(p => ctx.lineTo(p.x, p.y + off));
  ctx.lineTo(pts[pts.length - 1].x + m, pts[pts.length - 1].y + off);
  ctx.lineTo(pts[pts.length - 1].x + m, pts[0].y + eyeW * 2);
  ctx.lineTo(pts[0].x - m, pts[0].y + eyeW * 2);
  ctx.closePath(); ctx.clip();
}

// Draw sprite-based lashes for one eye (image warp rendering)
function drawSpriteEye(ctx, landmarks, side, W, H, sp) {
  const U = userLidFromLandmarks(landmarks, side, W, H);
  if (U.w < 15) return;
  // Measure tone every 15 frames (right eye only)
  if (side === 'R' && (toneTick++ % 15 === 0)) measureSpriteTone(ctx, U, sp.refLash);
  // Eye openness: scale lash height when blinking
  const upperIdx = side === 'R' ? R_UPPER : L_UPPER;
  const lowerIdx = side === 'R' ? R_LOWER : L_LOWER;
  const P = i => v2(landmarks[i].x * W, landmarks[i].y * H);
  const cUp = P(upperIdx[Math.floor(upperIdx.length / 2)]);
  const cLo = P(lowerIdx[Math.floor(lowerIdx.length / 2)]);
  const ratio = vlen(sub(cUp, cLo)) / U.w;
  const sideKey = side;
  openMax[sideKey] = Math.max((openMax[sideKey] || 0.2) * 0.999, ratio);
  const openness = ratio / Math.max(0.05, openMax[sideKey]);
  const k = openness > 0.85 ? 1 : Math.max(0.3, openness);
  ctx.save();
  clipBelowBrow(ctx, landmarks, side, W, H, U.w);
  drawLidStrips(ctx, U, sp.lid, sp.w, sp.img, k, 0.02);
  ctx.restore();
}

// Redraw original video pixels over eye apertures so lashes don't cover the iris
function occludeEyeAperture(ctx, src, landmarks, W, H) {
  ctx.save(); ctx.beginPath();
  for (const [up, lo] of [[R_UPPER, R_LOWER], [L_UPPER, L_LOWER]]) {
    const pts = up.map(i => landmarks[i]).concat(lo.slice().reverse().map(i => landmarks[i]));
    pts.forEach((p, j) => j ? ctx.lineTo(p.x * W, p.y * H) : ctx.moveTo(p.x * W, p.y * H));
    ctx.closePath();
  }
  ctx.clip(); ctx.drawImage(src, 0, 0, W, H); ctx.restore();
}

// Landmark EMA smoothing (reduces jitter between frames)
let emaLm = null;
function smoothLandmarks(raw) {
  if (!emaLm || emaLm.length !== raw.length) {
    emaLm = raw.map(p => ({ x: p.x, y: p.y, z: p.z })); return emaLm;
  }
  for (let i = 0; i < raw.length; i++) {
    const e = emaLm[i], p = raw[i];
    e.x = e.x * 0.5 + p.x * 0.5;
    e.y = e.y * 0.5 + p.y * 0.5;
    e.z = p.z;
  }
  return emaLm;
}

// ---- Draw lashes for one eye (Bezier parametric — presets) ----
function drawEye(ctx, landmarks, upperIdx, lowerIdx, side, W, H, faceUp, preset, opacity) {
  const P = i => v2(landmarks[i].x * W, landmarks[i].y * H);
  let upper = upperIdx.map(P), lower = lowerIdx.map(P);
  const nose = P(168);
  if (vlen(sub(upper[0], nose)) > vlen(sub(upper[upper.length - 1], nose))) {
    upper = upper.slice().reverse(); lower = lower.slice().reverse();
  }
  const inner = upper[0], outer = upper[upper.length - 1];
  const width = vlen(sub(outer, inner));
  if (width < 15) return;
  const pxPerMm = width / 28;
  const cUp = upper[Math.floor(upper.length / 2)], cLo = lower[Math.floor(lower.length / 2)];
  const center = mul(add(cUp, cLo), 0.5);
  const ratio = vlen(sub(cUp, cLo)) / width;
  openMax[side] = Math.max(openMax[side] * 0.999, ratio);
  const openness = Math.min(1, ratio / openMax[side]);
  const axis = norm(sub(outer, inner));
  const list = strands[side];
  const curlRad = CURL_RAD[preset.curl] || 0.75;

  ctx.lineCap = 'round';
  for (const s of list) {
    const { p, tan } = alongPolyline(upper, s.t);
    if (!p) continue;
    let nrm = v2(-tan.y, tan.x);
    if ((nrm.x * (p.x - center.x) + nrm.y * (p.y - center.y)) < 0) nrm = mul(nrm, -1);
    const closing = Math.max(0, 0.5 - openness) * 2;
    nrm = norm(add(mul(nrm, 1 - 0.65 * closing), mul(faceUp, -closing * 0.6)));
    const fanDir = norm(add(nrm, mul(axis, (s.t - 0.35) * 0.5 + s.fan)));
    const L = zoneLength(preset.zones, s.t) * pxPerMm * s.lenJit;
    const curl = curlRad * s.curlJit;
    const root = add(p, mul(nrm, pxPerMm * 0.25));
    const sign = Math.sign(fanDir.x * faceUp.y - fanDir.y * faceUp.x) || 1;
    const d1 = rot(fanDir, -sign * curl * 0.45), d2 = rot(fanDir, -sign * curl);
    const c1 = add(root, mul(fanDir, L * 0.4));
    const c2 = add(root, add(mul(fanDir, L * 0.55), mul(d1, L * 0.3)));
    const end = add(c2, mul(d2, L * 0.3));
    const segs = 6, base = (0.7 + 0.55 * pxPerMm / 6) * s.w;
    let prev = root;
    for (let k = 1; k <= segs; k++) {
      const u = k / segs, q = bez(root, c1, c2, end, u);
      ctx.beginPath(); ctx.moveTo(prev.x, prev.y); ctx.lineTo(q.x, q.y);
      ctx.lineWidth = Math.max(0.35, base * (1 - u * 0.85));
      ctx.strokeStyle = `rgba(14,9,11,${opacity * (1.05 - u * 0.4)})`;
      ctx.stroke(); prev = q;
    }
  }
}

// ---- Draw frame with lashes ----
function drawWithLashes(ctx, canvas, src, W, H, landmarks, withLashes) {
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  ctx.save();
  ctx.clearRect(0, 0, W, H);
  // Mirror for selfie
  ctx.translate(W, 0); ctx.scale(-1, 1);
  ctx.drawImage(src, 0, 0, W, H);
  if (landmarks && withLashes) {
    const smoothed = smoothLandmarks(landmarks);
    const sp = spriteCache[style]; // sprite for current design (null for presets)
    if (sp && sp.img && sp.img.complete) {
      // Sprite warp rendering (shop designs with real lash photos)
      drawSpriteEye(ctx, smoothed, 'R', W, H, sp);
      drawSpriteEye(ctx, smoothed, 'L', W, H, sp);
      // Occlude: redraw original pixels over eye openings
      occludeEyeAperture(ctx, src, smoothed, W, H);
    } else {
      // Bezier parametric rendering (presets)
      const preset = STYLES[style] || STYLES.natural;
      if (!strands) strands = makeStrands(preset);
      const eyeMid = v2((smoothed[33].x + smoothed[263].x) / 2 * W, (smoothed[33].y + smoothed[263].y) / 2 * H);
      const faceUp = norm(sub(v2(smoothed[10].x * W, smoothed[10].y * H), eyeMid));
      ctx.shadowColor = 'rgba(0,0,0,0.3)'; ctx.shadowBlur = 0.6;
      drawEye(ctx, smoothed, R_UPPER, R_LOWER, 'R', W, H, faceUp, preset, strengthVal);
      drawEye(ctx, smoothed, L_UPPER, L_LOWER, 'L', W, H, faceUp, preset, strengthVal);
      ctx.shadowBlur = 0;
    }
  }
  ctx.restore();
}

// ---- Camera management ----
async function startCamera() {
  if (!videoEl) {
    videoEl = document.createElement('video');
    videoEl.setAttribute('playsinline', '');
    videoEl.muted = true;
    videoEl.style.cssText = 'position:fixed;top:-9999px;left:-9999px;width:1px;height:1px;opacity:0;pointer-events:none';
    document.body.appendChild(videoEl);
  }
  if (videoEl.srcObject) return true;
  try {
    const s = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    videoEl.srcObject = s;
    await videoEl.play();
    cameraReady = true;
    trackEvent('camera_start', { ok: true });
    return true;
  } catch (e) {
    console.error('Camera failed:', e);
    trackEvent('camera_start', { ok: false });
    // Show error in camera status
    const statusEl = document.querySelector('[data-screen="2"] .status');
    if (statusEl) {
      statusEl.textContent = t('cameraOff');
    }
    return false;
  }
}

// ---- Rendering loops ----
function runCameraPreview() {
  if (currentScreen !== 2) return;
  const W = videoEl.videoWidth, H = videoEl.videoHeight;
  if (!W || !H) { animId = requestAnimationFrame(runCameraPreview); return; }

  if (!cameraCanvas) {
    cameraCanvas = document.querySelector('#camCanvas');
    if (!cameraCanvas) { animId = requestAnimationFrame(runCameraPreview); return; }
    cameraCtx = cameraCanvas.getContext('2d');
  }

  if (videoEl.currentTime !== lastVideoTime) {
    lastVideoTime = videoEl.currentTime;
    if (lm) {
      const res = lm.detectForVideo(videoEl, performance.now());
      lastLandmarks = res.faceLandmarks?.[0] || null;
    }
    // Draw camera feed (no lashes, just show face detection)
    drawWithLashes(cameraCtx, cameraCanvas, videoEl, W, H, lastLandmarks, false);
    // Update status text
    const statusEl = document.querySelector('[data-screen="2"] .status');
    if (statusEl) {
      if (lastLandmarks) {
        statusEl.setAttribute('data-t', 'cameraStatus');
      } else {
        statusEl.textContent = t('noFace');
      }
    }
  }
  animId = requestAnimationFrame(runCameraPreview);
}

function runLiveOverlay() {
  if (currentScreen !== 3) return;
  const W = videoEl.videoWidth, H = videoEl.videoHeight;
  if (!W || !H) { animId = requestAnimationFrame(runLiveOverlay); return; }

  if (!liveCanvas) {
    liveCanvas = document.querySelector('#liveCanvas');
    if (!liveCanvas) { animId = requestAnimationFrame(runLiveOverlay); return; }
    liveCtx = liveCanvas.getContext('2d');
  }

  if (videoEl.currentTime !== lastVideoTime) {
    lastVideoTime = videoEl.currentTime;
    if (lm) {
      const res = lm.detectForVideo(videoEl, performance.now());
      lastLandmarks = res.faceLandmarks?.[0] || null;
    }
    drawWithLashes(liveCtx, liveCanvas, videoEl, W, H, lastLandmarks, true);
    if (lastLandmarks && !faceDetectedOnce) {
      faceDetectedOnce = true;
      trackEvent('face_detect');
    }
  }
  animId = requestAnimationFrame(runLiveOverlay);
}

// ---- Capture ----
function doCapture() {
  if (!videoEl || !liveCanvas || !liveCtx) return;
  const W = videoEl.videoWidth, H = videoEl.videoHeight;
  if (!W || !H) return;

  // Capture "before" (no lashes)
  const beforeCanvas = document.createElement('canvas');
  beforeCanvas.width = W; beforeCanvas.height = H;
  const bctx = beforeCanvas.getContext('2d');
  drawWithLashes(bctx, beforeCanvas, videoEl, W, H, lastLandmarks, false);
  capturedBefore = beforeCanvas.toDataURL('image/jpeg', 0.92);

  // Capture "after" (with lashes)
  capturedAfter = liveCanvas.toDataURL('image/jpeg', 0.92);

  // Set result images
  const beforeImg = document.querySelector('#beforeImg');
  if (beforeImg) { beforeImg.src = capturedBefore; beforeImg.style.display = 'block'; }

  // Mark result scene as ready
  const resultScene = document.querySelector('#resultScene');
  if (resultScene) resultScene.classList.add('result-ready');

  // Fix the after container's inner image
  const afterInnerImg = document.querySelector('#afterInnerImg');
  if (afterInnerImg) { afterInnerImg.src = capturedAfter; afterInnerImg.style.display = 'block'; }

  trackEvent('capture', { style });
}

// ---- Screen transitions ----
function onScreen(n) {
  const prev = currentScreen;
  currentScreen = n;
  cancelAnimationFrame(animId);

  if (n === 2) {
    if (!cameraReady) startCamera().then(ok => { if (ok) onScreen(2); });
    if (cameraReady) {
      document.querySelector('#cameraScene')?.classList.add('cam-active');
      runCameraPreview();
    }
  } else if (n === 3) {
    if (!cameraReady) startCamera().then(ok => { if (ok) onScreen(3); });
    if (cameraReady) {
      document.querySelector('#live')?.classList.add('cam-active');
      lastVideoTime = -1;
      runLiveOverlay();
    }
  } else if (n === 4) {
    // Capture before transitioning to result
    doCapture();
    // Animate progress steps
    const steps = document.querySelectorAll('[data-screen="4"] .progress > div');
    if (steps.length >= 3) {
      setTimeout(() => {
        steps[1].classList.remove('now');
        const dot1 = steps[1].querySelector('.dot');
        if (dot1) dot1.replaceWith(document.createTextNode('✓ '));
        steps[2].classList.add('now');
      }, 1000);
    }
  }

  // Clean up when leaving camera screens
  if (prev === 2 && n !== 2) document.querySelector('#cameraScene')?.classList.remove('cam-active');
  if (prev === 3 && n !== 3) document.querySelector('#live')?.classList.remove('cam-active');

  // Clean up result screen when navigating away
  if (prev === 5 && n !== 5) {
    const rs = document.querySelector('#resultScene');
    if (rs) rs.classList.remove('result-ready');
    const bi = document.querySelector('#beforeImg');
    const ai = document.querySelector('#afterInnerImg');
    if (bi) { bi.src = ''; bi.style.display = 'none'; }
    if (ai) { ai.src = ''; ai.style.display = 'none'; }
  }
}

// ---- Load salon designs from API ----
const shopId = new URLSearchParams(window.location.search).get('shop') || '';

async function loadDesigns() {
  try {
    let url = `${API}/api/designs`;
    if (shopId) url += `?shop=${encodeURIComponent(shopId)}`;
    const res = await fetch(url);
    if (!res.ok) return;
    const designs = await res.json();
    if (!designs.length) return;

    const chipContainer = document.querySelector('[data-screen="3"] .styles');
    const gridContainer = document.querySelector('[data-screen="1"] .grid');
    const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

    for (const d of designs) {
      if (!d.lashmap) continue;
      const key = 'd' + d.id;
      const lm = d.lashmap;

      // Register style preset from lashmap analysis (Bezier fallback)
      STYLES[key] = {
        zones: lm.zone_lengths_mm || [9, 10, 11, 10, 9],
        curl: lm.curl || 'C',
        volume: lm.volume || 'natural',
        texture: lm.texture || 'even',
      };

      // Load sprite for image-warp rendering (if available)
      if (d.sprite && d.sprite.png_url) {
        const sp = d.sprite;
        const spriteImg = new Image();
        spriteImg.crossOrigin = 'anonymous';
        spriteImg.src = API + sp.png_url;
        const inner = v2(sp.inner[0], sp.inner[1]);
        const outer = v2(sp.outer[0], sp.outer[1]);
        spriteCache[key] = {
          img: spriteImg,
          lid: {
            inner, outer,
            top: mul(add(inner, outer), 0.5), // midpoint as top (sprite is flattened)
            up: v2(sp.up[0], sp.up[1]),
          },
          w: sp.w,
          refLash: sp.ref_lash,
        };
        // Pre-decode the image (non-blocking)
        spriteImg.decode().catch(() => {});
      }

      // Register display name (global from inline script)
      if (window.names) window.names[key] = { ko: d.name, en: d.name };

      const img = d.image_url ? `${API}${d.image_url}` : '';
      const short = [lm.curl + ' curl', lm.style, lm.texture !== 'even' ? lm.texture : ''].filter(Boolean).join(' · ');

      if (chipContainer) {
        const chip = document.createElement('button');
        chip.className = 'chip';
        chip.dataset.style = key;
        chip.innerHTML = `<div class="mini"${img ? ` style="background:url('${img}') center/cover"` : ''}></div><span>${esc(d.name)}</span>`;
        chipContainer.insertBefore(chip, chipContainer.firstChild);
      }

      if (gridContainer) {
        const btn = document.createElement('button');
        btn.className = 'design';
        btn.dataset.style = key;
        btn.innerHTML = `<div class="thumb${img ? ' real-photo' : ''}"${img ? ` style="background:url('${img}') center/cover"` : ''}></div><b>${esc(d.name)}</b><small>${esc(d.description || short)}</small>`;
        gridContainer.insertBefore(btn, gridContainer.firstChild);
      }
    }
  } catch { /* API not available */ }
}

// ---- Event tracking (fire-and-forget) ----
function trackEvent(type, data = {}) {
  const evt = {
    event: type,
    src: window._src,
    sid: sessionId,
    shop: shopId || null,
    from: fromSource,
    style,
    lang: document.documentElement.lang,
    ts: new Date().toISOString(),
    ...data,
  };
  fetch(`${API}/api/events`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(evt),
  }).catch(() => {});
}
window._trackEvent = trackEvent;

// ---- Init ----
async function init() {
  trackEvent('page_open', {
    ua: navigator.userAgent,
    ref: document.referrer,
    sw: screen.width,
    sh: screen.height,
  });

  // Load salon designs first (doesn't need MediaPipe, shouldn't block on it)
  await loadDesigns();

  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    lm = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numFaces: 1,
    });
  } catch (e) {
    console.error('MediaPipe load failed:', e);
    return;
  }

  // Start camera eagerly
  await startCamera();

  // Listen for screen changes (dispatched by patched show())
  window.addEventListener('lash:screen', e => onScreen(e.detail));

  // Listen for style changes
  document.addEventListener('click', e => {
    const chip = e.target.closest('[data-style]');
    if (chip && (currentScreen === 1 || currentScreen === 3)) {
      style = chip.dataset.style;
      strands = null;
      trackEvent('design_select', { design_id: style, screen: currentScreen });
    }
  });

  // Listen for strength slider
  const slider = document.querySelector('#strength');
  if (slider) slider.addEventListener('input', () => { strengthVal = slider.value / 120; });

  // Save button — download captured result
  document.addEventListener('click', e => {
    if (e.target.closest('[data-t="save"]') && capturedAfter) {
      trackEvent('result_save', { style });
      const a = document.createElement('a');
      a.href = capturedAfter;
      a.download = `lash-tryon-${style}-${Date.now()}.jpg`;
      a.click();
    }
    // Book button — open booking URL or show toast
    if (e.target.closest('[data-t="book"]')) {
      const url = window.LASH_BOOKING_URL;
      trackEvent('booking_click', { style, has_url: !!url });
      if (url) {
        window.open(url, '_blank');
      } else {
        const lang = document.documentElement.lang;
        const msg = t('bookingSoon');
        const toast = document.createElement('div');
        toast.style.cssText = 'position:fixed;bottom:24px;left:50%;transform:translateX(-50%);background:#25191f;color:#fff;padding:13px 20px;border-radius:12px;font-size:13px;z-index:999;opacity:0;transition:.2s';
        toast.textContent = msg;
        document.body.appendChild(toast);
        requestAnimationFrame(() => { toast.style.opacity = '1'; });
        setTimeout(() => { toast.style.opacity = '0'; setTimeout(() => toast.remove(), 300); }, 1800);
      }
    }
  });

  // If already on a camera screen, start
  const activeScreen = document.querySelector('.screen.active');
  if (activeScreen) {
    const n = parseInt(activeScreen.dataset.screen);
    if (n === 2 || n === 3) onScreen(n);
  }
}

init().catch(console.error);
