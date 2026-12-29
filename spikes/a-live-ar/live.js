/**
 * live.js — Camera + MediaPipe Face Mesh + Live lash rendering + API integration
 * Connects the Figma Make client prototype to the real lash try-on backend.
 *
 * server.py 가 샵 페이지(/<샵이름>)를 열 때 window.LASH_SHOP 에 그 샵의 공개 디자인만 넣어준다. 없으면 샘플 체험.
 */
import { FaceLandmarker, FilesetResolver } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const SHOP = window.LASH_SHOP || null;
const UA = navigator.userAgent;
const IN_APP = /Instagram|FBAN|FBAV|KAKAOTALK|Line\/|NAVER\(inapp/i.test(UA);
const _params = new URLSearchParams(window.location.search);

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
  ko: { noFace: '얼굴을 찾고 있어요...', loading: '얼굴 인식을 준비하고 있어요...', sampleBook: '샘플 체험이라 예약은 연결되지 않아요', saveFail: '저장하지 못했어요. 화면을 캡처해 주세요',
    deniedT: '카메라 허용이 필요해요', deniedP: '주소창의 카메라 설정에서 허용으로 바꾼 뒤 다시 시도해 주세요. 영상은 이 기기 안에서만 처리돼요.',
    inappT: '이 앱 안에서는 카메라가 막힐 수 있어요', inappP: '메뉴(···)에서 "외부 브라우저로 열기"를 누르거나, 주소를 복사해 Safari나 Chrome에 붙여넣어 주세요.',
    noCamT: '카메라를 찾지 못했어요', noCamP: '다른 앱이 카메라를 쓰고 있으면 닫고 다시 시도해 주세요.', modelT: '얼굴 인식을 불러오지 못했어요', modelP: '인터넷 연결을 확인하고 다시 시도해 주세요.',
    retry: '다시 시도', openOut: '브라우저로 열기', copy: '주소 복사', copied: '복사했어요',
    empty: '아직 공개된 디자인이 없어요.\n샵에서 준비하고 있어요.', preview: '미리보기 · 통계에 포함되지 않아요', shopHero: '의 속눈썹,\n내 눈에서 먼저.' },
  en: { noFace: 'Looking for your face...', loading: 'Getting face tracking ready...', sampleBook: 'This is a sample, so booking is not connected', saveFail: 'Could not save. Please take a screenshot',
    deniedT: 'Camera access is needed', deniedP: 'Allow the camera in your browser settings, then try again. Video is processed only on this device.',
    inappT: 'The camera may be blocked inside this app', inappP: 'Choose "Open in browser" from the menu (···), or copy the link into Safari or Chrome.',
    noCamT: 'No camera found', noCamP: 'Close other apps using the camera, then try again.', modelT: 'Face tracking did not load', modelP: 'Check your connection and try again.',
    retry: 'Try again', openOut: 'Open in browser', copy: 'Copy link', copied: 'Copied',
    empty: 'No designs are available yet.\nThe studio is getting them ready.', preview: 'Preview · not counted in results', shopHero: ' lashes,\non your eyes first.' },
};
const t = (key) => (L[document.documentElement.lang] || L.en)[key];
const copyText = key => window.copyText ? window.copyText(key) : '';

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
const tried = new Set();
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
  // 왼쪽 눈썹은 점 순서가 반대(바깥→안쪽)라, 정렬하지 않으면 영역이 꼬여 왼쪽 눈 속눈썹이 잘린다
  const pts = idx.map(j => v2(landmarks[j].x * W, landmarks[j].y * H)).sort((a, b) => a.x - b.x);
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

// ---- 막혔을 때 안내 ----
function showHelp(kind) {
  document.querySelector('.help')?.remove();
  const box = document.createElement('div'); box.className = 'help'; box.setAttribute('role', 'alert');
  const h = document.createElement('h2'), p = document.createElement('p');
  h.textContent = t(kind + 'T'); p.textContent = t(kind + 'P'); box.append(h, p);
  const btn = (label, fn, cls) => { const b = document.createElement('button'); b.className = cls; b.textContent = label; b.onclick = fn; box.append(b); return b; };
  const here = location.href;
  if (kind === 'inapp') {
    if (/KAKAOTALK/i.test(UA)) btn(t('openOut'), () => { location.href = 'kakaotalk://web/openExternal?url=' + encodeURIComponent(here); }, 'primary');
    else if (/Android/i.test(UA)) btn(t('openOut'), () => { location.href = 'intent://' + here.replace(/^https?:\/\//, '') + '#Intent;scheme=https;end'; }, 'primary');
    const c = btn(t('copy'), async () => { try { await navigator.clipboard.writeText(here); c.textContent = t('copied'); } catch { prompt(t('copy'), here); } }, 'secondary');
  }
  btn(t('retry'), () => { box.remove(); if (kind === 'model') loadModel(); onScreen(currentScreen); }, 'secondary');
  (document.querySelector('.screen.active') || document.body).append(box);
}

function toast(msg) {
  const el = document.createElement('div'); el.className = 'toast'; el.setAttribute('role', 'status'); el.textContent = msg;
  document.body.appendChild(el); setTimeout(() => el.remove(), 2600);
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
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('unsupported');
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
    trackEvent('camera_start', { ok: false, reason: e.name || 'unsupported', in_app: IN_APP });
    showHelp(IN_APP ? 'inapp' : e.name === 'NotAllowedError' ? 'denied' : 'noCam');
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
      const msg = !lm ? t('loading') : lastLandmarks ? copyText('cameraStatus') : t('noFace');
      if (statusEl.textContent !== msg) statusEl.textContent = msg;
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
    if (lastLandmarks && !tried.has(style)) { tried.add(style); trackEvent('live_design', { style }); }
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

// ---- 샵 디자인: 샵 페이지에서는 그 샵이 공개한 것만 보여준다 ----
function setupDesigns() {
  const chips = document.querySelector('[data-screen="3"] .styles'), grid = document.querySelector('[data-screen="1"] .grid');
  if (!SHOP) {
    document.querySelectorAll('.thumb, .mini').forEach(el => drawThumb(el, STYLES[el.closest('[data-style]').dataset.style]));
    return;
  }
  chips.replaceChildren(); grid.replaceChildren();
  for (const d of SHOP.designs) {
    if (!d.sprite) continue;
    const key = 'd' + d.id, sp = d.sprite, img = new Image();
    img.src = sp.png_url; img.decode().catch(() => {});
    const inner = v2(...sp.inner), outer = v2(...sp.outer);
    spriteCache[key] = { img, lid: { inner, outer, top: mul(add(inner, outer), 0.5), up: v2(...sp.up) }, w: sp.w, refLash: sp.ref_lash };
    window.names[key] = { ko: d.name, en: d.name };
    const item = (cls, box, ...rest) => {
      const b = document.createElement('button'); b.className = cls; b.dataset.style = key;
      const pic = document.createElement('div'); pic.className = box + ' real-photo'; pic.style.background = `url("${d.image_url}") center/cover`;
      b.append(pic, ...rest.map(([tag, txt]) => { const e = document.createElement(tag); e.textContent = txt; return e; })); return b;
    };
    chips.append(item('chip', 'mini', ['span', d.name]));
    grid.append(item('design', 'thumb', ['b', d.name], ['small', d.description || '']));
  }
  document.querySelector('[data-screen="0"] .brand').textContent = SHOP.name;
  const hero = document.querySelector('.hero'), first = SHOP.designs[0];
  if (first) { hero.classList.add('photo'); hero.style.background = `url("${first.image_url}") center/cover`; }
  else {
    const p = document.createElement('p'); p.className = 'empty'; p.textContent = t('empty'); hero.replaceChildren(p);
    document.querySelector('[data-screen="0"] [data-next]').hidden = true;
  }
  if (SHOP.preview) { const p = document.createElement('div'); p.className = 'preview'; p.textContent = t('preview'); document.querySelector('.phone').append(p); }
  const want = 'd' + _params.get('design');
  const pick = spriteCache[want] ? want : first && 'd' + first.id;
  if (pick) document.querySelector(`[data-style="${pick}"]`)?.click();
}

// 샘플 썸네일: 길이, 컬, 질감 값을 그대로 그려서 서로 다르게 보이게
function drawThumb(el, preset) {
  const W = 328, H = 200, c = document.createElement('canvas'); c.width = W; c.height = H; c.className = 'lash-thumb';
  const x = c.getContext('2d'), at = u => v2(W * (0.22 + 0.56 * u), H * (0.70 + 0.55 * (u - 0.5) * (u - 0.5)));
  x.lineCap = 'round'; x.strokeStyle = '#20271c'; x.lineWidth = 4; x.beginPath();
  for (let i = 0; i <= 30; i++) { const p = at(i / 30); i ? x.lineTo(p.x, p.y) : x.moveTo(p.x, p.y); } x.stroke();
  const n = preset.volume === 'volume' ? 58 : 30, curl = CURL_RAD[preset.curl];
  for (let i = 0; i < n; i++) {
    const u = 0.03 + 0.94 * i / (n - 1), spike = preset.texture === 'wispy' ? (i % 5 === 2 ? 1.25 : 0.68) : 1;
    const len = (zoneLength(preset.zones, u) - 4.5) * 15 * spike, p = at(u), a = -Math.PI / 2 + (u - 0.42) * 1.2;
    const m = v2(p.x + Math.cos(a) * len * 0.55, p.y + Math.sin(a) * len * 0.5), b = a + Math.tanh((u - 0.42) * 4) * curl * 0.5;
    x.lineWidth = spike > 1 ? 3 : 1.9; x.beginPath(); x.moveTo(p.x, p.y); x.quadraticCurveTo(m.x, m.y, m.x + Math.cos(b) * len * 0.5, m.y + Math.sin(b) * len * 0.5); x.stroke();
  }
  el.classList.add('real-photo'); el.replaceChildren(c);
}

// ---- Event tracking (fire-and-forget) ----
function trackEvent(type, data = {}) {
  if (SHOP?.preview) return;
  const evt = {
    event: type,
    src: window._src,
    sid: sessionId,
    shop: SHOP ? SHOP.slug : null,
    from: fromSource,
    style,
    lang: document.documentElement.lang,
    ts: new Date().toISOString(),
    ...data,
  };
  fetch('/api/events', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(evt),
  }).catch(() => {});
}
window._trackEvent = trackEvent;

async function loadModel() {
  try {
    const vision = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
    const make = delegate => FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', delegate },
      runningMode: 'VIDEO', numFaces: 1,
    });
    lm = await make('GPU').catch(() => make('CPU'));
  } catch (e) {
    console.error('MediaPipe load failed:', e);
    trackEvent('model_fail');
    modelFailed = true;
    if (currentScreen === 2 || currentScreen === 3) showHelp('model');
  }
}
let modelFailed = false;

// 저장: 휴대폰은 공유창(사진 저장, 인스타 등), 안 되면 내려받기
async function saveResult() {
  const img = new Image(); img.src = capturedAfter; await img.decode();
  const c = document.createElement('canvas'), bar = Math.round(img.width * 0.07); c.width = img.width; c.height = img.height + bar;
  const x = c.getContext('2d'); x.drawImage(img, 0, 0); x.fillStyle = '#0d0e0f'; x.fillRect(0, img.height, c.width, bar);
  x.fillStyle = '#fff'; x.textBaseline = 'middle'; x.font = `600 ${Math.round(bar * 0.38)}px sans-serif`;
  const label = (SHOP ? SHOP.name + ' · ' : 'LASH PRO · ') + (window.names[style]?.[document.documentElement.lang] || '');
  x.fillText(label, bar * 0.5, img.height + bar / 2, c.width - bar);
  const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.92));
  const file = new File([blob], `lash-${Date.now()}.jpg`, { type: 'image/jpeg' });
  if (/Android|iPhone|iPad/i.test(UA) && navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file] }); return; } catch (e) { if (e.name === 'AbortError') return; }
  }
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = file.name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

// ---- Init ----
async function init() {
  if (SHOP) {
    const label = () => {
      document.querySelector('[data-screen="0"] h1').innerText = SHOP.name + t('shopHero');
      const b = document.querySelector('[data-t="book"]'); if (!SHOP.booking_url && !SHOP.instagram) b.hidden = true;
    };
    window.addEventListener('lash:paint', label); label();
  }
  trackEvent('page_open', {
    ua: navigator.userAgent,
    ref: document.referrer,
    sw: screen.width,
    sh: screen.height,
  });

  // Listen for screen changes (dispatched by patched show())
  window.addEventListener('lash:screen', e => { document.querySelector('.help')?.remove(); onScreen(e.detail); if (modelFailed && !lm && e.detail === 2) showHelp('model'); });

  // Listen for style changes
  document.addEventListener('click', e => {
    const chip = e.target.closest('[data-style]');
    if (chip) {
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
      saveResult().catch(() => toast(t('saveFail')));
    }
    // Book button — open booking URL or show toast
    if (e.target.closest('[data-t="book"]')) {
      const url = SHOP && (SHOP.booking_url || (SHOP.instagram && 'https://instagram.com/' + SHOP.instagram));
      trackEvent('booking_click', { style, has_url: !!url });
      if (url) window.open(url, '_blank', 'noopener'); else toast(t('sampleBook'));
    }
  });

  setupDesigns();
  loadModel();

  // If already on a camera screen, start
  const activeScreen = document.querySelector('.screen.active');
  if (activeScreen) {
    const n = parseInt(activeScreen.dataset.screen);
    if (n === 2 || n === 3) onScreen(n);
  }
}

init().catch(console.error);
