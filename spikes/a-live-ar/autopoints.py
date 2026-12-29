"""속눈썹 뿌리 라인 자동 찾기. 셀러가 점을 맞추지 않아도 되게 한다. AI 호출 없음(무료).

뜬 눈: 셀러 브라우저의 얼굴 인식 모델이 눈 하나로 만든 좌우대칭 얼굴에서 윗눈꺼풀 선을 두 번(눈앞이 왼쪽/오른쪽이라는 가정) 찾아 보낸다.
       두 선의 바깥 포락선이 뿌리 라인이다. 두 결과가 서로 어긋나면(score 가 크면) 뜬 눈이 아니라고 본다.
감은 눈: 가장 그럴듯한 어두운 가닥 덩어리에서 매끈한 쪽이 뿌리, 들쭉날쭉한 쪽이 끝이다.
눈앞/눈꼬리: 속눈썹은 눈꼬리 바깥으로 뻗으므로 바깥 속눈썹이 많은 쪽이 눈꼬리다.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

OPEN_SCORE, HINT_SCORE = 0.68, 1.5


def _dark(img):
    """주변 피부보다 뚜렷하게 어두운 픽셀 (작게 줄인 사진 기준). returns (mask, scale)"""
    k = min(1.0, 900 / max(img.size))
    s = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS) if k < 1 else img
    g = np.asarray(s.convert("L"), np.float32)
    n = max(g.shape)
    small = ndi.zoom(g, .25, order=1)
    bg = ndi.gaussian_filter(ndi.percentile_filter(small, 75, size=max(5, int(n * .0625))), n * .01)
    bg = ndi.zoom(bg, np.array(g.shape) / np.array(bg.shape), order=1)
    return g < bg * .58, k


def _outer(mask, k, curve, up):
    """+면 curve 의 끝쪽이 눈꼬리. 눈 끝에서 바깥으로 뻗은 속눈썹 양을 비교한다."""
    a, b = curve[0], curve[-1]
    w = np.linalg.norm(b - a)
    ex, mid = (b - a) / w, (a + b) / 2
    r = []
    for lo, hi in ((.3, .72), (.5, .8)):
        U, V = np.meshgrid(np.linspace(lo, hi, 60), np.linspace(-.05, .4, 60))
        z = []
        for s in (1, -1):
            P = np.floor((mid + (s * U[..., None] * ex + V[..., None] * up) * w) * k).astype(int)
            x, y = P[..., 0], P[..., 1]
            ok = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
            z.append(int(mask[y[ok], x[ok]].sum()))
        r.append((z[0] - z[1]) / max(1, sum(z)))
    return sum(r) / 2


def _five(curve):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    d /= d[-1]
    s = np.linspace(0, 1, 5)
    return np.stack([np.polynomial.Polynomial.fit(d, curve[:, j], 4)(s) for j in (0, 1)], 1)


def _lid_curve(eyes):
    """두 가정의 윗눈꺼풀 선(up, lo: 눈꼬리→눈앞 9점) → 바깥 포락선과 위쪽 방향"""
    a, b = (np.array(e["up"], float) for e in eyes)
    lo = (np.array(eyes[0]["lo"], float) + np.array(eyes[1]["lo"], float)[::-1]) / 2
    w = np.linalg.norm(b[0] - a[0])
    ex, m = (b[0] - a[0]) / w, (a[0] + b[0]) / 2
    ey = np.array([-ex[1], ex[0]])
    if ey @ ((a[4] + b[4]) / 2 - lo[4]) < 0:
        ey = -ey

    def local(z):
        u = np.stack([(z - m) @ ex, (z - m) @ ey], 1)
        return u[u[:, 0].argsort()]
    fa, fb = local(a), local(b)
    t = np.linspace(-w / 2, w / 2, 17) * (1 - 1e-6)           # 끝점이 계산 오차로 선 밖에 놓이지 않게
    h = np.maximum(np.interp(t, fa[:, 0], fa[:, 1], left=-1e9, right=-1e9), np.interp(t, fb[:, 0], fb[:, 1], left=-1e9, right=-1e9))
    return m + t[:, None] * ex + h[:, None] * ey, ey


def _lash_blob(mask, k, hint):
    """감은 눈의 속눈썹 덩어리 → (뿌리 곡선, 속눈썹이 뻗는 방향) 또는 None"""
    H, W = mask.shape
    lab, _ = ndi.label(ndi.binary_closing(np.pad(mask, 12), iterations=5)[12:-12, 12:-12])
    best = None
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        y, x = np.nonzero(lab[sl] == i)
        if len(x) < W * H * .004:
            continue
        x, y = x + sl[1].start, y + sl[0].start
        c = np.array([x.mean(), y.mean()])
        ev, E = np.linalg.eigh(np.cov((np.stack([x, y], 1) - c).T))
        L, T = 4 * ev[1] ** .5, 4 * max(ev[0], 0) ** .5
        if L / max(T, 1) < 1.6:
            continue
        edge = ((x < 2) | (y < 2) | (x > W - 3) | (y > H - 3)).sum() / (2 * (L + T))      # 사진 밖으로 이어지면 머리카락이나 배경
        s = L * (1 - min(1, 3 * edge))
        if hint is not None:
            s *= np.exp(-(np.linalg.norm(c / k - np.array(hint)) * k / (.35 * W)) ** 2)
        if best is None or s > best[0]:
            best = (s, i, c, E[:, 1])
    if best is None or best[0] < .2 * max(W, H):
        return None
    _, i, c, ax = best
    ay = np.array([-ax[1], ax[0]])
    y, x = np.nonzero(mask & (lab == i))
    q = np.stack([x, y], 1) - c
    u, v = np.round(q @ ax).astype(int), q @ ay
    o = np.argsort(u)
    u, v = u[o], v[o]
    us = np.arange(int(np.percentile(u, 1)), int(np.percentile(u, 99)) + 1)
    lo, hi = np.full(len(us), np.nan), np.full(len(us), np.nan)
    for j, (s, e) in enumerate(zip(np.searchsorted(u, us), np.searchsorted(u, us, "right"))):
        if e - s > 2:
            lo[j], hi[j] = np.percentile(v[s:e], [2, 98])
    ok = ~np.isnan(lo)
    us, lo, hi = us[ok], lo[ok], hi[ok]
    if len(us) < 60:
        return None
    n = max(3, int(len(us) * .03))                             # 가닥 사이 빈틈을 메운 윤곽
    lo, hi = ndi.minimum_filter1d(lo, n), ndi.maximum_filter1d(hi, n)
    rl, rh = (max(1e-3, float(np.abs(z - ndi.gaussian_filter1d(z, n * 1.5)).mean())) for z in (lo, hi))
    h, _ = np.histogram((v - np.interp(u, us, lo)) / np.maximum(1, np.interp(u, us, hi) - np.interp(u, us, lo)), 10, (0, 1))
    side = np.log(rh / rl) + 1.5 * np.log(max(1, h[1:4].sum()) / max(1, h[6:9].sum()))      # 뿌리 쪽은 매끈하고 촘촘하다
    if abs(side) < .35:                                        # 어느 쪽이 뿌리인지 가려지지 않으면 속눈썹이 아니다 (눈썹 등)
        return None
    root, sign = (lo, 1) if side > 0 else (hi, -1)
    m = .06 * (us[-1] - us[0])
    inside = (us >= us[0] + m) & (us <= us[-1] - m)
    wt = inside * 1.0
    for _ in range(6):
        f = np.polynomial.Polynomial.fit(us[wt > 0], root[wt > 0], 4, w=wt[wt > 0])
        wt = np.where(inside, 1 / (1 + ((root - f(us)) / 3) ** 2), 0)
    t = np.linspace(us[0] + m, us[-1] - m, 17)
    return (c + t[:, None] * ax + f(t)[:, None] * ay) / k, sign * ay


def find(img, eyes=None, score=9.0):
    """returns (점 5개 [눈앞→눈꼬리], 'up'|'down') 또는 None. eyes: 브라우저가 찾은 [{up, lo}, {up, lo}]"""
    mask, k = _dark(img)
    got = None
    if eyes and score < OPEN_SCORE:
        got = _lid_curve(eyes)
    else:
        hint = np.mean([e["up"][j] for e in eyes for j in (0, 8)], 0) if eyes and score < HINT_SCORE else None
        got = _lash_blob(mask, k, hint)
    if got is None:
        return None
    curve, up = got
    p = _five(curve if _outer(mask, k, curve, up) >= 0 else curve[::-1])
    p = np.clip(p, 0, [img.width, img.height])
    e = p[4] - p[0]
    w = np.linalg.norm(e)
    if w < .1 * min(img.size) or (np.diff((p - p[0]) @ e / max(w, 1) ** 2) < .08).any() or np.abs((p - p[0]) @ np.array([-e[1], e[0]])).max() > .55 * w ** 2:
        return None                                            # 눈꺼풀로 볼 수 없는 모양
    n = np.array([-e[1], e[0]])
    n = n if n @ up > 0 else -n
    return [(float(x), float(y)) for x, y in p], ("down" if n[1] > 0 else "up")
