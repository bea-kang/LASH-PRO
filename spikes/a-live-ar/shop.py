"""셀러 기능: 로그인, 샵과 짧은 링크, 디자인 등록, 통계. 데이터는 DATA_DIR/lash.db(SQLite)와 DATA_DIR/media/.

로그인은 두 가지: 관리자가 만든 1회용 초대 링크, Google(GOOGLE_CLIENT_ID/SECRET 이 있을 때만).
server.py 가 Handler 에 StudioMixin 을 섞고 아래 hooks 를 채운다.
"""
import base64
import hashlib
import hmac
import io
import json
import math
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
import urllib.parse
from contextlib import contextmanager

import numpy as np
import requests
from PIL import Image, ImageOps
from scipy import ndimage

import autopoints
import i18n
import lashcomp

HERE = os.path.dirname(os.path.abspath(__file__))
hooks = {"data_dir": lambda: os.path.join(HERE, "runs"), "app_env": "prod",
         "ai_ready": lambda: False, "translate": None, "eyepoints": None}

SESSION_DAYS, INVITE_DAYS, STATS_KEEP_DAYS = 90, 7, 400
MAX_BODY = 9 * 1024 * 1024
MAX_DESIGNS = 60
MAX_SIDE = 1800
AI_PER_DAY = 40
KST = 9 * 3600
Image.MAX_IMAGE_PIXELS = 50_000_000
_work = threading.Semaphore(1)          # 사진 변환은 메모리를 많이 써서 한 번에 하나만
_ready, _ready_lock = set(), threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE COLLATE NOCASE, google_sub TEXT UNIQUE, note TEXT, created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, expires INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS invites(token_hash TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id) ON DELETE CASCADE, note TEXT, expires INTEGER NOT NULL, used_at INTEGER);
CREATE TABLE IF NOT EXISTS shops(id INTEGER PRIMARY KEY, owner_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
  slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL, phone TEXT NOT NULL DEFAULT '', instagram TEXT NOT NULL DEFAULT '', booking_url TEXT NOT NULL DEFAULT '',
  consent TEXT NOT NULL, created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS old_slugs(slug TEXT PRIMARY KEY, shop_id INTEGER NOT NULL REFERENCES shops(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS designs(id TEXT PRIMARY KEY, shop_id INTEGER NOT NULL REFERENCES shops(id) ON DELETE CASCADE,
  name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', published INTEGER NOT NULL DEFAULT 0, photo TEXT NOT NULL, w INTEGER, h INTEGER,
  points TEXT, direction TEXT, sprite TEXT, sprite_file TEXT, checks TEXT, created_at INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS designs_shop ON designs(shop_id);
CREATE TABLE IF NOT EXISTS stats(shop_id INTEGER NOT NULL REFERENCES shops(id) ON DELETE CASCADE, day TEXT NOT NULL, event TEXT NOT NULL,
  design_id TEXT NOT NULL DEFAULT '', sid TEXT NOT NULL, src TEXT NOT NULL DEFAULT '', PRIMARY KEY(shop_id, day, event, design_id, sid)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS ai_use(shop_id INTEGER NOT NULL, day TEXT NOT NULL, n INTEGER NOT NULL, PRIMARY KEY(shop_id, day));
"""


@contextmanager
def db():
    d = hooks["data_dir"]()
    path = os.path.join(d, "lash.db")
    con = None
    try:
        with _ready_lock:
            fresh = path not in _ready or not os.path.exists(path)
            if fresh:
                os.makedirs(d, mode=0o700, exist_ok=True)
                os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
            con = sqlite3.connect(path, timeout=15)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys=ON")
            if fresh:
                con.executescript(SCHEMA)
                _ready.add(path)
        with con:
            yield con
    finally:
        if con:
            con.close()


def media_dir():
    d = os.path.join(hooks["data_dir"](), "media")
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


def now():
    return int(time.time())


def day(ts=None):
    return time.strftime("%Y-%m-%d", time.gmtime((ts or time.time()) + KST))


# ---------------------------------------------------------------- 샵 링크
SLUG = re.compile(r"[a-z0-9](?:-?[a-z0-9]){2,29}")
RESERVED = set("""admin administrator analytics api app assets auth billing blog business contact css dashboard data demo design designs dev docs
download email embed faq favicon file files help home image images img index info instagram invite invites js lash lashes lashpro lash-pro lash-tryon lashtryon legal live
login logout mail main media me my news null official owner pay payment preset presets press pricing privacy public qa robots root runs search security seller sellers
server settings shop shops signin signup sitemap staff static stats status studio support system team terms test tests undefined upload uploads user users waitlist
webhook webhooks well-known www""".split())


class Bad(Exception):
    def __init__(self, code, status=400, **extra):
        super().__init__(code)
        self.status, self.body = status, {"error": code, **extra}


def norm_slug(v):
    v = re.sub(r"[\s_.]+", "-", str(v or "").strip().lower())
    return re.sub(r"-{2,}", "-", v).strip("-")


def slug_problem(con, slug, shop_id=None):
    if not SLUG.fullmatch(slug) or len(slug) > 30:
        return "format"
    if slug in RESERVED:
        return "reserved"
    r = con.execute("SELECT id FROM shops WHERE slug=?", (slug,)).fetchone()
    if r and r["id"] != shop_id:
        return "taken"
    r = con.execute("SELECT shop_id FROM old_slugs WHERE slug=?", (slug,)).fetchone()   # 다른 샵이 쓰던 주소도 넘겨주지 않는다
    if r and r["shop_id"] != shop_id:
        return "taken"
    return None


def slug_ideas(con, slug, shop_id=None):
    base = re.sub(r"[^a-z0-9-]", "", slug).strip("-")[:22].strip("-") or "lash-studio"
    if len(base) < 3:
        base += "-lash"
    out = []
    for c in [base + "-lash", base + "-studio", base + "-seoul"] + [f"{base}-{n}" for n in range(2, 40)]:
        if not slug_problem(con, c, shop_id):
            out.append(c)
        if len(out) == 3:
            break
    return out


def clean_text(v, n):
    return re.sub(r"[\x00-\x1f\x7f]", " ", str(v or "")).strip()[:n]


def clean_shop(b):
    name = clean_text(b.get("name"), 40)
    if not name:
        raise Bad("name")
    phone = clean_text(b.get("phone"), 30)
    if len(re.sub(r"\D", "", phone)) < 7 or not re.fullmatch(r"[\d+() .-]+", phone):
        raise Bad("phone")
    insta = clean_text(b.get("instagram"), 100)
    insta = re.sub(r"^(https?://)?(www\.)?instagram\.com/", "", insta, flags=re.I).split("?")[0].strip("/@ ")
    if insta and not re.fullmatch(r"[A-Za-z0-9._]{1,30}", insta):
        raise Bad("instagram")
    url = clean_text(b.get("booking_url"), 500)
    if url:
        if "://" not in url:
            url = "https://" + url
        p = urllib.parse.urlsplit(url)
        if p.scheme not in ("http", "https") or "." not in (p.hostname or "") or p.username or re.search(r"[\s\"'<>\\]", url):
            raise Bad("booking_url")
    return {"name": name, "phone": phone, "instagram": insta, "booking_url": url}


# ---------------------------------------------------------------- 사진 → 속눈썹
def open_photo(data_url):
    try:
        head, b64 = str(data_url).split(",", 1)
        if not re.match(r"data:image/(jpeg|png|webp)", head):
            raise Bad("photo_type")
        img = Image.open(io.BytesIO(base64.b64decode(b64)))
        if img.format not in ("JPEG", "PNG", "WEBP"):
            raise Bad("photo_type")
        if img.width * img.height > 25_000_000:                # 512MB 서버에서 메모리가 넘치지 않게
            raise Bad("too_big")
        img = ImageOps.exif_transpose(img).convert("RGB")      # 다시 저장하므로 위치 정보 등 EXIF 는 사라진다
    except Bad:
        raise
    except Exception:
        raise Bad("photo_type")
    if min(img.size) < 500:
        raise Bad("photo_small")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


def clean_points(pts, w, h):
    try:
        pts = [(float(x), float(y)) for x, y in pts]
    except (TypeError, ValueError):
        raise Bad("points")
    if len(pts) != 5 or not all(0 <= x <= w and 0 <= y <= h for x, y in pts):
        raise Bad("points")
    p = np.array(pts)
    axis = p[4] - p[0]
    width = float(np.linalg.norm(axis))
    if width < 1:
        raise Bad("points")
    t = (p - p[0]) @ axis / width ** 2
    if (np.diff(t) <= 0.02).any():                             # 눈앞 → 눈꼬리 순서로 있어야 함
        raise Bad("points_order")
    return pts, width


def only_lashes(png, y_root, w):
    """스프라이트에서 속눈썹 위로 떨어져 있는 눈썹과 잡티를 지운다."""
    im = Image.open(io.BytesIO(png)); a = np.array(im); al = a[..., 3]
    on = al > 30
    rows = on[:, int(w * .25):int(w * 1.25)].mean(1)
    y0 = int(y_root - w * .04)                                  # 뿌리 바로 위에서 시작해 위로 올라가며 빈 띠를 찾는다
    peak, gap, need, cut = rows[max(0, y0 - int(w * .1)):y0].max(initial=0), 0, max(3, int(w * .035)), 0
    for y in range(y0 - int(w * .08), -1, -1):
        gap = gap + 1 if rows[y] < max(.012, peak * .05) else 0
        if gap >= need:
            cut = y + need
            break
    lab, n = ndimage.label(al > 12, np.ones((3, 3)))
    if n:
        size = np.bincount(lab.ravel()); size[0] = 1 << 30
        al[size[lab] < max(12, w * w * .00006)] = 0
        if cut and rows[:cut].max(initial=0) > max(.05, peak * .15):  # 빈 띠 위에 다시 진한 덩어리가 있으면 눈썹
            low = ndimage.maximum(np.arange(len(al))[:, None] * np.ones(al.shape[1], int), lab, np.arange(n + 1))
            far = low < cut; far[0] = False                     # 아래 속눈썹과 이어진 긴 가닥은 남긴다
            al[far[lab]] = 0
    buf = io.BytesIO(); Image.fromarray(a).save(buf, "PNG")
    return buf.getvalue()


def clean_eyes(b):
    """브라우저가 보낸 눈 인식 결과 확인. returns (eyes|None, score)"""
    e, score = b.get("eyes"), b.get("score")
    try:
        ok = len(e) == 2 and all(len(x[k]) == 9 for x in e for k in ("up", "lo"))
        e = [{k: [(float(p[0]), float(p[1])) for p in x[k]] for k in ("up", "lo")} for x in e]
        ok = ok and 0 <= float(score) < 100 and all(abs(v) < 20000 for x in e for k in x for p in x[k] for v in p)
        ok = ok and math.dist(e[0]["up"][0], e[1]["up"][0]) > 20 and all(math.dist(x["up"][0], x["up"][8]) > 20 for x in e)
    except (TypeError, ValueError, KeyError, IndexError):
        ok = False
    return (e, float(score)) if ok else (None, 9.0)


def extract(img, pts, direction):
    """점 5개(눈앞→눈꼬리 뿌리 라인)로 눈을 수평·속눈썹 위 방향으로 펴서 스프라이트를 만든다. returns (sprite, checks)."""
    W, H = img.size
    pts, width = clean_points(pts, W, H)
    p = np.array(pts)
    e1 = (p[4] - p[0]) / 1000.0                                # 출력 1px 당 원본 이동량. 눈 너비 = 1000px
    e2 = np.array([-e1[1], e1[0]])
    if (e2[1] > 0) != (direction == "down"):
        e2 = -e2
    size, ox, oy = (1800, 1400), 400, 1050
    #   원본 = p0 + (X-ox)*e1 + (oy-Y)*e2
    c = p[0] - ox * e1 + oy * e2
    coef = (e1[0], -e2[0], c[0], e1[1], -e2[1], c[1])
    a = np.asarray(img)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    flat = img.transform(size, Image.AFFINE, coef, Image.BICUBIC, fillcolor=tuple(int(v) for v in np.median(border, 0)))
    M = np.stack([e1, e2], 1)
    q = [np.linalg.solve(M, x - p[0]) for x in p]
    root = [(float(ox + u), float(oy - v)) for u, v in q]
    eye = {"inner": (root[0][0], root[0][1] + 500), "outer": (root[4][0], root[4][1] + 500), "root": root}   # +500: 속눈썹 방향을 항상 위로
    sp = lashcomp.rect_sprite(flat, eye, "root")
    sp["png"] = only_lashes(sp["png"], sp["inner"][1], sp["w"])
    # 품질 확인
    g = np.asarray(flat.convert("L"), np.float32)[oy - 550:oy + 60, ox - 50:ox + 1050]
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    sharp = float(lap.std()) * 1000 / max(width, 1) if width > 1000 else float(lap.std())
    tip = [p[0] + u * 1000 * e1 + 450 * e2 for u in (0, .5, 1)]
    out = {"errors": [], "warnings": []}
    act = sp["quality"]["active_ratio"]
    if width < 220:
        out["errors"].append("eye_small")
    elif width < 400:
        out["warnings"].append("eye_smallish")
    if act < 0.012:
        out["errors"].append("no_lashes")
    elif act > 0.45:
        out["errors"].append("too_dark")
    if g.mean() < 60:
        out["warnings"].append("dark")
    if sharp < 1.6:
        out["warnings"].append("blurry")
    if sp["quality"]["color_leak_ratio"] > 0.25:
        out["warnings"].append("color")
    if any(not (0 <= x <= W and 0 <= y <= H) for x, y in tip):
        out["warnings"].append("cropped")
    out["measure"] = {"eye_px": round(width), "sharp": round(sharp, 2), "active": round(act, 4)}
    return sp, out


def ai_points(img):
    """AI 로 뿌리 라인 5점 찾기. 관리자가 ANTHROPIC_API_KEY 를 넣었을 때만 쓴다."""
    def b64(i):
        buf = io.BytesIO(); i.save(buf, "JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode()
    W, H = img.size
    m = hooks["translate"](b64(img), "image/jpeg")
    if not m.get("is_lash_photo") or m.get("is_product_strip"):
        raise Bad("not_lash")
    ix, iy, ox, oy = (m[k] * s for k, s in (("inner_corner_x", W), ("inner_corner_y", H), ("outer_corner_x", W), ("outer_corner_y", H)))
    ew = ((ox - ix) ** 2 + (oy - iy) ** 2) ** .5
    if ew < 20:
        raise Bad("not_lash")
    cw = min(W, ew * 2.2); ch = min(H, cw * .7)
    x0 = max(0, min(W - cw, (ix + ox) / 2 - cw / 2)); y0 = max(0, min(H - ch, (iy + oy) / 2 - ch * .55))
    k = max(1, 1024 / cw)
    crop = img.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize((int(cw * k), int(ch * k)), Image.LANCZOS)
    r = hooks["eyepoints"](b64(crop), "image/jpeg")
    pts = [(min(W, max(0, x0 + r[f"root_x{j}"] * cw)), min(H, max(0, y0 + r[f"root_y{j}"] * ch))) for j in range(5)]
    mid = (pts[0][1] + pts[4][1]) / 2
    return pts, ("down" if pts[2][1] > mid else "up")


# ---------------------------------------------------------------- 통계
STAT_EVENTS = {"page_open": "visit", "live_design": "tryon", "booking_click": "booking"}


def record_event(evt, src):
    kind = STAT_EVENTS.get(evt.get("event"))
    slug, sid = str(evt.get("shop") or ""), re.sub(r"\W", "", str(evt.get("sid") or ""))[:40]
    if not kind or not slug or not sid:
        return
    did = str(evt.get("style") or "")[1:] if kind != "visit" else ""
    with db() as con:
        s = con.execute("SELECT id FROM shops WHERE slug=?", (slug,)).fetchone()
        if not s:
            return
        if did and not con.execute("SELECT 1 FROM designs WHERE id=? AND shop_id=?", (did, s["id"])).fetchone():
            return
        con.execute("DELETE FROM stats WHERE day<?", (day(now() - STATS_KEEP_DAYS * 86400),))
        con.execute("INSERT OR IGNORE INTO stats VALUES(?,?,?,?,?,?)", (s["id"], day(), kind, did, sid, src[:120]))


def shop_stats(con, shop_id, days):
    t = now()
    span = [day(t - i * 86400) for i in range(days - 1, -1, -1)]
    prev = day(t - (2 * days - 1) * 86400)

    def totals(a, b):
        r = {k: 0 for k in ("visit", "tryon", "more", "booking")}
        for x in con.execute("SELECT event, COUNT(DISTINCT sid) n FROM stats WHERE shop_id=? AND day>=? AND day<=? AND event IN('visit','tryon','booking') GROUP BY event", (shop_id, a, b)):
            r[x["event"]] = x["n"]
        # 디자인을 2개 이상 체험한 고객 수
        r["more"] = con.execute("""SELECT COUNT(*) n FROM (SELECT sid FROM stats WHERE shop_id=? AND day>=? AND day<=? AND event='tryon' AND design_id<>''
                                   GROUP BY sid HAVING COUNT(DISTINCT design_id)>1)""", (shop_id, a, b)).fetchone()["n"]
        return r
    daily = {d: {"day": d, "visit": 0, "tryon": 0} for d in span}
    for x in con.execute("SELECT day, event, COUNT(DISTINCT sid) n FROM stats WHERE shop_id=? AND day>=? AND event IN('visit','tryon') GROUP BY day, event", (shop_id, span[0])):
        if x["day"] in daily:
            daily[x["day"]][x["event"]] = x["n"]
    designs = {}
    for x in con.execute("""SELECT d.id, d.name, s.event, COUNT(DISTINCT s.sid) n FROM designs d JOIN stats s ON s.design_id=d.id
                            WHERE d.shop_id=? AND s.shop_id=? AND s.day>=? AND s.event IN('tryon','booking') GROUP BY d.id, s.event""", (shop_id, shop_id, span[0])):
        designs.setdefault(x["id"], {"id": x["id"], "name": x["name"], "tryon": 0, "booking": 0})[x["event"]] = x["n"]
    src = [{"name": x["src"] or "direct", "visit": x["n"]} for x in con.execute(
        "SELECT src, COUNT(DISTINCT sid) n FROM stats WHERE shop_id=? AND day>=? AND event='visit' GROUP BY src ORDER BY n DESC LIMIT 8", (shop_id, span[0]))]
    guests = {}                                                 # 익명 고객별로 가장 멀리 간 행동 하나 (sid 는 내보내지 않는다)
    rank, seen = {"tryon": 0, "more": 1, "booking": 2}, {}
    for x in con.execute("""SELECT s.sid, s.day, s.event, s.design_id, COALESCE(d.name,'') design FROM stats s LEFT JOIN designs d ON d.id=s.design_id
                            WHERE s.shop_id=? AND s.day>=? AND s.event IN('tryon','booking') ORDER BY s.day DESC, s.sid DESC""", (shop_id, span[0])):
        g = guests.get(x["sid"])
        if not g:
            if len(guests) >= 20:
                break
            g = guests[x["sid"]] = {"guest": sha(x["sid"])[:4].upper(), "day": x["day"], "stage": x["event"], "design": x["design"]}
        elif rank[x["event"]] > rank[g["stage"]]:
            g.update(stage=x["event"], design=x["design"] or g["design"])
        if x["event"] == "tryon" and x["design_id"]:
            seen.setdefault(x["sid"], set()).add(x["design_id"])
            if g["stage"] == "tryon" and len(seen[x["sid"]]) > 1:
                g["stage"] = "more"
    return {"days": days, "guests": list(guests.values()), "total": totals(span[0], span[-1]), "before": totals(prev, day(t - days * 86400)), "daily": list(daily.values()),
            "designs": sorted(designs.values(), key=lambda d: (-d["booking"], -d["tryon"])), "sources": src}


# ---------------------------------------------------------------- 출력 모양
def design_out(d, owner=False):
    o = {"id": d["id"], "name": d["name"], "description": d["description"], "image_url": "/uploads/" + d["photo"],
         "lashmap": {"zone_lengths_mm": [9, 10, 11, 10, 9], "curl": "C", "volume": "natural", "texture": "even", "style": "natural"}}
    if d["sprite_file"]:
        o["sprite"] = {**json.loads(d["sprite"]), "png_url": "/uploads/" + d["sprite_file"]}
    if owner:
        o.update(published=bool(d["published"]), w=d["w"], h=d["h"], points=json.loads(d["points"] or "null"), direction=d["direction"],
                 checks=json.loads(d["checks"] or "null"))
    return o


def shop_out(s):
    return {k: s[k] for k in ("slug", "name", "phone", "instagram", "booking_url")}


def drop_files(*names):
    for n in names:
        if n:
            try:
                os.remove(os.path.join(media_dir(), os.path.basename(n)))
            except FileNotFoundError:
                pass


def in_script(v):
    return json.dumps(v, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


class StudioMixin:
    # ---- 공통
    def _base_url(self):
        base = os.environ.get("PUBLIC_URL", "").rstrip("/")
        if base:
            return base
        proto = "https" if self.headers.get("X-Forwarded-Proto", "") == "https" else "http"
        return f"{proto}://{re.sub(r'[^A-Za-z0-9.:-]', '', self.headers.get('Host', 'localhost'))}"

    def _reply(self, status, body=b"", ctype="application/json; charset=utf-8", headers=()):
        self._private = True
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _cookie(self, name):
        m = re.search(r"(?:^|;\s*)" + re.escape(name) + r"=([A-Za-z0-9_.-]+)", self.headers.get("Cookie", ""))
        return m.group(1) if m else ""

    def _set_cookie(self, name, value, age, path="/"):
        secure = "; Secure" if self._base_url().startswith("https") else ""
        return ("Set-Cookie", f"{name}={value}; Path={path}; Max-Age={age}; HttpOnly; SameSite=Lax{secure}")

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = 0
        if n > MAX_BODY:
            self.close_connection = True
            raise Bad("too_big", 413)
        try:
            b = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            raise Bad("json")
        if not isinstance(b, dict):
            raise Bad("json")
        return b

    def _same_site(self):
        # 다른 사이트가 로그인된 브라우저를 이용해 요청하는 것 차단
        if self.headers.get("X-LP") != "1" or self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            raise Bad("forbidden", 403)

    def _user(self, con):
        t = self._cookie("lp_session")
        r = t and con.execute("SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires>?", (sha(t), now())).fetchone()
        if not r:
            raise Bad("login", 401)
        return r

    def _shop(self, con):
        s = con.execute("SELECT * FROM shops WHERE owner_id=?", (self._user(con)["id"],)).fetchone()
        if not s:
            raise Bad("no_shop", 409)
        return s

    def _start_session(self, con, user_id):
        t = secrets.token_urlsafe(32)
        con.execute("DELETE FROM sessions WHERE expires<?", (now(),))
        con.execute("INSERT INTO sessions VALUES(?,?,?)", (sha(t), user_id, now() + SESSION_DAYS * 86400))
        return self._set_cookie("lp_session", t, SESSION_DAYS * 86400)

    # ---- 라우팅. 처리했으면 True
    def studio_route(self, method):
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        if not re.match(r"/(studio|invite|auth|api/studio|api/admin)(/|$)", path):
            return False
        self._private = True
        try:
            if path.startswith("/api/admin/"):
                if not self._admin_ok():
                    return True
                if method != "GET":
                    self._same_site()
                self._admin_api(method, path[len("/api/admin/"):])
            elif path.startswith("/api/studio/"):
                if method != "GET":
                    self._same_site()
                self._studio_api(method, path[len("/api/studio/"):])
            elif method == "GET" and path == "/studio":
                self._studio_page()
            elif path.startswith("/invite/"):
                self._invite(method, path[len("/invite/"):])
            elif method == "GET" and path == "/auth/google":
                self._google_start()
            elif method == "GET" and path == "/auth/google/callback":
                self._google_back()
            else:
                raise Bad("not_found", 404)
        except Bad as e:
            self._reply(e.status, e.body)
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            sys.stderr.write("studio: ERR %s\n" % e)
            self._reply(500, {"error": "server"})
        return True

    def _studio_page(self, **boot):
        with open(os.path.join(HERE, "studio.html"), encoding="utf-8") as f:
            html = f.read()
        # 광고 페이지(/business)의 대시보드와 같은 스타일 파일을 쓴다 (디자인이 갈라지지 않게)
        for d in (os.path.join(HERE, "business-app"), os.path.join(HERE, "..", "..", "business-app")):
            if os.path.isfile(os.path.join(d, "modern.css")):
                with open(os.path.join(d, "modern.css"), encoding="utf-8") as f:
                    html = html.replace("/*__MODERN__*/", f.read())
                break
        boot = {"google": bool(os.environ.get("GOOGLE_CLIENT_ID") and os.environ.get("GOOGLE_CLIENT_SECRET")), "ai": bool(hooks["ai_ready"]()),
                "lang": self._pick_lang(), "langs": i18n.LABELS, "i18n": i18n.STUDIO, "base": self._base_url(), "dev": hooks["app_env"] == "dev", **boot}
        self._reply(200, html.replace("</head>", i18n.CSS + "</head>", 1).replace('"__BOOT__"', in_script(boot)).encode(), "text/html; charset=utf-8")

    # ---- 로그인
    def _invite(self, method, token):
        """링크 미리보기 봇이 열어도 소모되지 않게, 화면의 버튼(POST)을 눌러야 로그인된다."""
        if method == "GET":
            return self._studio_page(invite=True)
        if method != "POST":
            raise Bad("not_found", 404)
        self._same_site()
        with db() as con:
            r = con.execute("SELECT * FROM invites WHERE token_hash=?", (sha(token),)).fetchone()
            if not r or r["used_at"] or r["expires"] < now():
                raise Bad("invite", 410)
            if con.execute("UPDATE invites SET used_at=? WHERE token_hash=? AND used_at IS NULL", (now(), sha(token))).rowcount != 1:
                raise Bad("invite", 410)
            uid = r["user_id"] or con.execute("INSERT INTO users(note, created_at) VALUES(?,?)", (r["note"], now())).lastrowid
            ck = self._start_session(con, uid)
        self._reply(200, {"ok": True}, headers=[ck])

    def _google_start(self):
        cid = os.environ.get("GOOGLE_CLIENT_ID")
        if not cid:
            raise Bad("not_found", 404)
        state, nonce, ver = (secrets.token_urlsafe(32) for _ in range(3))
        ch = base64.urlsafe_b64encode(hashlib.sha256(ver.encode()).digest()).rstrip(b"=").decode()
        q = urllib.parse.urlencode({"client_id": cid, "redirect_uri": self._base_url() + "/auth/google/callback", "response_type": "code",
                                    "scope": "openid email", "state": state, "nonce": nonce, "code_challenge": ch, "code_challenge_method": "S256", "prompt": "select_account"})
        self._reply(302, headers=[("Location", "https://accounts.google.com/o/oauth2/v2/auth?" + q), self._set_cookie("lp_oauth", f"{state}.{nonce}.{ver}", 600, "/auth")])

    def _google_back(self):
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        clear = self._set_cookie("lp_oauth", "x", 0, "/auth")
        fail = lambda: self._reply(302, headers=[("Location", "/studio?login=failed"), clear])
        parts = self._cookie("lp_oauth").split(".")
        if len(parts) != 3 or not hmac.compare_digest(parts[0], q.get("state", [""])[0]) or not q.get("code"):
            return fail()
        try:
            r = requests.post("https://oauth2.googleapis.com/token", timeout=15, data={
                "code": q["code"][0], "client_id": os.environ["GOOGLE_CLIENT_ID"], "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
                "redirect_uri": self._base_url() + "/auth/google/callback", "grant_type": "authorization_code", "code_verifier": parts[2]})
            # id_token 은 구글 서버에서 TLS 로 직접 받은 것이라 서명 대신 내용만 확인한다
            p = r.json()["id_token"].split(".")[1]
            c = json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))
            ok = (c["aud"] == os.environ["GOOGLE_CLIENT_ID"] and c["iss"] in ("https://accounts.google.com", "accounts.google.com")
                  and c["exp"] > now() and hmac.compare_digest(c.get("nonce", ""), parts[1]) and c.get("email_verified") is True)
        except (requests.RequestException, KeyError, ValueError, IndexError):
            ok = False
        if not ok:
            return fail()
        with db() as con:
            u = con.execute("SELECT id FROM users WHERE google_sub=?", (c["sub"],)).fetchone()
            if u:
                uid = u["id"]
            else:
                try:                                            # 초대 링크로 이미 로그인한 셀러면 그 계정에 구글을 연결
                    cur = self._user(con)
                except Bad:
                    cur = None
                if cur and not cur["google_sub"]:
                    uid = cur["id"]
                    con.execute("UPDATE users SET google_sub=?, email=? WHERE id=?", (c["sub"], c["email"], uid))
                else:
                    uid = con.execute("INSERT INTO users(email, google_sub, created_at) VALUES(?,?,?)", (c["email"], c["sub"], now())).lastrowid
            ck = self._start_session(con, uid)
        self._reply(302, headers=[("Location", "/studio"), ck, clear])

    # ---- 관리자
    def _admin_api(self, method, what):
        if method == "GET" and what == "shops":
            with db() as con:
                rows = con.execute("""SELECT u.id user_id, u.note, u.email, u.created_at, s.slug, s.name, s.phone, s.instagram,
                    (SELECT COUNT(*) FROM designs d WHERE d.shop_id=s.id AND d.published=1) designs,
                    (SELECT COUNT(DISTINCT sid) FROM stats t WHERE t.shop_id=s.id AND t.event='visit') visits
                    FROM users u LEFT JOIN shops s ON s.owner_id=u.id ORDER BY u.id DESC""").fetchall()
            return self._reply(200, [dict(r) for r in rows])
        if method == "POST" and what == "invites":
            b = self._body()
            t = secrets.token_urlsafe(32)
            with db() as con:
                uid = b.get("user_id")
                if uid is not None and not con.execute("SELECT 1 FROM users WHERE id=?", (uid,)).fetchone():
                    raise Bad("user", 404)
                con.execute("DELETE FROM invites WHERE expires<?", (now() - 30 * 86400,))
                con.execute("INSERT INTO invites VALUES(?,?,?,?,NULL)", (sha(t), uid, clean_text(b.get("note"), 60), now() + INVITE_DAYS * 86400))
            return self._reply(201, {"url": f"{self._base_url()}/invite/{t}", "days": INVITE_DAYS})
        raise Bad("not_found", 404)

    # ---- 셀러 API
    def _studio_api(self, method, what):
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        key = (method, what)
        if key != ("POST", "logout"):                          # 큰 사진을 읽기 전에 로그인부터 확인
            with db() as con:
                self._user(con)
        if key == ("GET", "me"):
            with db() as con:
                u = self._user(con)
                s = con.execute("SELECT * FROM shops WHERE owner_id=?", (u["id"],)).fetchone()
                return self._reply(200, {"email": u["email"], "google": bool(u["google_sub"]), "shop": shop_out(s) if s else None})
        if key == ("GET", "slug"):
            with db() as con:
                u = self._user(con)
                s = con.execute("SELECT id FROM shops WHERE owner_id=?", (u["id"],)).fetchone()
                sid = s["id"] if s else None
                slug = norm_slug(q.get("v", [""])[0])
                why = slug_problem(con, slug, sid)
                return self._reply(200, {"slug": slug, "ok": not why, "reason": why, "ideas": slug_ideas(con, slug, sid) if why else []})
        if key == ("POST", "logout"):
            with db() as con:
                con.execute("DELETE FROM sessions WHERE token_hash=?", (sha(self._cookie("lp_session")),))
            return self._reply(200, {"ok": True}, headers=[self._set_cookie("lp_session", "x", 0)])
        if key in (("POST", "shop"), ("PUT", "shop")):
            return self._save_shop(method, self._body())
        if key == ("DELETE", "shop"):
            return self._delete_shop(self._body())
        if key == ("GET", "stats"):
            days = 30 if q.get("days", ["7"])[0] == "30" else 7
            with db() as con:
                return self._reply(200, shop_stats(con, self._shop(con)["id"], days))
        if key == ("GET", "qr.svg"):
            import segno
            with db() as con:
                slug = self._shop(con)["slug"]
            buf = io.BytesIO()
            segno.make(f"{self._base_url()}/{slug}?from=qr", error="m").save(buf, kind="svg", scale=10, border=2, dark="#0d0e0f", light="#ffffff")
            return self._reply(200, buf.getvalue(), "image/svg+xml")
        if key == ("GET", "designs"):
            with db() as con:
                rows = con.execute("SELECT * FROM designs WHERE shop_id=? ORDER BY created_at DESC, id DESC", (self._shop(con)["id"],)).fetchall()
            return self._reply(200, [design_out(r, True) for r in rows])
        if key == ("POST", "designs"):
            return self._add_design(self._body())
        m = re.fullmatch(r"designs/([a-z0-9]{16})(/extract|/detect|/auto)?", what)
        if m:
            with db() as con:
                shop = self._shop(con)
                d = con.execute("SELECT * FROM designs WHERE id=? AND shop_id=?", (m.group(1), shop["id"])).fetchone()   # 자기 샵 것만
            if not d:
                raise Bad("not_found", 404)
            if method == "POST" and m.group(2) == "/extract":
                return self._extract(d, self._body())
            if method == "POST" and m.group(2) == "/auto":
                return self._auto(d, self._body())
            if method == "POST" and m.group(2) == "/detect":
                return self._detect(d, shop)
            if method == "PUT" and not m.group(2):
                return self._edit_design(d, self._body())
            if method == "DELETE" and not m.group(2):
                with db() as con:
                    con.execute("DELETE FROM designs WHERE id=?", (d["id"],))
                drop_files(d["photo"], d["sprite_file"])
                return self._reply(200, {"ok": True})
        raise Bad("not_found", 404)

    def _save_shop(self, method, b):
        f = clean_shop(b)
        slug = norm_slug(b.get("slug"))
        with db() as con:
            u = self._user(con)
            s = con.execute("SELECT * FROM shops WHERE owner_id=?", (u["id"],)).fetchone()
            if method == "POST" and s:
                raise Bad("exists", 409)
            if method == "PUT" and not s:
                raise Bad("no_shop", 409)
            if method == "POST" and b.get("consent") is not True:
                raise Bad("consent")
            sid = s["id"] if s else None
            why = slug_problem(con, slug, sid)
            if why:
                raise Bad("slug_" + why, 409 if why == "taken" else 400, ideas=slug_ideas(con, slug, sid))
            try:
                if s:
                    con.execute("UPDATE shops SET slug=?, name=?, phone=?, instagram=?, booking_url=? WHERE id=?", (slug, *f.values(), sid))
                    if slug != s["slug"]:                       # 이미 인스타에 올린 예전 링크도 계속 열리게
                        con.execute("DELETE FROM old_slugs WHERE slug=?", (slug,))
                        con.execute("INSERT OR REPLACE INTO old_slugs VALUES(?,?)", (s["slug"], sid))
                else:
                    con.execute("INSERT INTO shops(owner_id, slug, name, phone, instagram, booking_url, consent, created_at) VALUES(?,?,?,?,?,?,?,?)",
                                (u["id"], slug, *f.values(), hooks["privacy_version"], now()))
            except sqlite3.IntegrityError:                      # 두 사람이 동시에 같은 주소를 저장한 경우
                raise Bad("slug_taken", 409, ideas=slug_ideas(con, slug, sid))
            out = shop_out(con.execute("SELECT * FROM shops WHERE owner_id=?", (u["id"],)).fetchone())
        self._reply(200, out)

    def _delete_shop(self, b):
        with db() as con:
            s = self._shop(con)
            if norm_slug(b.get("confirm")) != s["slug"]:
                raise Bad("confirm")
            files = [x for r in con.execute("SELECT photo, sprite_file FROM designs WHERE shop_id=?", (s["id"],)) for x in r]
            con.execute("DELETE FROM users WHERE id=?", (s["owner_id"],))      # 샵, 디자인, 통계, 로그인까지 함께 지워진다
        drop_files(*files)
        self._reply(200, {"ok": True}, headers=[self._set_cookie("lp_session", "x", 0)])

    def _add_design(self, b):
        with db() as con:
            sid = self._shop(con)["id"]
            if con.execute("SELECT COUNT(*) FROM designs WHERE shop_id=?", (sid,)).fetchone()[0] >= MAX_DESIGNS:
                raise Bad("too_many", 409)
        if b.get("rights") is not True:
            raise Bad("rights")
        with _work:
            img = open_photo(b.get("image"))
        did = secrets.token_hex(8)
        photo = secrets.token_hex(12) + ".jpg"
        img.save(os.path.join(media_dir(), photo), "JPEG", quality=90)
        with db() as con:
            con.execute("INSERT INTO designs(id, shop_id, name, description, photo, w, h, created_at) VALUES(?,?,?,?,?,?,?,?)",
                        (did, sid, clean_text(b.get("name"), 40) or "새 디자인", clean_text(b.get("description"), 60), photo, *img.size, now()))
            d = con.execute("SELECT * FROM designs WHERE id=?", (did,)).fetchone()
        self._reply(201, design_out(d, True))

    def _extract(self, d, b):
        direction = "down" if b.get("direction") == "down" else "up"
        with _work:
            with Image.open(os.path.join(media_dir(), d["photo"])) as im:
                sp, checks = extract(im.convert("RGB"), b.get("points"), direction)
        name = secrets.token_hex(12) + ".png"
        with open(os.path.join(media_dir(), name), "wb") as f:
            f.write(sp["png"])
        meta = json.dumps({k: sp[k] for k in ("inner", "outer", "w", "up", "ref_lash")})
        with db() as con:
            con.execute("UPDATE designs SET points=?, direction=?, sprite=?, sprite_file=?, checks=?, published=CASE WHEN ? THEN 0 ELSE published END WHERE id=?",
                        (json.dumps(b["points"]), direction, meta, name, json.dumps(checks), bool(checks["errors"]), d["id"]))
            new = con.execute("SELECT * FROM designs WHERE id=?", (d["id"],)).fetchone()
        drop_files(d["sprite_file"])
        self._reply(200, design_out(new, True))

    def _auto(self, d, b):
        """점을 맞추지 않아도 되게: 뿌리 라인을 찾아 바로 추출까지 한다."""
        eyes, score = clean_eyes(b)
        with _work:
            with Image.open(os.path.join(media_dir(), d["photo"])) as im:
                got = autopoints.find(im.convert("RGB"), eyes, score)
        if not got:
            raise Bad("no_eye", 422)
        self._extract(d, {"points": got[0], "direction": got[1]})

    def _detect(self, d, shop):
        if not hooks["ai_ready"]():
            raise Bad("ai_off", 409)
        with db() as con:
            con.execute("INSERT INTO ai_use VALUES(?,?,1) ON CONFLICT(shop_id, day) DO UPDATE SET n=n+1", (shop["id"], day()))
            if con.execute("SELECT n FROM ai_use WHERE shop_id=? AND day=?", (shop["id"], day())).fetchone()[0] > AI_PER_DAY:
                raise Bad("ai_limit", 429)
        with Image.open(os.path.join(media_dir(), d["photo"])) as im:
            pts, direction = ai_points(im.convert("RGB"))
        self._reply(200, {"points": pts, "direction": direction})

    def _edit_design(self, d, b):
        name = clean_text(b.get("name", d["name"]), 40) or d["name"]
        desc = clean_text(b.get("description", d["description"]), 60)
        pub = bool(b.get("published", d["published"]))
        if pub and (not d["sprite_file"] or json.loads(d["checks"] or "{}").get("errors")):
            raise Bad("not_ready", 409)
        with db() as con:
            con.execute("UPDATE designs SET name=?, description=?, published=? WHERE id=?", (name, desc, pub, d["id"]))
            new = con.execute("SELECT * FROM designs WHERE id=?", (d["id"],)).fetchone()
        self._reply(200, design_out(new, True))

    # ---- 고객용 샵 페이지  /<샵이름>
    def shop_page(self, slug, preview=False):
        """returns ('ok', data) | ('moved', slug) | None"""
        want = norm_slug(slug)
        if not SLUG.fullmatch(want):
            return None
        with db() as con:
            s = con.execute("SELECT * FROM shops WHERE slug=?", (want,)).fetchone()
            if not s:
                o = con.execute("SELECT s.slug FROM old_slugs o JOIN shops s ON s.id=o.shop_id WHERE o.slug=?", (want,)).fetchone()
                return ("moved", o["slug"]) if o else None
            if slug != want:
                return ("moved", want)
            if preview:
                try:
                    preview = self._user(con)["id"] == s["owner_id"]
                except Bad:
                    preview = False
            rows = con.execute("SELECT * FROM designs WHERE shop_id=? AND sprite_file IS NOT NULL" + ("" if preview else " AND published=1") + " ORDER BY created_at DESC, id DESC", (s["id"],)).fetchall()
        return ("ok", {"slug": s["slug"], "name": s["name"], "instagram": s["instagram"], "booking_url": s["booking_url"], "preview": preview,
                       "designs": [design_out(r) for r in rows]})
