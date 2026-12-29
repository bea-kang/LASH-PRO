"""셀러 기능 테스트: 로그인, 짧은 링크, 샵끼리 분리, 사진 등록, 통계."""
import base64, io, json, math, os, re, sqlite3, sys, threading, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw
from test_privacy import PW, PrivacyTest as Base, server
import numpy as np
import shop

X = {"X-LP": "1", "Sec-Fetch-Site": "same-origin"}


def lash_photo(w=1200, h=900, lashes=True, uneven=False):
    img = Image.new("RGB", (w, h), (222, 180, 158)); d = ImageDraw.Draw(img)
    root = lambda t: (w * (.2 + .6 * t), h * (.62 - .10 * math.sin(math.pi * t)))
    if lashes:
        for i in range(70):
            t = i / 69; x, y = root(t); k = 1 - .3 * (i * 7 % 5) / 4 if uneven else 1; d.line([(x, y), (x + (t - .5) * 160 * k, y - h * .2 * k)], fill=(20, 14, 14), width=5 if uneven else 3)
    b = io.BytesIO(); img.save(b, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode(), [root(t) for t in (0, .25, .5, .75, 1)]


class ShopTest(Base):
    for _n in [n for n in dir(Base) if n.startswith("test_")]: locals()[_n] = None   # 부모 테스트는 다시 돌리지 않는다

    def api(self, m, path, body=None, ck=None, headers=None):
        h = {**(X if m != "GET" else {}), **(headers or {})}
        if ck: h["Cookie"] = ck
        code, text, r = self.req(m, path, body, headers=h)
        try: return code, json.loads(text), r
        except ValueError: return code, text, r

    def login(self, note="t"):
        code, text, _ = self.req("POST", "/api/admin/invites", {"note": note}, pw=PW, headers=X)
        self.assertEqual(code, 201)
        path = "/invite/" + json.loads(text)["url"].rsplit("/", 1)[1]
        code, _, r = self.api("POST", path, {})
        self.assertEqual(code, 200)
        return r.getheader("Set-Cookie").split(";")[0], path

    def shop(self, slug, **kw):
        ck, _ = self.login()
        code, out, _ = self.api("POST", "/api/studio/shop", {"name": "샵 " + slug, "slug": slug, "phone": "010-0000-0000", "consent": True, **kw}, ck)
        self.assertEqual(code, 200, out)
        return ck

    def design(self, ck, publish=True):
        img, pts = lash_photo()
        code, d, _ = self.api("POST", "/api/studio/designs", {"image": img, "name": "디자인", "rights": True}, ck); self.assertEqual(code, 201, d)
        code, d, _ = self.api("POST", f"/api/studio/designs/{d['id']}/extract", {"points": pts, "direction": "up"}, ck)
        self.assertEqual((code, d["checks"]["errors"]), (200, []), d)
        if publish: self.assertEqual(self.api("PUT", f"/api/studio/designs/{d['id']}", {"published": True}, ck)[0], 200)
        return d

    def page_shop(self, path, **kw):
        code, html, _ = self.req("GET", path, **kw); self.assertEqual(code, 200, path)
        return json.loads(re.search(r"window\.LASH_SHOP=(.*?)</script>", html).group(1))

    def test_invite_once_and_preview_safe(self):
        ck, path = self.login()
        self.assertEqual(self.api("GET", "/api/studio/me", ck=ck)[0], 200)
        self.assertEqual(self.api("POST", path, {})[0], 410)
        _, text, _ = self.req("POST", "/api/admin/invites", {"note": "x"}, pw=PW, headers=X)
        p = "/invite/" + json.loads(text)["url"].rsplit("/", 1)[1]
        for _ in range(2): self.assertEqual(self.req("GET", p)[0], 200)      # 열어보기만 해서는 소모되지 않음
        self.assertEqual(self.api("POST", p, {})[0], 200)
        raw = open(os.path.join(self.tmp.name, "lash.db"), "rb").read()
        self.assertNotIn(p.rsplit("/", 1)[1].encode(), raw); self.assertNotIn(ck.split("=")[1].encode(), raw)

    def test_login_required_and_csrf(self):
        for m, p in (("GET", "me"), ("GET", "designs"), ("GET", "stats"), ("GET", "qr.svg"), ("POST", "designs"), ("PUT", "shop"), ("DELETE", "shop")):
            self.assertEqual(self.api(m, "/api/studio/" + p, {} if m != "GET" else None)[0], 401, p)
        ck = self.shop("alpha-lash")
        self.assertEqual(self.req("POST", "/api/studio/logout", {}, headers={"Cookie": ck})[0], 403)
        self.assertEqual(self.req("POST", "/api/studio/logout", {}, headers={"Cookie": ck, **X, "Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.req("GET", "/api/admin/shops")[0], 401); self.assertEqual(self.req("POST", "/api/admin/invites", {}, headers=X)[0], 401)
        self.assertEqual(self.api("POST", "/api/studio/logout", {}, ck)[0], 200); self.assertEqual(self.api("GET", "/api/studio/me", ck=ck)[0], 401)

    def test_slug_rules(self):
        a = self.shop("Alpha Lash"); ck, _ = self.login()
        for v, why in (("alpha-lash", "taken"), ("ALPHA_LASH", "taken"), ("admin", "reserved"), ("Studio", "reserved"), ("ab", "format"), ("한글샵", "format"), ("a/b/c", "format"), ("x" * 31, "format")):
            _, r, _ = self.api("GET", "/api/studio/slug?v=" + server.urllib.parse.quote(v), ck=ck); self.assertEqual(r["reason"], why, v)
        _, r, _ = self.api("GET", "/api/studio/slug?v=alpha-lash", ck=ck); self.assertEqual(len(r["ideas"]), 3)
        code, r, _ = self.api("POST", "/api/studio/shop", {"name": "b", "slug": "alpha-lash", "phone": "01000000000", "consent": True}, ck)
        self.assertEqual((code, r["error"]), (409, "slug_taken"))
        # 주소를 바꾸면 예전 주소는 새 주소로, 다른 샵이 가져갈 수는 없음
        base = {"name": "a", "phone": "01000000000"}
        self.assertEqual(self.api("PUT", "/api/studio/shop", {**base, "slug": "alpha-new"}, a)[0], 200)
        code, _, r = self.req("GET", "/alpha-lash?from=ig"); self.assertEqual((code, r.getheader("Location")), (302, "/alpha-new?from=ig"))
        _, r, _ = self.api("GET", "/api/studio/slug?v=alpha-lash", ck=ck); self.assertEqual(r["reason"], "taken")
        self.assertEqual(self.api("PUT", "/api/studio/shop", {**base, "slug": "alpha-lash"}, a)[0], 200)
        self.assertEqual(self.req("GET", "/alpha-lash")[0], 200); self.assertEqual(self.req("GET", "/alpha-new")[0], 302)

    def test_slug_race(self):
        cks = [self.login()[0] for _ in range(5)]; codes = []
        def go(ck): codes.append(self.api("POST", "/api/studio/shop", {"name": "r", "slug": "same-name", "phone": "01000000000", "consent": True}, ck)[0])
        ts = [threading.Thread(target=go, args=(c,)) for c in cks]; [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(sorted(codes), [200, 409, 409, 409, 409])

    def test_shop_fields(self):
        ck, _ = self.login(); ok = {"name": "n", "slug": "field-shop", "phone": "010-1111-2222", "consent": True}
        for bad in ({"consent": False}, {"name": ""}, {"phone": "abc"}, {"booking_url": "javascript:alert(1)//a.b"}, {"booking_url": "https://u:p@a.b"}, {"instagram": "a b"}):
            self.assertEqual(self.api("POST", "/api/studio/shop", {**ok, **bad}, ck)[0], 400, bad)
        _, s, _ = self.api("POST", "/api/studio/shop", {**ok, "name": "</script><b>x", "booking_url": "booking.naver.com/x", "instagram": "https://www.instagram.com/my.lash/?hl=ko"}, ck)
        self.assertEqual((s["booking_url"], s["instagram"]), ("https://booking.naver.com/x", "my.lash"))
        html = self.req("GET", "/field-shop")[1]; self.assertNotIn("</script><b>x", html)
        self.assertNotIn("010-1111-2222", html)                              # 연락처는 고객 화면에 내보내지 않음

    def test_shops_are_isolated(self):
        a, b = self.shop("shop-aaa"), self.shop("shop-bbb"); da, db = self.design(a), self.design(b)
        self.assertEqual([d["id"] for d in self.page_shop("/shop-aaa")["designs"]], [da["id"]])
        self.assertEqual([d["id"] for d in self.page_shop("/shop-bbb")["designs"]], [db["id"]])
        for m, p, body in (("PUT", "", {"published": False}), ("DELETE", "", {}), ("POST", "/extract", {"points": []}), ("POST", "/detect", {})):
            self.assertEqual(self.api(m, f"/api/studio/designs/{da['id']}{p}", body, b)[0], 404, (m, p))
        self.api("PUT", f"/api/studio/designs/{da['id']}", {"published": False}, a)
        self.assertEqual(self.page_shop("/shop-aaa")["designs"], [])
        self.assertEqual(self.page_shop("/shop-aaa?preview=1")["preview"], False)
        self.assertEqual(self.page_shop("/shop-aaa?preview=1", headers={"Cookie": b})["designs"], [])
        self.assertEqual(len(self.page_shop("/shop-aaa?preview=1", headers={"Cookie": a})["designs"]), 1)

    def test_unknown_shop(self):
        code, html, _ = self.req("GET", "/no-such-shop"); self.assertEqual(code, 404); self.assertIn("샵을 찾을 수 없어요", html)
        self.assertEqual(self.req("GET", "/?shop=no-such-shop")[0], 404)
        self.shop("real-shop"); _, _, r = self.req("GET", "/Real-Shop"); self.assertEqual(r.getheader("Location"), "/real-shop")
        self.assertEqual(self.req("GET", "/?shop=real-shop&from=a")[2].getheader("Location"), "/real-shop?from=a")

    def test_photo_rules(self):
        ck = self.shop("photo-shop"); img, pts = lash_photo(); P = "/api/studio/designs"
        small = lash_photo(400, 300)[0]
        for body, err in (({"image": img}, "rights"), ({"image": small, "rights": True}, "photo_small"), ({"image": "data:image/svg+xml;base64,AAAA", "rights": True}, "photo_type"), ({"image": "data:image/jpeg;base64,AAAA", "rights": True}, "photo_type")):
            code, r, _ = self.api("POST", P, body, ck); self.assertEqual((code, r["error"]), (400, err))
        _, d, _ = self.api("POST", P, {"image": lash_photo(lashes=False)[0], "rights": True}, ck); one = f"{P}/{d['id']}"
        self.assertEqual(self.api("PUT", one, {"published": True}, ck)[0], 409)          # 추출 전에는 공개 불가
        self.assertEqual(self.api("POST", one + "/extract", {"points": pts[:4]}, ck)[1]["error"], "points")
        self.assertEqual(self.api("POST", one + "/extract", {"points": [pts[i] for i in (0, 3, 2, 1, 4)]}, ck)[1]["error"], "points_order")
        _, r, _ = self.api("POST", one + "/extract", {"points": pts, "direction": "up"}, ck); self.assertIn("no_lashes", r["checks"]["errors"])
        self.assertEqual(self.api("PUT", one, {"published": True}, ck)[0], 409)
        self.assertEqual(self.api("POST", one + "/detect", {}, ck)[1]["error"], "ai_off")
        media = os.path.join(self.tmp.name, "media"); self.assertEqual(len(os.listdir(media)), 2)
        self.assertEqual(self.api("DELETE", one, {}, ck)[0], 200); self.assertEqual(os.listdir(media), [])

    def test_any_orientation_gives_same_lashes(self):
        img, pts = lash_photo(); im = Image.open(io.BytesIO(base64.b64decode(img.split(",")[1]))); W, H = im.size
        base = shop.extract(im, pts, "up")[1]["measure"]["active"]
        flip = shop.extract(im.transpose(Image.FLIP_TOP_BOTTOM), [(x, H - y) for x, y in pts], "down")[1]
        mirror = shop.extract(im.transpose(Image.FLIP_LEFT_RIGHT), [(W - x, y) for x, y in pts], "up")[1]
        for r in (flip, mirror): self.assertEqual(r["errors"], []); self.assertAlmostEqual(r["measure"]["active"], base, delta=base * .1)

    def test_auto_points(self):
        """점을 맞추지 않아도 사진만으로 뿌리 라인을 찾아 추출한다."""
        ck = self.shop("auto-shop"); img, pts = lash_photo(uneven=True)
        up = lambda i: self.api("POST", "/api/studio/designs", {"image": i, "name": "a", "rights": True}, ck)[1]
        d = up(img); st, r = self.api("POST", f"/api/studio/designs/{d['id']}/auto", {"eyes": None, "score": 9}, ck)[:2]
        self.assertEqual(st, 200, r); self.assertEqual(r["checks"]["errors"], []); self.assertEqual(r["direction"], "up")
        near = lambda q: min(math.dist(q, (pts[0][0] + (pts[4][0] - pts[0][0]) * k / 200, 900 * (.62 - .10 * math.sin(math.pi * k / 200)))) for k in range(201))
        for q in r["points"]: self.assertLess(near(q), 25)
        blank = up(lash_photo(lashes=False)[0]); self.assertEqual(self.api("POST", f"/api/studio/designs/{blank['id']}/auto", {}, ck)[0:2], (422, {"error": "no_eye"}))
        for bad in ({"eyes": [1, 2], "score": 0}, {"eyes": [{"up": [[0, 0]] * 9, "lo": [[0, 0]] * 9}] * 2, "score": 0}, {"eyes": "x", "score": "y"}, {"eyes": None, "score": None}):
            self.assertIn(self.api("POST", f"/api/studio/designs/{blank['id']}/auto", bad, ck)[0], (422,), bad)
        self.assertEqual(self.api("POST", f"/api/studio/designs/{d['id']}/auto", {}, self.shop("auto-other"))[0], 404)

    def test_open_eye_curve_and_corner(self):
        """브라우저가 보낸 두 눈꺼풀 선의 포락선을 쓰고, 바깥 속눈썹이 많은 쪽을 눈꼬리로 고른다."""
        W, H = 1200, 900; root = lambda t: (300 + 600 * t, 520 - 120 * math.sin(math.pi * t)); im = Image.new("RGB", (W, H), (222, 180, 158)); d = ImageDraw.Draw(im)
        for i in range(60): t = i / 59; x, y = root(t); d.line([(x, y), (x + 20 + 170 * t, y - 110 - 40 * t)], fill=(20, 14, 14), width=4)
        lo = [(300 + 600 * j / 8, 520 + 60 * math.sin(math.pi * j / 8)) for j in range(9)]; up = [root(j / 8) for j in range(9)]
        eyes = [{"up": up, "lo": lo}, {"up": up[::-1], "lo": lo[::-1]}]
        for img, m in ((im, lambda p: p), (im.transpose(Image.FLIP_LEFT_RIGHT), lambda p: (W - p[0], p[1])), (im.rotate(180), lambda p: (W - p[0], H - p[1]))):
            e = [{k: [m(p) for p in x[k]] for k in x} for x in eyes]; pts, way = shop.autopoints.find(img, e, .2)
            self.assertLess(math.dist(pts[0], m(root(0))), 25); self.assertLess(math.dist(pts[4], m(root(1))), 25)
            self.assertEqual(way, "down" if m((0, 1))[1] > 400 else "up")

    def test_eyebrow_removed(self):
        a = np.zeros((481, 1000, 4), np.uint8); a[330:430, 200:800:12, 3] = 255; a[240:430, 500:504, 3] = 255; a[20:120, 200:800:9, 3] = 255; a[20:120, 200:800, 3] |= 120
        b = io.BytesIO(); Image.fromarray(a).save(b, "PNG"); o = np.array(Image.open(io.BytesIO(shop.only_lashes(b.getvalue(), 468, 625))))[..., 3]
        self.assertEqual(o[:200].max(), 0); self.assertGreater(o[250, 500:504].max(), 0); self.assertGreater(o[380].max(), 0)

    def test_stats(self):
        a, b = self.shop("stat-aaa"), self.shop("stat-bbb"); d = self.design(a)
        ev = lambda e, sid, **k: self.req("POST", "/api/events", {"event": e, "sid": sid, "shop": "stat-aaa", **k})
        for sid in ("s1", "s1", "s2"): ev("page_open", sid)
        ev("live_design", "s1", style="d" + d["id"]); ev("booking_click", "s1", style="d" + d["id"]); ev("live_design", "s2", style="dffffffffffffffff"); ev("page_open", "s3", shop="nope")
        s = self.api("GET", "/api/studio/stats?days=7", ck=a)[1]
        self.assertEqual(s["total"], {"visit": 2, "tryon": 1, "more": 0, "booking": 1}); self.assertEqual(s["designs"][0]["booking"], 1); self.assertEqual(len(s["daily"]), 7)
        self.assertEqual(self.api("GET", "/api/studio/stats", ck=b)[1]["total"]["visit"], 0)
        g = s["guests"]; self.assertEqual([(x["stage"], x["design"]) for x in g], [("booking", d["name"])]); self.assertNotIn("s1", json.dumps(g))   # 가장 멀리 간 행동 하나, 원래 식별자는 숨김
        self.assertEqual(self.api("GET", "/api/studio/stats", ck=b)[1]["guests"], [])
        d2 = self.design(a)                                                   # 디자인을 2개 이상 체험한 고객
        for x in (d, d2, d2): ev("live_design", "s4", style="d" + x["id"])
        ev("live_design", "s5", style="d" + d["id"]); ev("result_save", "s5", style="d" + d["id"])
        s = self.api("GET", "/api/studio/stats?days=7", ck=a)[1]
        self.assertEqual((s["total"]["tryon"], s["total"]["more"]), (3, 1)); self.assertEqual(sorted(x["stage"] for x in s["guests"]), ["booking", "more", "tryon"])

    def test_studio_uses_original_dashboard_style(self):
        html = self.req("GET", "/studio")[1]; html = html.decode() if isinstance(html, bytes) else html
        css = open(os.path.join(os.path.dirname(shop.__file__), "..", "..", "business-app", "modern.css"), encoding="utf-8").read()
        self.assertIn(css, html); self.assertNotIn("__MODERN__", html)

    def test_delete_shop_removes_everything(self):
        ck = self.shop("gone-shop"); d = self.design(ck); self.req("POST", "/api/events", {"event": "page_open", "sid": "s", "shop": "gone-shop"})
        self.assertEqual(self.api("DELETE", "/api/studio/shop", {"confirm": "x"}, ck)[0], 400)
        self.assertEqual(self.api("DELETE", "/api/studio/shop", {"confirm": "gone-shop"}, ck)[0], 200)
        self.assertEqual(self.req("GET", "/gone-shop")[0], 404); self.assertEqual(self.req("GET", d["image_url"])[0], 404)
        con = sqlite3.connect(os.path.join(self.tmp.name, "lash.db"))
        for t in ("users", "sessions", "shops", "designs", "stats"): self.assertEqual(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0], 0, t)
        con.close()

    def test_private_files(self):
        self.design(self.shop("priv-shop"))
        for p in ("/lash.db", "/uploads/../lash.db", "/uploads/%2e%2e/lash.db", "/uploads/", "/shop.py", "/studio.html", "/media/"): self.assertEqual(self.req("GET", p)[0], 404, p)

    def test_google_login(self):
        env = {"GOOGLE_CLIENT_ID": "cid", "GOOGLE_CLIENT_SECRET": "sec"}
        self.assertEqual(self.req("GET", "/auth/google")[0], 404)
        with mock.patch.dict(os.environ, env):
            def flow(ck="", **over):
                _, _, r = self.req("GET", "/auth/google"); c = r.getheader("Set-Cookie").split(";")[0]
                q = server.urllib.parse.parse_qs(r.getheader("Location").split("?")[1])
                claims = {"aud": "cid", "iss": "https://accounts.google.com", "exp": shop.now() + 60, "nonce": q["nonce"][0], "email_verified": True, "email": "o@example.com", "sub": "42", **over}
                tok = "h." + base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=") + ".s"
                with mock.patch.object(shop.requests, "post") as p:
                    p.return_value.json.return_value = {"id_token": tok}
                    r = self.req("GET", "/auth/google/callback?code=c&state=" + over.get("state", q["state"][0]), headers={"Cookie": c + ("; " + ck if ck else "")})[2]
                return r.getheader("Location"), next((v.split(";")[0] for k, v in r.getheaders() if k == "Set-Cookie" and v.startswith("lp_session")), None)
            for bad in ({"aud": "other"}, {"nonce": "z"}, {"exp": 1}, {"email_verified": False}, {"iss": "https://evil"}, {"state": "zz"}):
                self.assertEqual(flow(**bad), ("/studio?login=failed", None), bad)
            inv = self.shop("goog-shop"); to, ck = flow(inv); self.assertEqual(to, "/studio")
            self.assertEqual(self.api("GET", "/api/studio/me", ck=ck)[1]["shop"]["slug"], "goog-shop")   # 초대 계정에 구글 연결
            self.assertEqual(self.api("GET", "/api/studio/me", ck=flow()[1])[1]["shop"]["slug"], "goog-shop")


del Base
if __name__ == "__main__":
    unittest.main()
