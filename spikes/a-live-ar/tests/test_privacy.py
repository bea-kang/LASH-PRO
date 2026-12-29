"""신청자 정보 보호 테스트. 실행: python -m unittest discover -s spikes/a-live-ar/tests"""
import base64, http.client, json, os, re, stat, sys, tempfile, threading, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import server

PW = "test-password-1234"


class PrivacyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        server.DATA_DIR = self.tmp.name; server.ADMIN_PASSWORD = PW; server.AUTH_FAIL_DELAY = 0
        class Quiet(server.Handler):
            def log_message(self, *a): pass
        self.srv = server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close); self.addCleanup(self.srv.shutdown)

    def req(self, method, path, body=None, pw=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=20)
        h = dict(headers or {})
        if pw is not None: h["Authorization"] = "Basic " + base64.b64encode(("me:" + pw).encode()).decode()
        c.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode(), h)
        r = c.getresponse(); data = r.read(); c.close()
        return r.status, data.decode("utf-8", "replace"), r

    def lead(self, **kw):
        return self.req("POST", "/api/events", {"event": "main_lead", "page": "main", "sid": "s1", "consent": True, **kw})[0]

    def test_contact_split_from_events(self):
        self.assertEqual(self.lead(phone="010-0000-1111", email="owner@example.com"), 200)
        events = open(os.path.join(self.tmp.name, "events.jsonl")).read()
        for leaked in ("owner@example.com", "010-0000-1111", "_ip", "127.0.0.1"): self.assertNotIn(leaked, events)
        p = os.path.join(self.tmp.name, "leads.jsonl")
        self.assertIn("owner@example.com", open(p).read())
        self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)

    def test_admin_needs_password(self):
        self.lead(email="owner@example.com")
        for path in ("/admin", "/admin/", "/admin?x=1", "/admin/leads.csv", "/analytics", "/analytics?x=1"):
            for pw in (None, "", "wrong-password-99"):
                code, body, _ = self.req("GET", path, pw=pw)
                self.assertEqual(code, 401, path); self.assertNotIn("owner@", body)
            code, _, r = self.req("GET", path, pw=PW)
            self.assertEqual(code, 200, path); self.assertEqual(r.getheader("Cache-Control"), "no-store")
            self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))
        self.assertIn("owner@example.com", self.req("GET", "/admin", pw=PW)[1])
        self.assertIn("owner@example.com", self.req("GET", "/admin/leads.csv", pw=PW)[1])

    def test_locked_without_strong_password_when_deployed(self):
        for pw in ("", "short"):
            server.ADMIN_PASSWORD = pw
            self.assertEqual(self.req("GET", "/admin", pw=pw, headers={"Fly-Client-IP": "1.2.3.4"})[0], 503)

    def test_private_files_not_served(self):
        for path in ("/runs/events.jsonl", "/runs/leads.jsonl", "/runs/", "/data/designs.json", "/server.py", "/lashcomp.py", "/.env", "/.cert/key.pem",
                     "/presets/", "/uploads/", "/./runs/events.jsonl", "//server.py", "/presets/../server.py", "/presets/%2e%2e/server.py", "/%2e/server.py", "/presets/..%2fserver.py", "/server.py?x=.png", "/tests/test_privacy.py"):
            for m in ("GET", "HEAD"): self.assertEqual(self.req(m, path)[0], 404, (m, path))

    def test_public_pages_still_work(self):
        for path in ("/", "/live.js", "/design.css", "/presets/catalog.json", "/studio", "/main?v=a", "/main?v=b", "/business", "/waitlist", "/privacy", "/privacy?lang=en"):
            self.assertEqual(self.req("GET", path)[0], 200, path)

    def test_writes_need_password(self):
        for m, path in (("POST", "/api/tryon"), ("POST", "/api/feedback"), ("POST", "/api/lashmap"), ("POST", "/api/eyepoints"), ("POST", "/api/lashsprite"), ("GET", "/api/admin/shops")):
            self.assertEqual(self.req(m, path, {})[0], 401, (m, path))

    def test_contact_needs_consent_and_valid_format(self):
        for bad in ({"consent": False}, {"consent": None}, {"consent": "true"}, {"email": "nope"}, {"phone": "123"}):
            self.assertEqual(self.lead(**{"email": "owner@example.com", **bad}), 400, bad)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "leads.jsonl")))
        self.assertEqual(self.lead(consent=None, method="insta"), 200)   # 연락처 없는 이벤트는 동의가 필요 없다
        self.lead(email="owner@example.com")
        self.assertIn(server.PRIVACY_VERSION, self.req("GET", "/admin/leads.csv", pw=PW)[1])

    def test_language_order(self):
        def lang(path, **h):
            return re.search(r'<html lang="([\w-]+)"', self.req("GET", path, headers={k.replace("_", "-"): v for k, v in h.items()})[1]).group(1)
        for path in ("/", "/main", "/business", "/waitlist", "/privacy"):
            self.assertEqual(lang(path), "ko", path)
            self.assertEqual(lang(path, Accept_Language="ko-KR,ko;q=0.9,en;q=0.8"), "ko", path)
            self.assertEqual(lang(path, Accept_Language="en-CA,en;q=0.9,ko;q=0.5"), "en", path)
            self.assertEqual(lang(path, Accept_Language="fr"), "en", path)
            self.assertEqual(lang(path, Accept_Language="ja,en;q=0.8"), "ja", path)
            self.assertEqual(lang(path, Accept_Language="zh-TW,zh;q=0.9,en;q=0.8"), "zh-TW", path)
            self.assertEqual(lang(path, Accept_Language="ko", Cookie="lp_lang=zh-TW"), "zh-TW", path)
            self.assertEqual(lang(path + "?lang=xx", Accept_Language="ja"), "ja", path)
            self.assertEqual(lang(path, Accept_Language="en-US", Cookie="lp_lang=ko"), "ko", path)
            self.assertEqual(lang(path + "?lang=en", Accept_Language="ko", Cookie="lp_lang=ko"), "en", path)
        self.assertIn("lp_lang=en", self.req("GET", "/main?lang=en")[2].getheader("Set-Cookie"))

    def test_source_saved_and_cleaned(self):
        self.lead(email="ad@example.com", src={"utm_source": "instagram", "utm_campaign": "launch", "utm_content": "video1", "evil": "x", "ref": "<b>"})
        row = json.loads(open(os.path.join(self.tmp.name, "leads.jsonl")).read())
        self.assertEqual(row["src"], {"utm_source": "instagram", "utm_campaign": "launch", "utm_content": "video1", "ref": "b"})
        for path in ("/admin", "/analytics", "/admin/leads.csv"):
            self.assertIn("instagram / launch / video1", self.req("GET", path, pw=PW)[1])

    def test_from_cannot_inject_script(self):
        body = self.req("GET", "/waitlist?from=%22%3C/script%3E%3Cscript%3Ealert(1)%3C/script%3E")[1]
        self.assertNotIn("alert(1)", body)

    def test_old_leads_deleted(self):
        self.lead(email="new@example.com")
        p = os.path.join(self.tmp.name, "leads.jsonl")
        with open(p, "a") as f: f.write('{"ts": "2020-01-01T00:00:00Z", "email": "old@example.com"}\n')
        body = self.req("GET", "/admin", pw=PW)[1]
        self.assertIn("new@example.com", body); self.assertNotIn("old@example.com", body)
        with open(p) as f: self.assertNotIn("old@example.com", f.read())
        self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)

    def test_bad_input(self):
        self.assertEqual(self.req("POST", "/api/events", b"[1]")[0], 400)
        self.assertEqual(self.req("POST", "/api/events", b"nope")[0], 400)
        self.assertEqual(self.req("POST", "/api/events", b"x" * 20000)[0], 413)
        self.assertEqual(self.lead(email="<script>alert(1)</script>@x.co", phone="=1+1 000 0000"), 200)
        self.assertNotIn("<script>alert", self.req("GET", "/admin", pw=PW)[1])
        self.assertIn("'=1+1", self.req("GET", "/admin/leads.csv", pw=PW)[1])


if __name__ == "__main__":
    unittest.main()
