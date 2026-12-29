"""추가 언어(일본어, 대만어) 문구가 빠지거나 한국어가 섞이지 않는지 확인."""
import os, re, sys, unittest

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i18n
from test_privacy import PrivacyTest as _Base

EXTRA = [k for k in i18n.LANGS if k not in ("ko", "en")]
KEY = re.compile(r"(?:^|[,{\s])(\w+):\s*(?=['\"\[])")
read = lambda *p: open(os.path.join(HERE, *p), encoding="utf-8").read()


def strings(v):
    if isinstance(v, str): yield v
    elif isinstance(v, dict):
        for x in v.values(): yield from strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v: yield from strings(x)


def keys(block):
    return set(KEY.findall(re.sub(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"", "''", block)))


class I18nTest(unittest.TestCase):
    def test_same_keys_as_source(self):
        studio = read("studio.html"); app = read("index.html"); live = read("live.js"); srv = read("server.py")
        en = studio[studio.index("\nen:{"):studio.index("let lang=BOOT.lang")]
        want = {
            "STUDIO": keys(en) - {"en"},
            "APP": keys(app[app.index("},en:{"):app.index("copy.ko.heroSub=")]) - {"en"} | {"liveNow", "liveHint"},
            "LIVE": keys(live[live.index("  en: {"):live.index("\n};", live.index("  en: {"))]) - {"en"},
            "GATE": keys(srv[srv.index("  en:{h:"):srv.index("var consentText")]) - {"en"},
        }
        biz = read("..", "..", "business-app", "index.html"); canada = read("..", "..", "business-app", "canada.js")
        want["BUSINESS"] = keys(biz[biz.index("},en:{"):biz.index("const titles=")]) - {"en"} | keys(canada[canada.index("Object.assign(text.en, {"):canada.index("const main")]) | {"barsLabel"}
        m = srv[srv.index('"title": "Boost bookings'):srv.index("**i18n.MAIN")]; want["MAIN"] = set(re.findall(r'^\s*"(\w+)":', m, re.M))
        for name, k in want.items():
            self.assertGreater(len(k), 10, name)
            for lang in EXTRA:
                self.assertEqual(set(getattr(i18n, name)[lang]), k, (name, lang))
        for lang in EXTRA:
            for page in i18n.WAITLIST.values(): self.assertEqual(set(page[lang]), set(page[EXTRA[0]]))
            for d in (i18n.CONSENT, i18n.PRIVACY, i18n.PAGE): self.assertIn(lang, d)
            self.assertEqual(len(i18n.PRIVACY[lang][1]), 9)

    def test_clean_text(self):
        for name in ("APP", "LIVE", "STUDIO", "MAIN", "BUSINESS", "GATE", "CONSENT", "PRIVACY", "PAGE"):
            for lang in EXTRA:
                for s in strings(getattr(i18n, name)[lang]):
                    self.assertTrue(s.strip(), (name, lang)); self.assertNotRegex(s, r"[가-힣]|—", (name, lang))


class PagesTest(_Base):
    def test_no_korean_left(self):
        for lang in EXTRA:
            for path in ("/main?v=a", "/main?v=b", "/waitlist", "/privacy", "/no-such-shop-x"):
                html = self.req("GET", path + ("&" if "?" in path else "?") + "lang=" + lang)[1]
                self.assertIn(f'<html lang="{lang}"', html, path)
                self.assertNotRegex(re.sub(r"<(script|style)\b.*?</\1>|<!--.*?-->", "", html, flags=re.S), r"[가-힣]", (path, lang))
            for path in ("/", "/business", "/main"):
                self.assertIn(f"let lang='{lang}'", self.req("GET", f"{path}?lang={lang}")[1], path)


for n in [n for n in dir(_Base) if n.startswith("test_")]: setattr(PagesTest, n, None)   # 물려받은 테스트는 다시 돌리지 않음
del _Base
if __name__ == "__main__": unittest.main()
