"""spike dev server: static files + /api/lashmap (사진 -> 래시 맵 JSON) + /api/tryon (사진 그대로 합성).

Run:  python3 server.py  (port 8787)
Keys: 같은 폴더의 .env (gitignore됨). OPENAI_API_KEY 하나로 다 됨. GEMINI_API_KEY 는 비교용 선택.
"""
import base64
import hmac
import html as html_lib
import io
import json
import os
import posixpath
import re
import ssl
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import urllib.error
import urllib.parse
import urllib.request

import requests
import lashcomp
from PIL import Image

sys.path.insert(0, os.path.join(HERE, "..", "eval")) if False else None

HERE = os.path.dirname(os.path.abspath(__file__))
OPENAI_VISION_MODEL = os.environ.get("OPENAI_VISION_MODEL", "gpt-4.1")          # 1차: 래시 맵 + 대략 위치 (빠름)
# 2026-09-29: 번역·눈 점·채점(이미지→JSON) 호출을 Claude로. OpenAI 크레딧 소진 → Anthropic 크레딧 사용. VISION_PROVIDER=openai 로 되돌릴 수 있음
ANTHROPIC_VISION_MODEL = os.environ.get("ANTHROPIC_VISION_MODEL", "claude-opus-5")
VISION_PROVIDER = os.environ.get("VISION_PROVIDER", "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "openai")
OPENAI_POINTS_MODEL = os.environ.get("OPENAI_POINTS_MODEL", "gpt-5.5")          # 2차: 정밀 점 (2026-09-22 비교: 4.1보다 확실히 정확, low effort 8초)
OPENAI_POINTS_EFFORT = os.environ.get("OPENAI_POINTS_EFFORT", "low")
GEMINI_IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
OPENAI_IMAGE_MODEL = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-1")


def load_dotenv():
    """spikes/a-live-ar/.env 의 KEY=VALUE 를 환경변수로 (이미 있으면 건드리지 않음)."""
    path = os.path.join(HERE, ".env")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()
# .env 를 읽은 뒤에 제공자 결정 (위의 기본값 계산 시점엔 키가 아직 안 실려 있음)
VISION_PROVIDER = os.environ.get("VISION_PROVIDER", "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "openai")
ANTHROPIC_VISION_MODEL = os.environ.get("ANTHROPIC_VISION_MODEL", "claude-opus-5")

# ---- Design storage (JSON file, persists across restarts) ----
DESIGNS_FILE = os.path.join(HERE, "data", "designs.json")

# ---- 개인정보 보관 (2026-12-29) ----
# 연락처는 leads.jsonl, 행동 기록은 events.jsonl 로 분리. 둘 다 웹으로 직접 못 받고 관리자 비밀번호가 있어야 본다.
# 배포 서버에서는 DATA_DIR 를 영구 볼륨(예: /data)으로 지정할 것. 아니면 재배포 때 사라진다.
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(HERE, "runs")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
ADMIN_MIN_LEN = 12
MAX_EVENT_BYTES = 16 * 1024
APP_ENV = os.environ.get("APP_ENV", "prod")          # dev 이면 테스트 표시, 검색 제외, Google Analytics 끔
SOURCE_KEYS = ("utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term", "from", "ref")


def clean_source(v):
    """유입 정보는 정해진 항목만, 안전한 글자만 남긴다."""
    v = v if isinstance(v, dict) else {}
    out = {k: re.sub(r"[^\w .:/+-]", "", str(v.get(k) or ""))[:80].strip() for k in SOURCE_KEYS}
    return {k: x for k, x in out.items() if x}


def source_label(src):
    src = src if isinstance(src, dict) else {}
    parts = [src.get("utm_source") or src.get("from") or src.get("ref") or "direct", src.get("utm_campaign"), src.get("utm_content")]
    return " / ".join(p for p in parts if p)


# 탭에 들어온 유입 경로를 기억해 모든 기록에 붙인다. 광고 링크 예: /main?v=a&utm_source=instagram&utm_campaign=launch&utm_content=video1
SOURCE_JS = """<script>
window._src=(function(){
  var q=new URLSearchParams(location.search),o={};
  ['utm_source','utm_medium','utm_campaign','utm_content','utm_term','from'].forEach(function(n){var v=q.get(n);if(v)o[n]=v.slice(0,80)});
  // 새 광고 링크가 아니면 이 탭에서 처음 들어온 경로를 유지
  try{var s=sessionStorage.getItem('lp_src');if(s&&!Object.keys(o).length)return JSON.parse(s)}catch(e){}
  try{var h=document.referrer&&new URL(document.referrer).hostname;if(h&&h!==location.hostname)o.ref=h}catch(e){}
  try{if(Object.keys(o).length)sessionStorage.setItem('lp_src',JSON.stringify(o))}catch(e){}
  return o})();
</script>"""
DEV_BANNER = '<div style="position:fixed;left:8px;bottom:8px;z-index:9999;background:#b3261e;color:#fff;font:700 11px sans-serif;padding:4px 8px;pointer-events:none">TEST</div>'
AUTH_FAIL_DELAY = 1.0   # 무차별 대입 늦추기 (초)
PRIVACY_VERSION = "2026-12-29"   # /privacy 내용을 바꾸면 날짜도 바꿀 것 (신청마다 어떤 안내에 동의했는지 기록)
LEAD_KEEP_DAYS = 183     # 신청자 연락처 보관 기간. 지나면 자동 삭제
_data_lock = threading.Lock()
# 웹에 공개하는 정적 파일은 이 목록뿐 (소스, runs/, data/, .env 등은 전부 404)
PUBLIC_FILES = {"/", "/index.html", "/live.js", "/design.css", "/presets/catalog.json"}
PUBLIC_IMAGES = re.compile(r"^/(presets|presets/baked|uploads)/[A-Za-z0-9_-][A-Za-z0-9._-]*\.(png|jpe?g|webp)$")


CONSENT = {
    "ko": {"label": '(필수) 출시 안내를 받기 위한 <a href="/privacy?lang=ko" target="_blank" rel="noopener">개인정보 수집·이용</a>에 동의합니다. 6개월 보관 후 삭제돼요.',
           "err": "저장하지 못했어요. 입력한 내용을 확인하고 다시 시도해 주세요."},
    "en": {"label": '(Required) I agree to the <a href="/privacy?lang=en" target="_blank" rel="noopener">collection and use of my contact details</a> for launch updates. Deleted after 6 months.',
           "err": "We couldn't save this. Please check your details and try again."},
}
CONSENT_CSS = """
label.consent{display:flex;align-items:flex-start;gap:8px;margin:4px 0 14px;text-align:left;font-size:12px;line-height:1.55;color:#60645d;cursor:pointer}
label.consent input[type=checkbox]{flex:none;display:block;width:18px;height:18px;min-height:0;margin:1px 0 0;padding:0;accent-color:#356f00}
label.consent a{color:inherit;text-decoration:underline}
.lead-err{margin:0 0 10px;font-size:13px;line-height:1.5;color:#b3261e;text-align:left}.lead-err:empty{display:none}
form button[disabled]{opacity:.55;cursor:default}
"""
# 서버가 저장했다고 답할 때만 완료 화면을 보여준다. post(name,data) 는 각 페이지가 정의.
LEAD_JS = """
function sendLead(form,name,data,done,errText){
  var b=form.querySelector('button[type=submit]'),er=form.querySelector('.lead-err');
  if(b.disabled||!form.consent.checked)return;
  b.disabled=true;er.textContent='';data.consent=true;
  post(name,data).then(function(r){if(!r.ok)throw new Error(r.status);form.classList.add('hide');done.classList.add('show')})
    .catch(function(){er.textContent=errText}).then(function(){b.disabled=false});
}
"""


def append_private(name, row):
    os.makedirs(DATA_DIR, mode=0o700, exist_ok=True)
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    with _data_lock:
        fd = os.open(os.path.join(DATA_DIR, name), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as f:
            f.write(line)


def read_private(name):
    rows = []
    try:
        with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except FileNotFoundError:
        pass
    return rows


def purge_leads():
    """보관 기간이 지난 연락처를 지운다. 서버 시작, 새 신청, 목록 조회 때 실행."""
    path = os.path.join(DATA_DIR, "leads.jsonl")
    cutoff = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - LEAD_KEEP_DAYS * 86400))
    with _data_lock:
        try:
            with open(path, encoding="utf-8") as f:
                lines = f.readlines()
        except FileNotFoundError:
            return
        keep = []
        for line in lines:
            try:
                if str(json.loads(line).get("ts", "")) < cutoff:
                    continue
            except (json.JSONDecodeError, AttributeError):
                pass          # 읽을 수 없는 줄은 지우지 않고 남긴다
            keep.append(line)
        if len(keep) == len(lines):
            return
        fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(keep)
            f.flush(); os.fsync(f.fileno())
        os.replace(path + ".tmp", path)


def load_leads():
    """신청자 목록, 최신순. 분리 전 events.jsonl 에 섞여 있던 연락처도 함께 읽는다."""
    purge_leads()
    rows = read_private("leads.jsonl") + [e for e in read_private("events.jsonl") if e.get("phone") or e.get("email")]
    return sorted(rows, key=lambda r: str(r.get("ts", "")), reverse=True)


def load_designs():
    try:
        with open(DESIGNS_FILE) as f:
            designs = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    # Backfill shop_id for existing designs
    for d in designs:
        if "shop_id" not in d:
            d["shop_id"] = "default"
    return designs


def save_designs(designs):
    os.makedirs(os.path.dirname(DESIGNS_FILE), exist_ok=True)
    with open(DESIGNS_FILE, "w") as f:
        json.dump(designs, f, ensure_ascii=False, indent=1)


def design_out(d):
    """Internal design dict -> API response dict."""
    o = {k: d[k] for k in ("id", "name", "description", "lashmap", "created_at", "shop_id") if k in d}
    if d.get("image_file"):
        o["image_url"] = "/uploads/" + d["image_file"]
    if d.get("sprite"):
        s = d["sprite"]
        o["sprite"] = {k: s[k] for k in ("inner", "outer", "w", "up", "ref_lash") if k in s}
        if s.get("png_file"):
            o["sprite"]["png_url"] = "/uploads/" + s["png_file"]
    return o


LASHMAP_SCHEMA = {
    "type": "object",
    "properties": {
        "is_lash_photo": {"type": "boolean"},
        # 시판 속눈썹(스트립) 제품 사진: 흰/단색 배경에 띠 형태. 이 경우 눈 기준점 대신 띠 양 끝점을 씀
        "is_product_strip": {"type": "boolean"},
        # 제품 사진 안의 '착용 눈 실사' 영역 (있으면 그걸 레퍼런스로 씀, 2026-10-30). 이미지 폭·높이 대비 0~1
        "has_worn_eye_photo": {"type": "boolean"},
        "worn_x0": {"type": "number"}, "worn_y0": {"type": "number"}, "worn_x1": {"type": "number"}, "worn_y1": {"type": "number"},
        "strip_left_x": {"type": "number"}, "strip_left_y": {"type": "number"},
        "strip_right_x": {"type": "number"}, "strip_right_y": {"type": "number"},
        "strip_lashes_side": {"type": "string", "enum": ["up", "down", "left", "right"]},
        "curl": {"type": "string", "enum": ["J", "C", "D"]},
        # structured output은 minItems>1, minimum/maximum을 안 받음 → 5구간 개별 필드 + 서버에서 클램프
        "len_inner_mm": {"type": "integer"},
        "len_inner_mid_mm": {"type": "integer"},
        "len_center_mm": {"type": "integer"},
        "len_outer_mid_mm": {"type": "integer"},
        "len_outer_mm": {"type": "integer"},
        "volume": {"type": "string", "enum": ["natural", "volume", "mega"]},
        "style": {"type": "string", "enum": ["natural", "cat", "doll"]},
        "texture": {"type": "string", "enum": ["even", "wispy"]},
        "lower_lashes": {"type": "boolean"},
        "drama": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        # 레퍼런스 눈 기준점 (이미지 폭·높이 대비 0~1). 눈이 여러 개면 가장 크고 선명한 눈 하나
        "inner_corner_x": {"type": "number"}, "inner_corner_y": {"type": "number"},
        "outer_corner_x": {"type": "number"}, "outer_corner_y": {"type": "number"},
        "lash_root_center_x": {"type": "number"}, "lash_root_center_y": {"type": "number"},
        "confidence": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["has_worn_eye_photo", "worn_x0", "worn_y0", "worn_x1", "worn_y1", "is_lash_photo", "is_product_strip", "strip_left_x", "strip_left_y", "strip_right_x", "strip_right_y", "strip_lashes_side", "curl", "len_inner_mm", "len_inner_mid_mm", "len_center_mm", "len_outer_mid_mm", "len_outer_mm", "volume", "style", "texture", "lower_lashes", "drama", "inner_corner_x", "inner_corner_y", "outer_corner_x", "outer_corner_y", "lash_root_center_x", "lash_root_center_y", "confidence", "notes"],
    "additionalProperties": False,
}

PROMPT = """이 사진은 속눈썹 디자인 레퍼런스입니다. (a) 샵 시술 결과 사진이거나 (b) 시판 속눈썹(스트립/붙임 속눈썹) 제품 사진입니다. 이 디자인을 다른 사람 눈에 재현하기 위한 래시 맵(시술 사양)으로 번역하세요.

- is_product_strip: 눈이 아니라 제품 자체(띠에 붙은 속눈썹, 보통 흰/단색 배경, 케이스 위)가 찍힌 사진이면 true. 이 경우 strip_left/right는 띠(뿌리 밴드)의 양 끝점(이미지 폭·높이 대비 0~1), strip_lashes_side는 띠 기준으로 속눈썹 가닥이 뻗어 있는 방향. 제품이 여러 개면 가장 크고 선명한 것 하나. 눈 사진이면 false로 두고 strip 값은 0, side는 up.

- has_worn_eye_photo / worn_x0,y0,x1,y1: 제품 사진 안에 '실제 눈에 착용한 모습' 실사(눈·홍채·눈꺼풀이 보이는 사진)가 같이 들어 있으면 true 와 그 영역의 바운딩 박스(왼쪽 위 x0,y0 / 오른쪽 아래 x1,y1, 0~1). 케이스·클러스터 일러스트·핀셋 그림은 제외. 없으면 false 와 0.
- curl: J(거의 직선, 살짝 올라감) / C(표준 컬) / D(강한 컬, 눈꺼풀 쪽으로 많이 감김)
- len_inner_mm → len_inner_mid_mm → len_center_mm → len_outer_mid_mm → len_outer_mm: 눈앞(내안각)부터 눈꼬리(외안각)까지 5구간의 연장 길이(mm). 실제 샵 사양 범위(6~15mm)로. 사진의 자연 속눈썹 길이와 비교해 추정.
- volume: natural(1:1 클래식, 성근 느낌) / volume(2~4D, 촘촘) / mega(5D 이상, 매우 빽빽)
- style: natural(균일) / cat(눈꼬리로 갈수록 길어짐) / doll(중앙이 가장 김)
- texture: even(길이가 고르게 정렬된 클래식/볼륨) / wispy(몇 가닥씩 뾰족하게 모여 스파이크를 이루는 요정·위스피 스타일. 긴 스파이크와 짧은 베이스가 번갈아 보임)
- lower_lashes: 아래 속눈썹에도 연장/스파이크가 있으면 true.
- drama: 과감도 1(아주 자연스러움)~5(매우 과감, 길고 빽빽). 샵 레퍼런스는 대개 3~5. 실제보다 낮게 읽는 경향이 있으니 보이는 그대로.
- inner_corner / outer_corner / lash_root_center: 사진에서 가장 크고 선명한 눈 하나의 기준점. 이미지 폭·높이 대비 0~1 좌표. inner_corner는 코 쪽 눈구석(눈물점), outer_corner는 바깥 눈꼬리 끝, lash_root_center는 윗눈꺼풀 속눈썹 뿌리 라인의 한가운데(눈동자 위쪽 라인). 눈이 감겨 있어도 라인 기준으로.
- confidence: 0~1. 사진이 눈을 감고 있거나 접사라 열린 눈 상태를 추정해야 하면 낮게.
- notes: 한 줄. 특징(예: "눈꼬리 3구간만 길게, 컬러 브라운") 또는 추정 근거.
- 속눈썹 사진이 아니면 is_lash_photo=false 로 하고 나머지는 기본값(C, 8-9-10-10-9, natural, natural, even, 0).
"""


_anthropic = None


def anthropic_client():
    global _anthropic
    if _anthropic is None:
        import anthropic
        _anthropic = anthropic.Anthropic()          # ANTHROPIC_API_KEY (.env)
    return _anthropic


def img_block(b64: str, media_type: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}}


def claude_json(content: list, schema: dict, effort: str = "low", max_tokens: int = 8000) -> dict:
    """이미지+텍스트 → JSON(schema 보장). content: [{type:image...}, {type:text...}] 순서.
    claude-opus-5 + 적응형 사고(effort로 깊이 조절) + 서버측 refusal fallback(기본). 반환 dict 에 _usage 포함."""
    import anthropic
    client = anthropic_client()
    kw = dict(model=ANTHROPIC_VISION_MODEL, max_tokens=max_tokens,
              messages=[{"role": "user", "content": content}],
              output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    try:
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
    except (TypeError, anthropic.BadRequestError):
        resp = client.messages.create(**kw)          # fallback 파라미터를 못 받는 환경이면 없이
    if resp.stop_reason == "refusal":
        d = getattr(resp, "stop_details", None)
        raise RuntimeError("model refused: " + str(getattr(d, "explanation", "") or getattr(d, "category", "") or ""))
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Claude 응답이 max_tokens 에 잘렸어요")
    text = next((b.text for b in resp.content if b.type == "text"), None)
    if text is None:
        raise RuntimeError("Claude 응답에 텍스트가 없어요: " + str([b.type for b in resp.content]))
    data = json.loads(text)
    u = resp.usage
    data["_usage"] = {"in": getattr(u, "input_tokens", None), "out": getattr(u, "output_tokens", None), "model": getattr(resp, "model", None)}
    return data


def translate(image_b64: str, media_type: str) -> dict:
    if VISION_PROVIDER == "anthropic":
        data = claude_json([img_block(image_b64, media_type), {"type": "text", "text": PROMPT}], LASHMAP_SCHEMA, effort="low")
        data["zone_lengths_mm"] = [max(6, min(15, int(data.pop(k)))) for k in ("len_inner_mm", "len_inner_mid_mm", "len_center_mm", "len_outer_mid_mm", "len_outer_mm")]
        data["confidence"] = max(0.0, min(1.0, float(data["confidence"])))
        return data
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY가 없어요. spikes/a-live-ar/.env 에 OPENAI_API_KEY=sk-... 를 넣고 서버를 다시 띄우세요.")
    body = {
        "model": OPENAI_VISION_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_b64}", "detail": "high"}},
                {"type": "text", "text": PROMPT},
            ],
        }],
        "response_format": {"type": "json_schema", "json_schema": {"name": "lash_map", "strict": True, "schema": LASHMAP_SCHEMA}},
    }
    r = requests.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI {r.status_code}: {r.text[:600]}")
    msg = r.json()["choices"][0]["message"]
    if msg.get("refusal"):
        raise RuntimeError("model refused: " + msg["refusal"])
    data = json.loads(msg["content"])
    data["zone_lengths_mm"] = [
        max(6, min(15, int(data.pop(k))))
        for k in ("len_inner_mm", "len_inner_mid_mm", "len_center_mm", "len_outer_mid_mm", "len_outer_mm")
    ]
    data["confidence"] = max(0.0, min(1.0, float(data["confidence"])))
    u = r.json().get("usage", {})
    data["_usage"] = {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}
    return data


EYEPOINTS_SCHEMA = {
    "type": "object",
    "properties": {
        "inner_corner_x": {"type": "number"}, "inner_corner_y": {"type": "number"},
        "outer_corner_x": {"type": "number"}, "outer_corner_y": {"type": "number"},
        # 윗눈꺼풀 속눈썹 뿌리 라인: 눈앞→눈꼬리 등간격 5점
        "root_x0": {"type": "number"}, "root_y0": {"type": "number"},
        "root_x1": {"type": "number"}, "root_y1": {"type": "number"},
        "root_x2": {"type": "number"}, "root_y2": {"type": "number"},
        "root_x3": {"type": "number"}, "root_y3": {"type": "number"},
        "root_x4": {"type": "number"}, "root_y4": {"type": "number"},
        "confidence": {"type": "number"},
    },
    "required": ["inner_corner_x", "inner_corner_y", "outer_corner_x", "outer_corner_y",
                 "root_x0", "root_y0", "root_x1", "root_y1", "root_x2", "root_y2", "root_x3", "root_y3", "root_x4", "root_y4", "confidence"],
    "additionalProperties": False,
}

EYEPOINTS_PROMPT = """이 이미지는 한쪽 눈을 크게 자른 사진입니다. 이미지 폭·높이 대비 0~1 좌표로 다음을 정확히 찍으세요.
- inner_corner: 코 쪽 눈구석(눈물점). 눈 구멍(흰자/눈동자가 보이는 영역)의 안쪽 끝점.
- outer_corner: 바깥 눈꼬리. 눈 구멍의 바깥 끝점. 속눈썹 끝이 아니라 눈꺼풀이 만나는 지점.
- root_0..root_4: 윗눈꺼풀의 속눈썹이 피부에서 나오는 뿌리 라인을 눈앞(root_0)에서 눈꼬리(root_4)까지 등간격 5점. 이 라인은 눈 구멍의 위쪽 경계와 거의 같고, 속눈썹 가닥의 아래 끝입니다. 쌍꺼풀 선이나 눈썹이 아닙니다. 눈동자 바로 위를 지납니다.
- confidence: 0~1.
"""


EYEPOINTS_EXT_SCHEMA = json.loads(json.dumps(EYEPOINTS_SCHEMA))
for _j in range(5):
    EYEPOINTS_EXT_SCHEMA["properties"][f"lower_x{_j}"] = {"type": "number"}; EYEPOINTS_EXT_SCHEMA["properties"][f"lower_y{_j}"] = {"type": "number"}
    EYEPOINTS_EXT_SCHEMA["required"] += [f"lower_x{_j}", f"lower_y{_j}"]
EYEPOINTS_EXT_PROMPT = EYEPOINTS_PROMPT + "- lower_0..lower_4: 아랫눈꺼풀 라인(눈 구멍의 아래 경계, 아래 속눈썹 뿌리)을 눈앞(lower_0)에서 눈꼬리(lower_4)까지 등간격 5점.\n"


def eyepoints(image_b64: str, media_type: str, lower: bool = False) -> dict:
    if VISION_PROVIDER == "anthropic":
        return claude_json([img_block(image_b64, media_type), {"type": "text", "text": EYEPOINTS_EXT_PROMPT if lower else EYEPOINTS_PROMPT}],
                           EYEPOINTS_EXT_SCHEMA if lower else EYEPOINTS_SCHEMA, effort="medium")   # low 는 뿌리 라인을 쌍꺼풀에 찍음 (2026-09-29 비교), medium 이 gpt-5.5 와 거의 일치
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY가 없어요.")
    body = {
        "model": OPENAI_POINTS_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_b64}", "detail": "high"}},
            {"type": "text", "text": EYEPOINTS_EXT_PROMPT if lower else EYEPOINTS_PROMPT},
        ]}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "eye_points", "strict": True, "schema": EYEPOINTS_EXT_SCHEMA if lower else EYEPOINTS_SCHEMA}},
    }
    if OPENAI_POINTS_MODEL.startswith(("gpt-5", "o")):
        body["reasoning_effort"] = OPENAI_POINTS_EFFORT
    r = requests.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI {r.status_code}: {r.text[:600]}")
    msg = r.json()["choices"][0]["message"]
    if msg.get("refusal"):
        raise RuntimeError("model refused: " + msg["refusal"])
    return json.loads(msg["content"])


STYLE_LINE = {"natural": "even length across the lid", "cat": "cat-eye: longest toward the outer corner, sweeping outward", "doll": "doll-eye: longest at the center of the lid"}
TEX_LINE = {"even": "evenly aligned tips (classic/volume set)", "wispy": "wispy: distinct pointed clusters (spikes) with shorter lashes between them"}
CURL_LINE = {"J": "J curl (nearly straight, slight lift)", "C": "C curl, lifted upward", "D": "D curl, strongly curled up toward the lid"}


def build_prompt(m, geom, guided):
    """레퍼런스 충실도 프롬프트. 2026-09-22 비교: 추정 mm 사양은 결과를 얌전하게 만들어 뺌. 실측 기하(픽셀)만 숫자로 넣음."""
    m = m or {}; geom = geom or {}
    lines = []
    if guided:
        lines.append("Image 1 is a close-up photo of a person's eyes with a ROUGH OVERLAY of the eyelash extensions already drawn in place (dark strands on the upper lash line). Image 2 is the salon reference photo of the same lash design.")
        lines.append("Turn image 1 into a photorealistic photo of this person actually wearing these eyelash extensions. The overlay marks the correct placement, lengths and spike positions — keep them there; replace the flat drawn strands with realistic individual lashes matching image 2's texture, sheen and color.")
    else:
        lines.append("Image 1 is a close-up photo of a person's eyes. Image 2 is a salon reference photo of eyelash extensions.")
        lines.append("Put the EXACT lash design from image 2 onto the person in image 1.")
    drama = m.get("drama") or 3
    sparse = m.get("volume") == "natural" or m.get("texture") == "wispy"
    if sparse:
        lines.append("IMPORTANT: image 2 is a SPARSE, separated design — only a few distinct lashes/spikes with visible skin and gaps between them. Do NOT fill the lash line into a full, dense, uniform fan. Fewer lashes than you would normally draw. If in doubt, draw fewer.")
    if drama >= 4:
        lines.append("Match image 2's boldness (long, dramatic) at the same intensity relative to the eye. Do not shorten it.")
    else:
        lines.append("Match image 2's intensity exactly — neither bolder nor more natural than the reference.")
    lines.append("Copy these from image 2 precisely:")
    tip = geom.get("tipRatio")
    if tip:
        lines.append(f"- Length: the longest lashes reach about {int(round(tip * 100))}% of the eye's width above the lash line (measured on image 2). Keep that proportion on image 1's eyes.")
    spikes = geom.get("spikes")
    if m.get("texture") == "wispy":
        lines.append(f"- Spikes: {TEX_LINE['wispy']}" + (f", about {spikes} spikes per upper lid" if spikes else "") + ".")
    else:
        lines.append(f"- Tips: {TEX_LINE.get(m.get('texture'), 'as in image 2')}.")
    lines.append(f"- Shape: {STYLE_LINE.get(m.get('style'), 'as in image 2')}.")
    lines.append("- Density: exactly as dense as image 2 — no fuller." if sparse else "- Density: full and dark along the whole upper lash line, as dense as image 2.")
    if m.get("lower_lashes"):
        lines.append("- Lower lashes: image 2 also has short wispy spikes on the lower lash line — add them too.")
    lines.append(f"- Curl: {CURL_LINE.get(m.get('curl'), 'as in image 2')}. Color: black.")
    lines.append("Do not reinterpret the style. Keep everything else in image 1 exactly as it is: eye shape and size, eyelids, skin, iris, eyebrows, lighting, framing. No skin retouching, no eyeliner, no other makeup, no face changes.")
    lines.append("Return only the edited version of image 1, same size and framing.")
    return "\n".join(lines)


def spec_text(m: dict) -> str:
    """번역된 래시 맵을 프롬프트용 사양 문장으로. 해석 여지를 줄이는 용도."""
    if not m:
        return ""
    z = m.get("zone_lengths_mm") or []
    parts = [
        f"Measured spec of image 2 (follow it exactly): {CURL_DESC.get(m.get('curl'), m.get('curl'))}",
        f"lengths from inner corner to outer corner: {', '.join(str(x) for x in z)} mm" if len(z) == 5 else "",
        f"density: {VOL_DESC.get(m.get('volume'), m.get('volume'))}",
        f"shape: {STYLE_DESC.get(m.get('style'), m.get('style'))}",
        f"texture: {TEX_DESC.get(m.get('texture'), m.get('texture'))}",
        f"notes: {m['notes']}" if m.get("notes") else "",
    ]
    return "\n" + "; ".join(x for x in parts if x) + "."


def split_data_url(data_url: str):
    header, b64 = data_url.split(",", 1)
    return header[5:].split(";")[0], b64


def gemini_tryon(frame_b64, frame_mime, ref_b64, ref_mime, prompt):
    """Returns (mime_type, base64) of the edited image."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY가 없어요. spikes/a-live-ar/.env 에 GEMINI_API_KEY=... 를 넣고 서버를 다시 띄우세요. (Google AI Studio에서 발급)")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_IMAGE_MODEL}:generateContent"
    body = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": frame_mime, "data": frame_b64}},
                {"inlineData": {"mimeType": ref_mime, "data": ref_b64}},
            ],
        }],
        "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "3:2"}},  # 입력(1536x1024)과 같은 비율로 → 전/후 정렬
    }
    def _call(b):
        req = urllib.request.Request(url, data=json.dumps(b).encode(), method="POST", headers={"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    try:
        try:
            resp = _call(body)
        except urllib.error.HTTPError as e:
            if e.code == 400 and "imageConfig" in json.dumps(body):   # 모델이 imageConfig 를 안 받으면 빼고 재시도
                body["generationConfig"].pop("imageConfig", None); resp = _call(body)
            else:
                raise
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:600]
        raise RuntimeError(f"Gemini {e.code}: {detail}") from None
    # 응답에서 첫 이미지 파트 찾기 (inlineData / inline_data 둘 다 대응)
    for cand in resp.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            blob = part.get("inlineData") or part.get("inline_data")
            if blob and blob.get("data"):
                return blob.get("mimeType") or blob.get("mime_type") or "image/png", blob["data"]
    # 이미지가 없으면 텍스트라도 돌려줌 (거절 사유 등)
    texts = [p.get("text") for c in resp.get("candidates", []) for p in c.get("content", {}).get("parts", []) if p.get("text")]
    raise RuntimeError("이미지가 안 돌아왔어요: " + (" ".join(texts)[:300] or json.dumps(resp)[:300]))


def openai_tryon(frame_b64, frame_mime, ref_b64, ref_mime, prompt):
    """OpenAI Images edit: image[] 여러 장 + prompt. input_fidelity=high 로 얼굴 보존."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY가 없어요. spikes/a-live-ar/.env 에 OPENAI_API_KEY=sk-... 를 넣고 서버를 다시 띄우세요.")
    ext = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}
    files = [
        ("image[]", ("frame." + ext.get(frame_mime, "png"), base64.b64decode(frame_b64), frame_mime)),
        ("image[]", ("reference." + ext.get(ref_mime, "png"), base64.b64decode(ref_b64), ref_mime)),
    ]
    data = {
        "model": OPENAI_IMAGE_MODEL,
        "prompt": prompt + "\n(The first image is image 1, the second image is image 2.)",
        "size": "1536x1024",
        "quality": "high",
        "input_fidelity": "high",
        "n": "1",
    }
    r = requests.post("https://api.openai.com/v1/images/edits", headers={"Authorization": f"Bearer {key}"}, files=files, data=data, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI {r.status_code}: {r.text[:600]}")
    out = r.json()["data"][0]
    if out.get("b64_json"):
        return "image/png", out["b64_json"]
    if out.get("url"):
        img = requests.get(out["url"], timeout=60).content
        return "image/png", base64.b64encode(img).decode()
    raise RuntimeError("이미지가 안 돌아왔어요: " + json.dumps(out)[:300])


ENGINES = {"gemini": gemini_tryon, "openai": openai_tryon}


# ---- 눈 단위 합성 (2026-09-26): 배율 맞춘 눈 크롭 → 생성 → 속눈썹만 전이 (lashcomp.py) ----
def single_eye_prompt(prompt: str) -> str:
    """전체 프레임용 프롬프트를 한쪽 눈 크롭용으로. 배율이 같다는 것과 눈을 옮기지 말라는 것을 명시."""
    prompt = prompt.replace("Image 1 is a close-up photo of a person's eyes. Image 2 is a salon reference photo of eyelash extensions.",
                            "Image 1 is a close-up photo of ONE eye of a person. Image 2 is a salon reference photo of eyelash extensions on one eye, shown at the SAME SCALE as image 1 (both eyes are about the same width in the frame), so copy the lash lengths and thickness at the same pixel scale.")
    return prompt.replace("Return only the edited version of image 1, same size and framing.",
                          "The eye in image 1 must stay at exactly the same position, size and shape; only add the lashes. Return only the edited version of image 1, same size and framing.")


def _pts_to_eye(m: dict, W: int, H: int) -> dict:
    P = lambda kx, ky: (m[kx] * W, m[ky] * H)
    e = {"inner": P("inner_corner_x", "inner_corner_y"), "outer": P("outer_corner_x", "outer_corner_y"), "root": [P(f"root_x{j}", f"root_y{j}") for j in range(5)]}
    if "lower_x0" in m: e["lower"] = [P(f"lower_x{j}", f"lower_y{j}") for j in range(5)]
    return e


def tryon_eyes(frame_b64, ref_b64, ref_mime, eyes, ref_eye, engine, prompt, lower, both=False):
    """eyes: {side: {inner:[x,y], outer:[x,y], root:[[x,y]*n], lower:[[x,y]*n]}} (프레임 픽셀). ref_eye: {inner, outer} (레퍼런스 크롭 픽셀, 1536x1024 기준).
    returns (result PIL, per-eye dict)."""
    import io as _io, threading
    import lashcomp
    from PIL import Image
    frame = Image.open(_io.BytesIO(base64.b64decode(frame_b64))).convert("RGB"); W, H = frame.size
    ri, ro = ref_eye["inner"], ref_eye["outer"]
    ref_frac = max(0.2, min(0.8, ((ro[0] - ri[0]) ** 2 + (ro[1] - ri[1]) ** 2) ** 0.5 / lashcomp.OUT_W))
    ref_center = ((ri[0] + ro[0]) / 2 / lashcomp.OUT_W, (ri[1] + ro[1]) / 2 / lashcomp.OUT_H)
    per = {}
    geo = {}
    for side, e in eyes.items():
        eye = {"inner": tuple(e["inner"]), "outer": tuple(e["outer"]), "root": [tuple(p) for p in e["root"]]}
        if e.get("lower"): eye["lower"] = [tuple(p) for p in e["lower"]]
        geo[side] = (eye, lashcomp.crop_box(eye, W, H, ref_frac, ref_center))
    # 기본은 한쪽 눈만 생성 (더 큰/정면인 눈) → (u,v) 매트를 두 눈에 렌더. 두 눈 따로 생성하면 길이·밀도가 서로 달라져 "비율이 흔들림" (2026-09-26 폰 테스트)
    gen_sides = list(eyes) if both else [max(geo, key=lambda k: lashcomp.eye_axes(geo[k][0])[3])]
    def work(side, e):
        t0 = time.time()
        eye, box = geo[side]
        if engine == "reference":
            # 우회 경로(2026-10-04): 생성 모델 없이 레퍼런스 사진의 속눈썹을 직접 (u,v) 전이. Claude 눈 점만 사용
            mime, out_b64 = ref_mime, ref_b64
        else:
            cb = lashcomp.crop_b64(frame, box)
            sys.stderr.write("tryon_eyes[%s]: crop %.1fs\n" % (side, time.time() - t0))
            mime, out_b64 = ENGINES[engine](cb, "image/jpeg", ref_b64, ref_mime, prompt)
        t1 = time.time()
        out = Image.open(_io.BytesIO(base64.b64decode(out_b64))).convert("RGB").resize((lashcomp.OUT_W, lashcomp.OUT_H), Image.LANCZOS)
        buf = _io.BytesIO(); out.save(buf, "JPEG", quality=90); out_jpg = base64.b64encode(buf.getvalue()).decode()
        m = eyepoints(out_jpg, "image/jpeg", lower=True)           # 생성 결과 위의 눈 점 (눈이 옮겨져도 (u,v) 로 전이)
        sys.stderr.write("tryon_eyes[%s]: gen %.1fs (%s) · points %.1fs\n" % (side, t1 - t0, {"gemini": GEMINI_IMAGE_MODEL, "openai": OPENAI_IMAGE_MODEL}.get(engine, engine), time.time() - t1))
        eye_out = _pts_to_eye(m, lashcomp.OUT_W, lashcomp.OUT_H)
        per[side] = {"eye": eye, "box": box, "out": out, "out_jpg": out_jpg, "pts": m, "eye_out": eye_out, "gen_seconds": round(time.time() - t0, 1)}
    errors = {}
    def safe(side, e):
        try: work(side, e)
        except Exception as ex:  # noqa: BLE001
            errors[side] = ex; sys.stderr.write("tryon_eyes[%s]: ERR %s\n" % (side, str(ex)[:400]))
    threads = [threading.Thread(target=safe, args=(side, eyes[side])) for side in gen_sides]
    for t in threads: t.start()
    for t in threads: t.join()
    if len(per) != len(gen_sides):
        msg = str(next(iter(errors.values()))) if errors else "원인 불명"
        if "Gemini 429" in msg and "free_tier" in msg:
            msg = "Gemini 이미지 생성 한도 초과 — 이 키가 무료 티어로 잡혀 있어요(이미지 모델은 무료 한도 0). Google AI Studio 결제 연결/크레딧을 확인해 주세요."
        raise RuntimeError("눈 합성 실패: " + msg[:300])
    result = frame; t2 = time.time()
    for side in eyes:
        src = per[side] if side in per else per[gen_sides[0]]          # 생성 안 한 눈은 생성한 눈의 매트를 그대로
        maps = src.setdefault("maps", lashcomp.lash_maps(src["out"], src["eye_out"], lower))
        eye, box = geo[side]
        result, a_mean = lashcomp.render_eye(result, eye, box, maps)
        per.setdefault(side, {"eye": eye, "box": box, "from": gen_sides[0]})["alpha_mean"] = round(a_mean, 4)
    sys.stderr.write("tryon_eyes: render %.1fs\n" % (time.time() - t2))
    return result, per


def judge_result(ref_b64, ref_mime, out_b64, out_mime, crop_left=True):
    """합성 결과를 레퍼런스와 비교 채점 (spikes/eval/judge.py). 실패해도 합성은 성공으로 둠."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("judge", os.path.join(HERE, "..", "eval", "judge.py"))
        judge = importlib.util.module_from_spec(spec); spec.loader.exec_module(judge)
        from PIL import Image
        import io as _io
        ref = Image.open(_io.BytesIO(base64.b64decode(ref_b64))).convert("RGB")
        out = Image.open(_io.BytesIO(base64.b64decode(out_b64))).convert("RGB")
        # 결과는 양쪽 눈 크롭(1536x1024) → 왼쪽 절반(한쪽 눈)만
        if crop_left: out = out.crop((0, 0, out.width // 2, out.height))
        return judge.judge(ref, out, n=1)["runs"][0]
    except Exception as e:  # noqa: BLE001
        sys.stderr.write("judge: ERR %s\n" % e)
        return None


def _auto_sprite(b64, mt, lashmap, design_id, uploads_dir):
    """Auto-generate sprite PNG + anchors from a lash reference photo.
    1. Use eyepoints() to get precise 5-point root line
    2. Run lashcomp.rect_sprite() to extract the flattened (u,v) sprite
    3. Save PNG to uploads/ and return metadata dict."""
    try:
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        W, H = img.size
        # If product strip with worn eye, we'd already have re-processed — use whatever lashmap has
        m = lashmap
        # Get crop of the eye region for precise point detection
        ix, iy = m.get("inner_corner_x", 0.3), m.get("inner_corner_y", 0.5)
        ox, oy = m.get("outer_corner_x", 0.7), m.get("outer_corner_y", 0.5)
        if ix == 0 and iy == 0 and ox == 0 and oy == 0:
            return None
        # Crop around the eye for 2nd-pass precise detection
        eye_w = ((ox - ix) ** 2 + (oy - iy) ** 2) ** 0.5 * max(W, H)
        cx, cy = (ix + ox) / 2 * W, (iy + oy) / 2 * H
        cw = min(W, eye_w * 2.2)
        ch = min(H, cw * 0.7)
        x0 = max(0, min(W - cw, cx - cw / 2))
        y0 = max(0, min(H - ch, cy - ch * 0.55))
        crop = img.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch)))
        scale = max(1, 1024 / cw)
        crop = crop.resize((int(cw * scale), int(ch * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, "JPEG", quality=90)
        crop_b64 = base64.b64encode(buf.getvalue()).decode()
        pts = eyepoints(crop_b64, "image/jpeg", lower=bool(m.get("lower_lashes")))
        # Map back to full image coords
        def back(nx, ny):
            return (x0 + nx * cw, y0 + ny * ch)
        eye = {
            "inner": back(pts["inner_corner_x"], pts["inner_corner_y"]),
            "outer": back(pts["outer_corner_x"], pts["outer_corner_y"]),
            "root": [back(pts[f"root_x{j}"], pts[f"root_y{j}"]) for j in range(5)],
        }
        if f"lower_x0" in pts:
            eye["lower"] = [back(pts[f"lower_x{j}"], pts[f"lower_y{j}"]) for j in range(5)]
        t0 = time.time()
        up = lashcomp.rect_sprite(img, eye, "root")
        sprite_file = design_id + "_sprite.png"
        with open(os.path.join(uploads_dir, sprite_file), "wb") as f:
            f.write(up["png"])
        result = {
            "png_file": sprite_file,
            "inner": up["inner"],
            "outer": up["outer"],
            "w": up["w"],
            "up": up["up"],
            "ref_lash": up["ref_lash"],
        }
        sys.stderr.write("auto_sprite %s: %.1fs alpha %.3f\n" % (design_id, time.time() - t0, up["alpha_mean"]))
        return result
    except Exception as e:  # noqa: BLE001
        sys.stderr.write("auto_sprite: ERR %s\n" % e)
        import traceback
        traceback.print_exc()
        return None


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    _private = False
    _set_lang = None

    def end_headers(self):
        if self._set_lang:
            self.send_header("Set-Cookie", f"lp_lang={self._set_lang}; Path=/; Max-Age=15552000; SameSite=Lax" + ("" if APP_ENV == "local" else "; Secure"))
        if APP_ENV == "dev":
            self.send_header("X-Robots-Tag", "noindex, nofollow")
        if self._private:
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            return super().end_headers()
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_head(self):
        """정적 파일은 허용 목록만 (GET, HEAD 공통)."""
        path = posixpath.normpath(urllib.parse.unquote(urllib.parse.urlsplit(self.path).path))
        if path not in PUBLIC_FILES and not PUBLIC_IMAGES.match(path):
            self.send_error(404)
            return None
        self.path = path
        return super().send_head()

    def _pick_lang(self, qs=None):
        """주소의 lang > 전에 고른 언어(쿠키) > 브라우저 언어. 한국어가 아니면 영어. 정보가 없으면 한국어."""
        qs = qs if qs is not None else urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        want = qs.get("lang", [""])[0]
        if want in ("ko", "en"):
            self._set_lang = want
            return want
        m = re.search(r"(?:^|;\s*)lp_lang=(ko|en)\b", self.headers.get("Cookie", ""))
        if m:
            return m.group(1)
        best, best_q = "ko", 0.0
        for part in self.headers.get("Accept-Language", "").split(","):
            tag, _, params = part.strip().partition(";")
            try:
                q = float(params.partition("q=")[2] or 1)
            except ValueError:
                q = 0.0
            if tag and tag != "*" and q > best_q:
                best, best_q = ("ko" if tag.lower().split("-")[0] == "ko" else "en"), q
        return best

    def _admin_ok(self):
        """관리자 비밀번호(Basic 인증) 확인. 실패하면 응답까지 보내고 False.
        비밀번호가 없으면 이 컴퓨터에서 직접 연 경우(로컬 개발)만 허용하고, 배포 서버에서는 잠근다."""
        if not ADMIN_PASSWORD:
            proxied = any(self.headers.get(h) for h in ("Fly-Client-IP", "X-Forwarded-For", "Forwarded"))
            if self.client_address[0] in ("127.0.0.1", "::1") and not proxied:
                return True
        if len(ADMIN_PASSWORD) < ADMIN_MIN_LEN:
            self._json(503, {"error": "관리자 기능이 잠겨 있어요. ADMIN_PASSWORD 를 12자 이상으로 설정하세요."})
            return False
        kind, _, token = self.headers.get("Authorization", "").partition(" ")
        if kind.lower() == "basic":
            try:
                given = base64.b64decode(token, validate=True).partition(b":")[2]
            except ValueError:
                given = b""
            if hmac.compare_digest(given, ADMIN_PASSWORD.encode("utf-8")):
                return True
            time.sleep(AUTH_FAIL_DELAY)
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="LASH PRO admin", charset="UTF-8"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def _save_event(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= MAX_EVENT_BYTES:
                return self._json(413, {"error": "invalid size"})
            evt = json.loads(self.rfile.read(n))
            if not isinstance(evt, dict):
                raise ValueError("object required")
        except ValueError:
            return self._json(400, {"error": "invalid event"})
        evt["src"] = clean_source(evt.get("src"))
        contact = {k: str(evt.pop(k) or "").strip()[:200] for k in ("phone", "email") if k in evt}
        consent = evt.pop("consent", None) is True
        if any(contact.values()):
            if not consent:
                return self._json(400, {"error": "consent required"})
            if contact.get("email") and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", contact["email"]):
                return self._json(400, {"error": "invalid email"})
            if contact.get("phone") and len(re.sub(r"\D", "", contact["phone"])) < 7:
                return self._json(400, {"error": "invalid phone"})
        try:
            if any(contact.values()):
                lead = {k: str(evt.get(k) or "")[:100] for k in ("event", "page", "variant", "lang")}
                purge_leads()
                append_private("leads.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **lead, **contact, "src": evt["src"], "consent": PRIVACY_VERSION})
            append_private("events.jsonl", evt)      # 연락처와 IP 는 넣지 않는다
        except OSError as e:
            sys.stderr.write("event save: ERR %s\n" % e)
            return self._json(500, {"error": "save failed"})
        return self._json(200, {"ok": True})

    def _leads(self):
        cols = [("ts", "신청 시각(UTC)"), ("phone", "전화번호"), ("email", "이메일"), ("page", "페이지"), ("variant", "시안"), ("lang", "언어"), ("src", "유입 / 캠페인 / 소재"), ("consent", "동의한 안내")]
        leads = [{**r, "src": source_label(r.get("src") or {"from": r.get("from")})} for r in load_leads()]
        esc = lambda v: html_lib.escape(str(v or ""))
        head = "".join(f"<th>{esc(t)}</th>" for _, t in cols)
        body = "".join("<tr>" + "".join(f"<td>{esc(r.get(k))}</td>" for k, _ in cols) + "</tr>" for r in leads)
        return self._send_html(f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>LASH PRO 신청자</title>
<style>body{{font-family:-apple-system,system-ui,sans-serif;margin:0 auto;padding:24px 16px;max-width:960px;background:#f4f4f2;color:#0d0e0f}}h1{{font-size:22px;margin:0 0 4px}}p{{color:#5c5f5a;font-size:14px}}a{{color:#357000}}div{{overflow-x:auto;background:#fff;border:1px solid #d7d9d2}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:10px 12px;border-bottom:1px solid #e6e7e2;white-space:nowrap}}</style></head><body>
<h1>신청자 {len(leads)}명</h1><p><a href="/admin/leads.csv">CSV 내려받기</a> · <a href="/analytics">방문 통계</a></p>
<div><table><tr>{head}</tr>{body or '<tr><td colspan="8">아직 신청이 없어요.</td></tr>'}</table></div></body></html>""")

    def _privacy(self):
        """신청 폼의 개인정보 안내. 내용을 바꾸면 PRIVACY_VERSION 도 바꿀 것."""
        en = self._pick_lang() == "en"
        insta = '<a href="https://instagram.com/lash_tryon_app" target="_blank" rel="noopener">@lash_tryon_app</a>'
        if en:
            title, rows = "Privacy notice", [
                ("What we collect", "Email address, and phone number where the form asks for it. We also save the time you signed up, the page and language you used, and how you arrived."),
                ("Why", "To tell you about the LASH PRO launch and early customer offers."),
                ("How long", "6 months from sign-up, then deleted. Ask us and we will delete it sooner. Automatic backups may keep a copy for up to 5 more days."),
                ("Where it is stored", "On an encrypted disk at our hosting provider, Fly.io, Inc. (USA), in its Tokyo, Japan region. It is sent over an encrypted connection when you submit the form."),
                ("Usage records", "We record page views and clicks without your contact details. The main landing page also uses Google Analytics."),
                ("Camera", "The live try-on runs in your browser. Your face video is not sent to our server."),
                ("Your choice", "You can decline. We just will not be able to send you launch updates."),
                ("Contact", "To view, correct or delete your details, message " + insta + " on Instagram.")]
        else:
            title, rows = "개인정보 수집·이용 안내", [
                ("수집 항목", "이메일, 전화번호(입력란이 있는 폼만). 신청 시각, 신청한 페이지와 언어, 유입 경로도 함께 저장해요."),
                ("이용 목적", "LASH PRO 출시 소식과 초기 고객 혜택 안내"),
                ("보관 기간", "신청일부터 6개월 보관한 뒤 삭제해요. 요청하면 그 전에도 삭제합니다. 자동 백업에는 최대 5일 더 남을 수 있어요."),
                ("보관 장소(국외)", "호스팅 업체 Fly.io, Inc.(미국)의 일본 도쿄 서버에 암호화된 디스크로 보관해요. 신청 버튼을 누를 때 암호화된 연결로 전송됩니다."),
                ("이용 기록", "방문과 클릭 기록은 연락처 없이 저장해요. 메인 랜딩 페이지는 Google Analytics도 사용합니다."),
                ("카메라", "라이브 체험은 내 브라우저 안에서만 처리돼요. 얼굴 영상은 서버로 보내지 않습니다."),
                ("동의를 거부할 권리", "동의하지 않아도 돼요. 다만 출시 안내를 보내드릴 수 없습니다."),
                ("문의", "열람·수정·삭제를 원하면 인스타그램 " + insta + " 로 메시지를 보내주세요.")]
        body = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
        return self._send_html(f"""<!doctype html><html lang="{'en' if en else 'ko'}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LASH PRO · {title}</title>
<style>body{{font-family:Pretendard,-apple-system,system-ui,sans-serif;margin:0 auto;padding:32px 20px 64px;max-width:640px;background:#f4f4f2;color:#0d0e0f;line-height:1.65}}h1{{font-size:24px;margin:0 0 4px}}small{{color:#60645d}}dt{{font-weight:700;margin-top:22px}}dd{{margin:4px 0 0;color:#3c3f3a}}a{{color:#356f00}}</style></head><body>
<h1>{title}</h1><small>LASH PRO · {PRIVACY_VERSION}</small><dl>{body}</dl></body></html>""")

    def _leads_csv(self):
        import csv
        cols = ["ts", "phone", "email", "page", "variant", "lang", "source", "utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term", "consent"]
        safe = lambda v: "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r") else v   # 엑셀 수식 실행 방지
        out = io.StringIO(); w = csv.writer(out); w.writerow(cols)
        for r in load_leads():
            src = r.get("src") or {"from": r.get("from")}
            r = {**r, **src, "source": source_label(src)}
            w.writerow([safe(str(r.get(k) or "")) for k in cols])
        body = out.getvalue().encode("utf-8-sig")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", 'attachment; filename="lash-pro-leads.csv"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urllib.parse.urlsplit(self.path).path.rstrip("/")
        if route in ("/admin", "/admin/leads.csv", "/analytics"):
            self._private = True
            if not self._admin_ok():
                return
            return {"/admin": self._leads, "/admin/leads.csv": self._leads_csv, "/analytics": self._analytics}[route]()
        if route in ("", "/index.html"):
            with open(os.path.join(HERE, "index.html"), encoding="utf-8") as f:
                html = f.read()
            if self._pick_lang() == "en":
                html = html.replace('<html lang="ko"', '<html lang="en"', 1).replace("let lang='ko'", "let lang='en'", 1)
            return self._send_html(html)
        if route == "/privacy":
            return self._privacy()
        if self.path.startswith("/api/designs"):
            from urllib.parse import urlparse, parse_qs
            qs = parse_qs(urlparse(self.path).query)
            shop = qs.get("shop", [None])[0]
            designs = load_designs()
            if shop:
                designs = [d for d in designs if d.get("shop_id") == shop]
            return self._json(200, [design_out(d) for d in designs])
        if self.path.startswith("/waitlist"):
            return self._waitlist("consumer")
        if self.path.startswith("/main"):
            return self._main()
        if self.path.startswith("/business"):
            return self._business()
        if self.path.startswith("/demo"):
            # redirect /demo → /business (preserve query string)
            from urllib.parse import urlparse, parse_qs, urlencode
            qs = parse_qs(urlparse(self.path).query)
            target = "/business" + ("?" + urlencode(qs, doseq=True) if qs else "")
            self.send_response(301)
            self.send_header("Location", target)
            self.end_headers()
            return
        if self.path == "/qa":
            qa_html = os.path.join(HERE, "..", "eval", "reports", "qa", "index.html")
            if os.path.exists(qa_html):
                with open(qa_html, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            return self._json(404, {"error": "QA report not found. Run: python3 spikes/eval/qa_report.py"})
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/events":
            return self._save_event()
        # 사진을 저장하거나 디자인을 바꾸는 요청은 관리자만
        if self.path in ("/api/designs", "/api/tryon", "/api/feedback") and not self._admin_ok():
            return
        if self.path == "/api/designs":
            return self._create_design()
        if self.path == "/api/tryon":
            return self.do_tryon()
        if self.path == "/api/feedback":
            return self.do_feedback()
        if self.path == "/api/eyepoints":
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n))
                mt, b64 = split_data_url(req["image"])
                out = eyepoints(b64, mt, lower=bool(req.get("lower")))
                sys.stderr.write("eyepoints: %s\n" % json.dumps(out))
                return self._json(200, out)
            except Exception as e:  # noqa: BLE001
                return self._json(500, {"error": str(e)})
        if self.path == "/api/lashsprite":
            # 레퍼런스 사진 + 눈 점(사진 픽셀) → 라이브용 펴진 (u,v) 스프라이트 (서버 파이썬 매트. 브라우저 JS 매트보다 가닥이 진하고 또렷함, 2026-10-31)
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n))
                mt, b64 = split_data_url(req["image"])
                img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                e = req["eye"]; eye = {"inner": tuple(e["inner"]), "outer": tuple(e["outer"]), "root": [tuple(p) for p in e["root"]]}
                if e.get("lower"): eye["lower"] = [tuple(p) for p in e["lower"]]
                t0 = time.time()
                up = lashcomp.rect_sprite(img, eye, "root")
                out = {"upper": {**up, "png": base64.b64encode(up["png"]).decode()}}
                if req.get("lower") and eye.get("lower"):
                    lo = lashcomp.rect_sprite(img, eye, "lower")
                    out["lower"] = {**lo, "png": base64.b64encode(lo["png"]).decode()}
                sys.stderr.write("lashsprite: %.1fs upper alpha %.3f%s\n" % (time.time() - t0, up["alpha_mean"], (" lower %.3f" % out["lower"]["alpha_mean"]) if "lower" in out else ""))
                return self._json(200, out)
            except Exception as e:  # noqa: BLE001
                import traceback; traceback.print_exc()
                return self._json(500, {"error": str(e)})
        if self.path != "/api/lashmap":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n))
            data_url = req["image"]  # data:image/jpeg;base64,....
            header, b64 = data_url.split(",", 1)
            media_type = header[5:].split(";")[0]
            if media_type not in ("image/jpeg", "image/png", "image/webp", "image/gif"):
                return self._json(400, {"error": f"unsupported media type {media_type}"})
            result = translate(b64, media_type)
            sys.stderr.write("lashmap: %s\n" % json.dumps(result, ensure_ascii=False))
            return self._json(200, result)
        except requests.ConnectionError as e:
            return self._json(502, {"error": f"연결 실패: {e}"})
        except Exception as e:  # noqa: BLE001
            sys.stderr.write("lashmap: ERR %s\n" % e)
            return self._json(500, {"error": str(e)})


    def _send_html(self, html):
        if not self._private:
            html = html.replace("<head>", "<head>" + SOURCE_JS, 1)
            if APP_ENV == "dev":
                html = html.replace("</body>", DEV_BANNER + "</body>", 1)
        body = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        if not self._private:
            self.send_header("Cache-Control", "private, no-cache")
            self.send_header("Vary", "Accept-Language, Cookie")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _waitlist(self, page):
        """Server-rendered landing page: consumer (/waitlist) or business (/business).
        Design: business-app/modern.css — Geist font, green accent, square corners, editorial."""
        from urllib.parse import urlparse, parse_qs
        qs = parse_qs(urlparse(self.path).query)
        lang = self._pick_lang(qs)
        frm = re.sub(r"[^A-Za-z0-9_.-]", "", qs.get("from", ["direct"])[0])[:40] or "direct"
        if lang not in ("ko", "en"):
            lang = "ko"

        INSTA_PROFILE = "https://instagram.com/lash_tryon_app"  # TODO: 실제 계정으로 교체
        INSTA_DM = "https://ig.me/m/lash_tryon_app"             # TODO: 실제 계정으로 교체
        APP_URL = "/"
        slug = "waitlist" if page == "consumer" else "business"
        ko_on = "on" if lang == "ko" else ""
        en_on = "on" if lang == "en" else ""

        C = {
            "consumer": {
                "ko": {
                    "title": "예약 전에,\n내 눈에서 먼저.",
                    "sub": "카메라만 켜면 실시간으로 속눈썹을 입혀볼 수 있어요.",
                    "how": "이렇게 동작해요",
                    "s1": "카메라를 켜면", "s2": "원하는 디자인을 고르면", "s3": "내 눈 위에 실시간으로",
                    "phone_title": "예약 전에,<br>내 눈에서 먼저.",
                    "phone_sub": "실제 속눈썹 디자인을 라이브로 입혀보세요.",
                    "phone_cta": "라이브 체험하기",
                    "hint": "시술 후 후회, 이제 그만. 미리 보고 고르면 만족도가 달라요.",
                    "cta": "팔로우하고 출시 알림 받기",
                    "cta2": "지금 바로 체험해보기",
                    "foot": "곧 출시 예정 · 팔로우하면 가장 먼저 알려드려요",
                },
                "en": {
                    "title": "See it on your eyes\nbefore you book.",
                    "sub": "Just open your camera — try lash designs on in real time.",
                    "how": "How it works",
                    "s1": "Open your camera", "s2": "Pick a lash design", "s3": "See it live on your eyes",
                    "phone_title": "See it on your eyes<br>before you book.",
                    "phone_sub": "Try real lash designs on live video.",
                    "phone_cta": "Start live try-on",
                    "hint": "No more post-appointment regrets. Preview first, choose with confidence.",
                    "cta": "Follow for launch updates",
                    "cta2": "Try the demo now",
                    "foot": "Launching soon · Follow to be the first to know",
                },
            },
            "business": {
                "ko": {
                    "title": "우리 샵만의 링크로\n<em>디자인을 라이브 체험</em>하고\n바로 예약할 수 있어요",
                    "b1": "1인샵의 상담시간을 최소화하고 서비스에 집중할 수 있어요.",
                    "b2": "빠르게 디자인을 체험하고 예약 전환율을 높일 수 있어요.",
                    "cta": "데모 사이트 보기",
                    "cta2": "출시 알림 받기",
                    "lead_h": "서비스 완성 후 연락드릴게요",
                    "lead_p": "가게용 번호와 이메일을 남겨주시면 최초 고객용 30일 무료 데모를 보내드려요.",
                    "lead_phone": "가게 전화번호",
                    "lead_email": "이메일",
                    "lead_btn": "알림 신청하기",
                    "lead_ok": "신청 완료! 출시되면 가장 먼저 연락드릴게요.",
                    "foot": "속눈썹 샵 전용",
                },
                "en": {
                    "title": "Your salon's own link —\ncustomers <em>try designs live</em>\nand book instantly",
                    "b1": "Solo studio owners: minimize consultation time and focus on your craft.",
                    "b2": "Easy try-on experience that quickly boosts your booking conversion rate.",
                    "cta": "View demo site",
                    "cta2": "Get launch updates",
                    "lead_h": "We'll reach out when it's ready",
                    "lead_p": "Leave your studio number and email — we'll send you a free 30-day demo as one of our first partners.",
                    "lead_phone": "Studio phone number",
                    "lead_email": "Email",
                    "lead_btn": "Get notified",
                    "lead_ok": "You're in! We'll contact you first when we launch.",
                    "foot": "For lash studios",
                },
            },
        }
        t = C[page][lang]
        cta_url = INSTA_PROFILE if page == "consumer" else INSTA_DM
        cta_action = "follow" if page == "consumer" else "dm"

        # -- CSS: modern.css 토큰 싱크 (Geist, green accent, square corners, dot bg) --
        css = """@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700;900&family=Geist+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.css');
*{box-sizing:border-box;margin:0;padding:0}
:root{--ink:#0d0e0f;--muted:#60645d;--bg:#f4f4f2;--paper:#ffffff;--green:#356f00;--rose:#e8eddf;--line:#d1d4cc;--ui:'Geist','Inter','Pretendard',sans-serif;--display:'Geist','Inter Tight','Pretendard',sans-serif;--mono:'Geist Mono','Pretendard',monospace}
body{font:14px/1.65 var(--ui);background-color:var(--bg);background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20'%3E%3Ccircle cx='1' cy='1' r='.65' fill='%23d7d9d2'/%3E%3C/svg%3E");color:var(--ink);min-height:100dvh;-webkit-font-smoothing:antialiased;overflow-x:hidden}
a{color:inherit;text-decoration:none}button,a{transition:background-color .15s,color .15s}
.top{display:flex;align-items:center;justify-content:space-between;padding:16px 20px;position:sticky;top:0;z-index:10;background:rgba(244,244,242,.8);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border-bottom:1px solid rgba(0,0,0,.08)}
.logo{font:900 18px/1 var(--display);letter-spacing:-.055em}
.logo::after{content:'\u00AE';font:12px var(--mono);vertical-align:top;margin-left:3px}
.lang{display:flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.lang a{padding:8px 12px;font:12px var(--mono);color:var(--muted)}
.lang a.on{background:rgba(227,230,222,.6);color:var(--ink)}
.wrap{max-width:520px;margin:0 auto;padding:40px 20px 60px}
.head h1{font:800 clamp(32px,7vw,44px)/1.12 var(--display);letter-spacing:-.055em;margin:0}
:lang(ko) .head h1,:lang(ko) .phone-screen h3{font-family:'Pretendard',var(--display);font-weight:800;letter-spacing:-.04em}
.head h1 em{font-style:normal;color:var(--green)}
.head p{margin:16px 0 0;color:var(--muted);font-size:14px;line-height:1.7}
.section{margin-top:32px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:0;border-bottom:1px solid var(--line);padding-bottom:24px}
.stat{border-right:1px solid var(--line);padding:0 20px}
.stat:first-child{padding-left:0}
.stat:last-child{border-right:0}
.stat span{display:block;font:12px/1.6 var(--mono);color:var(--muted)}
.stat strong{display:block;font:900 clamp(36px,8vw,52px)/1.1 var(--display);letter-spacing:-.06em;margin-top:12px;font-variant-numeric:lining-nums tabular-nums}
.stat strong i{font-style:normal;font:500 16px var(--mono)}
.stat:last-child strong{color:var(--green)}
.stat small{display:block;font:12px/1.6 var(--mono);color:var(--green);margin-top:10px}
.panel{margin-top:28px}
.panel-head{display:flex;align-items:center;justify-content:space-between;padding-bottom:10px;border-bottom:1px solid var(--line);margin-bottom:20px}
.panel-head h2{font-size:16px;font-weight:700;letter-spacing:-.03em;margin:0}
.funnel{display:grid;gap:18px}
.funnel-row{display:grid;grid-template-columns:1fr auto;gap:10px;font-size:14px}
.funnel-row span{color:var(--muted)}
.funnel-row b{font:500 14px var(--mono)}
.track{grid-column:1/-1;height:4px;background:#dfe2d9}
.track i{display:block;height:100%;width:var(--w);background:var(--green)}
.step{display:flex;align-items:center;gap:14px;padding:14px 0;border-top:1px solid var(--line);font-size:14px}
.step:first-of-type{border-top:0}
.num{width:26px;height:26px;display:flex;align-items:center;justify-content:center;background:rgba(229,234,220,.6);color:var(--green);font:700 12px var(--mono);flex-shrink:0;border-radius:8px}
.phone{width:280px;margin:0 auto;border:1px solid #a7ad9e;border-radius:24px;overflow:hidden;background:var(--bg)}
.phone-screen{padding:24px 18px;color:var(--ink)}
.phone-screen .logo{display:block;font:12px var(--mono);letter-spacing:.05em;margin-bottom:0}
.phone-screen .logo::after{display:none}
.phone-screen h3{font:900 26px/1.12 var(--display);letter-spacing:-.05em;margin:36px 0 10px}
.phone-screen p{font-size:12px;line-height:1.6;color:var(--muted)}
.phone-eye{height:150px;margin:20px -18px;background:#ddd9cf}
.phone-cta{display:grid;place-items:center;height:44px;font-size:13px;font-weight:600;background:var(--ink);color:white;margin-top:16px;border-radius:10px}
.hint{background:rgba(232,237,223,.5);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);color:#2d4c1a;border-left:2px solid var(--green);padding:14px 16px;font-size:13px;line-height:1.7;margin-top:24px;border-radius:0 12px 12px 0}
.places{margin-top:24px}
.place{display:flex;align-items:center;gap:16px;padding:18px 0;border-top:1px solid var(--line)}
.place i{width:36px;height:36px;display:grid;place-items:center;background:rgba(229,234,220,.5);color:var(--green);font-style:normal;flex-shrink:0;border-radius:10px}
.place span{font-size:13px}
.benefits{margin-top:28px;display:grid;gap:12px}
.benefit{display:flex;align-items:flex-start;gap:14px;padding:16px;background:rgba(255,255,255,.45);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,.4);border-radius:14px;font-size:14px;line-height:1.7;color:var(--muted)}
.benefit .b-num{width:28px;height:28px;display:flex;align-items:center;justify-content:center;background:var(--green);color:white;font:700 13px var(--mono);border-radius:8px;flex-shrink:0;margin-top:2px}
.cta-group{margin-top:32px;display:grid;gap:10px}
.primary{display:block;min-height:46px;line-height:46px;background:var(--ink);border:1px solid var(--ink);color:white;font-size:14px;font-weight:600;text-align:center;cursor:pointer;border-radius:12px}
.primary:hover{background:var(--green);border-color:var(--green)}
.ghost{display:block;min-height:44px;line-height:44px;background:rgba(255,255,255,.55);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);border:1px solid rgba(255,255,255,.45);color:var(--ink);font-size:13px;font-weight:600;text-align:center;cursor:pointer;border-radius:12px}
.ghost:hover{background:rgba(255,255,255,.75)}
.lead{margin-top:36px;padding:24px 20px;background:rgba(255,255,255,.5);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border:1px solid rgba(255,255,255,.45);border-radius:16px}
.lead h3{font:700 16px/1.3 var(--display);letter-spacing:-.03em;margin:0 0 6px}
.lead p{font-size:13px;color:var(--muted);line-height:1.6;margin:0 0 18px}
.lead input{display:block;width:100%;height:44px;padding:0 14px;border:1px solid var(--line);background:rgba(255,255,255,.6);font:14px var(--ui);color:var(--ink);margin-bottom:10px;outline:none;border-radius:10px}
.lead input:focus{border-color:var(--green)}
.lead input::placeholder{color:#a0a399}
.lead button{display:block;width:100%;height:44px;background:var(--green);border:0;color:white;font:600 14px var(--ui);cursor:pointer;border-radius:10px}
.lead button:hover{background:#2a5900}
.lead-ok{display:none;padding:16px;background:rgba(229,234,220,.6);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);color:#2d4c1a;font:500 14px/1.5 var(--ui);text-align:center;border-radius:10px}
.lead-ok.show{display:block}
.lead form.hide{display:none}
.foot{text-align:center;margin-top:28px;font:12px/1.6 var(--mono);color:var(--muted)}
@media(max-width:420px){.stats{grid-template-columns:1fr;gap:16px;border-bottom:0;padding-bottom:0}.stat{border-right:0;border-bottom:1px solid var(--line);padding:0 0 16px}.stat:last-child{border-bottom:0}.phone{width:100%;max-width:280px}}"""

        # -- page body --
        if page == "consumer":
            body = (
f'<div class="head"><h1>{t["title"].replace(chr(10),"<br>")}</h1>'
f'<p>{t["sub"]}</p></div>'
f'<div class="section"><div class="phone"><div class="phone-screen">'
f'<span class="logo">LASH PRO</span>'
f'<h3>{t["phone_title"]}</h3><p>{t["phone_sub"]}</p>'
f'<div class="phone-eye"></div>'
f'<div class="phone-cta">{t["phone_cta"]}</div>'
f'</div></div></div>'
f'<div class="panel"><div class="panel-head"><h2>{t["how"]}</h2></div>'
f'<div class="step"><span class="num">1</span>{t["s1"]}</div>'
f'<div class="step"><span class="num">2</span>{t["s2"]}</div>'
f'<div class="step"><span class="num">3</span>{t["s3"]}</div></div>'
f'<div class="cta-group">'
f'<a class="primary" href="{cta_url}" target="_blank" rel="noopener" onclick="track(\'{cta_action}\')">{t["cta"]}</a>'
f'<a class="ghost" href="{APP_URL}" onclick="track(\'try\')">{t["cta2"]}</a></div>'
f'<p class="foot">{t["foot"]}</p>')
        else:
            body = (
f'<div class="head"><h1>{t["title"].replace(chr(10),"<br>")}</h1></div>'
f'<div class="benefits">'
f'<div class="benefit"><span class="b-num">1</span><span>{t["b1"]}</span></div>'
f'<div class="benefit"><span class="b-num">2</span><span>{t["b2"]}</span></div></div>'
f'<div class="cta-group">'
f'<a class="primary" href="/demo?lang={lang}" onclick="track(\'try\')">{t["cta"]}</a>'
f'<a class="ghost" href="{cta_url}" target="_blank" rel="noopener" onclick="track(\'{cta_action}\')">{t["cta2"]}</a></div>'
f'<div class="lead" id="leadBox"><h3>{t["lead_h"]}</h3><p>{t["lead_p"]}</p>'
f'<form id="leadForm" onsubmit="return submitLead(event)"><input type="tel" name="phone" placeholder="{t["lead_phone"]}" required>'
f'<input type="email" name="email" placeholder="{t["lead_email"]}" required>'
f'<label class="consent"><input type="checkbox" name="consent" required><span>{CONSENT[lang]["label"]}</span></label><p class="lead-err" role="alert"></p>'
f'<button type="submit">{t["lead_btn"]}</button></form>'
f'<div class="lead-ok" id="leadOk">{t["lead_ok"]}</div></div>'
f'<p class="foot">{t["foot"]}</p>')

        html = f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Lash Pro{"" if page == "consumer" else " for Studios"}</title>
<style>{css}{CONSENT_CSS}</style></head><body>
<nav class="top"><a href="/business?lang={lang}" class="logo">LASH PRO</a>
<div class="lang"><a href="/{slug}?lang=ko&from={frm}" class="{ko_on}">KO</a><a href="/{slug}?lang=en&from={frm}" class="{en_on}">EN</a></div></nav>
<div class="wrap">{body}</div>
<script>
var _p="{page}",_f="{frm}",_l="{lang}";
function _sid(){{var s=sessionStorage.getItem("wl_sid");if(!s){{s=Date.now().toString(36)+Math.random().toString(36).slice(2,7);sessionStorage.setItem("wl_sid",s)}};return s}}
function post(name,data){{return fetch("/api/events",{{method:"POST",headers:{{"Content-Type":"application/json"}},body:JSON.stringify(Object.assign({{src:window._src,event:name,page:_p,from:_f,lang:_l,sid:_sid(),ts:new Date().toISOString()}},data||{{}}))}})}}
function ev(name,data){{if(window.top!==window)return;post(name,data).catch(function(){{}})}}
{LEAD_JS}
ev("waitlist_view");
function track(action){{ev("waitlist_cta",{{action:action}})}}
function submitLead(e){{e.preventDefault();var f=e.target;var phone=f.phone.value.trim();var email=f.email.value.trim();if(!phone||!email)return false;sendLead(f,"waitlist_lead",{{phone:phone,email:email}},document.getElementById("leadOk"),{json.dumps(CONSENT[lang]["err"], ensure_ascii=False)});return false}}
</script></body></html>"""
        return self._send_html(html)

    _biz_html_cache = None

    @classmethod
    def _load_biz_html(cls):
        """Load & cache the Figma Make export HTML with blur gate injected."""
        if cls._biz_html_cache is not None:
            return cls._biz_html_cache

        import pathlib
        code_dir = pathlib.Path(__file__).resolve().parent.parent.parent / "business-app"
        if not code_dir.is_dir():
            code_dir = pathlib.Path(__file__).resolve().parent / "business-app"
        index_path = code_dir / "index.html"
        modern_path = code_dir / "modern.css"
        canada_path = code_dir / "canada.js"

        base_html = index_path.read_text("utf-8")
        modern_css = modern_path.read_text("utf-8")
        canada_js = canada_path.read_text("utf-8")

        # -- Inject modern.css inline right before </head> so it overrides the base styles
        modern_block = f"\n<style id=\"modern\">\n{modern_css}\n</style>\n"

        # -- Gate CSS (matches modern.css design tokens: square corners, Geist, green)
        gate_css = """
<style id="gate-styles">
.scroll-gate{position:fixed;inset:0;background:rgba(244,244,242,.85);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);z-index:40;display:flex;align-items:center;justify-content:center;padding:20px;opacity:0;pointer-events:none;transition:opacity .35s}
.scroll-gate.show{opacity:1;pointer-events:auto}
.gate{max-width:440px;width:100%;padding:36px 32px;background:var(--paper,#fff);border:1px solid var(--ink,#0d0e0f);text-align:center}
.gate h3{font:900 24px/1.2 var(--display,'Inter Tight',sans-serif);letter-spacing:-.05em;margin:0 0 10px}
.gate>p{font-size:14px;color:var(--muted,#60645d);line-height:1.7;white-space:pre-line;margin:0 0 24px}
.gate input{display:block;width:100%;height:48px;padding:0 16px;border:1px solid var(--line,#d1d4cc);background:var(--bg,#f4f4f2);font:14px var(--ui,'Geist',sans-serif);color:var(--ink);margin-bottom:10px;outline:none}
.gate input:focus{border-color:var(--green,#356f00)}
.gate .gbtn{display:block;width:100%;height:50px;background:var(--ink,#0d0e0f);border:0;color:white;font:600 14px var(--ui);cursor:pointer}
.gate .gbtn:hover{background:var(--green,#356f00)}
.gate-insta{display:flex;align-items:center;justify-content:center;width:100%;height:46px;background:var(--paper);border:1px solid var(--line);color:var(--ink);font:500 13px var(--ui);text-decoration:none;margin-top:24px}
.gate-insta:hover{background:#e9eddf}
.gate-ok{display:none;padding:16px;background:#e6eddc;color:var(--green);font:500 14px var(--ui);margin-top:12px}
.gate-ok.show{display:block}.gate form.hide{display:none}
/* exit modal */
.modal-bg{display:none;position:fixed;inset:0;background:rgba(0,0,0,.4);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);z-index:100;align-items:center;justify-content:center;padding:20px}
.modal-bg.show{display:flex}
.modal{background:var(--paper);padding:36px 28px;max-width:400px;width:100%;text-align:center;position:relative}
.modal h3{font:900 20px/1.2 var(--display);letter-spacing:-.04em;margin:0 0 10px}
.modal>p{font-size:14px;color:var(--muted);line-height:1.6;margin:0 0 20px}
.modal input{display:block;width:100%;height:46px;padding:0 16px;border:1px solid var(--line);background:var(--bg);font:14px var(--ui);color:var(--ink);margin-bottom:10px;outline:none}
.modal input:focus{border-color:var(--green)}
.modal .mbtn{display:block;width:100%;height:46px;background:var(--ink);border:0;color:white;font:600 14px var(--ui);cursor:pointer}
.modal .minsta{display:block;width:100%;height:46px;line-height:46px;background:var(--paper);border:1px solid var(--line);color:var(--ink);font:500 13px var(--ui);text-align:center;text-decoration:none;margin-top:8px}
.modal .mclose{position:absolute;top:12px;right:12px;background:transparent;border:0;font-size:18px;color:var(--muted);cursor:pointer;width:32px;height:32px;min-height:0}
.modal .mok{display:none;padding:14px;background:#e6eddc;color:var(--green);font:500 14px var(--ui);margin-top:8px}
.modal .mok.show{display:block}.modal form.hide{display:none}
""" + CONSENT_CSS + """</style>
"""

        # -- Gate + exit modal HTML (injected before </body>)
        # Uses __LANG__ placeholder, replaced per-request
        gate_html = """
<!-- Scroll gate -->
<div class="scroll-gate" id="scrollGate">
<div class="gate" id="gateBox">
<h3 id="gateH"></h3>
<p id="gateP"></p>
<form id="gateForm">
<input type="tel" name="phone" id="gatePhone" required>
<input type="email" name="email" id="gateEmail" required>
<label class="consent"><input type="checkbox" name="consent" required><span></span></label>
<p class="lead-err" role="alert"></p>
<button type="submit" class="gbtn" id="gateBtn"></button>
</form>
<a class="gate-insta" id="gateInsta" href="https://instagram.com/lash_tryon_app" target="_blank" rel="noopener"></a>
<div class="gate-ok" id="gateOk"></div>
</div>
</div>

<!-- Exit intent modal -->
<div class="modal-bg" id="exitModal">
<div class="modal">
<button class="mclose" id="exitClose">&times;</button>
<h3 id="exitH"></h3>
<p id="exitSub"></p>
<form id="exitForm">
<input type="email" name="email" id="exitEmail" required>
<label class="consent"><input type="checkbox" name="consent" required><span></span></label>
<p class="lead-err" role="alert"></p>
<button type="submit" class="mbtn" id="exitBtn"></button>
</form>
<a class="minsta" id="exitInsta" href="https://instagram.com/lash_tryon_app" target="_blank" rel="noopener"></a>
<div class="mok" id="exitOk"></div>
</div>
</div>

<script>
(function(){
var gateText={
  ko:{h:'최초 고객은 무료로 시작해요',p:'지금 이메일만 남기면, 출시와 동시에\\n무료로 사용할 수 있어요.',phone:'가게 전화번호',email:'이메일',btn:'최초 고객으로 시작하기',ok:'등록 완료! 출시되면 가장 먼저 연락드릴게요.',insta:'인스타 팔로우로 소식 받기',exitH:'출시되면 가장 먼저 알려드릴게요',exitSub:'이메일을 남기거나, 인스타를 팔로우하세요.',exitEmail:'이메일',exitBtn:'알림 받기',exitInsta:'인스타 팔로우하기',exitOk:'등록 완료!'},
  en:{h:'First customers get it free',p:'Leave your email and get free access\\nas soon as we launch.',phone:'Studio phone number',email:'Email',btn:'Join as a founding customer',ok:"You're in! We'll reach out first when we launch.",insta:'Follow on Instagram for updates',exitH:"We'll let you know first",exitSub:'Leave your email or follow us on Instagram.',exitEmail:'Email',exitBtn:'Notify me',exitInsta:'Follow on Instagram',exitOk:"You're in!"}
};
var consentText=__CONSENT__;
function getLang(){return document.documentElement.lang==='en'?'en':'ko'}
__LEAD_JS__function paintGate(){
  var t=gateText[getLang()];
  document.getElementById('gateH').textContent=t.h;
  document.getElementById('gateP').textContent=t.p.replace(/\\\\n/g,'\\n');
  document.getElementById('gatePhone').placeholder=t.phone;
  document.getElementById('gateEmail').placeholder=t.email;
  document.getElementById('gateBtn').textContent=t.btn;
  document.getElementById('gateOk').textContent=t.ok;
  document.getElementById('gateInsta').textContent=t.insta;
  document.getElementById('exitH').textContent=t.exitH;
  document.getElementById('exitSub').textContent=t.exitSub;
  document.getElementById('exitEmail').placeholder=t.exitEmail;
  document.getElementById('exitBtn').textContent=t.exitBtn;
  document.getElementById('exitInsta').textContent=t.exitInsta;
  document.getElementById('exitOk').textContent=t.exitOk;
  document.querySelectorAll('.consent span').forEach(function(el){el.innerHTML=consentText[getLang()].label});
}
// tracking
function _sid(){var s=sessionStorage.getItem('b_sid');if(!s){s=Date.now().toString(36)+Math.random().toString(36).slice(2,7);sessionStorage.setItem('b_sid',s)};return s}
function post(name,data){return fetch('/api/events',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.assign({src:window._src,event:name,page:'business',lang:getLang(),sid:_sid(),ts:new Date().toISOString()},data||{}))})}
function ev(name,data){post(name,data).catch(function(){})}
ev('business_view');
// scroll gate
var gateEl=document.getElementById('scrollGate');
var gateShown=false;
window.addEventListener('scroll',function(){
  if(!gateShown&&window.scrollY>window.innerHeight*0.5){
    gateShown=true;gateEl.classList.add('show');ev('business_scroll_dashboard');
  }
},{ passive:true });
// also show gate on any tab click after a delay
document.addEventListener('click',function(e){
  var v=e.target.closest('[data-view]');
  if(v){setTimeout(function(){paintGate()},50);
    if(!gateShown){setTimeout(function(){gateShown=true;gateEl.classList.add('show')},800)}
  }
  var l=e.target.closest('[data-lang]');
  if(l)setTimeout(paintGate,50);
});
// gate form
document.getElementById('gateForm').addEventListener('submit',function(e){
  e.preventDefault();var ph=this.phone.value.trim(),em=this.email.value.trim();
  if(!ph||!em)return;sendLead(this,'business_lead',{phone:ph,email:em},document.getElementById('gateOk'),consentText[getLang()].err);
});
document.getElementById('gateInsta').addEventListener('click',function(){ev('business_lead',{method:'insta'})});
// exit intent
var _exitShown=false;
var _privacyAt=0;   // 개인정보 안내를 새 탭으로 볼 때는 이탈로 세지 않음
document.addEventListener('click',function(e){if(e.target.closest('.consent a'))_privacyAt=Date.now()});
function showExit(){if(Date.now()-_privacyAt<3000||_exitShown||sessionStorage.getItem('b_exit'))return;_exitShown=true;sessionStorage.setItem('b_exit','1');document.getElementById('exitModal').classList.add('show');ev('business_exit_show')}
document.getElementById('exitClose').addEventListener('click',function(){document.getElementById('exitModal').classList.remove('show')});
document.getElementById('exitForm').addEventListener('submit',function(e){
  e.preventDefault();var em=this.email.value.trim();if(!em)return;
  sendLead(this,'business_exit_lead',{email:em,method:'email'},document.getElementById('exitOk'),consentText[getLang()].err);
});
document.getElementById('exitInsta').addEventListener('click',function(){ev('business_exit_lead',{method:'insta'})});
document.addEventListener('mouseout',function(e){if(!e.relatedTarget&&e.clientY<5)showExit()});
document.addEventListener('visibilitychange',function(){if(document.hidden)showExit()});
paintGate();
// re-paint gate when lang changes (observe html lang attribute)
new MutationObserver(paintGate).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
})();
</script>
"""

        gate_html = gate_html.replace("__CONSENT__", json.dumps(CONSENT, ensure_ascii=False)).replace("__LEAD_JS__", LEAD_JS)

        # Assemble: inject modern.css + gate CSS before </head>, gate HTML before </body>
        html = base_html.replace("</head>", modern_block + gate_css + "</head>")
        html = html.replace("</body>", gate_html + "</body>")

        # Inline canada.js instead of external reference
        html = html.replace('<script defer src="canada.js"></script>',
                           f"<script defer>\n{canada_js}\n</script>")
        # Remove external modern.css link (already inlined above)
        html = html.replace('<link rel="stylesheet" href="modern.css">', '')

        cls._biz_html_cache = html
        return html

    def _business(self):
        """Serve the Figma Make dashboard with scroll-based blur gate for lead capture.
        Add ?dev=1 to bypass gate for development."""
        from urllib.parse import urlparse, parse_qs
        qs = parse_qs(urlparse(self.path).query)
        lang = self._pick_lang(qs)
        dev = qs.get("dev", ["0"])[0] == "1"
        if lang not in ("ko", "en"):
            lang = "ko"

        html = self._load_biz_html()
        if dev:
            # Strip gate + exit modal + gate JS for dev access
            gate_start = html.find('<!-- Scroll gate -->')
            if gate_start > 0:
                html = html[:gate_start] + '</body></html>'
        if lang == "en":
            html = html.replace('lang="ko"', 'lang="en"', 1)
            html = html.replace("let lang='ko'", "let lang='en'", 1)
        return self._send_html(html)

    def _main(self):
        """B2B landing + dashboard one-scroll page for ad funnels (/main?lang=ko&v=a)."""
        import re
        from urllib.parse import urlparse, parse_qs
        qs = parse_qs(urlparse(self.path).query)
        lang = self._pick_lang(qs)
        variant = qs.get("v", ["a"])[0]
        if lang not in ("ko", "en"):
            lang = "ko"
        if variant not in ("a", "b"):
            variant = "a"

        # --- i18n ---
        T = {
          "ko": {
            "title": "속눈썹 AR 체험으로 예약을 늘리세요",
            "hero_h": "고객이 직접 체험하고<br>바로 예약하는 시대",
            "hero_sub": "속눈썹 AR 체험 링크 하나로, 상담 시간은 줄이고 예약은 늘리세요.",
            "b1": "상담 시간 50% 감소",
            "b1_d": "고객이 미리 체험하고 오니까 상담이 절반으로 줄어요.",
            "b2": "예약 전 이탈 50% 감소",
            "b2_d": "직접 입혀보고 결정하니까 이탈이 반으로 줍니다.",
            "b3": "시술 후 불만 제로",
            "b3_d": "\u201c생각한 거랑 다르다\u201d \u2014 이제 없습니다.",
            "how_h": "이렇게 사용해요",
            "s1": "디자인 등록",
            "s1_d": "시술 사진을 올리면 AI가 AR 디자인으로 변환합니다.",
            "s2": "링크 공유",
            "s2_d": "인스타, 카카오, 예약 페이지에 체험 링크를 붙이세요.",
            "s3": "고객 체험 → 예약",
            "s3_d": "고객이 카메라로 미리 입혀보고, 맘에 들면 바로 예약.",
            "video_h": "고객 체험 영상",
            "video_soon": "영상 준비 중",
            "pricing_h": "요금",
            "pricing_plan": "PRO PLAN",
            "pricing_price": "무료",
            "pricing_period": "30일간 \u00b7 초기 고객 혜택",
            "pf1": "속눈썹 디자인 무제한 등록",
            "pf2": "고객 라이브 AR 체험",
            "pf3": "예약 전환 대시보드",
            "pf4": "고객 반응 리드 수집",
            "pf4_d": "클릭·체험률이 높은 디자인을 알려드려요.",
            "pf5": "인스타\u00b7예약 페이지 연동",
            "pf5_d": "페이지 이탈 없이 즉시 예약할 수 있도록 지원해요.",
            "pricing_cta": "무료로 시작하기",
            "dash_h": "대시보드 미리보기",
            "dash_sub": "실제 운영 화면을 스크롤해서 확인해 보세요",
            "float_cta": "무료로 시작하기",
            "app_preview": "고객이 보는 화면",
            "owner_feats": "사장님이 설정하는 것",
            "hero_h_b": "상담 시간 · 이탈률<br>둘 다 50% 감소",
            "hero_sub_b": "고객이 내 디자인을 라이브로 체험하고 예약해요.",
            "hero_cta_b": "30일 무료 체험",
          },
          "en": {
            "title": "Boost bookings with AR lash try-on",
            "hero_h": "Customers try first,<br>then book instantly",
            "hero_sub": "One AR try-on link \u2014 cut consultation time and boost bookings.",
            "b1": "Consultation time cut 50%",
            "b1_d": "Customers arrive prepared \u2014 consultations drop by half.",
            "b2": "Pre-booking drop-off down 50%",
            "b2_d": "They try it on, decide, and book \u2014 half the hesitation gone.",
            "b3": "Zero post-service complaints",
            "b3_d": "\u201cNot what I expected\u201d \u2014 gone for good.",
            "how_h": "How it works",
            "s1": "Upload designs",
            "s1_d": "Upload a service photo \u2014 AI converts it into an AR design.",
            "s2": "Share the link",
            "s2_d": "Add the try-on link to Instagram, KakaoTalk, or your booking page.",
            "s3": "Customers try \u2192 book",
            "s3_d": "They preview lashes on camera and book their favorite instantly.",
            "video_h": "Customer experience",
            "video_soon": "Video coming soon",
            "pricing_h": "Pricing",
            "pricing_plan": "PRO PLAN",
            "pricing_price": "Free",
            "pricing_period": "for 30 days \u00b7 Early customer offer",
            "pf1": "Unlimited lash design uploads",
            "pf2": "Customer live AR try-on",
            "pf3": "Booking conversion dashboard",
            "pf4": "Customer lead collection",
            "pf4_d": "See which designs get the most clicks and try-ons.",
            "pf5": "Instagram & booking page integration",
            "pf5_d": "Customers book instantly without leaving the page.",
            "pricing_cta": "Start for free",
            "dash_h": "Dashboard preview",
            "dash_sub": "Scroll through the actual management interface",
            "float_cta": "Start for free",
            "app_preview": "What customers see",
            "owner_feats": "What you set up",
            "hero_h_b": "Consultation &amp; drop-off<br>both down 50%",
            "hero_sub_b": "Customers try your designs live and book.",
            "hero_cta_b": "Free for 30 days",
          },
        }[lang]

        # --- Extract parts from business dashboard HTML ---
        biz = self._load_biz_html()

        # All <style> blocks (original + modern.css + gate CSS)
        biz_styles = '\n'.join(re.findall(r'<style[^>]*>.*?</style>', biz, re.DOTALL))

        # Dashboard body: from <div class="app"> to just before <!-- Scroll gate -->
        dash_body = biz[biz.index('<div class="app">'):biz.index('<!-- Scroll gate -->')]
        if lang == "en":
            dash_body = dash_body.replace("let lang='ko'", "let lang='en'", 1)

        # Gate + exit modal + gate JS
        gate = biz[biz.index('<!-- Scroll gate -->'):biz.index('</body>')]
        gate = gate.replace("page:'business'", "page:'main',variant:'" + variant + "'")
        gate = gate.replace("ev('business_view');", "")
        # Gate trigger: show after scrolling 1 viewport into dashboard section
        gate = gate.replace(
            "window.scrollY>window.innerHeight*0.5",
            "(function(){var d=document.getElementById('dashSection');"
            "return d&&window.scrollY>d.offsetTop+window.innerHeight})()"
        )
        # Allow gate to be dismissed and re-triggered on further scroll
        gate = gate.replace(
            "gateShown=true;gateEl.classList.add('show')",
            "gateEl.classList.add('show')"
        )
        # Remove tab-click auto-gate (let users explore dashboard freely)
        gate = gate.replace(
            "if(!gateShown){setTimeout(function(){gateShown=true;gateEl.classList.add('show')},800)}",
            ""
        )
        gate = gate.replace("business_scroll_dashboard", "main_scroll_gate")
        gate = gate.replace("business_lead", "main_lead")
        gate = gate.replace("business_exit_show", "main_exit_show")
        gate = gate.replace("business_exit_lead", "main_exit_lead")
        gate = gate.replace("'b_sid'", "'m_sid'")
        gate = gate.replace("'b_exit'", "'m_exit'")
        # Add close button to gate
        gate = gate.replace(
            '<div class="gate" id="gateBox">',
            '<div class="gate" id="gateBox"><button class="gate-close" id="gateClose">&times;</button>'
        )
        # Remove phone input from gate (email only)
        gate = gate.replace(
            '<input type="tel" name="phone" id="gatePhone" required>\n', ''
        )
        # Fix gate form submit: email only (no phone check)
        gate = gate.replace(
            "var ph=this.phone.value.trim(),em=this.email.value.trim();\n"
            "  if(!ph||!em)return;sendLead(this,'main_lead',{phone:ph,email:em},",
            "var em=this.email.value.trim();\n"
            "  if(!em)return;sendLead(this,'main_lead',{email:em},"
        )
        # Remove gatePhone reference from paintGate (element was removed)
        gate = gate.replace(
            "document.getElementById('gatePhone').placeholder=t.phone;\n", ""
        )
        # Update gate text
        gate = gate.replace(
            "email:'이메일'",
            "email:'이메일 입력하기'"
        )
        gate = gate.replace(
            "btn:'최초 고객으로 시작하기'",
            "btn:'출시시 안내 드려요'"
        )
        gate = gate.replace(
            "insta:'인스타 팔로우로 소식 받기'",
            "insta:'인스타그램 팔로우하기'"
        )
        gate = gate.replace(
            "exitInsta:'인스타 팔로우하기'",
            "exitInsta:'인스타그램 팔로우하기'"
        )
        # Force spacing on insta buttons
        gate = gate.replace(
            '<a class="gate-insta"',
            '<a class="gate-insta" style="margin-top:24px"'
        )

        # --- Landing CSS (plain string — no f-string escaping needed) ---
        landing_css = """<style id="landing">
.landing-nav{display:flex;align-items:center;justify-content:space-between;padding:16px 20px;position:sticky;top:0;z-index:50;background:rgba(244,244,242,.85);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border-bottom:1px solid rgba(0,0,0,.08)}
.landing-nav .ln-logo{font:900 20px/1 var(--display,'Geist',sans-serif);letter-spacing:-.055em;color:var(--ink,#0d0e0f);text-decoration:none}
.landing-nav .ln-logo::after{content:'\\00AE';font:12px var(--mono,'Geist Mono',monospace);vertical-align:top;margin-left:3px}
.ln-lang{display:flex;gap:4px}
.ln-lang button{border:1px solid var(--line,#d1d4cc);background:transparent;min-height:34px;padding:0 12px;font:12px var(--mono);color:var(--muted,#60645d);cursor:pointer}
.ln-lang button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.ln-wrap{max-width:720px;margin:0 auto;padding:0 20px}
.ln-hero{padding:48px 0 36px;text-align:center}
.ln-hero h1{font:900 clamp(32px,7vw,52px)/1.12 var(--display);letter-spacing:-.05em;margin:0}
:lang(ko) .ln-hero h1{font-family:'Pretendard',var(--display);font-weight:800;letter-spacing:-.04em}
.ln-hero p{margin:16px auto 0;max-width:480px;font:15px/1.75 var(--ui);color:var(--muted)}
.ln-hero-cta{display:inline-block;margin-top:28px;height:52px;line-height:52px;padding:0 36px;background:var(--ink);color:#fff;font:600 15px var(--ui);border:0;cursor:pointer;text-decoration:none}
.ln-hero-cta:hover{background:var(--green)}
.ln-benefits{padding:36px 0;border-top:1px solid var(--line)}
.ln-bgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:24px}
.ln-bcard{padding:28px 24px;background:var(--paper,#fff);border:1px solid var(--line)}
.ln-bcard h3{font:700 16px/1.3 var(--display);letter-spacing:-.03em;margin:0 0 8px}
:lang(ko) .ln-bcard h3{font-family:'Pretendard',var(--display)}
.ln-bcard p{font:13px/1.7 var(--ui);color:var(--muted);margin:0}
.ln-how{padding:36px 0;border-top:1px solid var(--line)}
.ln-sh{font:900 clamp(22px,4vw,30px)/1.2 var(--display);letter-spacing:-.04em;margin:0 0 20px}
:lang(ko) .ln-sh{font-family:'Pretendard',var(--display);font-weight:800}
.ln-steps{display:grid;gap:10px}
.ln-step{display:flex;gap:12px;padding:14px;background:var(--paper);border:1px solid var(--line)}
.ln-sn{font:700 16px var(--mono);color:var(--green,#356f00);flex-shrink:0;width:28px}
.ln-step h4{font:600 13px/1.4 var(--ui);margin:0 0 2px}
:lang(ko) .ln-step h4{font-family:'Pretendard',var(--ui)}
.ln-step p{font:12px/1.6 var(--ui);color:var(--muted);margin:0}
.ln-how-duo{display:grid;grid-template-columns:auto 1fr;gap:36px;align-items:center}
.ln-how-duo .ln-steps{margin:0}
.ln-how-phone{text-align:center}
.ln-how-phone p{font:11px var(--mono);color:var(--muted);margin:0 0 10px;text-transform:uppercase;letter-spacing:.06em}
@media(max-width:680px){.ln-how-duo{grid-template-columns:1fr;justify-items:center}}
.ln-pricing{padding:36px 0;border-top:1px solid var(--line);max-width:480px;margin:0 auto}
.ln-feats-h{font:600 15px/1.4 var(--ui);color:var(--ink);margin:0 0 16px}
:lang(ko) .ln-feats-h{font-family:'Pretendard',var(--ui)}
.ln-pfeats{list-style:none;padding:0;margin:0 0 20px;text-align:left}
.ln-pfeats li{padding:8px 0;border-bottom:1px solid var(--line);font:14px/1.6 var(--ui);color:var(--ink)}
.ln-pfeats li::before{content:'\\2713  ';color:var(--green);font-weight:700}
.ln-pcta{display:block;width:100%;height:52px;background:var(--ink);border:0;color:#fff;font:600 15px var(--ui);cursor:pointer}
.ln-pcta:hover{background:var(--green)}
.ln-duo{display:grid;grid-template-columns:auto 1fr;gap:40px;align-items:center;padding:36px 0;border-top:1px solid var(--line)}
.ln-duo-phone{text-align:center}
.ln-duo-phone p{font:12px var(--mono);color:var(--muted);margin:0 0 12px;text-transform:uppercase;letter-spacing:.06em}
.ln-phone{width:240px;height:460px;background:#1a1a1a;border-radius:36px;overflow:hidden;box-shadow:0 2px 0 #333,0 4px 0 #222,0 20px 50px rgba(0,0,0,.25),0 2px 6px rgba(0,0,0,.1);padding:8px}
.ln-phone iframe{width:100%;height:100%;border:0;border-radius:28px;background:#fff}
.ln-duo-feats h3{font:600 15px/1.4 var(--ui);color:var(--ink);margin:0 0 16px}
:lang(ko) .ln-duo-feats h3{font-family:'Pretendard',var(--ui)}
@media(max-width:680px){.ln-duo{grid-template-columns:1fr;justify-items:center;gap:24px}.ln-duo-feats{text-align:center;width:100%}}
.ln-trans{padding:40px 0 24px;text-align:center;border-top:1px solid var(--line)}
.ln-trans p{font:13px var(--mono);color:var(--muted);margin:0}
.ln-arr{font-size:24px;color:var(--muted);display:block;margin-top:16px}
.gate-close{position:absolute;top:10px;right:10px;background:transparent;border:0;font-size:18px;color:var(--muted);cursor:pointer;width:32px;height:32px;min-height:0;z-index:2}
.gate-insta{display:flex!important;align-items:center!important;justify-content:center!important;height:46px!important;line-height:normal!important}
.scroll-gate .gate{position:relative}
.dashboard-embed{position:relative;padding-top:40px;border-top:1px solid var(--line)}
.dashboard-embed .app{min-height:auto;height:auto}
.dashboard-embed .side{position:static;height:auto}
.float-bar{position:fixed;bottom:0;left:0;right:0;z-index:30;background:rgba(13,14,15,.95);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);padding:12px 20px;display:flex;align-items:center;justify-content:center;transform:translateY(100%);transition:transform .3s ease}
.float-bar.show{transform:translateY(0)}
.float-bar button{height:44px;padding:0 32px;background:var(--green);border:0;color:#fff;font:600 14px var(--ui);cursor:pointer}
.float-bar button:hover{background:#2a5900}
@keyframes ln-up{from{opacity:0;transform:translateY(8px);filter:blur(2px)}to{opacity:1;transform:none;filter:none}}
.ln-reveal{opacity:0}
.ln-reveal.ln-visible{animation:ln-up .5s ease both}
.ln-stagger.ln-visible>:nth-child(1){animation-delay:0s}
.ln-stagger.ln-visible>:nth-child(2){animation-delay:.06s}
.ln-stagger.ln-visible>:nth-child(3){animation-delay:.12s}
.ln-stagger.ln-visible>:nth-child(4){animation-delay:.18s}
.ln-stagger.ln-visible>:nth-child(5){animation-delay:.24s}
.ln-stagger.ln-visible>*{opacity:0;animation:ln-up .5s ease both}
@media(prefers-reduced-motion:reduce){.ln-reveal,.ln-stagger>*{animation:none!important;opacity:1!important}}
@media(max-width:680px){.ln-bgrid{grid-template-columns:1fr}.ln-hero{padding:36px 0 28px}}
</style>"""

        # --- Tracking JS (plain string with placeholder replacement) ---
        tracking_js = """<script>
(function(){
var variant='__V__',lang='__L__';
function _sid(){var s=sessionStorage.getItem('m_sid');if(!s){s=Date.now().toString(36)+Math.random().toString(36).slice(2,7);sessionStorage.setItem('m_sid',s)};return s}
function ev(name,data){fetch('/api/events',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.assign({src:window._src,event:name,page:'main',lang:lang,variant:variant,sid:_sid(),ts:new Date().toISOString()},data||{}))}).catch(function(){})}
ev('main_view');
// scroll-reveal (portfolio stagger-in pattern)
if(!window.matchMedia('(prefers-reduced-motion:reduce)').matches){
  var rio=new IntersectionObserver(function(entries){entries.forEach(function(e){if(e.isIntersecting){e.target.classList.add('ln-visible');rio.unobserve(e.target)}})},{threshold:0.15});
  document.querySelectorAll('.ln-reveal,.ln-stagger').forEach(function(el){rio.observe(el)});
}else{document.querySelectorAll('.ln-reveal,.ln-stagger').forEach(function(el){el.classList.add('ln-visible')})}
var tracked={};
function trackOnce(id,evName){if(tracked[id])return;var el=document.getElementById(id);if(el&&window.scrollY+window.innerHeight>el.offsetTop+100){tracked[id]=true;ev(evName)}}
window.addEventListener('scroll',function(){
  trackOnce('benefitsSection','main_scroll_benefits');
  trackOnce('pricingSection','main_scroll_pricing');
  trackOnce('dashSection','main_scroll_dashboard');
  var hero=document.getElementById('heroSection'),bar=document.getElementById('floatBar'),gate=document.getElementById('scrollGate');
  if(hero&&bar){var pastHero=window.scrollY>hero.offsetTop+hero.offsetHeight;var gateVis=gate&&gate.classList.contains('show');bar.classList.toggle('show',pastHero&&!gateVis)}
},{passive:true});
var pCta=document.getElementById('pricingCta');if(pCta)pCta.addEventListener('click',function(){var g=document.getElementById('scrollGate');if(g){g.classList.add('show');ev('main_pricing_cta',{cta:'pricing'})}});
var hCta=document.getElementById('heroCta');if(hCta)hCta.addEventListener('click',function(){var g=document.getElementById('scrollGate');if(g){g.classList.add('show');ev('main_hero_cta',{cta:'hero'})}});
document.getElementById('floatCta').addEventListener('click',function(){var g=document.getElementById('scrollGate');if(g){g.classList.add('show');ev('main_float_cta',{cta:'float'})}});
var gateClose=document.getElementById('gateClose');
var gateDismissY=0;
if(gateClose)gateClose.addEventListener('click',function(){var g=document.getElementById('scrollGate');if(g){g.classList.remove('show');gateDismissY=window.scrollY}});
window.addEventListener('scroll',function(){var g=document.getElementById('scrollGate');if(g&&!g.classList.contains('show')&&gateDismissY>0&&window.scrollY>gateDismissY+window.innerHeight){g.classList.add('show');gateDismissY=0}},{passive:true});
document.querySelectorAll('[data-mlang]').forEach(function(btn){btn.addEventListener('click',function(){var u=new URL(window.location);u.searchParams.set('lang',this.dataset.mlang);window.location=u.toString()})});
document.addEventListener('click',function(e){var l=e.target.closest('[data-lang]');if(l){e.preventDefault();e.stopPropagation();var u=new URL(window.location);u.searchParams.set('lang',l.dataset.lang);window.location=u.toString()}},true);
document.querySelectorAll('a[href*="instagram"]').forEach(function(a){a.addEventListener('click',function(){ev('main_insta',{location:a.closest('.scroll-gate')?'gate':a.closest('.modal-bg')?'exit':'other'})})});
})();
</script>""".replace("__V__", variant).replace("__L__", lang)

        # --- Landing HTML (variant-branched) ---
        ko_on = "on" if lang == "ko" else ""
        en_on = "on" if lang == "en" else ""

        nav_html = f"""<div class="landing-nav">
<a href="/business?lang={lang}" class="ln-logo">LASH PRO</a>
<div class="ln-lang">
<button data-mlang="ko" class="{ko_on}">KO</button>
<button data-mlang="en" class="{en_on}">EN</button>
</div>
</div>"""

        features_html = f"""<section class="ln-pricing ln-reveal" id="pricingSection">
<h3 class="ln-feats-h">{T["owner_feats"]}</h3>
<ul class="ln-pfeats ln-stagger">
<li>{T["pf1"]}</li>
<li>{T["pf2"]}</li>
<li>{T["pf3"]}</li>
<li>{T["pf4"]}</li>
<li>{T["pf5"]}</li>
</ul>
<button class="ln-pcta" id="pricingCta">{T["pricing_cta"]}</button>
</section>"""

        trans_html = f"""<section class="ln-trans ln-reveal">
<h2 class="ln-sh">{T["dash_h"]}</h2>
<p>{T["dash_sub"]}</p>
<span class="ln-arr">\u2193</span>
</section>"""

        duo_html_b = f"""<section class="ln-duo ln-reveal" id="pricingSection">
<div class="ln-duo-phone">
<p>{T["app_preview"]}</p>
<div class="ln-phone"><iframe src="/waitlist?lang={lang}" loading="lazy"></iframe></div>
</div>
<div class="ln-duo-feats">
<h3>{T["owner_feats"]}</h3>
<ul class="ln-pfeats ln-stagger">
<li>{T["pf1"]}</li>
<li>{T["pf2"]}</li>
<li>{T["pf3"]}</li>
<li>{T["pf4"]}</li>
<li>{T["pf5"]}</li>
</ul>
<button class="ln-pcta" id="pricingCta">{T["pricing_cta"]}</button>
</div>
</section>"""

        if variant == "b":
            # B: short — Hero(다른 카피 + CTA) → Duo(폰+기능) → Dashboard
            landing_html = f"""
{nav_html}
<div class="ln-wrap">
<section class="ln-hero" id="heroSection">
<h1>{T["hero_h_b"]}</h1>
<p>{T["hero_sub_b"]}</p>
<button class="ln-hero-cta" id="heroCta">{T["hero_cta_b"]}</button>
</section>
{duo_html_b}
{trans_html}
</div>
"""
        else:
            # A: full — Hero → Benefits → How it works + Phone → Features → Dashboard
            landing_html = f"""
{nav_html}
<div class="ln-wrap">
<section class="ln-hero" id="heroSection">
<h1>{T["hero_h"]}</h1>
<p>{T["hero_sub"]}</p>
</section>
<section class="ln-benefits ln-reveal" id="benefitsSection">
<div class="ln-bgrid ln-stagger">
<div class="ln-bcard"><h3>{T["b1"]}</h3><p>{T["b1_d"]}</p></div>
<div class="ln-bcard"><h3>{T["b2"]}</h3><p>{T["b2_d"]}</p></div>
<div class="ln-bcard"><h3>{T["b3"]}</h3><p>{T["b3_d"]}</p></div>
</div>
</section>
<section class="ln-how ln-reveal" id="howSection">
<h2 class="ln-sh">{T["how_h"]}</h2>
<div class="ln-how-duo">
<div class="ln-how-phone">
<p>{T["app_preview"]}</p>
<div class="ln-phone"><iframe src="/waitlist?lang={lang}" loading="lazy"></iframe></div>
</div>
<div class="ln-steps ln-stagger">
<div class="ln-step"><span class="ln-sn">01</span><div><h4>{T["s1"]}</h4><p>{T["s1_d"]}</p></div></div>
<div class="ln-step"><span class="ln-sn">02</span><div><h4>{T["s2"]}</h4><p>{T["s2_d"]}</p></div></div>
<div class="ln-step"><span class="ln-sn">03</span><div><h4>{T["s3"]}</h4><p>{T["s3_d"]}</p></div></div>
<div class="ln-step"><span class="ln-sn">04</span><div><h4>{T["pf4"]}</h4><p>{T["pf4_d"]}</p></div></div>
<div class="ln-step"><span class="ln-sn">05</span><div><h4>{T["pf5"]}</h4><p>{T["pf5_d"]}</p></div></div>
</div>
</div>
</section>
{trans_html}
</div>
"""

        float_html = f'<div class="float-bar" id="floatBar"><button id="floatCta">{T["float_cta"]}</button></div>'

        # --- GA4 + universal click tracking ---
        ga4_id = "G-N4YRH5Q9LP"  # TODO: replace with real GA4 measurement ID
        ga4_js = f"""<script async src="https://www.googletagmanager.com/gtag/js?id={ga4_id}"></script>
<script>window.dataLayer=window.dataLayer||[];function gtag(){{dataLayer.push(arguments)}}gtag('js',new Date());gtag('config','{ga4_id}',{{page_title:'main',custom_map:{{dimension1:'variant',dimension2:'lang'}}}});gtag('set',{{variant:'{variant}',lang:'{lang}'}});</script>"""

        if APP_ENV != "prod":
            ga4_js = ""

        click_track_js = """<script>
(function(){
function sec(el){var s=el.closest('section,.landing-nav,.float-bar,.scroll-gate,.modal-bg,.dashboard-embed');if(!s)return'unknown';return s.id||s.className.split(/\\s/)[0]||'unknown'}
function label(el){return(el.textContent||'').trim().slice(0,40)||el.id||el.className.split(/\\s/)[0]||el.tagName}
document.addEventListener('click',function(e){
  var t=e.target.closest('a,button,[data-view],[data-lang],[data-mlang]');
  if(!t)return;
  var d={el:t.tagName.toLowerCase(),id:t.id||undefined,text:label(t),section:sec(t),href:t.href||undefined};
  // self-hosted event
  fetch('/api/events',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({src:window._src,event:'click',page:'main',lang:document.documentElement.lang,variant:'__V__',sid:sessionStorage.getItem('m_sid')||'',ts:new Date().toISOString(),click:d})}).catch(function(){});
  // GA4 event
  if(typeof gtag==='function')gtag('event','click',{event_category:d.section,event_label:d.text,element_id:d.id,element_tag:d.el});
});
})();
</script>""".replace("__V__", variant)

        # --- Assemble full page ---
        html = f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Lash Pro \u2014 {T["title"]}</title>
{ga4_js}
{biz_styles}
{landing_css}
</head><body>
{landing_html}
<section class="dashboard-embed" id="dashSection">
{dash_body}
</section>
{gate}
{float_html}
{tracking_js}
{click_track_js}
</body></html>"""

        return self._send_html(html)

    def _demo(self):
        """Demo page: business intro → dashboard preview → blur gate + lead capture."""
        from urllib.parse import urlparse, parse_qs
        qs = parse_qs(urlparse(self.path).query)
        lang = self._pick_lang(qs)
        if lang not in ("ko", "en"):
            lang = "ko"

        t = {
            "ko": {
                "h1": "고객이 직접 체험하고\n예약하는 시대",
                "sub": "속눈썹 AR 체험 링크 하나로, 상담 없이도 예약이 완성됩니다.",
                "what_h": "어떤 서비스인가요?",
                "what_p": "고객에게 우리 샵의 체험 링크를 보내면, 카메라로 속눈썹 디자인을 실시간 체험하고 바로 예약합니다.",
                "flow_h": "고객 사용 흐름",
                "f1": "샵에서 체험 링크 전송",
                "f2": "고객이 카메라로 디자인 체험",
                "f3": "마음에 드는 디자인 선택 → 예약",
                "impact_h": "예상 임팩트",
                "i1_n": "10", "i1_u": "분", "i1_l": "상담 시간", "i1_d": "30분 → 10분",
                "i2_n": "0", "i2_u": "건", "i2_l": "시술 후 불만", "i2_d": "미리 확인하니까",
                "i3_n": "2", "i3_u": "배", "i3_l": "예약 전환", "i3_d": "체험 → 바로 예약",
                "dash_h": "샵 대시보드 미리보기",
                "dash_menu1": "디자인 관리",
                "dash_menu2": "예약 현황",
                "dash_menu3": "고객 체험 로그",
                "dash_menu4": "매출 분석",
                "dash_row1": "내추럴 C컬", "dash_v1": "체험 42회", "dash_b1": "예약 12건",
                "dash_row2": "글래머 볼륨", "dash_v2": "체험 38회", "dash_b2": "예약 9건",
                "dash_row3": "캣아이", "dash_v3": "체험 25회", "dash_b3": "예약 7건",
                "dash_row4": "돌리 풍성", "dash_v4": "체험 18회", "dash_b4": "예약 4건",
                "gate_h": "서비스 준비 중이에요",
                "gate_p": "연락처를 남겨주시면 최초 고객용 무료 체험을 제공하고,\n출시 소식을 가장 먼저 보내드려요.",
                "gate_phone": "가게 전화번호",
                "gate_email": "이메일",
                "gate_btn": "무료 체험 신청하기",
                "gate_ok": "신청 완료! 출시되면 가장 먼저 연락드릴게요.",
            },
            "en": {
                "h1": "Customers try first,\nthen book",
                "sub": "One AR try-on link — bookings happen without lengthy consultations.",
                "what_h": "What is this?",
                "what_p": "Send your salon's try-on link to clients. They preview lash designs on camera and book their favorite — instantly.",
                "flow_h": "Customer journey",
                "f1": "Salon sends try-on link",
                "f2": "Customer tries designs on camera",
                "f3": "Picks a design → books appointment",
                "impact_h": "Expected impact",
                "i1_n": "10", "i1_u": "min", "i1_l": "Consultation", "i1_d": "30 → 10 min",
                "i2_n": "0", "i2_u": "", "i2_l": "Complaints", "i2_d": "They previewed first",
                "i3_n": "2", "i3_u": "x", "i3_l": "Booking rate", "i3_d": "Try-on → book",
                "dash_h": "Dashboard preview",
                "dash_menu1": "Designs",
                "dash_menu2": "Bookings",
                "dash_menu3": "Try-on logs",
                "dash_menu4": "Revenue",
                "dash_row1": "Natural C-curl", "dash_v1": "42 try-ons", "dash_b1": "12 bookings",
                "dash_row2": "Glamour Volume", "dash_v2": "38 try-ons", "dash_b2": "9 bookings",
                "dash_row3": "Cat Eye", "dash_v3": "25 try-ons", "dash_b3": "7 bookings",
                "dash_row4": "Dolly Full", "dash_v4": "18 try-ons", "dash_b4": "4 bookings",
                "gate_h": "We're still building",
                "gate_p": "Leave your contact info — we'll give you a free trial\nas one of our first partners, plus launch updates.",
                "gate_phone": "Studio phone number",
                "gate_email": "Email",
                "gate_btn": "Get free trial",
                "gate_ok": "You're in! We'll reach out first when we launch.",
            },
        }[lang]

        html = f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Lash Pro — Demo</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700;900&family=Geist+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.css');
*{{box-sizing:border-box;margin:0;padding:0}}
:root{{--ink:#0d0e0f;--muted:#60645d;--bg:#f4f4f2;--paper:#fff;--green:#356f00;--line:#d1d4cc;--ui:'Geist','Inter','Pretendard',sans-serif;--display:'Geist','Inter Tight','Pretendard',sans-serif;--mono:'Geist Mono','Pretendard',monospace}}
body{{font:14px/1.65 var(--ui);background:var(--bg);color:var(--ink);min-height:100dvh;-webkit-font-smoothing:antialiased;overflow-x:hidden}}
a{{color:inherit;text-decoration:none}}
.top{{display:flex;align-items:center;justify-content:space-between;padding:16px 20px;position:sticky;top:0;z-index:20;background:rgba(244,244,242,.8);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border-bottom:1px solid rgba(0,0,0,.08)}}
.logo{{font:900 18px/1 var(--display);letter-spacing:-.055em}}
.back{{font:13px var(--mono);color:var(--muted)}}
.wrap{{max-width:520px;margin:0 auto;padding:40px 20px 120px}}
/* hero */
.demo-h1{{font:800 clamp(28px,6vw,38px)/1.15 var(--display);letter-spacing:-.05em}}
:lang(ko) .demo-h1{{font-family:'Pretendard',var(--display);letter-spacing:-.04em}}
.demo-sub{{margin:12px 0 0;color:var(--muted);font-size:14px;line-height:1.7}}
/* sections */
.sec{{margin-top:36px}}
.sec-h{{font:700 16px/1.3 var(--display);letter-spacing:-.03em;margin:0 0 16px;padding-bottom:10px;border-bottom:1px solid var(--line)}}
:lang(ko) .sec-h{{font-family:'Pretendard',var(--display)}}
.what-p{{font-size:14px;line-height:1.75;color:var(--muted)}}
/* flow steps */
.flow{{display:grid;gap:10px}}
.fl{{display:flex;align-items:center;gap:14px;padding:14px 16px;background:rgba(255,255,255,.45);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,.4);border-radius:14px;font-size:14px}}
.fl .sn{{width:28px;height:28px;display:flex;align-items:center;justify-content:center;background:var(--green);color:white;font:700 13px var(--mono);border-radius:8px;flex-shrink:0}}
/* impact stats */
.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:0;margin-top:16px}}
.stat{{padding:0 16px}}
.stat:first-child{{padding-left:0}}
.stat:last-child{{border-right:0}}
.stat+.stat{{border-left:1px solid var(--line)}}
.stat span{{display:block;font:11px/1.6 var(--mono);color:var(--muted);text-transform:uppercase}}
.stat strong{{display:block;font:900 clamp(28px,6vw,40px)/1.1 var(--display);letter-spacing:-.06em;margin-top:8px}}
.stat strong i{{font-style:normal;font:500 14px var(--mono)}}
.stat:last-child strong{{color:var(--green)}}
.stat small{{display:block;font:11px/1.5 var(--mono);color:var(--green);margin-top:6px}}
/* dashboard mock */
.dash{{margin-top:16px;border:1px solid var(--line);border-radius:16px;overflow:hidden;background:var(--paper)}}
.dash-nav{{display:flex;border-bottom:1px solid var(--line);font:12px var(--mono)}}
.dash-nav span{{flex:1;padding:10px 0;text-align:center;color:var(--muted)}}
.dash-nav span:first-child{{color:var(--ink);font-weight:600;border-bottom:2px solid var(--green)}}
.dash-row{{display:grid;grid-template-columns:1fr auto auto;gap:8px;padding:14px 16px;border-bottom:1px solid rgba(0,0,0,.04);font-size:13px;align-items:center}}
.dash-row:last-child{{border-bottom:0}}
.dash-row b{{font-weight:600}}
.dash-row .dv{{color:var(--muted);font:12px var(--mono)}}
.dash-row .db{{color:var(--green);font:12px var(--mono);font-weight:600}}
/* blur gate */
.blur-zone{{position:relative;margin-top:-1px}}
.blur-zone::before{{content:'';position:absolute;top:-100px;left:-20px;right:-20px;bottom:0;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);background:linear-gradient(to bottom,rgba(244,244,242,0) 0%,rgba(244,244,242,.65) 25%,rgba(244,244,242,.92) 100%);z-index:1;pointer-events:none}}
.gate{{position:relative;z-index:2;padding:28px 20px;background:rgba(255,255,255,.65);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border:1px solid rgba(255,255,255,.5);border-radius:18px;text-align:center;margin-top:-30px}}
.gate h3{{font:700 18px/1.3 var(--display);letter-spacing:-.03em;margin:0 0 8px}}
:lang(ko) .gate h3{{font-family:'Pretendard',var(--display)}}
.gate>p{{font-size:13px;color:var(--muted);line-height:1.7;white-space:pre-line;margin:0 0 20px}}
.gate input{{display:block;width:100%;height:44px;padding:0 14px;border:1px solid var(--line);background:rgba(255,255,255,.7);font:14px var(--ui);color:var(--ink);margin-bottom:10px;outline:none;border-radius:10px;text-align:left}}
.gate input:focus{{border-color:var(--green)}}
.gate input::placeholder{{color:#a0a399}}
.gate button{{display:block;width:100%;height:46px;background:var(--green);border:0;color:white;font:600 14px var(--ui);cursor:pointer;border-radius:12px}}
.gate button:hover{{background:#2a5900}}
.gate-ok{{display:none;padding:16px;background:rgba(229,234,220,.6);color:#2d4c1a;font:500 14px/1.5 var(--ui);border-radius:10px;margin-top:10px}}
.gate-ok.show{{display:block}}
.gate form.hide{{display:none}}
@media(max-width:420px){{.stats{{grid-template-columns:1fr;gap:14px}}.stat+.stat{{border-left:0;border-top:1px solid var(--line);padding:14px 0 0}}}}
</style></head><body>
<nav class="top"><a href="/business?lang={lang}" class="logo">LASH PRO</a><a href="/business?lang={lang}" class="back">{"← 돌아가기" if lang == "ko" else "← Back"}</a></nav>
<div class="wrap">

<h1 class="demo-h1">{t["h1"].replace(chr(10),"<br>")}</h1>
<p class="demo-sub">{t["sub"]}</p>

<div class="sec">
<h2 class="sec-h">{t["what_h"]}</h2>
<p class="what-p">{t["what_p"]}</p>
</div>

<div class="sec">
<h2 class="sec-h">{t["flow_h"]}</h2>
<div class="flow">
<div class="fl"><span class="sn">1</span><span>{t["f1"]}</span></div>
<div class="fl"><span class="sn">2</span><span>{t["f2"]}</span></div>
<div class="fl"><span class="sn">3</span><span>{t["f3"]}</span></div>
</div>
</div>

<div class="sec">
<h2 class="sec-h">{t["impact_h"]}</h2>
<div class="stats">
<div class="stat"><span>{t["i1_l"]}</span><strong>{t["i1_n"]}<i>{t["i1_u"]}</i></strong><small>{t["i1_d"]}</small></div>
<div class="stat"><span>{t["i2_l"]}</span><strong>{t["i2_n"]}<i>{t["i2_u"]}</i></strong><small>{t["i2_d"]}</small></div>
<div class="stat"><span>{t["i3_l"]}</span><strong>{t["i3_n"]}<i>{t["i3_u"]}</i></strong><small>{t["i3_d"]}</small></div>
</div>
</div>

<div class="sec">
<h2 class="sec-h">{t["dash_h"]}</h2>
<div class="dash">
<div class="dash-nav"><span>{t["dash_menu1"]}</span><span>{t["dash_menu2"]}</span><span>{t["dash_menu3"]}</span><span>{t["dash_menu4"]}</span></div>
<div class="dash-row"><b>{t["dash_row1"]}</b><span class="dv">{t["dash_v1"]}</span><span class="db">{t["dash_b1"]}</span></div>
<div class="dash-row"><b>{t["dash_row2"]}</b><span class="dv">{t["dash_v2"]}</span><span class="db">{t["dash_b2"]}</span></div>
<div class="blur-zone">
<div class="dash-row"><b>{t["dash_row3"]}</b><span class="dv">{t["dash_v3"]}</span><span class="db">{t["dash_b3"]}</span></div>
<div class="dash-row"><b>{t["dash_row4"]}</b><span class="dv">{t["dash_v4"]}</span><span class="db">{t["dash_b4"]}</span></div>
<div class="gate">
<h3>{t["gate_h"]}</h3>
<p>{t["gate_p"]}</p>
<form id="gateForm" onsubmit="return submitGate(event)">
<input type="tel" name="phone" placeholder="{t["gate_phone"]}" required>
<input type="email" name="email" placeholder="{t["gate_email"]}" required>
<button type="submit">{t["gate_btn"]}</button>
</form>
<div class="gate-ok" id="gateOk">{t["gate_ok"]}</div>
</div>
</div>
</div>
</div>

</div>
<script>
function _sid(){{var s=sessionStorage.getItem("wl_sid");if(!s){{s=Date.now().toString(36)+Math.random().toString(36).slice(2,7);sessionStorage.setItem("wl_sid",s)}};return s}}
function ev(name,data){{fetch("/api/events",{{method:"POST",headers:{{"Content-Type":"application/json"}},body:JSON.stringify(Object.assign({{event:name,page:"demo",lang:"{lang}",sid:_sid(),ts:new Date().toISOString()}},data||{{}}))}}).catch(function(){{}})}}
ev("demo_view");
function submitGate(e){{e.preventDefault();var f=e.target;var phone=f.phone.value.trim();var email=f.email.value.trim();if(!phone||!email)return false;ev("demo_lead",{{phone:phone,email:email}});f.classList.add("hide");document.getElementById("gateOk").classList.add("show");return false}}
</script></body></html>"""
        return self._send_html(html)

    def _analytics(self):
        """Server-rendered analytics dashboard: funnel, sources, recent sessions, design popularity."""
        from collections import defaultdict
        from datetime import datetime, timezone
        events = read_private("events.jsonl")

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        # Group by session
        sessions = defaultdict(list)
        for e in events:
            sessions[e.get("sid", "?")].append(e)

        # Unique visitors
        total_sids = len(sessions)
        today_sids = len({sid for sid, evts in sessions.items() if any(e.get("ts", "").startswith(today) for e in evts)})

        # Funnel: count unique sessions that reached each screen
        FUNNEL_SCREENS = ["hero", "design", "camera", "live", "processing", "result"]
        FUNNEL_EVENTS = {"capture": "capture", "result_save": "save", "booking_click": "book"}
        funnel = {}
        for name in FUNNEL_SCREENS:
            funnel[name] = len({sid for sid, evts in sessions.items()
                                if any(e.get("event") == "screen_view" and e.get("name") == name for e in evts)})
        for evt_type, label in FUNNEL_EVENTS.items():
            funnel[label] = len({sid for sid, evts in sessions.items()
                                 if any(e.get("event") == evt_type for e in evts)})

        # Sources
        sources = defaultdict(set)
        for sid, evts in sessions.items():
            src = next((source_label(e["src"]) for e in evts if e.get("src")), None) or evts[0].get("from") or "direct"
            sources[src].add(sid)

        # Design popularity
        design_counts = defaultdict(int)
        for e in events:
            if e.get("event") == "design_select":
                design_counts[e.get("design_id", "?")] += 1

        # Waitlist metrics
        wl_views = defaultdict(int)   # page -> count
        wl_ctas = defaultdict(int)    # (page, action) -> count
        for e in events:
            if e.get("event") == "waitlist_view":
                wl_views[e.get("page", "?")] += 1
            elif e.get("event") == "waitlist_cta":
                wl_ctas[(e.get("page", "?"), e.get("action", "?"))] += 1

        # Recent 10 sessions (most recent first)
        recent = []
        for sid, evts in sessions.items():
            evts_sorted = sorted(evts, key=lambda e: e.get("ts", ""))
            first = evts_sorted[0] if evts_sorted else {}
            last = evts_sorted[-1] if evts_sorted else {}
            screen_names = [e.get("name") for e in evts_sorted if e.get("event") == "screen_view" and e.get("name")]
            designs = [e.get("design_id") for e in evts_sorted if e.get("event") == "design_select"]
            reached = screen_names[-1] if screen_names else "—"
            actions = [e.get("event") for e in evts_sorted if e.get("event") in ("capture", "result_save", "booking_click")]
            recent.append({
                "sid": sid[:12],
                "from": first.get("from", "?"),
                "shop": first.get("shop") or "—",
                "started": first.get("ts", "?")[:19].replace("T", " "),
                "reached": reached,
                "designs": ", ".join(designs[:5]) or "—",
                "actions": ", ".join(actions) or "—",
                "events": len(evts_sorted),
            })
        recent.sort(key=lambda r: r["started"], reverse=True)
        recent = recent[:10]

        # Build HTML
        esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        funnel_html = ""
        prev_count = None
        for label in FUNNEL_SCREENS + list(FUNNEL_EVENTS.values()):
            count = funnel.get(label, 0)
            pct = ""
            if prev_count and prev_count > 0:
                pct = f" ({round(count / prev_count * 100)}%)"
            bar_w = min(100, round(count / max(1, total_sids) * 100))
            funnel_html += f'<div style="margin:4px 0"><span style="display:inline-block;width:80px;font-size:13px">{esc(label)}</span><span style="display:inline-block;width:{bar_w}%;min-width:2px;height:18px;background:#75506a;border-radius:3px;vertical-align:middle"></span> <b>{count}</b>{pct}</div>\n'
            prev_count = count

        sources_html = ""
        lead_counts = defaultdict(int)
        for r in load_leads():
            lead_counts[source_label(r.get("src") or {"from": r.get("from")})] += 1
        for src, sids in sorted(sources.items(), key=lambda x: -len(x[1])):
            n = lead_counts.pop(src, 0)
            sources_html += f"<tr><td>{esc(src)}</td><td><b>{len(sids)}</b></td><td><b>{n}</b></td></tr>\n"
        for src, n in lead_counts.items():
            sources_html += f"<tr><td>{esc(src)}</td><td>-</td><td><b>{n}</b></td></tr>\n"

        designs_html = ""
        for d, cnt in sorted(design_counts.items(), key=lambda x: -x[1]):
            designs_html += f"<tr><td>{esc(d)}</td><td><b>{cnt}</b></td></tr>\n"

        recent_html = ""
        for r in recent:
            recent_html += f'<tr><td>{esc(r["sid"])}</td><td>{esc(r["from"])}</td><td>{esc(r["shop"])}</td><td>{esc(r["started"])}</td><td>{esc(r["reached"])}</td><td>{esc(r["designs"])}</td><td>{esc(r["actions"])}</td><td>{r["events"]}</td></tr>\n'

        html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lash Pro Analytics</title>
<meta http-equiv="refresh" content="30">
<style>
*{{box-sizing:border-box}}body{{font-family:-apple-system,system-ui,sans-serif;margin:0;padding:16px;background:#f5f3f0;color:#21191d;max-width:720px;margin:0 auto}}
h1{{font-size:20px;margin:0 0 4px}}h2{{font-size:15px;margin:20px 0 8px;color:#75506a}}
.card{{background:#fff;border-radius:12px;padding:16px;margin:12px 0;box-shadow:0 1px 4px rgba(0,0,0,.06)}}
.stat{{display:inline-block;text-align:center;margin:0 20px 0 0}}.stat b{{font-size:28px;display:block}}.stat small{{color:#786b71;font-size:12px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid #eee}}th{{color:#786b71;font-size:11px;text-transform:uppercase}}
</style></head><body>
<h1>Lash Pro Analytics</h1>
<p style="font-size:13px"><a href="/admin">신청자 목록</a></p>
<p style="color:#786b71;font-size:12px;margin:0">Auto-refresh 30s &middot; {esc(today)} &middot; {len(events)} events</p>

<div class="card">
<div class="stat"><b>{today_sids}</b><small>today</small></div>
<div class="stat"><b>{total_sids}</b><small>total visitors</small></div>
</div>

<div class="card"><h2>Funnel</h2>{funnel_html}</div>

<div class="card"><h2>Sources</h2><table><tr><th>유입 / 캠페인 / 소재</th><th>방문</th><th>신청</th></tr>{sources_html}</table></div>

<div class="card"><h2>Design Popularity</h2><table><tr><th>design</th><th>clicks</th></tr>{designs_html or '<tr><td colspan="2" style="color:#999">no data yet</td></tr>'}</table></div>

<div class="card"><h2>Waitlist</h2>
<table><tr><th>page</th><th>views</th><th>CTA clicks</th><th>conv %</th></tr>
{"".join(f'<tr><td>{esc(p)}</td><td><b>{wl_views[p]}</b></td><td><b>{sum(v for (pg,a),v in wl_ctas.items() if pg==p)}</b></td><td>{round(sum(v for (pg,a),v in wl_ctas.items() if pg==p)/wl_views[p]*100) if wl_views[p] else 0}%</td></tr>' for p in ("consumer","business")) if any(wl_views.values()) else '<tr><td colspan="4" style="color:#999">no waitlist data yet</td></tr>'}
</table>
{('<table style="margin-top:8px"><tr><th>action</th><th>clicks</th></tr>' + "".join(f"<tr><td>{esc(p)}:{esc(a)}</td><td><b>{c}</b></td></tr>" for (p,a),c in sorted(wl_ctas.items(), key=lambda x:-x[1])) + "</table>") if wl_ctas else ""}
</div>

<div class="card"><h2>Recent Sessions</h2>
<div style="overflow-x:auto"><table><tr><th>sid</th><th>from</th><th>shop</th><th>started</th><th>reached</th><th>designs</th><th>actions</th><th>#</th></tr>
{recent_html or '<tr><td colspan="8" style="color:#999">no sessions yet</td></tr>'}
</table></div></div>

</body></html>"""
        return self._send_html(html)

    def do_tryon(self):
        global GEMINI_IMAGE_MODEL, OPENAI_IMAGE_MODEL
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n))
            fm, fb = split_data_url(req["frame"])
            rm, rb = split_data_url(req["reference"])
            engine = req.get("engine", "auto")
            lm = req.get("lashmap") or {}
            if engine == "auto":
                # 2026-09-26 비교: 위스피/과감 → gemini-3-pro-image(질감 4.0), 고른 스타일 → gemini-3.1-flash-image(실제감 5.0, 싸다)
                if os.environ.get("GEMINI_API_KEY"):
                    engine = "gemini"
                    GEMINI_IMAGE_MODEL = "gemini-3-pro-image" if (lm.get("texture") == "wispy" or (lm.get("drama") or 0) >= 4) else "gemini-3.1-flash-image"
                else:
                    engine = "openai"
            if engine not in ENGINES and engine != "reference":
                return self._json(400, {"error": f"unknown engine {engine}"})
            if req.get("model"):                       # 실험용: 이 요청의 생성 모델 지정 (eval/replay.py --engines)
                if engine == "gemini": GEMINI_IMAGE_MODEL = req["model"]
                elif engine == "openai": OPENAI_IMAGE_MODEL = req["model"]
            prompt = build_prompt(req.get("lashmap"), req.get("geom"), bool(req.get("guided")))
            t0 = time.time()
            run_id = time.strftime("%Y%m%d-%H%M%S")
            d = os.path.join(HERE, "runs", run_id); os.makedirs(d, exist_ok=True)
            extra = {}
            if req.get("eyes"):
                # 눈 단위: 눈마다 레퍼런스 배율로 크롭 → 생성 → 속눈썹만 전이. 눈·피부·눈썹은 원본 그대로
                import io as _io
                prompt = single_eye_prompt(prompt)
                lower = bool(lm.get("lower_lashes"))
                try:
                    result, per = tryon_eyes(fb, rb, rm, req["eyes"], req["refEye"], engine, prompt, lower, both=bool(req.get("both")))
                except RuntimeError as ex:
                    if engine == "reference" or req.get("no_fallback"):
                        raise
                    # 생성 모델(Gemini/OpenAI) 한도·거부 → 레퍼런스 직접 전이로 우회
                    sys.stderr.write("tryon: %s 실패 → reference 우회: %s\n" % (engine, str(ex)[:160]))
                    extra["note"] = "생성 모델 실패(" + str(ex)[:80] + ") → 레퍼런스 사진 픽셀을 직접 옮겼어요"
                    engine = "reference"
                    result, per = tryon_eyes(fb, rb, rm, req["eyes"], req["refEye"], engine, prompt, lower, both=bool(req.get("both")))
                sys.stderr.write("tryon: pipeline %.1fs\n" % (time.time() - t0))
                buf = _io.BytesIO(); result.save(buf, "JPEG", quality=92); mime, b64 = "image/jpeg", base64.b64encode(buf.getvalue()).decode()
                for side, e in per.items():
                    if "out" in e:
                        e["out"].save(os.path.join(d, f"eye-{side}-raw.jpg"), quality=90)
                        extra.setdefault("eyes", {})[side] = {"box": e["box"], "out": "data:image/jpeg;base64," + e["out_jpg"], "pts": e["pts"], "gen_seconds": e["gen_seconds"], "alpha_mean": e.get("alpha_mean")}
                    else:
                        extra.setdefault("eyes", {})[side] = {"box": e["box"], "from": e["from"], "alpha_mean": e.get("alpha_mean")}
                # 심사용: 생성한 눈 박스를 결과에서 잘라 레퍼런스와 비교
                side0 = next(k for k, v in per.items() if "out" in v); x0, y0, cw, ch = per[side0]["box"]
                jb = _io.BytesIO(); result.crop((x0, y0, x0 + cw, y0 + ch)).resize((1536, 1024)).save(jb, "JPEG", quality=90)
                judge_b64, judge_mime, judge_crop = base64.b64encode(jb.getvalue()).decode(), "image/jpeg", False
            else:
                mime, b64 = ENGINES[engine](fb, fm, rb, rm, prompt)
                judge_b64, judge_mime, judge_crop = b64, mime, True
            # 실험 기록: 입력/출력 이미지 + 메타 (runs/ 는 gitignore)
            for name, mt, data in (("frame", fm, fb), ("reference", rm, rb), ("result", mime, b64)):
                with open(os.path.join(d, name + "." + mt.split("/")[-1].replace("jpeg", "jpg")), "wb") as f:
                    f.write(base64.b64decode(data))
            meta = {"run_id": run_id, "engine": engine, "mode": "eyes" if req.get("eyes") else "frame", "guided": bool(req.get("guided")), "model": {"openai": OPENAI_IMAGE_MODEL, "gemini": GEMINI_IMAGE_MODEL}.get(engine, "none (reference transfer)"),
                    "seconds": round(time.time() - t0, 1), "lashmap": req.get("lashmap"), "geom": req.get("geom"), "prompt": prompt,
                    "request_eyes": req.get("eyes"), "request_ref_eye": req.get("refEye"),   # 재실험용: 폰 없이 같은 캡처를 다시 돌릴 수 있게
                    "eyes": {k: {"box": v["box"], "pts": v.get("pts"), "from": v.get("from"), "alpha_mean": v.get("alpha_mean"), "gen_seconds": v.get("gen_seconds")} for k, v in extra.get("eyes", {}).items()} or None}
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)
            sys.stderr.write("tryon[%s/%s] %s: ok %s %d bytes %.1fs\n" % (engine, meta["mode"], run_id, mime, len(b64), meta["seconds"]))
            score = judge_result(rb, rm, judge_b64, judge_mime, crop_left=judge_crop) if req.get("judge", True) else None
            if score:
                meta["judge"] = score
                with open(os.path.join(d, "meta.json"), "w") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=1)
                sys.stderr.write("judge %s: overall %s tex %s len %s | %s\n" % (run_id, score["overall_similarity"], score["texture_match"], score["length_match"], score["biggest_difference"]))
            return self._json(200, {"image": f"data:{mime};base64,{b64}", "run_id": run_id, "seconds": meta["seconds"], "judge": score, **extra})
        except Exception as e:  # noqa: BLE001
            sys.stderr.write("tryon: ERR %s\n" % e)
            return self._json(500, {"error": str(e)})


    def do_feedback(self):
        """합성 결과 평가 저장: runs/<run_id>/meta.json 에 합치고 runs/log.jsonl 에 한 줄 추가."""
        n = int(self.headers.get("Content-Length", 0))
        try:
            fb = json.loads(self.rfile.read(n))
            run_id = fb.get("run_id", "")
            d = os.path.join(HERE, "runs", run_id)
            if not run_id or not os.path.isdir(d):
                return self._json(404, {"error": "run not found"})
            with open(os.path.join(d, "meta.json")) as f:
                meta = json.load(f)
            meta["feedback"] = {k: fb.get(k) for k in ("looks_like_me", "matches_reference", "note")}
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)
            row = {k: meta.get(k) for k in ("run_id", "engine", "model", "seconds")}
            row.update(meta["feedback"]); row["lashmap"] = meta.get("lashmap")
            with open(os.path.join(HERE, "runs", "log.jsonl"), "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return self._json(200, {"ok": True})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)})

    def _create_design(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n))
            data_url = req.get("image", "")
            name = (req.get("name") or "").strip()[:100]
            desc = (req.get("description") or "").strip()[:100]
            shop_id = (req.get("shop_id") or "default").strip()[:50]
            if not data_url:
                return self._json(400, {"error": "image required"})
            mt, b64 = split_data_url(data_url)
            ext = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}.get(mt, "jpg")
            design_id = str(int(time.time() * 1000))
            img_file = design_id + "." + ext
            uploads = os.path.join(HERE, "uploads")
            os.makedirs(uploads, exist_ok=True)
            with open(os.path.join(uploads, img_file), "wb") as f:
                f.write(base64.b64decode(b64))
            lashmap = None
            try:
                lashmap = translate(b64, mt)
            except Exception as e:
                sys.stderr.write("design analysis: %s\n" % e)
            # Auto-generate sprite if lash photo detected
            sprite_data = None
            if lashmap and lashmap.get("is_lash_photo"):
                sprite_data = _auto_sprite(b64, mt, lashmap, design_id, uploads)
            design = {"id": design_id, "name": name or "Untitled", "description": desc,
                      "image_file": img_file, "lashmap": lashmap, "shop_id": shop_id,
                      "sprite": sprite_data,
                      "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            designs = load_designs()
            designs.append(design)
            save_designs(designs)
            sys.stderr.write("design created: %s (%s)\n" % (design_id, name))
            return self._json(201, design_out(design))
        except Exception as e:
            sys.stderr.write("design create: ERR %s\n" % e)
            return self._json(500, {"error": str(e)})

    def do_PUT(self):
        if not self._admin_ok():
            return
        if self.path.startswith("/api/designs/"):
            design_id = self.path[len("/api/designs/"):]
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n))
                designs = load_designs()
                for d in designs:
                    if d["id"] == design_id:
                        if "name" in req:
                            d["name"] = (req["name"] or "").strip()[:100]
                        if "description" in req:
                            d["description"] = (req["description"] or "").strip()[:100]
                        save_designs(designs)
                        return self._json(200, design_out(d))
                return self._json(404, {"error": "design not found"})
            except Exception as e:
                return self._json(500, {"error": str(e)})
        self._json(404, {"error": "not found"})

    def do_DELETE(self):
        if not self._admin_ok():
            return
        if self.path.startswith("/api/designs/"):
            design_id = self.path[len("/api/designs/"):]
            designs = load_designs()
            found = None
            for i, d in enumerate(designs):
                if d["id"] == design_id:
                    found = designs.pop(i)
                    break
            if not found:
                return self._json(404, {"error": "design not found"})
            if found.get("image_file"):
                p = os.path.join(HERE, "uploads", found["image_file"])
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            save_designs(designs)
            sys.stderr.write("design deleted: %s\n" % design_id)
            return self._json(200, {"ok": True})
        self._json(404, {"error": "not found"})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8787
    # --https: 폰 테스트용 (카메라는 https에서만 켜짐). .cert/ 의 자체서명 인증서 사용, 폰에서 경고 → "계속" 필요
    https = "--https" in sys.argv
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    if https:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(os.path.join(HERE, ".cert", "cert.pem"), os.path.join(HERE, ".cert", "key.pem"))
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    print(f"vision/json: {VISION_PROVIDER} ({ANTHROPIC_VISION_MODEL if VISION_PROVIDER == 'anthropic' else OPENAI_VISION_MODEL})", flush=True)
    print(f"spike A/B on {'https' if https else 'http'}://localhost:{port}  (openai key: {'yes' if os.environ.get('OPENAI_API_KEY') else 'NO'} [vision {OPENAI_VISION_MODEL}, points {OPENAI_POINTS_MODEL}/{OPENAI_POINTS_EFFORT}], gemini: {'yes' if os.environ.get('GEMINI_API_KEY') else 'NO'} [{GEMINI_IMAGE_MODEL}], openai: {'yes' if os.environ.get('OPENAI_API_KEY') else 'NO'} [{OPENAI_IMAGE_MODEL}])", flush=True)
    purge_leads()
    if len(ADMIN_PASSWORD) < ADMIN_MIN_LEN:
        print("ADMIN_PASSWORD 없음(또는 12자 미만): 신청자 목록과 통계는 배포 서버에서 잠깁니다", flush=True)
    srv.serve_forever()
