"""레퍼런스 사진 + 눈 점 → 라이브용 스프라이트 PNG + catalog.json 항목 (정적 데모용, 2026-12-12).

서버의 /api/lashsprite 와 같은 매트(lashcomp.rect_sprite)를 미리 돌려 파일로 저장한다.
정적 데모(Netlify)는 이 파일만 읽으므로 서버와 API 키가 필요 없다.

컬러는 여기서 정하지 않는다. 레퍼런스는 진한 색(블랙, 딥 브라운)으로 만들고, 컬러는 브라우저에서 재채색한다.
(매트가 붉은기와 채도가 높은 픽셀을 버리기 때문에 버건디나 밝은 브라운 레퍼런스는 가닥이 빠진다.)

사용:
  python3 bake_preset.py REF.jpg --id kwispy-01 --name "하늘하늘 내추럴" --name-en "Airy natural" \
      --points points.json [--lower] [--brand "LASH PRO"] [--brand-en "LASH PRO"]

points.json (REF 원본 픽셀 좌표):
  {"inner": [x, y], "outer": [x, y], "root": [[x, y], ... 5개, 눈앞→눈꼬리], "lower": [[x, y], ...] (선택)}
"""
import argparse
import json
import os

from PIL import Image

import lashcomp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "presets", "baked")
CATALOG = os.path.join(HERE, "presets", "catalog.json")
MAX_SIDE = 1024   # 브라우저가 서버로 보낼 때와 같은 배율 (index.html downscale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--name-en", default="")
    ap.add_argument("--brand", default="LASH PRO")
    ap.add_argument("--brand-en", default="LASH PRO")
    ap.add_argument("--points", required=True)
    ap.add_argument("--lower", action="store_true", help="아래 속눈썹 스프라이트도 만든다 (points 에 lower 필요)")
    a = ap.parse_args()

    img = Image.open(a.image).convert("RGB")
    s = min(1.0, MAX_SIDE / max(img.size))
    if s < 1.0:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    pts = json.load(open(a.points))
    f = lambda p: (p[0] * s, p[1] * s)
    eye = {"inner": f(pts["inner"]), "outer": f(pts["outer"]), "root": [f(p) for p in pts["root"]]}
    if pts.get("lower"):
        eye["lower"] = [f(p) for p in pts["lower"]]
    assert len(eye["root"]) == 5, "root 는 눈앞→눈꼬리 5점"

    os.makedirs(OUT_DIR, exist_ok=True)
    rel = lambda name: "presets/baked/" + name
    sprite = {}
    for which in ["root", "lower"] if (a.lower and eye.get("lower")) else ["root"]:
        sp = lashcomp.rect_sprite(img, eye, which)
        key = "upper" if which == "root" else "lower"
        name = f"{a.id}-{key}.png"
        open(os.path.join(OUT_DIR, name), "wb").write(sp["png"])
        sprite[key] = {"png": rel(name), "inner": sp["inner"], "outer": sp["outer"], "w": sp["w"], "up": sp["up"], "ref_lash": sp["ref_lash"]}
        print(f"{key}: alpha_mean {sp['alpha_mean']:.3f}, ref_lash {sp['ref_lash']:.0f}")

    thumb = img.copy(); thumb.thumbnail((512, 512))
    thumb_name = f"{a.id}.jpg"
    thumb.save(os.path.join(OUT_DIR, thumb_name), quality=88)

    entry = {"id": a.id, "brand": a.brand, "name": a.name, "image": rel(thumb_name), "buy": "",
             "brand_en": a.brand_en, "name_en": a.name_en, "sprite": sprite}
    cat = json.load(open(CATALOG, encoding="utf-8")) if os.path.exists(CATALOG) else []
    cat = [e for e in cat if e.get("id") != a.id] + [entry]
    json.dump(cat, open(CATALOG, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("catalog:", a.id, "->", CATALOG)


if __name__ == "__main__":
    main()
