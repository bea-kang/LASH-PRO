"""정적 데모 빌드 (Netlify, 2026-12-12): index.html + 미리 만든 스프라이트 프리셋만 dist 로 복사.

- index.html 에 window.LP_STATIC = true 를 넣어 서버 기능(업로드 번역, 캡처 생성, 피드백)을 숨긴다.
- catalog.json 에서 sprite 가 있는 항목만 남기고, 그 항목이 쓰는 파일만 복사한다 (브랜드 제품 사진은 배포하지 않음).

사용: python3 spikes/a-live-ar/build_static.py dist
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "dist")
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "presets"))

    html = open(os.path.join(HERE, "index.html"), encoding="utf-8").read()
    marker = "<script>"
    assert marker in html
    html = html.replace(marker, "<script>window.LP_STATIC = true;</script>\n" + marker, 1)
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(html)

    cat = json.load(open(os.path.join(HERE, "presets", "catalog.json"), encoding="utf-8"))
    baked = [p for p in cat if p.get("sprite")]
    files = set()
    for p in baked:
        files.add(p["image"])
        for s in p["sprite"].values():
            files.add(s["png"])
    for rel in sorted(files):
        src = os.path.join(HERE, rel)
        if not os.path.exists(src):
            sys.exit(f"missing file for preset: {rel}")
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
    json.dump(baked, open(os.path.join(out, "presets", "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"built {out}: {len(baked)} preset(s), {len(files)} file(s)")


if __name__ == "__main__":
    main()
