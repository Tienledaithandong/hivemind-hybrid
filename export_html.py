"""Bundle an offline replay of the default simulation and the verified results."""

import argparse
import base64
import json
from pathlib import Path

import torch
from web import ALGORITHMS, ASSETS, ROOT, encode, run_simulation


def embedded_asset(path, media_type):
    """Encode a small binary asset directly into the page."""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{b64}"


def build(target):
    """Produce a self-contained file with all seven trajectories."""
    torch.set_num_threads(1)
    runs = {
        algorithm: run_simulation({"algorithm": algorithm, "common": {}})
        for algorithm in ALGORITHMS
    }
    results = json.loads((ASSETS / "results.json").read_text("utf8"))
    path = ROOT / "verification" / "report_audit.json"
    audit = json.loads(path.read_bytes()) if path.is_file() else None
    bundle = (
        encode({"runs": runs, "results": results, "audit": audit})
        .decode()
        .replace("</", "<\\/")
    )
    html = (ASSETS / "index.html").read_text("utf8")
    css = (ASSETS / "style.css").read_text("utf8")
    for font in (ASSETS / "fonts").glob("*.ttf"):
        css = css.replace("fonts/" + font.name, embedded_asset(font, "font/ttf"))
    license_text = (ASSETS / "fonts" / "OFL-BeVietnamPro.txt").read_text("utf8")
    html = html.replace(
        '<link rel="stylesheet" href="style.css" />',
        f"<!-- {license_text} -->\n<style>{css}</style>",
    )
    html = html.replace(
        "mark.svg", embedded_asset(ASSETS / "mark.svg", "image/svg+xml")
    )
    scripts = [f"<script>window.embedded={bundle}</script>"]
    for name in ("meadow.js", "app.js"):
        html = html.replace(f'<script defer src="{name}"></script>', "")
        script = (ASSETS / name).read_text("utf8")
        scripts.append(f"<script>{script}</script>")
    html = html.replace("</body>", "\n".join(scripts) + "\n</body>")
    if 'href="style.css"' in html or "<script defer src=" in html:
        raise RuntimeError("Missing inline assets in offline export")
    target.write_text(html, encoding="utf8")
    print(target.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "target", nargs="?", type=Path, default=ROOT.parent / "HiveMind-Mo-phong.html"
    )
    build(parser.parse_args().target)
