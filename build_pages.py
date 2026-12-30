"""Build the public web app from a small allowlist of assets and verified data."""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIO = ROOT / "studio"
FILES = (
    "style.css",
    "mark.svg",
    "app.js",
    "browser-worker.js",
    "meadow.js",
    "results.json",
    "fonts/BeVietnamPro-Regular.ttf",
    "fonts/BeVietnamPro-SemiBold.ttf",
    "fonts/OFL-BeVietnamPro.txt",
)


def build(destination: Path) -> None:
    """Copy the site only. No server, private files or local paths are needed."""
    destination = destination.resolve()
    if destination in (ROOT, STUDIO):
        raise ValueError("Choose a separate output directory")
    destination.mkdir(parents=True, exist_ok=True)
    rows = json.loads((STUDIO / "results.json").read_bytes())
    if len(rows) != 358 or any("replay" not in row for row in rows):
        raise ValueError("Run verification/verify.py --publish before publishing")
    for name in FILES:
        target = destination / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(STUDIO / name, target)
    shutil.copyfile(
        ROOT / "verification/report_audit.json", destination / "report-audit.json"
    )
    html = (STUDIO / "index.html").read_text("utf8")
    marker = '<html lang="vi">'
    if marker not in html:
        raise ValueError("Cannot set the browser execution mode")
    html = html.replace(marker, '<html lang="vi" data-simulator="browser">')
    html = html.replace("Mô phỏng bằng PyTorch · CPU", "Mô phỏng trên trình duyệt")
    (destination / "index.html").write_text(html, encoding="utf8")
    (destination / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path, nargs="?", default=ROOT / "dist")
    build(parser.parse_args().destination)
