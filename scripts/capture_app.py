"""Capture real HiveMind browser views and the files exported by the app.

Start web.py first, then run this script from the repository root.
Use --output to store the screenshots and raw CSV files outside replay/.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def capture(page, url, directory):
    """Run the three comparisons in Firefox and save the visible panels."""
    art = directory / "figures/app"
    data = directory / "evidence/cases"
    for folder in (art, data):
        folder.mkdir(parents=True, exist_ok=True)
    requests = []

    def record(request):
        if request.url.endswith("/api/run") and request.method == "POST":
            requests.append(request.post_data_json)

    page.on("request", record)
    page.set_default_timeout(45000)
    page.goto(url, wait_until="load")
    page.wait_for_selector("#play:enabled")
    page.evaluate("document.fonts.ready")
    page.locator("#compare").click()
    page.wait_for_selector("#scene1 canvas")
    page.wait_for_selector("#play:enabled")

    for key, bees, beta, method in (
        ("A", 60, "0.05", "cl_only"),
        ("B", 200, "0.002", "ac1"),
        ("C", 200, "0.2", "ac1"),
    ):
        print("Testing", key, flush=True)
        if key != "A":
            page.select_option("#method1", method)
            page.fill("#n_bees", str(bees))
            page.fill("#beta", beta)
            if not page.is_visible("#opt1eta"):
                page.click("#advanced summary")
            page.fill("#opt1eta", "0.1")
            page.fill("#opt1s", "30")
            page.click("#apply")
            page.wait_for_selector("#play:enabled")
            page.locator("#scene1 .algorithm", has_text="Fermi").wait_for()
            page.click("#distribution")
        page.locator("#seek").press("End")
        assert page.locator("#seek").input_value() == "1500"
        page.locator("#simulation h1").click()
        page.mouse.move(2, 2)
        page.wait_for_timeout(1050)
        payloads = requests[-2:]
        assert len(payloads) == 2
        assert {r["algorithm"] for r in payloads} == {"baseline", method}
        assert all(
            r["common"]["n_bees"] == bees and r["common"]["beta"] == float(beta)
            for r in payloads
        )
        for suffix, selector in (("board", "#board"), ("results", ".lower")):
            page.locator(selector).screenshot(path=art / f"{key}-{suffix}.png")
        page.set_viewport_size({"width": 805, "height": 1060})
        page.wait_for_timeout(750)
        page.locator(".lower .stats").first.screenshot(path=art / f"{key}-curve.png")
        page.locator(".lower .stats").last.screenshot(path=art / f"{key}-states.png")
        page.set_viewport_size({"width": 1216, "height": 1120})
        page.wait_for_timeout(600)
        with page.expect_download() as dl:
            page.click("#csv")
        export = data / f"{key}.csv"
        dl.value.save_as(export)
        with export.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3002
        info = {
            "case": key,
            "requests": payloads,
            "step_shown": 1500,
            "display": page.locator(".lower").inner_text(),
            "csv_sha256": hashlib.sha256(export.read_bytes()).hexdigest(),
        }
        (data / f"{key}.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for row in [rows[1500], rows[-1]]:
            print(
                [
                    row[k]
                    for k in (
                        "algorithm",
                        "seed",
                        "beta",
                        "params",
                        "p_opt",
                        "ok",
                        "lock",
                        "undecided",
                        "first_update_above_90",
                    )
                ]
            )
        page.wait_for_timeout(2100)
    page.set_viewport_size({"width": 915, "height": 1140})
    page.click("#navReport")
    page.wait_for_selector("#tr button")
    page.wait_for_selector("#audit")
    page.mouse.move(2, 2)
    page.wait_for_timeout(900)
    page.locator("#summary").screenshot(path=art / "summary.png")
    page.locator("#audit").screenshot(path=art / "audit.png")
    page.locator("#study").screenshot(path=art / "curves.png")
    print(page.locator("#audit").inner_text()[:350])


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run Python without -O so all checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766/")
    parser.add_argument("--output", type=Path, default=Path("replay"))
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.firefox.launch()
        try:
            page = browser.new_page(
                viewport={"width": 1216, "height": 1120},
                device_scale_factor=2,
                accept_downloads=True,
            )
            capture(page, args.url, args.output)
        finally:
            browser.close()
