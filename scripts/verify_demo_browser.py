"""Capture the actual CPU demo and check the browser UI against validation examples."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8765"

def main():
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "evidence").mkdir(exist_ok=True)
    with (ROOT / "evidence/ui-server.log").open("w") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "service.app:app", "--host", "127.0.0.1", "--port", "8765"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(120):
                try:
                    with urlopen(BASE + "/health", timeout=2) as response:
                        if json.load(response)["ok"]:
                            break
                except (OSError, ValueError):
                    pass
                if server.poll() is not None:
                    raise RuntimeError("Inference server exited")
                time.sleep(0.5)
            else:
                raise RuntimeError("Inference server did not become ready")

            errors = []
            with sync_playwright() as playwright:
                options = {"headless": True, "args": ["--no-sandbox"]}
                if shutil.which("google-chrome"):
                    options["channel"] = "chrome"
                browser = playwright.chromium.launch(**options)
                page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1)
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(BASE, wait_until="domcontentloaded")
                page.wait_for_function("!document.getElementById('run').disabled")
                assert page.locator("#sample").input_value() == "success-southafrica-05-2364"
                page.get_by_role("button", name="Analyze changes").click()
                page.locator("#result").wait_for(state="visible")
                for element in ("#older", "#newer", "#reference"):
                    page.locator(element).evaluate("(image) => image.decode()")
                assert page.locator("#overlay").evaluate("(canvas) => canvas.width === 256 && canvas.height === 256")
                success = page.locator("#referenceNote").inner_text()
                assert "0.924" in success, success
                assert page.locator("#download").get_attribute("href").startswith("data:image/png;base64,")
                page.locator("#result").screenshot(path=str(ROOT / "docs/demo-screenshot.jpg"), type="jpeg", quality=88)
                page.locator("#sample").select_option("substantial-change")
                page.get_by_role("button", name="Analyze changes").click()
                page.locator("#result").wait_for(state="visible")
                failure = page.locator("#referenceNote").inner_text()
                assert "Possible annotation omission" in failure and "0.169" in failure, failure
                assert not errors, errors
                browser.close()
            report = {
                "status": "PASS",
                "scope": "Browser smoke test of the actual released ONNX model, following the separate six-example API verification.",
                "browser": "Chromium headless",
                "checks": ["model readiness", "success selected at startup", "real CPU inference", "reference mask loaded", "256x256 overlay", "downloadable PNG mask", "failure and reference caveat", "no JavaScript page errors"],
                "success_note": success,
                "failure_note": failure,
                "screenshot": "docs/demo-screenshot.jpg",
            }
            (ROOT / "evidence/ui_check.json").write_text(json.dumps(report, indent=2) + "\n")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    print("Browser checks and screenshot completed successfully")

if __name__ == "__main__":
    main()
