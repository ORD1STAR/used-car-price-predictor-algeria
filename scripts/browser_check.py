"""Headless browser check for the web app.

Starts the API on a free port, opens the page in headless Chromium, checks there
are no console errors, submits the form and checks the estimated price shows.
Exit code 0 on success.
"""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url: str, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"{url} did not answer within {timeout}s")


def check_page(page, url: str) -> list[str]:
    """Run the user flow; return a list of problems (empty = pass)."""
    problems = []
    page.goto(url, wait_until="networkidle")
    page.wait_for_function("document.querySelectorAll('#brand option').length > 0")
    page.select_option("#brand", "Volkswagen")
    page.select_option("#model", "Golf 7")
    page.fill("#year", "2017")
    page.fill("#mileage", "120000")
    page.fill("#price", "4200000")
    page.click("#submit")
    page.wait_for_selector("#result:not([hidden])", timeout=15000)
    predicted = page.inner_text("#predicted")
    if "DA" not in predicted:
        problems.append(f"no price shown: {predicted!r}")
    if "–" not in page.inner_text("#range"):
        problems.append("price range not shown")
    label = page.get_attribute("#verdict", "data-label")
    if label not in {"overpriced", "fair", "good_deal", "suspicious"}:
        problems.append(f"no verdict shown (label={label!r})")
    page.wait_for_selector("#scatter svg circle.user", timeout=15000)
    dots = page.locator("#scatter svg circle.dot:not(.user)").count()
    if dots < 2:
        problems.append(f"scatter chart has {dots} similar cars")
    if page.locator("#scatter svg line.predicted-line").count() != 1:
        problems.append("predicted price line missing")
    if page.locator("#factors svg rect.bar").count() < 1:
        problems.append("factor bar chart is empty")
    # a price far above the estimate must be flagged as overpriced
    page.fill("#price", "20000000")
    page.click("#submit")
    page.wait_for_function(
        "document.querySelector('#verdict').dataset.label === 'overpriced'", timeout=15000
    )
    return problems


def main() -> int:
    port = free_port()
    env = {**os.environ}
    proc = subprocess.Popen(
        [sys.executable, "-m", "carprice", "serve", "--port", str(port)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/"
    problems: list[str] = []
    try:
        wait_for(url)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            errors: list[str] = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            problems += check_page(page, url)
            shots = ROOT / ".screenshots"
            shots.mkdir(exist_ok=True)
            page.screenshot(path=str(shots / "app.png"), full_page=True)
            browser.close()
        problems += [f"console error: {e}" for e in errors]
    finally:
        proc.terminate()
        proc.wait(timeout=15)
    for problem in problems:
        print(f"FAIL {problem}")
    print("browser check passed" if not problems else "browser check failed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
