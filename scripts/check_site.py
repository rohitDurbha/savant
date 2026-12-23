"""Open the demo page in headless Chromium and check that the engine really runs.

Usage: python scripts/check_site.py URL [screenshot.png]

It waits for Pyodide to load, analyzes a planted demo table, a null demo table, a real
bench table and public tables. It fails if any run errors, if a planted table shows no
insight or chart, if the results tables are missing or if the page logs an uncaught error.
"""

from __future__ import annotations

import sys
import time

from playwright.sync_api import sync_playwright

BOOT_MS = 240_000
RUN_MS = 240_000


def run_one(page, selector: str, label: str, expect_insights: bool) -> str:
    tab = (
        "#tab-public"
        if "data-public" in selector
        else "#tab-real"
        if "data-real" in selector
        else "#tab-demos"
    )
    page.click(tab)
    page.wait_for_timeout(500)
    page.click(selector)
    page.wait_for_function(
        "() => { const s = document.querySelector('#status');"
        " return s.textContent.startsWith('Finished') || s.classList.contains('error'); }",
        timeout=RUN_MS,
    )
    status = page.inner_text("#status")
    if not status.startswith("Finished"):
        raise SystemExit(f"{label}: {status}")
    insights = page.locator("#output .insight").count()
    page.wait_for_timeout(1500)  # let Vega finish drawing
    charts = page.locator("#output .chart svg").count()
    if expect_insights and (insights == 0 or charts == 0):
        raise SystemExit(f"{label}: {insights} insights and {charts} charts rendered")
    graded = page.locator("#output p", has_text="planted")
    truth = graded.first.inner_text() if graded.count() else ""
    return f"{label}: {status} {insights} insights, {charts} charts. {truth}".strip()


def _diagnose(page, errors: list[str], responses: list[str]) -> str:
    try:
        status = page.inner_text("#status", timeout=2000)
    except Exception as e:  # the page may not even have the element
        status = f"(no status: {e})"
    return "\n".join(
        [f"status: {status}", "responses:", *responses[-25:], "errors:", *errors[-25:]]
    )


def main(url: str, shot: str | None) -> None:
    errors: list[str] = []
    responses: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        page.on("pageerror", lambda e: errors.append(f"page error: {e}"))
        page.on(
            "console",
            lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None,
        )
        page.on(
            "response",
            lambda r: responses.append(
                f"{r.status} {r.headers.get('content-type', '?')} {r.url[:120]}"
            ),
        )
        page.on("requestfailed", lambda r: errors.append(f"failed: {r.url[:120]} {r.failure}"))
        started = time.time()
        page.goto(url, wait_until="domcontentloaded")
        try:
            page.wait_for_function(
                "() => ['ready', 'error'].includes(document.body.dataset.state)", timeout=BOOT_MS
            )
        except Exception as e:
            msg = f"engine did not start: {e}\n{_diagnose(page, errors, responses)}"
            raise SystemExit(msg) from e
        if page.evaluate("document.body.dataset.state") != "ready":
            raise SystemExit(f"engine failed to load\n{_diagnose(page, errors, responses)}")
        print(f"engine ready in {time.time() - started:.0f} s: {page.inner_text('#status')}")

        print(run_one(page, "[data-demo='plant-000']", "planted demo", True))
        print(run_one(page, "[data-demo='null-000']", "null demo", False))
        print(run_one(page, "[data-public*='seattle-weather']", "Seattle weather", True))
        page.wait_for_timeout(1500)
        kpis = page.locator("#output .kpi-tile").count()
        panels = page.locator("#output .panel-card").count()
        drawn = page.locator("#output .dash-chart svg").count()
        if kpis < 3 or panels < 4 or drawn < 3:
            thin = f"{kpis} numbers, {panels} panels, {drawn} charts"
            raise SystemExit(f"the dashboard is thin: {thin}")
        print(f"Seattle dashboard: {kpis} numbers, {panels} panels, {drawn} charts")
        stages = page.locator("#stages li.on").count()
        roles = page.locator("#output .col-chip").count()
        if stages < 4 or roles < 3:
            raise SystemExit(f"the run card lit {stages} stages and {roles} columns were read")
        print(f"run card: {stages} stages lit, {roles} columns read")
        print(run_one(page, "[data-real*='DAT3']", "Capital Bikeshare", True))
        print(run_one(page, "[data-public*='birdstrikes']", "Bird strikes", True))
        print(run_one(page, "[data-public*='cars.json']", "cars", False))
        leads = page.locator("#output .lead-card").count()
        print(f"cars leads shown: {leads}")

        if shot:
            page.click("#tab-demos")
            page.wait_for_timeout(500)
            page.click("[data-demo='plant-000']")
            page.wait_for_function(
                "() => document.querySelector('#status').textContent.startsWith('Finished')",
                timeout=RUN_MS,
            )
            page.wait_for_timeout(1500)
            page.screenshot(path=shot, full_page=True)
        learn = browser.new_page(viewport={"width": 1200, "height": 900})
        learn.on("pageerror", lambda e: errors.append(f"learn page error: {e}"))
        learn.goto(url.rstrip("/").removesuffix("index.html") + "/learn.html")
        learn.wait_for_function("document.body.dataset.learn", timeout=60_000)
        if learn.evaluate("document.body.dataset.learn") != "ready":
            raise SystemExit("the Learn page could not load its results")
        charts = learn.locator(".viz svg").count()
        if charts < 5:
            raise SystemExit(f"the Learn page drew only {charts} charts")
        print(f"learn page: {charts} charts")
        browser.close()
    real = [e for e in errors if "favicon" not in e]
    if real:
        raise SystemExit("errors on the page:\n" + "\n".join(real))
    print("live check passed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
