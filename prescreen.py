#!/usr/bin/env python3
"""
Consent-banner pre-screen.

Run once per region, with your VPN / cloud VM already connected to that region:

    python prescreen.py --region DE --sites sites.csv
    python prescreen.py --region CH --sites sites.csv
    python prescreen.py --region HK --sites sites.csv
    python prescreen.py --region US --sites sites.csv

Each run appends one row per (company, region) to results.csv and saves
screenshots. Re-running skips pairs that are already in results.csv
(use --redo to visit them again).

What it records per visit:
  - whether the visit landed where you expect (geo check, final URL)
  - whether a banner is visible, and which consent platform (CMP) it is
  - whether Accept / Reject / Settings are visible on the first screen
  - an ESTIMATED click count to reject (1 = reject on first screen,
    2 = settings -> reject). It never clicks the final reject button.
  - button area / colour for accept vs reject (rough prominence signal)
  - number of distinct third-party registrable domains contacted before any
    interaction (rough; real classification with EasyPrivacy comes later)

IMPORTANT: the CMP selectors below are written from memory of each platform's
markup and WILL drift. Verify them on 3-4 live sites per CMP before trusting
the results. Anything not matched falls back to text matching (EN/DE/FR/IT).
Everything flagged "manual" in the output needs a human look at the screenshot.
"""
import argparse
import csv
import random
import re
import sys
import time

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

REGION_TZ = {
    "DE": "Europe/Berlin",
    "CH": "Europe/Zurich",
    "HK": "Asia/Hong_Kong",
    "US": "America/New_York",
}

# ---- Known consent platforms (verify on live sites; markup changes) --------
CMPS = {
    "onetrust": dict(
        banner="#onetrust-banner-sdk",
        accept="#onetrust-accept-btn-handler",
        reject="#onetrust-reject-all-handler",
        settings="#onetrust-pc-btn-handler",
        pref_reject=".ot-pc-refuse-all-handler, #onetrust-reject-all-handler",
    ),
    "cookiebot": dict(
        banner="#CybotCookiebotDialog",
        accept="#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll, "
               "#CybotCookiebotDialogBodyButtonAccept",
        reject="#CybotCookiebotDialogBodyButtonDecline",
        settings="#CybotCookiebotDialogBodyButtonDetails, "
                 "#CybotCookiebotDialogBodyLevelButtonCustomize",
        pref_reject="#CybotCookiebotDialogBodyButtonDecline",
    ),
    "usercentrics": dict(
        banner="#usercentrics-root",
        accept='[data-testid="uc-accept-all-button"]',
        reject='[data-testid="uc-deny-all-button"]',
        settings='[data-testid="uc-more-button"]',
        pref_reject='[data-testid="uc-deny-all-button"]',
    ),
    "didomi": dict(
        banner="#didomi-host, #didomi-notice",
        accept="#didomi-notice-agree-button",
        reject="#didomi-notice-disagree-button",
        settings="#didomi-notice-learn-more-button",
        pref_reject="",
    ),
    "trustarc": dict(
        banner="#truste-consent-track, #consent_blackbar",
        accept="#truste-consent-button",
        reject="#truste-consent-required",
        settings="#truste-show-consent",
        pref_reject="",
    ),
    "cookieyes": dict(
        banner=".cky-consent-container",
        accept=".cky-btn-accept",
        reject=".cky-btn-reject",
        settings=".cky-btn-customize",
        pref_reject=".cky-btn-reject",
    ),
    "osano": dict(
        banner=".osano-cm-window",
        accept=".osano-cm-accept-all",
        reject=".osano-cm-denyAll",
        settings=".osano-cm-manage",
        pref_reject=".osano-cm-denyAll",
    ),
    # Detected by presence only; buttons come from the text fallback.
    "quantcast": dict(banner=".qc-cmp2-container", accept="", reject="", settings="", pref_reject=""),
    "sourcepoint": dict(banner='iframe[id^="sp_message_iframe"]', accept="", reject="", settings="", pref_reject=""),
}

# ---- Text fallback (EN / DE / FR / IT) --------------------------------------
REJECT_RE = re.compile(
    r"\b(reject|decline|deny|refuse|do not accept|don't accept|not accept|"
    r"only (strictly )?(necessary|essential)|necessary( cookies)? only|"
    r"continue without|ablehnen|nur (notwendige|erforderliche|essenzielle)|"
    r"refuser|rifiuta)",
    re.I,
)
ACCEPT_RE = re.compile(
    r"\b(accept|allow all|i agree|agree|ok|okay|got it|akzeptieren|zustimmen|"
    r"alle zulassen|accepter|accetta)\b",
    re.I,
)
SETTINGS_RE = re.compile(
    r"(settings|preferences|manage|customi[sz]e|more options|einstellungen|"
    r"anpassen|verwalten|param[eé]trer|personnaliser|impostazioni)",
    re.I,
)
CLICKABLE = "button, a, [role=button]"
SECOND_LEVEL = {"co.uk", "org.uk", "com.hk", "com.au", "co.jp", "com.cn"}
BLOCK_RE = re.compile(r"access denied|just a moment|captcha|attention required|are you a robot", re.I)

FIELDS = [
    "timestamp", "company", "sector", "region", "geo_country", "geo_ok",
    "input_url", "final_url", "redirected_domain", "status",
    "cmp", "banner_detected", "accept_visible", "reject_first_screen",
    "settings_visible", "reject_clicks_est", "accept_clicks_est", "reject_path",
    "accept_area", "reject_area", "area_ratio", "accept_bg", "reject_bg",
    "third_party_domains_before", "screenshot", "notes",
]


def registrable(host):
    parts = (host or "").split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in SECOND_LEVEL:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def in_overlay(el):
    """True if the element sits inside a fixed/sticky container (banner-like)."""
    try:
        return el.evaluate(
            "e => { let n = e; while (n && n !== document.body) {"
            " const p = getComputedStyle(n).position;"
            " if (p === 'fixed' || p === 'sticky') return true; n = n.parentElement; }"
            " return false; }"
        )
    except Exception:
        return False


def find_visible(page, css=None, text_re=None, not_re=None):
    """Return the first visible element matching a CSS selector or a text regex,
    searching the main page and all iframes (many CMPs live in iframes)."""
    for frame in page.frames:
        try:
            if css:
                loc = frame.locator(css)
                for i in range(min(loc.count(), 10)):
                    el = loc.nth(i)
                    if el.is_visible():
                        return el
            elif text_re is not None:
                loc = frame.locator(CLICKABLE).filter(has_text=text_re)
                for i in range(min(loc.count(), 10)):
                    el = loc.nth(i)
                    if not el.is_visible():
                        continue
                    txt = (el.inner_text(timeout=1000) or "").strip()
                    if not txt or len(txt) > 40:
                        continue
                    if not_re is not None and not_re.search(txt):
                        continue
                    if in_overlay(el):
                        return el
        except Exception:
            continue
    return None


def measure(el):
    try:
        box = el.bounding_box()
        bg = el.evaluate("e => getComputedStyle(e).backgroundColor")
        area = round(box["width"] * box["height"]) if box else None
        return area, bg
    except Exception:
        return None, None


def detect_cmp(page):
    for name, cfg in CMPS.items():
        for frame in page.frames:
            try:
                if frame.locator(cfg["banner"]).count() > 0:
                    return name
            except Exception:
                continue
    return ""


def current_country(playwright):
    ctx = playwright.request.new_context()
    for url, parse in (
        ("https://api.country.is", lambda r: r.json().get("country")),
        ("https://ipapi.co/country/", lambda r: r.text().strip()),
    ):
        try:
            r = ctx.get(url, timeout=15000)
            if r.ok:
                return parse(r)
        except Exception:
            continue
    return None


def screen_site(browser, row, region, args, shots_dir, geo_country, geo_ok):
    company = row["company"].strip()
    url = (row.get(region) or "").strip() or (row.get("default_url") or "").strip()
    out = {k: "" for k in FIELDS}
    out.update(
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        company=company, sector=row.get("sector", ""), region=region,
        geo_country=geo_country or "", geo_ok=geo_ok, input_url=url,
    )
    if not url:
        out["status"] = "no url for region"
        return out

    ctx = browser.new_context(
        locale=args.locale,
        timezone_id=REGION_TZ[region],
        viewport={"width": 1366, "height": 768},
    )
    page = ctx.new_page()
    hosts = set()
    page.on("request", lambda r: hosts.add(urlparse(r.url).hostname or ""))
    notes = []
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=45000)
        page.wait_for_timeout(args.wait * 1000)

        out["final_url"] = page.url
        out["redirected_domain"] = (
            registrable(urlparse(url).hostname) != registrable(urlparse(page.url).hostname)
        )
        out["status"] = "blocked?" if BLOCK_RE.search(page.title() or "") else "ok"

        first_party = registrable(urlparse(page.url).hostname)
        third = {registrable(h) for h in hosts if h and registrable(h) != first_party}
        out["third_party_domains_before"] = len(third)

        cmp_name = detect_cmp(page)
        cfg = CMPS.get(cmp_name, {})
        out["cmp"] = cmp_name or "unknown"

        # First-screen buttons: CMP selectors first, text fallback second.
        accept = find_visible(page, css=cfg.get("accept")) if cfg.get("accept") else None
        reject = find_visible(page, css=cfg.get("reject")) if cfg.get("reject") else None
        settings = find_visible(page, css=cfg.get("settings")) if cfg.get("settings") else None
        if accept is None:
            accept = find_visible(page, text_re=ACCEPT_RE, not_re=REJECT_RE)
        if reject is None:
            reject = find_visible(page, text_re=REJECT_RE)
        banner_seen = accept is not None or reject is not None
        if settings is None and banner_seen:
            settings = find_visible(page, text_re=SETTINGS_RE)

        out["banner_detected"] = bool(banner_seen or settings is not None)
        out["accept_visible"] = accept is not None
        out["reject_first_screen"] = reject is not None
        out["settings_visible"] = settings is not None
        if accept is not None:
            out["accept_clicks_est"] = 1

        a_area, a_bg = measure(accept) if accept is not None else (None, None)
        r_area, r_bg = measure(reject) if reject is not None else (None, None)
        out.update(accept_area=a_area or "", reject_area=r_area or "",
                   accept_bg=a_bg or "", reject_bg=r_bg or "")
        if a_area and r_area:
            out["area_ratio"] = round(a_area / r_area, 2)

        shot = shots_dir / f"{slug(company)}_{region}.png"
        page.screenshot(path=str(shot))
        out["screenshot"] = str(shot)

        # Reject click count (estimate; the final reject click is never made).
        if reject is not None:
            out["reject_clicks_est"] = 1
            out["reject_path"] = "first screen"
        elif settings is not None:
            try:
                settings.click(timeout=5000)
                page.wait_for_timeout(1500)
                pref_css = cfg.get("pref_reject")
                pref = find_visible(page, css=pref_css) if pref_css else None
                if pref is None:
                    pref = find_visible(page, text_re=REJECT_RE)
                page.screenshot(path=str(shots_dir / f"{slug(company)}_{region}_settings.png"))
                if pref is not None:
                    out["reject_clicks_est"] = 2
                    out["reject_path"] = "settings -> reject"
                    notes.append("a confirm/save click may be needed (not counted)")
                else:
                    out["reject_path"] = "settings opened, no reject found (manual)"
            except Exception as e:
                out["reject_path"] = f"settings click failed: {type(e).__name__} (manual)"
        elif out["banner_detected"]:
            out["reject_path"] = "banner seen, no reject/settings found (manual)"
        else:
            out["reject_path"] = "no banner detected"
    except Exception as e:
        out["status"] = f"error: {type(e).__name__}"
    finally:
        out["notes"] = "; ".join(notes)
        ctx.close()
    return out


def load_done(path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["company"], r["region"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", required=True, choices=sorted(REGION_TZ))
    ap.add_argument("--sites", default="sites.csv")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--shots", default="screenshots")
    ap.add_argument("--locale", default="en-US", help="browser language, e.g. en-US or en-GB")
    ap.add_argument("--wait", type=int, default=6, help="seconds to wait for the banner after load")
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--skip-geo-check", action="store_true")
    ap.add_argument("--redo", action="store_true", help="revisit pairs already in the results file")
    args = ap.parse_args()

    out_path = Path(args.out)
    shots_dir = Path(args.shots)
    shots_dir.mkdir(parents=True, exist_ok=True)

    with open(args.sites, newline="", encoding="utf-8") as f:
        sites = list(csv.DictReader(f))

    done = set() if args.redo else load_done(out_path)
    new_file = not out_path.exists() or out_path.stat().st_size == 0

    with sync_playwright() as p:
        geo = None
        geo_ok = "skipped"
        if not args.skip_geo_check:
            geo = current_country(p)
            geo_ok = geo == args.region
            print(f"Exit country: {geo}  (expected {args.region})")
            if not geo_ok:
                print("Geo check failed. Connect to the right VPN/VM or pass --skip-geo-check.")
                sys.exit(2)

        browser = p.chromium.launch(headless=not args.headed)
        with out_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            n_banner = n_total = 0
            for row in sites:
                company = row["company"].strip()
                if (company, args.region) in done:
                    print(f"skip {company} ({args.region}) - already in {out_path}")
                    continue
                print(f"[{args.region}] {company} ...", end=" ", flush=True)
                res = screen_site(browser, row, args.region, args, shots_dir, geo, geo_ok)
                writer.writerow(res)
                fh.flush()
                n_total += 1
                n_banner += 1 if res["banner_detected"] is True else 0
                print(f"{res['status']} | cmp={res['cmp'] or '-'} | banner={res['banner_detected']} | "
                      f"reject={res['reject_path'] or '-'}")
                time.sleep(random.uniform(3, 7))  # be polite, avoid bot detection
            browser.close()
    print(f"\nDone: {n_total} visited, {n_banner} with a banner detected -> {out_path}")


if __name__ == "__main__":
    main()
