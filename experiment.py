#!/usr/bin/env python3
"""
Consent-banner experiment: does rejecting actually reduce tracking?

One visit per company per run. Run it once per VPN country (one --out file and
one --raw folder per ROUND, so a later round is not skipped as "already done"):

    python3 experiment.py --region DE --shortlist banners_shortlist.txt --vpn "Windscribe" --label r1 --out exp_r1.csv --raw raw_r1 --shots shots_r1 --shuffle
    python3 experiment.py --region CH ... (same flags)
    python3 experiment.py --region HK ... (same flags)
    python3 experiment.py --region US --expect-state California --shortlist banners_shortlist.txt --vpn "Windscribe" --label r1 --out exp_r1.csv --raw raw_r1 --shots shots_r1 --shuffle

Needs prescreen.py in the same folder (it holds the consent-platform selectors,
so they only have to be fixed in one place).

VPN exit verification (new)
  Before the run the exit IP is looked up at three independent services
  (ipapi.co, ipinfo.io, country.is). At least two must answer and ALL answers must
  equal --region, otherwise the run stops (exit code 2). --expect-state California also
  requires the reported state/region to match (leave it off outside the US).
  The exit is re-checked every --recheck-every visits (default 10) and at the
  end of the run. Rows are only written once the check AFTER them
  passes; if it fails (VPN dropped or switched country) that batch is discarded, the
  script stops (exit code 3), and re-running the same command redoes just those sites.
  Every row records exit_ip (before its batch), exit_ip_end (after), ASN, organisation,
  state, city, the per-service countries (geo_sources), --vpn and --label.
  --timezone overrides the region's timezone (e.g. America/Los_Angeles for a
  California exit). --skip-geo-check disables all of this (e.g. for local tests).

What one visit does (fresh browser profile, region timezone, English locale):

  phase "pre"     load the page, wait, record every network request
                  (BEFORE any interaction with the banner)
  phase "click"   click through the reject path (first-screen reject, or
                  settings -> reject -> confirm, or a "Do Not Sell/Share" link
                  -> opt-out), wait a few seconds, record requests
  phase "reload"  reload the page with the stored choice, wait the same time
                  as in "pre", record requests

  The comparison that matters is pre vs reload: same page, same wait, with and
  without the reject choice. "click" shows what fires right after the click.

Outputs (one row per visit, appended; finished pairs are skipped on re-run):
  experiment.csv   counts per phase, cookie counts, derived changes, click path
  raw/             one .jsonl per visit with every request (phase, time, url,
                   type, third-party flag, tracking flag) and a cookies .json
                   (names and domains only, never values)
  screenshots/     pre / after-click / after-reload screenshots

Tracker classification: a domain / path-prefix subset of EasyPrivacy, parsed in
pure Python (downloaded to easyprivacy.txt on first run). It does NOT apply
wildcard or regex rules, so it undercounts. The raw logs keep every request, so
you can re-classify later with a full filter engine.

Limits to keep in mind (write them in your methods section):
  - Selectors for consent platforms drift; text matching is the fallback.
    Check the screenshots for every row you rely on.
  - Ad auctions are random: some "reduction" or "increase" is noise. A second
    untouched visit would estimate that noise (not done here).
  - Rows with reject_done = False carry only the "pre" numbers.
"""
import argparse
import csv
import json
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

from prescreen import (
    ACCEPT_RE, BLOCK_RE, CMPS, REGION_TZ, REJECT_RE, SETTINGS_RE,
    detect_cmp, find_visible, load_done, registrable, slug,
)

CONFIRM_RE = re.compile(
    r"(confirm|save|apply|submit|bestätig|speicher|auswahl|übernehmen|"
    r"valider|enregistrer|confirmer|conferma|salva)", re.I)
DNSS_RE = re.compile(
    r"(do not sell|don't sell|do not share|your privacy choices|"
    r"your california privacy|opt[- ]?out of (the )?(sale|sharing)|limit the use)", re.I)
OPTOUT_RE = re.compile(
    r"(opt[- ]?out|turn off|do not (sell|share)|don't (sell|share)|"
    r"reject|decline|deny|confirm my choice)", re.I)

FILTER_URLS = {
    "easyprivacy.txt": "https://easylist.to/easylist/easyprivacy.txt",
    "easylist.txt": "https://easylist.to/easylist/easylist.txt",
}

PHASES = ["pre", "click", "reload"]
STATS = ["requests", "third_party_requests", "third_party_domains",
         "tracking_requests", "tracking_domains"]
FIELDS = (
    ["timestamp", "company", "sector", "region", "geo_country", "geo_ok",
     "exit_ip", "exit_ip_end", "exit_asn", "exit_org", "exit_region", "exit_city",
     "geo_sources", "vpn", "run_label",
     "input_url", "final_url", "status", "outcome", "cmp", "banner_pre",
     "reject_path", "reject_clicks", "reject_done",
     "banner_gone_after_click", "banner_after_reload"]
    + [f"{p}_{s}" for p in PHASES for s in STATS]
    + ["pre_cookies", "pre_third_party_cookies",
       "reload_cookies", "reload_third_party_cookies",
       "tracking_requests_change", "tracking_domains_change",
       "tracking_domains_reduction_pct", "new_tracking_domains_after_reject",
       "third_party_domains_change",
       "classifier", "screenshots", "raw_log", "notes"]
)


# ---------------------------------------------------------------- VPN exit --
def _split_org(org):
    """ipinfo reports org as 'AS7922 Comcast Cable ...'; return (asn, name)."""
    org = org or ""
    m = re.match(r"^(AS\d+)\s+(.*)$", org)
    return (m.group(1), m.group(2)) if m else ("", org)


GEO_SOURCES = [
    ("ipapi.co", "https://ipapi.co/json/",
     lambda j: dict(ip=j.get("ip"), country=j.get("country_code") or j.get("country"),
                    region=j.get("region"), city=j.get("city"),
                    asn=j.get("asn"), org=j.get("org"))),
    ("ipinfo.io", "https://ipinfo.io/json",
     lambda j: dict(ip=j.get("ip"), country=j.get("country"), region=j.get("region"),
                    city=j.get("city"), asn=_split_org(j.get("org"))[0],
                    org=_split_org(j.get("org"))[1])),
    ("country.is", "https://api.country.is",
     lambda j: dict(ip=j.get("ip"), country=j.get("country"))),
]


def geo_skipped():
    return dict(ok="skipped", ip="", asn="", org="", region="", city="",
                sources="", country="", reason="")


def check_exit(playwright, expected, expect_state=None, min_sources=2, attempts=2):
    """Look up the current exit IP at several independent services and decide
    whether it really is in `expected` (a country code, optionally a state name).
    Returns a dict with ok (bool), the IP details, per-service answers and a reason."""
    answers = {}
    ctx = playwright.request.new_context()
    try:
        for attempt in range(attempts):
            answers = {}
            for name, url, parse in GEO_SOURCES:
                try:
                    r = ctx.get(url, timeout=15000)
                    if r.ok:
                        d = parse(r.json())
                        if d.get("country"):
                            d["country"] = d["country"].strip().upper()
                            answers[name] = d
                except Exception:
                    continue
            if len(answers) >= min_sources:
                break
            if attempt + 1 < attempts:
                time.sleep(3)
    finally:
        ctx.dispose()

    def first(key):
        return next((d[key] for d in answers.values() if d.get(key)), "")

    info = dict(ok=False, ip=first("ip") or "", asn=first("asn") or "", org=first("org") or "",
                region=first("region") or "", city=first("city") or "",
                sources=";".join(f"{n}={d['country']}" for n, d in answers.items()),
                country="/".join(sorted({d["country"] for d in answers.values()})), reason="")
    if len(answers) < min_sources:
        info["reason"] = (f"only {len(answers)} geolocation service(s) answered, "
                          f"need {min_sources}")
    elif any(d["country"] != expected for d in answers.values()):
        info["reason"] = f"exit country mismatch (expected {expected}): {info['sources']}"
    elif expect_state and not any(expect_state.lower() in (d.get("region") or "").lower()
                                  for d in answers.values()):
        info["reason"] = (f"exit is in '{info['region'] or '?'}', expected state/region "
                          f"'{expect_state}'")
    else:
        info["ok"] = True
    return info


# ----------------------------------------------------------------- trackers --
def ensure_filters(paths):
    """Download the default filter lists if they are missing."""
    for p in paths:
        path = Path(p)
        if path.exists() or path.name not in FILTER_URLS:
            continue
        print(f"Downloading {path.name} ...", end=" ", flush=True)
        try:
            with urllib.request.urlopen(FILTER_URLS[path.name], timeout=60) as r:
                path.write_bytes(r.read())
            print("ok")
        except Exception as e:
            print(f"failed ({type(e).__name__}). Download {FILTER_URLS[path.name]} "
                  f"and save it as {path} to enable tracker classification.")


class TrackerList:
    """Domain and path-prefix subset of ABP/EasyPrivacy rules ('||host^' and
    '||host/path'). Wildcard, regex and exception rules are skipped."""

    def __init__(self, paths):
        self.domains, self.paths, self.sources = set(), {}, []
        for p in paths:
            path = Path(p)
            if not path.exists():
                continue
            with path.open(encoding="utf-8", errors="ignore") as f:
                for line in f:
                    self._add(line.strip())
            self.sources.append(path.name)

    @property
    def active(self):
        return bool(self.domains or self.paths)

    @property
    def label(self):
        return ("domain-subset:" + "+".join(self.sources)) if self.active else "none"

    def _add(self, line):
        if (not line or line[0] in "![" or line.startswith("@@") or "##" in line
                or "#@#" in line or "#?#" in line or not line.startswith("||")):
            return
        body, _, opts = line[2:].partition("$")
        if opts and ("domain=" in opts or "~" in opts):
            return
        m = re.match(r"^([a-z0-9][a-z0-9.-]*[a-z0-9])(.*)$", body, re.I)
        if not m:
            return
        host, rest = m.group(1).lower(), m.group(2)
        if rest in ("", "^", "^|"):
            self.domains.add(host)
        elif rest.startswith("/") and not any(c in rest for c in "*|"):
            prefix = rest.rstrip("^")
            if prefix and "^" not in prefix:
                self.paths.setdefault(host, []).append(prefix)

    def is_tracking(self, url):
        if not self.active:
            return None
        u = urlparse(url)
        host = (u.hostname or "").lower()
        if not host:
            return False
        pq = (u.path or "/") + (("?" + u.query) if u.query else "")
        labels = host.split(".")
        for i in range(len(labels) - 1):
            h = ".".join(labels[i:])
            if h in self.domains:
                return True
            for pre in self.paths.get(h, ()):
                if pq.startswith(pre):
                    return True
        return False


# ---------------------------------------------------------------- recording --
class Recorder:
    def __init__(self, page):
        self.records = []
        self.phase = "pre"
        self.t0 = time.monotonic()
        page.on("request", self._on_request)

    def start(self, phase):
        self.phase = phase
        self.t0 = time.monotonic()

    def _on_request(self, req):
        url = req.url
        if not url.startswith(("http://", "https://")):
            return
        try:
            sub = req.resource_type == "document" and req.frame.parent_frame is not None
        except Exception:  # service-worker requests have no frame
            sub = False
        self.records.append(dict(
            phase=self.phase, t=round(time.monotonic() - self.t0, 3), url=url,
            rtype=req.resource_type, method=req.method, subframe=sub))


def annotate(records, first_party, tl):
    for r in records:
        r["domain"] = registrable(urlparse(r["url"]).hostname or "")
        r["third_party"] = r["domain"] != first_party
        r["tracking"] = tl.is_tracking(r["url"])


def phase_stats(records, phase, classified):
    rs = [r for r in records if r["phase"] == phase]
    tp = [r for r in rs if r["third_party"]]
    trk = [r for r in rs if r["tracking"]]
    stats = {
        "requests": len(rs),
        "third_party_requests": len(tp),
        "third_party_domains": len({r["domain"] for r in tp}),
        "tracking_requests": len(trk) if classified else "",
        "tracking_domains": len({r["domain"] for r in trk}) if classified else "",
    }
    return stats, {r["domain"] for r in trk}


def cookie_stats(ctx, first_party):
    cookies = ctx.cookies()
    tp = [c for c in cookies if registrable(c["domain"].lstrip(".")) != first_party]
    slim = [{k: c.get(k) for k in ("name", "domain", "path", "expires", "secure",
                                   "httpOnly", "sameSite")} for c in cookies]
    return len(cookies), len(tp), slim


# --------------------------------------------------------------- interaction --
def locate_controls(page, cfg):
    accept = find_visible(page, css=cfg["accept"]) if cfg.get("accept") else None
    reject = find_visible(page, css=cfg["reject"]) if cfg.get("reject") else None
    settings = find_visible(page, css=cfg["settings"]) if cfg.get("settings") else None
    if accept is None:
        accept = find_visible(page, text_re=ACCEPT_RE, not_re=REJECT_RE)
    if reject is None:
        reject = find_visible(page, text_re=REJECT_RE)
    if settings is None and (accept is not None or reject is not None):
        settings = find_visible(page, text_re=SETTINGS_RE)
    return accept, reject, settings


def find_link(page, text_re):
    """A visible link/button anywhere on the page (footer links are not overlays)."""
    for frame in page.frames:
        try:
            loc = frame.locator("a, button, [role=button]").filter(has_text=text_re)
            for i in range(min(loc.count(), 10)):
                el = loc.nth(i)
                if el.is_visible() and len((el.inner_text(timeout=1000) or "").strip()) <= 80:
                    return el
        except Exception:
            continue
    return None


def act(el):
    try:
        el.click(timeout=5000)
    except Exception:
        el.click(timeout=5000, force=True)


def confirm_if_needed(page):
    page.wait_for_timeout(1000)
    confirm = find_visible(page, text_re=CONFIRM_RE)
    if confirm is not None:
        act(confirm)
        return 1
    return 0


def do_reject(page, cfg, reject, settings):
    """Returns dict(path, clicks, done). Never guesses: unresolved -> done=False."""
    clicks = 0
    try:
        if reject is not None:
            act(reject)
            return dict(path="first screen", clicks=1, done=True)

        if settings is not None:
            act(settings)
            clicks = 1
            page.wait_for_timeout(1500)
            pref = find_visible(page, css=cfg["pref_reject"]) if cfg.get("pref_reject") else None
            if pref is None:
                pref = find_visible(page, text_re=REJECT_RE)
            if pref is None:
                return dict(path="settings opened, no reject found (manual)", clicks=clicks, done=False)
            act(pref)
            clicks += 1
            path = "settings -> reject"
            extra = confirm_if_needed(page)
            if extra:
                clicks += extra
                path += " -> confirm"
            return dict(path=path, clicks=clicks, done=True)

        link = find_link(page, DNSS_RE)
        if link is not None:
            act(link)
            clicks = 1
            page.wait_for_timeout(2000)
            opt = find_visible(page, text_re=OPTOUT_RE)
            if opt is None:
                return dict(path="do-not-sell link opened, no opt-out control found (manual)",
                            clicks=clicks, done=False)
            act(opt)
            clicks += 1
            path = "do-not-sell link -> opt-out"
            extra = confirm_if_needed(page)
            if extra:
                clicks += extra
                path += " -> confirm"
            return dict(path=path, clicks=clicks, done=True)
    except Exception as e:
        return dict(path=f"click failed: {type(e).__name__} (manual)", clicks=clicks, done=False)
    return dict(path="", clicks=0, done=False)


def scroll(page):
    for f in (0.33, 0.66, 1.0):
        try:
            page.evaluate("f => window.scrollTo(0, document.documentElement.scrollHeight * f)", f)
        except Exception:
            pass
        page.wait_for_timeout(600)
    try:
        page.evaluate("window.scrollTo(0, 0)")
    except Exception:
        pass


def snap(page, path):
    try:
        page.screenshot(path=str(path))
        return str(path)
    except Exception:
        return ""


# --------------------------------------------------------------------- visit --
def run_visit(browser, row, region, args, dirs, tl, geo):
    company = row["company"].strip()
    url = (row.get(region) or "").strip() or (row.get("default_url") or "").strip()
    out = {k: "" for k in FIELDS}
    out.update(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               company=company, sector=row.get("sector", ""), region=region,
               geo_country=geo["country"], geo_ok=geo["ok"],
               exit_ip=geo["ip"], exit_asn=geo["asn"], exit_org=geo["org"],
               exit_region=geo["region"], exit_city=geo["city"], geo_sources=geo["sources"],
               vpn=args.vpn, run_label=args.label, input_url=url,
               classifier=tl.label)
    if not url:
        out["status"], out["outcome"] = "no url for region", "skipped"
        return out

    base = f"{slug(company)}_{region}"
    ctx = browser.new_context(locale=args.locale, timezone_id=args.timezone or REGION_TZ[region],
                              viewport={"width": 1366, "height": 768})
    page = ctx.new_page()
    rec = Recorder(page)
    shots, notes, cookies_log = [], [], {}
    first_party = ""
    try:
        # ---- phase: pre (no interaction) ----
        rec.start("pre")
        page.goto(url, wait_until="domcontentloaded", timeout=45000)
        page.wait_for_timeout(args.wait * 1000)
        if args.scroll:
            scroll(page)
        try:
            title = page.title() or ""
        except Exception:
            title = ""
        landing = page.url
        out["final_url"] = landing
        out["status"] = "blocked?" if BLOCK_RE.search(title) else "ok"
        first_party = registrable(urlparse(landing).hostname)
        n_ck, n_tp_ck, cookies_log["pre"] = cookie_stats(ctx, first_party)
        out.update(pre_cookies=n_ck, pre_third_party_cookies=n_tp_ck)
        shots.append(snap(page, dirs["shots"] / f"{base}_pre.png"))

        cmp_name = detect_cmp(page)
        cfg = CMPS.get(cmp_name, {})
        out["cmp"] = cmp_name or "unknown"
        accept, reject, settings = locate_controls(page, cfg)
        out["banner_pre"] = any(c is not None for c in (accept, reject, settings))

        done = False
        if out["status"] == "ok":
            # ---- phase: click ----
            rec.start("click")
            res = do_reject(page, cfg, reject, settings)
            out.update(reject_path=res["path"], reject_clicks=res["clicks"] or "",
                       reject_done=res["done"])
            done = res["done"]
            if done:
                page.wait_for_timeout(args.settle * 1000)
                shots.append(snap(page, dirs["shots"] / f"{base}_postclick.png"))
                out["banner_gone_after_click"] = not any(
                    c is not None for c in locate_controls(page, cfg))

                # ---- phase: reload (stored choice applied) ----
                rec.start("reload")
                if page.url.split("#")[0] != landing.split("#")[0]:
                    page.goto(landing, wait_until="domcontentloaded", timeout=45000)
                else:
                    page.reload(wait_until="domcontentloaded", timeout=45000)
                page.wait_for_timeout(args.wait * 1000)
                if args.scroll:
                    scroll(page)
                out["banner_after_reload"] = any(
                    c is not None for c in locate_controls(page, cfg))
                shots.append(snap(page, dirs["shots"] / f"{base}_reload.png"))
                n_ck, n_tp_ck, cookies_log["reload"] = cookie_stats(ctx, first_party)
                out.update(reload_cookies=n_ck, reload_third_party_cookies=n_tp_ck)

        # ---- outcome ----
        if out["status"] != "ok":
            out["outcome"] = "blocked"
        elif done:
            out["outcome"] = "rejected"
        elif out["banner_pre"]:
            out["outcome"] = "banner, reject not completed"
        else:
            out["outcome"] = "no banner or opt-out found"

        # ---- statistics ----
        annotate(rec.records, first_party, tl)
        classified = tl.active
        pre_s, pre_set = phase_stats(rec.records, "pre", classified)
        for k, v in pre_s.items():
            out[f"pre_{k}"] = v
        if done:
            click_s, click_set = phase_stats(rec.records, "click", classified)
            rel_s, rel_set = phase_stats(rec.records, "reload", classified)
            for k, v in click_s.items():
                out[f"click_{k}"] = v
            for k, v in rel_s.items():
                out[f"reload_{k}"] = v
            out["third_party_domains_change"] = (rel_s["third_party_domains"]
                                                 - pre_s["third_party_domains"])
            if classified:
                out["tracking_requests_change"] = rel_s["tracking_requests"] - pre_s["tracking_requests"]
                out["tracking_domains_change"] = rel_s["tracking_domains"] - pre_s["tracking_domains"]
                if pre_s["tracking_domains"]:
                    out["tracking_domains_reduction_pct"] = round(
                        100 * (pre_s["tracking_domains"] - rel_s["tracking_domains"])
                        / pre_s["tracking_domains"], 1)
                out["new_tracking_domains_after_reject"] = len((click_set | rel_set) - pre_set)
            if out["banner_after_reload"]:
                notes.append("banner shown again after reload (choice may not persist)")

        raw_path = dirs["raw"] / f"{base}.jsonl"
        with raw_path.open("w", encoding="utf-8") as f:
            for r in rec.records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (dirs["raw"] / f"{base}_cookies.json").write_text(
            json.dumps(cookies_log, indent=1), encoding="utf-8")
        out["raw_log"] = str(raw_path)
    except Exception as e:
        out["status"] = out["status"] if out["status"] else f"error: {type(e).__name__}"
        out["outcome"] = f"error: {type(e).__name__}"
    finally:
        out["screenshots"] = ";".join(s for s in shots if s)
        out["notes"] = "; ".join(notes)
        ctx.close()
    return out


def read_names(path):
    with open(path, encoding="utf-8") as f:
        return {ln.strip().lower() for ln in f if ln.strip() and not ln.startswith("#")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", required=True, choices=sorted(REGION_TZ))
    ap.add_argument("--sites", default="sites.csv")
    ap.add_argument("--shortlist", help="text file, one company name per line")
    ap.add_argument("--only", help="comma-separated company names (overrides nothing else)")
    ap.add_argument("--out", default="experiment.csv")
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--shots", default="screenshots_exp")
    ap.add_argument("--filters", nargs="*", default=["easyprivacy.txt"])
    ap.add_argument("--no-classify", action="store_true", help="skip tracker classification")
    ap.add_argument("--locale", default="en-US")
    ap.add_argument("--wait", type=int, default=8, help="seconds to observe after each page load")
    ap.add_argument("--settle", type=int, default=5, help="seconds to observe after the reject click")
    ap.add_argument("--scroll", action="store_true", help="scroll the page in every phase")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--browser-arg", action="append", default=[],
                    help="extra Chromium flag, e.g. --browser-arg=--proxy-server=...")
    ap.add_argument("--skip-geo-check", action="store_true",
                    help="do not verify the VPN exit (local tests only)")
    ap.add_argument("--expect-state", help="also require this state/region, e.g. California")
    ap.add_argument("--min-geo-sources", type=int, default=2,
                    help="how many geolocation services must answer (default 2); all must agree")
    ap.add_argument("--recheck-every", type=int, default=10,
                    help="re-verify the exit every N visits (default 10; 0 = only at the end)")
    ap.add_argument("--timezone", help="override the region's timezone, e.g. America/Los_Angeles")
    ap.add_argument("--vpn", default="", help="VPN provider name, recorded in every row")
    ap.add_argument("--label", default="", help="free label recorded in every row, e.g. r1 or US-CA")
    ap.add_argument("--shuffle", action="store_true", help="visit sites in random order")
    ap.add_argument("--seed", type=int, help="seed for --shuffle (printed if not given)")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    dirs = {"raw": Path(args.raw), "shots": Path(args.shots)}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    with open(args.sites, newline="", encoding="utf-8") as f:
        sites = list(csv.DictReader(f))
    wanted = set()
    if args.shortlist:
        wanted |= read_names(args.shortlist)
    if args.only:
        wanted |= {n.strip().lower() for n in args.only.split(",") if n.strip()}
    if wanted:
        known = {r["company"].strip().lower() for r in sites}
        missing = sorted(wanted - known)
        if missing:
            print("Not found in sites file:", ", ".join(missing))
        sites = [r for r in sites if r["company"].strip().lower() in wanted]

    tl = TrackerList([])
    if not args.no_classify:
        ensure_filters(args.filters)
        tl = TrackerList(args.filters)
    print(f"Tracker classifier: {tl.label}"
          + (f" ({len(tl.domains)} domain rules, {sum(map(len, tl.paths.values()))} path rules)"
             if tl.active else " - tracking columns will be blank"))

    if out_path.exists() and out_path.stat().st_size:
        with out_path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != FIELDS:
            sys.exit(f"{out_path} has different columns (written by an older version of this "
                     "script). Use a new --out file, or rename the old one.")
    done = set() if args.redo else load_done(out_path)
    new_file = not out_path.exists() or out_path.stat().st_size == 0

    if args.shuffle:
        seed = args.seed if args.seed is not None else random.randrange(1 << 30)
        random.Random(seed).shuffle(sites)
        print(f"Site order shuffled (seed {seed})")
    todo = []
    for row in sites:
        company = row["company"].strip()
        if (company, args.region) in done:
            print(f"skip {company} ({args.region}) - already in {out_path}")
        else:
            todo.append(row)

    check_kw = dict(expected=args.region, expect_state=args.expect_state,
                    min_sources=args.min_geo_sources)
    with sync_playwright() as p:
        if args.skip_geo_check:
            geo = geo_skipped()
        else:
            geo = check_exit(p, **check_kw)
            print(f"Exit: {geo['ip'] or '?'} | {geo['sources'] or 'no answer'} | "
                  f"{geo['region'] or '?'}, {geo['city'] or '?'} | {geo['asn']} {geo['org']}")
            if not geo["ok"]:
                print(f"Geo check failed ({geo['reason']}). Connect to the right VPN exit "
                      "or pass --skip-geo-check.")
                sys.exit(2)
            print(f"Exit verified: {args.region}"
                  + (f" / {args.expect_state}" if args.expect_state else ""))

        browser = p.chromium.launch(headless=not args.headed, args=args.browser_arg)
        n = n_rej = 0
        batch = []
        with out_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
                fh.flush()
            for i, row in enumerate(todo):
                company = row["company"].strip()
                print(f"[{args.region}] {company} ...", end=" ", flush=True)
                res = run_visit(browser, row, args.region, args, dirs, tl, geo)
                batch.append(res)
                n += 1
                n_rej += 1 if res["outcome"] == "rejected" else 0
                trk = (f" | tracking domains {res['pre_tracking_domains']} -> {res['reload_tracking_domains']}"
                       if res["outcome"] == "rejected" and tl.active else "")
                print(f"{res['outcome']} | cmp={res['cmp'] or '-'} | "
                      f"path={res['reject_path'] or '-'}{trk}")
                last = i == len(todo) - 1
                if args.skip_geo_check:
                    writer.writerows(batch)
                    fh.flush()
                    batch = []
                elif last or (args.recheck_every and len(batch) >= args.recheck_every):
                    geo_end = check_exit(p, **check_kw)
                    if not geo_end["ok"]:
                        names = ", ".join(r["company"] for r in batch)
                        print(f"\nExit check FAILED after these visits ({geo_end['reason']}): {names}\n"
                              "Those rows were NOT saved. Reconnect to the right VPN exit and run "
                              "the same command again; finished sites are skipped.")
                        sys.exit(3)
                    for r in batch:
                        r["exit_ip_end"] = geo_end["ip"]
                    writer.writerows(batch)
                    fh.flush()
                    batch = []
                    geo = geo_end
                if not last:
                    time.sleep(random.uniform(4, 8))
        browser.close()
    print(f"\nDone: {n} visited, {n_rej} rejected cleanly -> {out_path}")


if __name__ == "__main__":
    main()
