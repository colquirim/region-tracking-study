#!/usr/bin/env python3
"""Find which companies show a cookie banner, per region and across regions.

Reads one or more result CSVs (prescreen.py `results.csv`, or experiment.py
`experiment.csv`), one per region run or already combined. Region comes from the
`region` column, so file names do not matter.

Examples
  python3 findbanners.py results.csv                              # one combined file (default name)
  python3 findbanners.py results_DE.csv results_CH.csv results_HK.csv results_US.csv
  python3 findbanners.py results_*.csv --regions HK US            # banner in both HK and US
  python3 findbanners.py results_*.csv --min-regions 3            # banner in at least 3 regions
  python3 findbanners.py results_*.csv --out-prefix mystudy       # custom output names

Outputs (in the current folder)
  <prefix>_table.csv      one row per company, status per region
  <prefix>_shortlist.txt  companies that qualify, one per line (use with experiment.py --shortlist)
  <prefix>_retest.txt     companies that would qualify if their unknown regions turned out to have a banner
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict

DEFAULT_REGIONS = ["DE", "CH", "HK", "US"]
BANNER_COLS = ("banner_detected", "banner_pre")  # prescreen.py, experiment.py
TRUE = {"true", "1", "yes", "y"}
FALSE = {"false", "0", "no", "n"}


def classify(row, col, require_geo):
    """Return 'banner', 'none' or 'unknown' for one result row."""
    if require_geo and (row.get("geo_ok") or "").strip().lower() == "false":
        return "unknown"  # visited from the wrong country, so the result does not count
    status = (row.get("status") or "").strip().lower()
    if status.startswith("error") or status.startswith("blocked") or status == "no url for region":
        return "unknown"
    outcome = (row.get("outcome") or "").strip().lower()
    if outcome in ("blocked", "skipped") or outcome.startswith("error"):
        return "unknown"
    val = (row.get(col) or "").strip().lower()
    if val in TRUE:
        return "banner"
    if val in FALSE:
        return "none"
    return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", default=["results.csv"],
                    help="result CSV file(s); default: results.csv (one combined file is fine)")
    ap.add_argument("--regions", nargs="+", default=DEFAULT_REGIONS,
                    help="regions that must ALL show a banner (default: DE CH HK US)")
    ap.add_argument("--min-regions", type=int, default=None,
                    help="instead of all of --regions, require a banner in at least N of them")
    ap.add_argument("--column", default=None, help="banner column (auto-detected by default)")
    ap.add_argument("--ignore-geo", action="store_true",
                    help="count rows even when geo_ok is False (not recommended)")
    ap.add_argument("--out-prefix", default="banners")
    args = ap.parse_args()
    regions = [r.upper() for r in args.regions]
    need = args.min_regions or len(regions)

    latest = {}  # (company, region) -> (timestamp, row, source); newest row wins on re-runs
    meta = {}
    col = args.column
    for path in args.files:
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if col is None:
                col = next((c for c in BANNER_COLS if c in (rd.fieldnames or [])), None)
                if col is None:
                    sys.exit(f"{path}: no banner column found (expected one of {BANNER_COLS})")
            elif col not in (rd.fieldnames or []):
                sys.exit(f"{path}: column '{col}' not found")
            for row in rd:
                company, region = (row.get("company") or "").strip(), (row.get("region") or "").strip().upper()
                if not company or not region:
                    continue
                meta.setdefault(company, row.get("sector") or "")
                key = (company, region)
                ts = row.get("timestamp") or ""
                if key not in latest or ts >= latest[key][0]:
                    latest[key] = (ts, row)

    status = defaultdict(dict)
    for (company, region), (_, row) in latest.items():
        status[company][region] = classify(row, col, not args.ignore_geo)

    # Per-region summary
    print(f"Banner column: {col} | {len(status)} companies | files: {len(args.files)}\n")
    print(f"{'region':<8}{'banner':>8}{'none':>8}{'unknown':>9}{'visited':>9}{'banner %':>10}")
    for r in sorted({r for s in status.values() for r in s}, key=lambda x: (x not in DEFAULT_REGIONS, DEFAULT_REGIONS.index(x) if x in DEFAULT_REGIONS else 0, x)):
        c = Counter(s.get(r) for s in status.values() if r in s)
        known = c["banner"] + c["none"]
        pct = f"{100 * c['banner'] / known:.0f}%" if known else "-"
        print(f"{r:<8}{c['banner']:>8}{c['none']:>8}{c['unknown']:>9}{sum(c.values()):>9}{pct:>10}")

    qualify, retest = [], []
    for company in sorted(status, key=str.lower):
        s = status[company]
        n_banner = sum(s.get(r) == "banner" for r in regions)
        n_unknown = sum(s.get(r, "unknown") == "unknown" for r in regions)
        if n_banner >= need:
            qualify.append(company)
        elif n_banner + n_unknown >= need and n_unknown:
            retest.append(company)

    label = f"banner in {'all of' if not args.min_regions else 'at least ' + str(need) + ' of'} {' '.join(regions)}"
    print(f"\nCompanies with {label}: {len(qualify)}")
    print(f"Companies that could still qualify (unknown in some regions, retest): {len(retest)}")

    # Per-region lists of banner companies, for quick reading
    print("\nBanner companies per region:")
    for r in regions:
        names = sorted((c for c, s in status.items() if s.get(r) == "banner"), key=str.lower)
        print(f"  {r} ({len(names)}): {', '.join(names) if names else '-'}")
    print(f"\nQualifying ({len(qualify)}): {', '.join(qualify) if qualify else '-'}")

    with open(f"{args.out_prefix}_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["company", "sector"] + regions + ["banner_regions", "qualifies"])
        for company in sorted(status, key=str.lower):
            s = status[company]
            w.writerow([company, meta.get(company, "")] + [s.get(r, "not visited") for r in regions]
                       + [sum(s.get(r) == "banner" for r in regions), company in qualify])
    with open(f"{args.out_prefix}_shortlist.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(qualify) + ("\n" if qualify else ""))
    with open(f"{args.out_prefix}_retest.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(retest) + ("\n" if retest else ""))
    print(f"\nWrote {args.out_prefix}_table.csv, {args.out_prefix}_shortlist.txt, {args.out_prefix}_retest.txt")


if __name__ == "__main__":
    main()
