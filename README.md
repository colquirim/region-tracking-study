# Consent Banners Across Regions

Code and data for the study **"Consent Banners Across Regions: Design and Tracking After Rejection"** (Coleen Quirim, University of Basel, 2026).

The same multinational websites were visited from **Germany, Switzerland, Hong Kong, and California** to compare how their cookie banners are designed and whether rejecting cookies reduces tracking.

## Pipeline

| Step | Script | Input | Output |
|---|---|---|---|
| 1. Pre-screen 300 sites | `prescreen.py` | `sites.csv` | `results.csv`, `screenshots/` |
| 2. Pick sites with a banner in all regions | `findbanners.py` | `results.csv` | `banners_shortlist.txt` (17 sites), `banners_table.csv`, `banners_retest.txt` |
| 3. Log tracking before and after rejecting | `experiment.py` | `banners_shortlist.txt` | `exp_*.csv`, `raw_*/`, `shots_*/` |
| 4. Analyze | `analyze.py` | `exp_*.csv`, `results.csv` | `analysis/` |

## Setup

```bash
pip install playwright pandas numpy scipy matplotlib
python -m playwright install chromium
```

Steps 1 and 3 need a VPN connected to the target region (the study used Windscribe). Each script verifies the exit location and stops if it does not match.

## Usage

```bash
# 1. Pre-screen, once per region
python3 prescreen.py --region DE --sites sites.csv

# 2. Shortlist
python3 findbanners.py results.csv --out-prefix banners

# 3. Experiment, once per region and round (r1, r2, r3)
python3 experiment.py --region US --expect-state California --shortlist banners_shortlist.txt \
    --vpn "Windscribe" --label r1 --out exp_r1.csv --raw raw_r1 --shots shots_r1 --shuffle

# 4. Analysis (no browser or VPN needed)
python3 analyze.py --rounds exp_r1.csv exp_r2.csv exp_r3.csv \
    --control exp_chvpn.csv --shortlist banners_shortlist.txt --outdir analysis
```

Run `python3 <script>.py --help` for all options.

## How a visit works

Each visit in `experiment.py` uses a fresh headless Chromium profile (en-US, 1366 × 768) and has three phases:

1. **Before:** load the page and log all requests for 8 s.
2. **Click:** follow the reject path (first-screen button, settings dialog, or "Do Not Sell or Share" link) and log for 5 s.
3. **Reload:** reload with the stored choice and log for 8 s.

Tracking is the number of distinct domains matching the domain and path rules of [EasyPrivacy](https://easylist.to/) (`easyprivacy.txt`, version of November 16, 2026). Other rule types are skipped, so tracking is undercounted.

## Data

| Path | Content |
|---|---|
| `results.csv`, `screenshots/` | Pre-screen: 300 sites × 4 regions (November 3–16, 2026) |
| `exp_r1.csv` – `exp_r3.csv` | Experiment: 17 sites × 4 regions, three rounds (November 17, 2026; German round 3 on December 5) |
| `exp_chvpn.csv` | Control round: Switzerland through a Swiss VPN exit |
| `raw_*/` | Every request per visit (`.jsonl`) and cookie names and domains (`_cookies.json`, no values) |
| `shots_*/` | Screenshots before, after clicking, and after reloading |
| `analysis/` | Summary, test results, tables, and figures |

VPN exits: Frankfurt, Hong Kong, and Los Angeles (Windscribe). Switzerland used a direct connection from Basel.

## Limitations

- Tracking is undercounted (partial filter list).
- Banner detection relies on consent-platform selectors and button text, which can change over time.
- Blocked visits are detected from the page title only.
- A VPN changes only the apparent location.
- The scripts measure site behavior, not legal compliance.

## Ethics

Only public home pages were visited, 3–8 s apart, with an empty browser profile. No personal data or cookie values are stored.
