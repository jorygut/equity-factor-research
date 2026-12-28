# Pre-registration: issuance-intent filings (S-3, 424B5, S-8)

**Written and committed BEFORE these features were built or evaluated.**
Date 2026-12-27. Signs are fixed here and must be copied unchanged into
`src/features/issuance_filing_features.py`.

## Why

`net_share_issuance` is the strongest signal in this repo. It reads issuance
from the share count, which moves a quarter or more after the decision to
issue. The decision itself is public earlier, in EDGAR filings:
- **S-3 / S-3ASR:** a shelf registration, the option to issue.
- **424B5:** a prospectus supplement, the takedown of an offering off the
  shelf. This includes at-the-market programmes.
- **S-8:** registration of shares for employee plans, future dilution.

These filings are public the day they are filed, so `filed < rebalance
date` is enough for point-in-time use.

They come from the EDGAR submissions JSON already cached for every
universe CIK (`.cache/sec.sqlite`, fetched for `sec_filings_meta`, which
kept only 10-K/10-Q/8-K). No returns were looked at. Form counts were
tabulated on a 150-firm sample:
- 424B5 at 103 of 150 firms.
- S-3/S-3ASR at about 115.
- S-8 at 148.

## Features and signs

| Feature | Construction | Sign | Basis |
|---|---|---|---|
| `shelf_takedowns_12m` | log(1 + number of 424B5 filed in the 365 days before t) | **−** | Shelf and ATM issuers underperform: Autore, Kumar & Shome (2008, JFQA); Billett, Floros & Garfinkel (2019, JFQA). Takedowns include debt, and debt issuers also underperform (Spiess & Affleck-Graves 1999). |
| `shelf_registered_12m` | 1 if an S-3, S-3ASR, S-3/A or F-3 was filed in the 365 days before t, else 0 | **−** | Autore et al. (2008). Registering the option signals intent. |
| `s8_filings_12m` | log(1 + number of S-8 filed in the 365 days before t) | **−** | Employee-plan registrations precede dilution. Fama & French (2008) and Pontiff & Woodgate (2008) find that issuance through any channel predicts low returns. The weakest prior of the three. |
| `wksi_automatic_shelf` | 1 if any S-3ASR was ever filed before t | **0 (control)** | Automatic shelves are only for well-known seasoned issuers, so this mostly measures size and seasoning. No sign claimed. |

Rules for the counts:
- Firms with no filings get 0, not missing. Every name with a CIK in the
  universe is scored.
- Amendments (`/A`) do not count, except S-3/A in the shelf indicator,
  where an amended registration is still a registration.

## Decision rule (unchanged)

- Breadth ≥ 50 names on the median date. With zeros filled, breadth is the
  universe.
- Sign test ≥ 5 of 6.
- |NW t| ≥ 2.0 and Bonferroni 2.39.
- |rank corr with the composite| < 0.3.

Also reported, no decision: the correlation of each feature with
`net_share_issuance` itself.

Sample: 2008 onward, since the 12-month window needs 2007 filings.

## What I expect, stated in advance

- The S&P 1500 is mostly large seasoned firms, where 424B5 is
  overwhelmingly debt. So `shelf_takedowns_12m` will be weak, t around −1.
- `shelf_registered_12m` is nearly universal among WKSIs, which renew
  every three years. Expect noise.
- `s8_filings_12m` is the one I'd bet on, at t around −1.5. It is cheap,
  timely dilution, probably correlated about 0.2 with
  `net_share_issuance`.
- A family pass is unlikely. Ties at zero make the rank IC coarse.

## Trial budget

825 trials to date. This adds **4 × 2 = 8**, for **833**.
