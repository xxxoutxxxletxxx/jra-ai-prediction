# Production Model B: five-year Top1 return

- Evaluation period: 2021-09-01 to 2026-08-31
- Eligible races: 4,742; features: 115
- Training cadence: weekly expanding-window Walk-Forward; each week uses only earlier race results.
- Calibration: preceding 3 months; same `forecast_ranker` and international-prior code as production.
- Scope: JRA flat races in class 2, class 3, open, listed, G1, G2, or G3; first prize > 8,000,000 yen.
- Stakes: one 100-yen win bet and one separate 100-yen place bet on each race's rank 1.
- Payouts: official settled payout records; this is a historical reference, not a pre-race-odds simulation.

## Production Model B
- Win: 86.54% (410,390 / 474,200 yen; 1,371 hits).
- Place: 82.33% (390,400 / 474,200 yen; 2,626 hits).

## Top1-anchor wide-flow strategy

The wide-flow strategy based on Plackett-Luce place-probability gaps returned at most 81.43% across the tested 2.0x-to-1.1x thresholds. See the [threshold analysis](wide_place_thresholds/summary.md); this is an in-sample threshold comparison on the same five-year period and is not evidence of profitable future performance.

## Comparison on the same races
- Common races: 4,742.
- Saved 116-feature weekly Ranker: win 83.45%, place 83.21%.
- Production Model B, 115 features: win 86.54%, place 82.33%.
