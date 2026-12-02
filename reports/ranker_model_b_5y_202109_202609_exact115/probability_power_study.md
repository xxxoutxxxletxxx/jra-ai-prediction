# Model B win-probability power study

## Scope and method

- Source: the saved weekly out-of-fold predictions for the 115-feature production Model B.
- Period: 2021-09-04 through 2026-08-30; 4,742 races and 64,943 runners.
- Race scope: JRA flat races in class 2, class 3, open, listed, G1, G2, or G3, with first prize over 8,000,000 yen. Class 1 and lower are excluded.
- Split: choose a single power on 2021-09-01 through 2024-08-31, then evaluate it on 2024-09-01 through 2026-08-31. The later period was not used to select the power.
- Transformation: within each race, `q_i = p_i**gamma / sum(p_j**gamma)`.
- Selection criterion: runner-level Brier score over a grid from 0.80 to 1.50 in 0.025 increments.

The saved predictions are already weekly Walk-Forward predictions. The existing model also selects its softmax temperature from the preceding three-month calibration window.

## Results on the two-year holdout

The first three years selected `gamma = 1.00`, so the data did not support additional sharpening under the Brier criterion.

| Power | Brier | Log loss | Mean predicted win probability | Actual runner win rate | Top1 mean predicted probability | Top1 actual win rate |
|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 0.061786 | 0.226707 | 7.347% | 7.351% | 27.211% | 28.925% |
| 1.05 | 0.061799 | 0.226831 | 7.347% | 7.351% | 28.316% | 28.925% |
| 1.10 | 0.061841 | 0.227098 | 7.347% | 7.351% | 29.414% | 28.925% |
| 2.00 | 0.065733 | 0.250700 | 7.347% | 7.351% | 46.656% | 28.925% |

`gamma=1.05` brings the mean Top1 probability closer to its observed win rate, but slightly worsens both runner-level Brier score and log loss. Squaring probabilities (`gamma=2`) substantially worsens calibration. Since the power transform is monotonic within each race, it does not change the Top1 horse or the Top1 betting return.

## Holdout calibration by unchanged prediction rank

| Prediction rank | Runners | Mean predicted win probability | Actual win rate |
|---|---:|---:|---:|
| 1 | 1,898 | 27.21% | 28.93% |
| 2 | 1,898 | 16.83% | 15.28% |
| 3 | 1,898 | 12.26% | 11.49% |
| 4–5 | 3,796 | 8.50% | 8.88% |
| 6–8 | 5,629 | 4.93% | 4.90% |
| 9–12 | 6,452 | 2.64% | 2.50% |
| 13–16 | 4,004 | 1.40% | 1.65% |
| 17–20 | 259 | 1.13% | 0.77% |

The aggregate 13–16 group is underpredicted, not overpredicted. The 17–20 result is based on only 259 runners and two wins, so it is highly uncertain.

### Ranks with repeated overprediction

| Rank | Five-year sample; actual wins | Five-year predicted / actual | Holdout sample; actual wins | Holdout predicted / actual |
|---:|---:|---:|---:|---:|
| 9 | 4,479; 126 | 3.22% / 2.81% | 1,776; 46 | 3.31% / 2.59% |
| 15 | 2,344; 16 | 1.14% / 0.68% | 911; 6 | 1.23% / 0.66% |

Ranks 9 and 15 are overpredicted in both periods. Rank 15 has the larger relative gap, but only 16 actual wins across five years, so its observed rate is noisy. Other ranks beyond 12 do not show a consistent overprediction pattern; in particular, ranks 13, 14, and 16 were underpredicted in the two-year holdout.

### Full holdout list: ranks 1–18

The gap is predicted rate minus actual rate; positive values mean overprediction. “Predicted wins” is the sum of the probabilities for that rank.

| Rank | Runners | Predicted wins | Actual wins | Predicted win rate | Actual win rate | Gap |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,898 | 516.46 | 549 | 27.21% | 28.93% | −1.71 pt |
| 2 | 1,898 | 319.35 | 290 | 16.83% | 15.28% | +1.55 pt |
| 3 | 1,898 | 232.75 | 218 | 12.26% | 11.49% | +0.78 pt |
| 4 | 1,898 | 180.02 | 189 | 9.48% | 9.96% | −0.47 pt |
| 5 | 1,898 | 142.51 | 148 | 7.51% | 7.80% | −0.29 pt |
| 6 | 1,893 | 113.19 | 110 | 5.98% | 5.81% | +0.17 pt |
| 7 | 1,885 | 91.31 | 80 | 4.84% | 4.24% | +0.60 pt |
| 8 | 1,851 | 73.24 | 86 | 3.96% | 4.65% | −0.69 pt |
| 9 | 1,776 | 58.80 | 46 | 3.31% | 2.59% | +0.72 pt |
| 10 | 1,675 | 46.32 | 45 | 2.77% | 2.69% | +0.08 pt |
| 11 | 1,561 | 36.51 | 38 | 2.34% | 2.43% | −0.10 pt |
| 12 | 1,440 | 28.63 | 32 | 1.99% | 2.22% | −0.23 pt |
| 13 | 1,283 | 21.86 | 26 | 1.70% | 2.03% | −0.32 pt |
| 14 | 1,117 | 15.96 | 24 | 1.43% | 2.15% | −0.72 pt |
| 15 | 911 | 11.17 | 6 | 1.23% | 0.66% | +0.57 pt |
| 16 | 693 | 6.99 | 10 | 1.01% | 1.44% | −0.43 pt |
| 17 | 151 | 1.93 | 1 | 1.28% | 0.66% | +0.61 pt |
| 18 | 108 | 1.01 | 1 | 0.94% | 0.93% | +0.01 pt |

## Conclusion

No additional fixed power was added. On this recent Model B, runner-level predicted and actual win rates already agree closely, and the out-of-sample calibration criterion selects no extra sharpening. The earlier odds-band result came from a different evaluation/model and should not be assumed to describe this Model B.

The existing temperature calibration already controls probability sharpness: applying a normalized power to race probabilities is equivalent to changing the softmax temperature. Its selection is implemented in `src/ranker_walk_forward_backtest.py` and is used by production prediction and the five-year Walk-Forward evaluation.
