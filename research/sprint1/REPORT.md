# Sprint 1 research baseline — 18 December 2026

**Review status:** ready for sign-off; no merge yet. Baseline formulas from `10318f27` (PR #5). No tuning or changes to transfer optimisation.

## Run and data integrity

- Official FPL API: GW1–15 completed; GW16 deadline 19 December 11:00 UTC. Current four-week projection covers GW16–19, 683 players × 4 = 2,732 rows, no non-finite xPts. The GW16 forecast is timestamped before the deadline in `data/predictions/gw16.csv`.
- FFScout and RotoWire: 219/220 player rows matched each, coverage accepted for all 20 teams. NMA was a GW11 article and rejected; discovery now requires the requested GW and checks the title. No fresh market override supplied (strength model for all 40 horizon fixtures).
- Realised fixture stats identify historical clubs even after transfers. All 567 preseason player IDs match the live player codes; 28 have changed clubs. No positive-minute historical rows lacked historical club attribution in this capture. Team start probabilities reconcile to 11 (max error < 3e-12); zero goalkeeper attack warnings and missing xPts.
- Original tests: 14 passed; after fixes and new tests: 20 passed. Replay points matched the earlier run exactly within 1e-12; no stochastic seed is required. Input files, code hashes and package versions in `manifest.json`.

## Historical reconstruction — not live forecast validation

15 rolling target GWs, 567 preseason players, 8,505 player-GW observations. Target GW inputs never enter training; fixed preseason roster, clubs, prices and scheduled fixtures; no archived weekly injury or predicted XI evidence, no retrospective market adjustments. Previous-week realised stats supply evidence. Actual scores are retrospectively collected from the official API; they may include subsequent corrections. This is a stress test of the no-lineup fallback, not an estimate of the model's normal pre-deadline accuracy. New signings are not included in the reconstructed forecast universe. Zero-minute availability is a proxy; current live run also inherits the existing historical availability heuristic.

Benchmark: player 2025/26 average points per recorded GW (1.5 fallback), updated with current-season average using a four-GW prior. Both predictions evaluated on identical target observations. Independent transfer-candidate subset: top 100 by benchmark before each GW.

| Subset | N | Model MAE | Benchmark MAE | Model RMSE | Benchmark RMSE | Model rank corr | Benchmark rank corr | Minutes MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 8,505 | 1.808 | 1.377 | 2.549 | 2.268 | .270 | .630 | 36.27 |
| Model expected minutes ≥45 | 270 | 1.977 | 1.764 | 2.757 | 2.541 | .134 | .540 | 39.40 |
| Benchmark top 100 per GW | 1,500 | 2.553 | 2.852 | 3.848 | 3.519 | .022 | .125 | 43.83 |

Full-universe xPts bias +0.216; candidate top-100 bias -1.628. Start Brier .228, P60 Brier .217. Expected player xG MAE .068 and xA MAE .039, bias -.0046 and -.0026. Team Poisson deviance 1.223 across 300 team-match forecasts; team clean-sheet Brier .199. Rank correlation pooled across player-GWs, not mean per-GW correlation. Per-GW, price-band and position breakdowns in `metrics.csv`.

The model without current predicted XIs spreads start probability too evenly. A mere 270 of 8,505 projected observations reach 45 expected minutes. In the independent top-100 subset, MAE improves but RMSE and rank correlation are worse: systematically underpredicting reliable starters is not a good ranking strategy. This is a strong signal to test the minutes layer first, rather than an excuse to tune blindly or claim that a historical missing-input reconstruction represents the deployed model.

## Current forecast example (GW16; expected points, not results)

| Player | xPts | Expected minutes |
|---|---:|---:|
| Haaland | 6.52 | 82.0 |
| De Cuyper | 5.21 | 75.5 |
| Gabriel | 5.20 | 85.3 |
| Ndiaye | 5.16 | 79.5 |
| Enzo | 5.08 | 80.8 |

## Next proposed sprint (not implemented)

1. Build an as-of minutes/start model from recency-weighted prior starts, minutes, club and position; compare neutral fallback, historical model and source consensus.
2. Evaluate on rolling held-out weeks with identical player cohorts; report Brier, reliability bins, minutes MAE, top-candidate rank and points errors.
3. Begin genuine weekly archiving (all source coverage, actual deadline, immutable inputs/forecast). Use GW16 onward as prospective holdout. Do not optimise parameters on the whole replay and then call the same weeks independent validation.
4. Once the minutes layer earns its keep, tune central attacking/fixture forecasts and then add distributional simulation. No chip, transfer-price or optimiser changes here.

## Reproduce

`python -m src.research_run --inputs data/research_gw16_20261218 --output runs/reproduce_gw16`

The manifest records the actual captured run; rerunning after the deadline does not create a new genuine pre-deadline snapshot. The current forecast, input capture and aggregate metrics are checked in; detailed replay CSVs are generated locally by the command. The existing single-fixture model does not yet support blank/double GWs. Notebook's stale squad was deliberately not used; transfer optimisation was not rerun.
