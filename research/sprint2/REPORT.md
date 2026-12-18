# Sprint 2 — Expected minutes engine (18 December 2026)

Status: implemented, 28 local tests pass, approval required before merge. Based on frozen Sprint 1 (merge 53bffb8); M0 reproduced exactly on all reported baseline metrics. Scoring/fixture/attack/defcon/bonus formulas and optimiser untouched.

## Methods

- M0: original baseline.
- M1: historical start frequency over prior observations; six positional pseudo-observations.
- M2: exponential time-weighted prior starts, half-life five gameweeks; same shrinkage.
- M3: L2-regularised logistic model (fixed penalty, no retrospective hyperparameter search). Inputs: M1/M2, short 3/5/10-GW start rates, prior minutes, conditional starter and substitute minutes, substitute appearance frequency, age since last appearance and positional indicators. Train on rolling prior-season labelled observations from GW9 and current-season labels up to but not including target GW. Prior-season blank/double-week records are single-GW approximations (minutes capped at 90 and starts at 1). No historical status or current injury labels used in constructing prior features; some source statuses conflict with actual played minutes. New players' backfilled zero rows before their first observed appearance are excluded unless in preseason roster.
- M1–M4 share conditional minutes and appearance models: separate start, sub and DNP marginals; exponentially weighted conditional moments with fixed positional pseudo-observations. Start odds reconciled to 1 GK and 10 outfield starters per club; strict feasibility and 0–1 bounds. An unavailable player has zero probability for the immediately upcoming match; later weeks use the existing availability-recovery/lineup-decay weights.
- M4: selected historical M3 plus complete-XI source votes, fixed logit evidence 4.4 × (vote fraction – .5), decayed over horizon. Incomplete/missing club-source lineups are neutral. Weight not tuned, and no source-specific accuracy claimed. The historical variant is unchanged where no complete XI is available.

## Main chronological replay (no historical lineup evidence)

Identical fixed preseason roster (567), 15 target GWs, 8,505 observations per configuration. Prior-week results only; same schedule and non-minutes model as Sprint 1. M3 selected by lowest GW1–10 start Brier, ties by minutes MAE; GW11–15 is a later chronological diagnostic rather than untouched holdout. Fixed cohort and club membership, missing weekly injuries, retrospective outcomes/corrections and possible historic blank/double GWs limit live generalisation.

| Model | Minutes MAE | Start Brier | P60 Brier | xPts MAE | xPts RMSE | Spearman |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 36.271 | .2276 | .2167 | 1.8082 | 2.5489 | .2700 |
| M1 | 26.089 | .1607 | .1546 | 1.5504 | 2.3609 | .5363 |
| M2 | 27.293 | .1444 | .1435 | 1.5544 | 2.328 | .6162 |
| M3 | 19.996 | .1153 | .1162 | 1.3967 | 2.2338 | .6595 |
| Simple points benchmark | — | — | — | 1.3775 | 2.2677 | .6303 |

M3: 44.9% lower minutes MAE, 49.4% lower start Brier, 22.8% lower xPts MAE than M0. Slightly worse overall MAE than simple points benchmark, but lower RMSE and higher rank correlation. The candidate metric is independent of our selection model: the benchmark's top 100 per target GW.

| Top-100 candidates | Minutes MAE | Start Brier | xPts MAE | xPts RMSE | xPts bias | Spearman |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 43.827 | .3281 | 2.553 | 3.848 | -1.628 | .022 |
| M1 | 28.068 | .1747 | 2.620 | 3.563 | -.540 | .082 |
| M2 | 31.047 | .1716 | 2.525 | 3.551 | -.807 | .147 |
| M3 | 22.633 | .1295 | 2.600 | 3.437 | -.254 | .204 |

M3 does not improve every metric: candidate xPts MAE increases ~0.047 versus M0, despite lower RMSE, less negative bias and stronger ranks. M2 has the lowest candidate MAE. M3's later GW11–15 minutes MAE is 18.724 vs M0 35.795 and start Brier .1115 vs .2258; later period corroborates, but does not independently validate, selection.

## M4: limited historical sensitivity, genuine prospective forecast

One date-labelled GW1 archive, August 19 (FFScout and RotoWire, both with GW1 content); committed September 19, not independently authenticated as pre-deadline. Other early archives have ambiguous timezones/contents. Do not blend this subset into the homogeneous GW1–15 results or choose the source blend from one week. Same 567-player cohort; shared neutral availability; complete-XI restriction only applies to M4.

| Variant | GW1 minutes MAE | Start Brier | xPts MAE |
|---|---:|---:|---:|
| M0 with archive | 13.88 | .0742 | 1.395 |
| M3 historical | 26.84 | .1907 | 1.679 |
| M4 with archive | 20.87 | .1381 | 1.547 |

M4 improves over M3 with archived sources, but M0 with sources is better on this single reconstructed week. The source-fusion model is **experimental**, not yet a demonstrated improvement over the existing live engine. Source weight may be too conservative, or stricter complete-XI filtering may drop otherwise useful evidence; neither is resolved by one week. Maintain M0 as default; use M3 as tested no-source alternative and compare all three prospective forecasts.

GW16–19 forecasts for M0/M3/M4, each 2,732 rows, are in `gw16_19_forecasts.csv.gz` with real generation time and deadline; input capture from Sprint 1, not fresh sources. GW16 not yet realised; no score claimed. 683 players × 3 variants × 4 GWs. No missing xPts, team-start sums within 3e-12 of 11 and M3/M4 goalkeeper sums within 1e-12 of 1. M4 weekly CLI gives identical xPts to research run within 1e-12. Archive forecast precision eight decimal places. Calibration bins and full sample diagnostic tables included.

## Reproduce/use

```bash
OPENBLAS_NUM_THREADS=1 python -m src.selection_research --output runs/sprint2
OPENBLAS_NUM_THREADS=1 python -m src.research_run --inputs data/research_gw16_20261218 --output runs/sprint2_m4 --selection-model M4
python -m pytest -q
```

The regular weekly CLI accepts `--selection-model M0|M1|M2|M3|M4` and uses M3 for M4's missing-source fallback. For M4 in the ordinary historical replay, there are no historical source votes, so the result is M3, not a validation of lineup integration. Existing notebook and default CLI use M0 pending explicit model-promotion decision. No chip or transfer recommendations generated here. The original single-fixture-GW limitation remains.

Next research: prospectively score M0/M3/M4 against realised starts, appearances and points. Test stronger/learned source evidence only on earlier observations with genuine timestamped data, retaining later weeks as holdout. Also improve the time-varying historical player roster and availability proxy before calibrating attack/defence. Do not promote M4 or introduce Monte Carlo before proving the mean layer.
