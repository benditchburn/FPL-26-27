"""Reproducible deterministic projections using explicitly supplied inputs.

Historical replay is a reconstruction, not an archived pre-deadline forecast.
The original projection functions and their numerical defaults are retained.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from src.current_season import append_event_to_history, build_team_event_actuals
from src.season_update import (build_player_prior_exposure, update_attack_priors_from_events,
    update_external_attack_priors_from_events, update_team_strengths_from_events)
from src.historical_minutes import build_minute_priors
from src.lineup_consensus import build_consensus
from src.start_probs import build_start_probs
from src.minutes import build_expected_minutes
from src.appearance import build_appearance_priors
from src.horizon_minutes import build_minutes_horizon
from src.defensive_points import build_defensive_priors, build_defensive_xpts
from src.bonus_points import build_bonus_priors, build_bonus_xpts
from src.fotmob_history import match_external_priors
from src.fixture_projection import project_team_fixtures
from src.attack_projection import build_attack_horizon
from src.xpts import build_xpts

BASELINE_COMMIT = '10318f27c8fbc2eacdb6c142792f0c33a478c505'


def project(model, players, hist_base, team_base, external_history, events, fixtures,
            market_odds, start_gw, horizon, lineup_matches, calibrator, minutes_variants=None):
    """Return player/fixture forecasts; prohibit target/future events as evidence."""
    if any(gw >= start_gw for gw, _ in events):
        raise ValueError('Target or future GW supplied as training evidence')
    if list(gw for gw, _ in events) != list(range(1, start_gw)):
        raise ValueError('Expected every earlier gameweek, ordered and complete')
    max_gw = min(38, start_gw + horizon - 1)
    consensus = build_consensus(players, *lineup_matches)
    starts = build_start_probs(consensus)
    hist = hist_base.copy()
    for gw, event in events:
        # Only roster members enter player histories; other realised players can
        # still supply team-level attacking opportunity.
        hist = append_event_to_history(hist, event[event['Player ID'].isin(players['Player ID'])], players, gw)
    exposure = build_player_prior_exposure(hist_base, players, min_exposure=2.5,
                                           max_exposure=8., saturation_90s=12.)
    updated = update_attack_priors_from_events(model['Attack_Priors'], events, players,
            prior_exposure=exposure, reference_team_xg=1.5, min_evidence_scale=.35,
            max_evidence_scale=2., recency_decay=.90)
    team_parts = [build_team_event_actuals(event, fixtures, gw).assign(Season_GW=gw)
                  for gw, event in events]
    team_hist = update_team_strengths_from_events(team_base, pd.concat(team_parts, ignore_index=True)
                    if team_parts else pd.DataFrame(), prior_matches=10., recency_decay=.95)
    minutes = build_expected_minutes(starts, build_minute_priors(players, hist))
    mh = build_minutes_horizon(minutes, build_appearance_priors(players, hist), start_gw, max_gw)
    dp = build_defensive_priors(players, hist)
    bp = build_bonus_priors(players, hist)
    existing = updated.merge(model['Players'][['Player ID','Code']], on='Player ID', how='left')
    prior_by_code = existing[['Code','Current xG Share Prior','Current xA Share Prior']].drop_duplicates('Code')
    fallback = players.merge(prior_by_code, on='Code', how='left')
    ext = match_external_priors(fallback[fallback['Current xG Share Prior'].isna()], external_history)
    ext = update_external_attack_priors_from_events(ext, events, players, prior_exposure=6.,
                    reference_team_xg=1.5, min_evidence_scale=.35, max_evidence_scale=2., recency_decay=.90)
    fx, fit = project_team_fixtures(fixtures, team_hist, market_odds, start_gw=start_gw,
                                     max_gw=max_gw, ridge_lambda=2.)
    def finish(mh):
        attack = build_attack_horizon(minutes=mh, attack_priors=updated, workbook_players=model['Players'],
                                fixture_horizon=fx, external_priors=ext, start_gw=start_gw,max_gw=max_gw)
        base = build_xpts(attack, mh[['Player ID','GW','Appearance Prob','P60','Expected Appearance Pts']])
        ds, bs = [], []
        for gw in range(start_gw,max_gw+1):
            gs = mh[mh.GW.eq(gw)].merge(attack.loc[attack.GW.eq(gw),['Player ID','Opp xG']].drop_duplicates('Player ID'),
                                       on='Player ID',how='left',validate='one_to_one')
            ds.append(build_defensive_xpts(gs,dp,defcon_calibrator=calibrator).assign(GW=gw))
            bs.append(build_bonus_xpts(gs,bp).assign(GW=gw))
        d = pd.concat(ds,ignore_index=True)
        b = pd.concat(bs,ignore_index=True)
        result = base.merge(d[['Player ID','GW','xPts DefCon','xPts Saves']],on=['Player ID','GW'],how='left',validate='one_to_one')
        result = result.merge(b[['Player ID','GW','xPts Bonus']],on=['Player ID','GW'],how='left',validate='one_to_one')
        extra = ['xPts DefCon','xPts Saves','xPts Bonus']
        result[extra] = result[extra].fillna(0.)
        result['xPts Model'] = result['Base xPts'] + result[extra].sum(axis=1)
        if not np.isfinite(result['xPts Model']).all():
            raise ValueError('Non-finite projected points')
        return result, fx, fit, consensus
    if minutes_variants is not None:
        return {name: finish(frame) for name, frame in minutes_variants(consensus, mh).items()}
    return finish(mh)
