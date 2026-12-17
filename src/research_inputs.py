"""Parse captured FPL payloads; no network access in replay."""
import pandas as pd
import numpy as np


def fixture_rows(fixtures, teams):
    rows = []
    for f in fixtures:
        if f['event'] is None:
            continue
        for side, opp in [('h','a'),('a','h')]:
            rows.append({'GW':f['event'], 'Fixture ID':f['id'], 'Team':teams[f['team_'+side]],
                'Opponent':teams[f['team_'+opp]], 'H/A':side.upper(), 'Kickoff UTC':f['kickoff_time'],
                'Official FDR':f['team_'+side+'_difficulty'], 'Goals':f['team_'+side+'_score'],
                'Opponent Goals':f['team_'+opp+'_score']})
    return pd.DataFrame(rows)


def preseason_players(workbook):
    players = workbook.copy()
    # Preseason membership and starting prices only, never today's availability.
    # No archived weekly injury reports: use neutral availability in replay.
    players['Status'] = 'a'
    players['Chance Play Next'] = np.nan
    players['News'] = ''
    players['Current £m'] = players['Start £m']
    return players


def event_frame(payload, fixtures, teams, roster, gw):
    """Recover played-for club from fixture BPS lists, not today's club.

    A roster fallback is only accepted for positive-minute players when their
    recorded fixture contains that club. Unresolved positive minutes fail.
    For zero-minute records use roster team (no xG contribution).
    """
    team_by_id = {}
    fixture_by_id = {f['id']:f for f in fixtures if f['event']==gw}
    for f in fixture_by_id.values():
        for stat in f['stats']:
            for side in ['h','a']:
                for p in stat[side]:
                    name = teams[f['team_'+side]]
                    if p['element'] in team_by_id and team_by_id[p['element']] != name:
                        raise ValueError('Player associated with two teams in one GW')
                    team_by_id[p['element']] = name
    meta = roster.set_index('Player ID')['Team'].to_dict()
    rows=[]
    for element in payload['elements']:
        pid=element['id']; stats=element['stats']; team=team_by_id.get(pid)
        if team is None:
            fallback=meta.get(pid)
            possible={teams[f['team_'+s]] for x in element.get('explain',[]) for f in [fixture_by_id.get(x['fixture'])] if f for s in ['h','a']}
            if stats['minutes']>0 and fallback not in possible:
                # Retain realised player stats, but suppress team/role evidence
                # rather than assign the wrong club. Report unresolved coverage.
                team=None
            else:
                team=fallback
        rows.append({'Player ID':pid,'GW':gw,'Team':team,**stats})
    out=pd.DataFrame(rows)
    for col in ['minutes','starts','total_points','expected_goals','expected_assists','goals_scored','assists','clean_sheets','goals_conceded','saves','bonus','bps','defensive_contribution','expected_goals_conceded','expected_goal_involvements']:
        out[col]=pd.to_numeric(out[col],errors='raise')
    return out
