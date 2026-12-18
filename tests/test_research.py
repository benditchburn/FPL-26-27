import numpy as np
import pandas as pd
import pytest
from src.research import project
from src.research_inputs import preseason_players, event_frame, fixture_rows
from src.research_metrics import score_fixtures, score_players, summarize


def test_project_rejects_target_event_before_touching_inputs():
    with pytest.raises(ValueError,match='future GW'):
        project(None,None,None,None,None,[(3,None)],None,None,3,1,None,None)
    with pytest.raises(ValueError,match='earlier gameweek'):
        project(None,None,None,None,None,[(2,None)],None,None,3,1,None,None)


def test_preseason_player_snapshot_never_uses_live_status_or_price():
    p=pd.DataFrame({'Status':['Injured'],'Start £m':[5.],'Current £m':[8.],'News':['out']})
    q=preseason_players(p)
    assert q.Status.iloc[0]=='a' and q['Current £m'].iloc[0]==5.
    assert q.News.iloc[0]=='' and pd.isna(q['Chance Play Next'].iloc[0])
    assert p.Status.iloc[0]=='Injured'


def test_team_attribution_uses_realised_fixture_not_stale_roster():
    f=[{'event':2,'id':1,'team_h':1,'team_a':2,'stats':[{'identifier':'bps','h':[], 'a':[{'element':9,'value':4}]}]}]
    stats={k:0 for k in ['minutes','starts','total_points','expected_goals','expected_assists','goals_scored','assists','clean_sheets','goals_conceded','saves','bonus','bps','defensive_contribution','expected_goals_conceded','expected_goal_involvements']}
    stats['minutes']=90; stats['expected_goals']=.5
    event=event_frame({'elements':[{'id':9,'stats':stats}]},f,{1:'A',2:'B'},pd.DataFrame({'Player ID':[9],'Team':['A']}),2)
    assert event.Team.iloc[0]=='B'
    assert event.expected_goals.iloc[0]==.5


def test_poisson_and_clean_sheet_scoring():
    pred=pd.DataFrame({'GW':[1,1],'Team':['A','B'],'Opponent':['B','A'],'Team xG':[1.,2.],'CS Prob':[.2,.4]})
    realised=pd.DataFrame({'GW':[1,1],'Team':['A','B'],'Opponent':['B','A'],'Goals':[0,2],'Opponent Goals':[2,0]})
    out=score_fixtures(pred,realised)
    np.testing.assert_allclose(out['Poisson Deviance'],[2.,0.])
    np.testing.assert_allclose(out['CS Brier'],[.04,.36])


def test_nma_discovery_does_not_fall_back_to_wrong_gameweek(monkeypatch):
    from src import lineup_sources
    class Response:
        text='<a href="/old">Gameweek 11 predicted lineups</a>'
        def raise_for_status(self): pass
    monkeypatch.setattr(lineup_sources.requests,'get',lambda *a,**kw:Response())
    with pytest.raises(RuntimeError):
        lineup_sources.discover_nma_lineup_url(16)
