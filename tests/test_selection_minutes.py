import numpy as np
import pandas as pd
import pytest
from src.selection_minutes import SelectionHistory, horizon, reconcile

def fixture():
    n=18
    players=pd.DataFrame({'Player ID':range(n),'Code':range(100,100+n),
        'Player':[f'P{i}' for i in range(n)],'Team':'Club','FPL Pos':['GK']*3+['DEF']*5+['MID']*5+['FWD']*5,
        'Status':'a','Chance Play Next':np.nan,'News':''})
    # Ten outfield players and one GK have been regular starters.
    preferred=[0]+list(range(3,13))
    prior=pd.DataFrame([{'player_code':100+i,'GW':g,'minutes':90 if i in preferred else 0,
        'starts':int(i in preferred)} for g in range(1,39) for i in range(n)])
    c=players.copy()
    for col in ('FFScout','RotoWire','NMA'): c[col]=np.nan
    return players,prior,c

def test_chronological_features_exclude_target_and_future():
    players,prior,c=fixture()
    h1=SelectionHistory(players,prior,[],1)
    dirty=prior.copy(); dirty.loc[dirty.GW>=20,['minutes','starts']]=[90,1]
    h2=SelectionHistory(players,dirty,[],1)
    for i in range(3):
        np.testing.assert_allclose(h1.features(20)[i],h2.features(20)[i])
    with pytest.raises(ValueError,match='earlier'):
        SelectionHistory(players,prior,[(1,pd.DataFrame())],1)

@pytest.mark.parametrize('variant',['M1','M2','M3','M4'])
def test_valid_marginals_and_exact_team_constraints(variant):
    players,prior,c=fixture(); c.loc[c['Player ID']==0,'Status']='i'
    h=SelectionHistory(players,prior,[],1)
    p=horizon(h,c,variant,1,2)
    for gw,d in p.groupby('GW'):
        assert d['Start Prob'].sum()==pytest.approx(11)
        assert d.loc[d['FPL Pos']=='GK','Start Prob'].sum()==pytest.approx(1)
        np.testing.assert_allclose(d['Start Prob']+d['Sub Prob']+d['DNP Prob'],1.)
        np.testing.assert_allclose(d['Effective Mins'],d['Start Prob']*d['Mins If Start']+d['Sub Prob']*d['Mins If Sub'])
        assert (d[['Start Prob','Sub Prob','DNP Prob','P60','Appearance Prob']]>=-1e-12).all().all()
        assert (d.P60<=d['Appearance Prob']+1e-12).all()
        assert (d['Start Prob']<=d['Availability Prob']+1e-12).all()
    assert p.loc[(p.GW==1)&(p['Player ID']==0),'Appearance Prob'].iloc[0]==0

def test_missing_or_partial_source_is_neutral_and_complete_source_moves_odds():
    players,prior,c=fixture(); h=SelectionHistory(players,prior,[],1)
    base=horizon(h,c,'M2',1,1)
    c['FFScout']=0.; c.loc[c['Player ID'].isin([0,*range(3,12)]),'FFScout']=1.
    partial=horizon(h,c,'M4',1,1)
    np.testing.assert_allclose(base['Start Prob'],partial['Start Prob'])
    c.loc[c['Player ID']==13,'FFScout']=1.
    full=horizon(h,c,'M4',1,1)
    assert full.loc[full['Player ID']==13,'Start Prob'].iloc[0]>base.loc[base['Player ID']==13,'Start Prob'].iloc[0]

def test_infeasible_availability_fails_and_exact_capacity_works():
    with pytest.raises(ValueError,match='Insufficient'):
        reconcile([.5,.5],[.2,.5],1)
    np.testing.assert_allclose(reconcile([.1,.9],[.2,.8],1),[.2,.8])

def test_unknown_new_player_zero_rows_before_first_appearance_not_counted():
    players,prior,c=fixture()
    e=pd.DataFrame({'Player ID':range(18),'minutes':[0]*18,'starts':[0]*18})
    e2=e.copy(); e2.loc[17,['minutes','starts']]=[90,1]
    h=SelectionHistory(players,prior,[(1,e),(2,e2)],3,preseason_ids=range(17))
    assert np.isnan(h.m[17,38])
    assert h.m[17,39]==90
