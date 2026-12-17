"""CLI: python -m src.research_run --inputs ... --output ... [--refresh]."""
import argparse, hashlib, json, gzip
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import requests
from src.fpl_api import fetch_current_players,get_gameweek_state
from src.data_loader import load_model
from src.research import project, BASELINE_COMMIT
from src.research_inputs import fixture_rows, preseason_players,event_frame
from src.research_metrics import score_players,summarize,score_fixtures
from src.defcon_calibration import build_defcon_oof,fit_defender_calibrator
from src.lineup_sources import fetch_lineup_sources,parse_ffscout,parse_rotowire,parse_nma
from src.lineup_consensus import match_source_to_players
from src.market_inputs import load_market_overrides,combine_market_odds

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
WORKBOOK=DATA/'FPL_26_27_Model_v0.5_Team_Fixture_Engine_FIXED.xlsx'


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else json.loads(gzip.decompress(path.with_suffix('.json.gz').read_bytes()))


def capture(inputs):
    inputs.mkdir(parents=True,exist_ok=True)
    if any(inputs.iterdir()):
        raise ValueError('Capture directory must be empty: do not overwrite frozen inputs')
    def retrieve(name,endpoint):
        r=requests.get('https://fantasy.premierleague.com/api/'+endpoint,timeout=30); r.raise_for_status()
        (inputs/(name+'.json')).write_bytes(r.content); return r.json()
    bootstrap=retrieve('bootstrap','bootstrap-static/')
    state=get_gameweek_state(bootstrap)
    retrieve('fixtures','fixtures/')
    for event in bootstrap['events']:
        if event['finished']:
            g=event['id']; retrieve(f'gw{g:02}',f'event/{g}/live/')
    capture_lineups(inputs,state['planning_gw'],fetch_current_players(bootstrap))
    (inputs/'capture.json').write_text(json.dumps({'captured_utc':datetime.now(timezone.utc).isoformat(),'state':state},indent=2))


def capture_lineups(inputs, gw, players):
    paths=fetch_lineup_sources(ROOT,gameweek=gw,strict=False)
    report={}
    for name,parser in [('ffscout',parse_ffscout),('rotowire',parse_rotowire),('nma',parse_nma)]:
        try:
            parsed=parser(paths[name]); matched=match_source_to_players(parsed,players)
            matched.to_csv(inputs/f'{name}.csv',index=False)
            report[name]={'parsed_rows':len(parsed),'matched_rows':int(matched['Player ID'].notna().sum()) if 'Player ID' in matched else 0}
        except Exception as e:
            report[name]={'unavailable':str(e)}
    (inputs/'lineups.json').write_text(json.dumps(report,indent=2)); print(report,flush=True)
    market=DATA/'market_overrides.csv'
    if market.exists():
        (inputs/'market_overrides.csv').write_bytes(market.read_bytes())


def run(inputs,output):
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Output directory must be empty to preserve existing forecasts")
    boot=load_json(inputs/'bootstrap.json'); raw_fixtures=load_json(inputs/'fixtures.json')
    state=get_gameweek_state(boot); start=state['planning_gw']; end=state['last_finished_gw']
    if start!=end+1:
        raise ValueError('Baseline only supports planning GW immediately after completed GWs')
    deadline=next(e['deadline_time'] for e in boot['events'] if e['id']==start)
    teams={t['id']:t['name'] for t in boot['teams']}; fixtures=fixture_rows(raw_fixtures,teams)
    model=load_model(WORKBOOK); preseason=preseason_players(model['Players']); live=fetch_current_players(boot)
    # Stable actual played-for club attribution from realised fixture stat lists.
    events=[]
    known=preseason[['Player ID','Team']].copy()
    for g in range(1,end+1):
        event=event_frame(load_json(inputs/f'gw{g:02}.json'),raw_fixtures,teams,known,g)
        events.append((g,event))
        observed=event.loc[event.minutes.gt(0)&event.Team.notna(),['Player ID','Team']]
        known=pd.concat([known,observed]).drop_duplicates('Player ID',keep='last')
    unresolved=pd.concat([e[e.minutes.gt(0)&e.Team.isna()] for _,e in events])
    print('Unresolved played-for club rows:',len(unresolved),'xG excluded:',unresolved.expected_goals.sum(),flush=True)
    hist=pd.read_csv(DATA/'cache/minute_history_2025_26.csv'); ext=pd.read_csv(DATA/'cache/fotmob_attack_history_2025_26.csv'); team=pd.read_csv(DATA/'team_strength_25_26.csv')
    calibrator=fit_defender_calibrator(build_defcon_oof(hist,shrink_k=4))
    empty=pd.DataFrame(); matches=[]
    for name in ['ffscout','rotowire','nma']:
        try: matches.append(pd.read_csv(inputs/f'{name}.csv'))
        except (FileNotFoundError,pd.errors.EmptyDataError): matches.append(empty)
    market=combine_market_odds(model['Market_Odds'],load_market_overrides(inputs/'market_overrides.csv'))
    current,fx,fit,consensus=project(model,live,hist,team,ext,events,fixtures,market,start,4,matches,calibrator)
    current.to_csv(output/'current_projection.csv',index=False);
    from src.evaluation import save_projection_snapshot
    # A rerun of frozen inputs after deadline is reproducible, not a fresh forecast.
    if datetime.now(timezone.utc) < pd.Timestamp(deadline):
        save_projection_snapshot(current,output/'predictions',start,deadline)
    fx.to_csv(output/'current_fixtures.csv',index=False)
    consensus.groupby('Team')[['FFScout','RotoWire','NMA']].count().to_csv(output/'lineup_coverage.csv')
    print('Current projection',current.shape,flush=True)
    scored=[]; scored_fx=[]
    # The original workbook schedule is the documented preseason information set.
    # Only actual schedules for earlier completed GWs are used in training.
    for g,actual in events:
        past=[(w,e) for w,e in events if w<g]
        schedule=pd.concat([fixtures[fixtures.GW.lt(g)],model['Fixtures'][model['Fixtures'].GW.eq(g)]],ignore_index=True)
        pred,pfx,_,_=project(model,preseason,hist,team,ext,past,schedule,model['Market_Odds'],g,1,[empty]*3,calibrator)
        scored.append(score_players(pred,actual,preseason,past,hist))
        scored_fx.append(score_fixtures(pfx,fixtures[fixtures.GW.eq(g)]))
        print('Replayed GW',g,len(scored[-1]),flush=True)
    detail=pd.concat(scored,ignore_index=True); team_detail=pd.concat(scored_fx,ignore_index=True)
    detail.to_csv(output/'replay_players.csv',index=False); team_detail.to_csv(output/'replay_fixtures.csv',index=False)
    summarize(detail).to_csv(output/'metrics.csv',index=False)
    files=[p for p in inputs.iterdir() if p.is_file()]+[WORKBOOK,DATA/'cache/minute_history_2025_26.csv',DATA/'cache/fotmob_attack_history_2025_26.csv',DATA/'team_strength_25_26.csv']
    manifest={'baseline_commit':BASELINE_COMMIT,'run_utc':datetime.now(timezone.utc).isoformat(),'planning_gw':start,'last_finished_gw':end,'deadline_utc':deadline,
              'mode':'historical reconstruction (not original pre-deadline forecasts)', 'fixture_metric_n':len(team_detail),'unresolved_played_for_club_rows':len(unresolved),'unresolved_xg':float(unresolved.expected_goals.sum()),
              'fixture_poisson_deviance':team_detail['Poisson Deviance'].mean(),'fixture_cs_brier':team_detail['CS Brier'].mean(),
              'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'src').glob('*.py'))},
              'inputs_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              'python_packages':{n:__import__(n).__version__ for n in ['numpy','pandas','scipy','requests','openpyxl']}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(summarize(detail).to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--inputs',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--refresh',action='store_true'); a=p.parse_args()
    if a.refresh: capture(a.inputs)
    run(a.inputs,a.output)
