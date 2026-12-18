"""Sprint 2 rolling comparison on the frozen Sprint 1 input set.

Run: OPENBLAS_NUM_THREADS=1 python -m src.selection_research --output runs/sprint2
"""
import argparse, hashlib, json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from src.selection_minutes import SelectionHistory, horizon
from src.research_run import DATA, WORKBOOK, load_json
from src.data_loader import load_model
from src.fpl_api import fetch_current_players, get_gameweek_state
from src.research_inputs import preseason_players, fixture_rows, event_frame
from src.research import project
from src.research_metrics import score_players, metrics
from src.defcon_calibration import build_defcon_oof, fit_defender_calibrator
from src.market_inputs import combine_market_odds, load_market_overrides

INPUTS=DATA/'research_gw16_20261218'
HISTORICAL=('M1','M2','M3')


def summary(detail):
    rows=[]
    for split, period in [('GW1–15',detail),('GW1–10',detail[detail.GW<=10]),('GW11–15',detail[detail.GW>10])]:
        for variant, model in period.groupby('Variant'):
            for subset, sample in [('All',model),('Benchmark top 100',model[model['Benchmark Top 100']])]:
                rows.append({'Period':split,'Variant':variant,'Subset':subset,**metrics(sample),
                             'Appearance Brier':((sample['Appearance Prob']-sample.minutes.gt(0))**2).mean(),
                             'Mean predicted minutes':sample['Effective Mins'].mean()})
    return pd.DataFrame(rows)


def calibration(detail):
    rows=[]
    for variant, sample in detail.groupby('Variant'):
        for prob, actual in [('Start Prob',sample.starts.gt(0)),('P60',sample.minutes.ge(60)),('Appearance Prob',sample.minutes.gt(0))]:
            group=pd.DataFrame({'forecast':sample[prob],'actual':actual.astype(float)})
            bins=pd.cut(group.forecast,np.linspace(0,1,11),include_lowest=True)
            for interval, part in group.groupby(bins,observed=True):
                rows.append({'Variant':variant,'Probability':prob,'Bin':str(interval),'N':len(part),
                             'Forecast':part.forecast.mean(),'Observed':part.actual.mean()})
    return pd.DataFrame(rows)


def run(output, inputs=INPUTS):
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Output directory must be empty')
    boot=load_json(inputs/'bootstrap.json'); raw=load_json(inputs/'fixtures.json')
    state=get_gameweek_state(boot); start=state['planning_gw']; end=state['last_finished_gw']
    if end!=15 or start!=16:
        raise ValueError('Sprint 2 benchmark specified for frozen GW1–15 capture')
    teams={t['id']:t['name'] for t in boot['teams']}
    fixtures=fixture_rows(raw,teams); model=load_model(WORKBOOK)
    pre=preseason_players(model['Players']); live=fetch_current_players(boot)
    events=[]; known=pre[['Player ID','Team']].copy()
    for g in range(1,end+1):
        e=event_frame(load_json(inputs/f'gw{g:02}.json'),raw,teams,known,g)
        events.append((g,e))
        known=pd.concat([known,e.loc[e.minutes.gt(0)&e.Team.notna(),['Player ID','Team']]]).drop_duplicates('Player ID',keep='last')
    hist=pd.read_csv(DATA/'cache/minute_history_2025_26.csv')
    external=pd.read_csv(DATA/'cache/fotmob_attack_history_2025_26.csv')
    team=pd.read_csv(DATA/'team_strength_25_26.csv')
    calibrator=fit_defender_calibrator(build_defcon_oof(hist,shrink_k=4))
    empty=pd.DataFrame(); detail=[]
    def builders(players, past, g, max_gw, names, selected='M2'):
        history=SelectionHistory(players,hist,past,g,pre['Player ID'])
        def build(consensus,baseline):
            return {'M0':baseline,**{name:horizon(history,consensus,name,g,max_gw,selected) for name in names}}
        return build
    for g,actual in events:
        past=events[:g-1]
        schedule=pd.concat([fixtures[fixtures.GW.lt(g)],model['Fixtures'][model['Fixtures'].GW.eq(g)]],ignore_index=True)
        projected=project(model,pre,hist,team,external,past,schedule,model['Market_Odds'],g,1,[empty]*3,calibrator,
                          minutes_variants=builders(pre,past,g,g,HISTORICAL))
        for name,(pred,*_) in projected.items():
            scored=score_players(pred,actual,pre,past,hist).assign(Variant=name)
            if len(scored)!=len(pre):
                raise ValueError('Matched cohort changed across models')
            detail.append(scored)
        print('Replayed all variants GW',g,flush=True)
    d=pd.concat(detail,ignore_index=True)
    cols=['Variant','GW','Player ID','Player','FPL Pos','Effective Mins','Start Prob','P60','Appearance Prob',
          'xPts Model','total_points','minutes','starts','Benchmark Top 100','Benchmark xPts']
    d[cols].to_csv(output/'replay_players.csv',index=False)
    scores=summary(d); scores.to_csv(output/'metrics.csv',index=False)
    calibration(d).to_csv(output/'calibration.csv',index=False)
    # Prespecified primary metric: start Brier, GW1–10, with minutes MAE tie-break.
    dev=scores[(scores.Period=='GW1–10')&(scores.Subset=='All')&scores.Variant.isin(HISTORICAL)]
    selected=dev.sort_values(['Start Brier','Minutes MAE','Variant']).iloc[0].Variant
    # One older archive bears a date safely before GW1 even across timezones.
    # Its Git commit postdates GW1, so treat this as a limited reconstruction,
    # never a verified point-in-time observation or source for parameter fitting.
    from src.lineup_sources import parse_ffscout, parse_rotowire
    from src.lineup_consensus import match_source_to_players
    archive=DATA/'raw/lineups/2026-08-19_2238'
    archive_matches=[match_source_to_players(parse_ffscout(archive/'ffscout.html'),pre),
                     match_source_to_players(parse_rotowire(archive/'rotowire.html'),pre),empty]
    archive_projection=project(model,pre,hist,team,external,[],model['Fixtures'],model['Market_Odds'],1,1,
                               archive_matches,calibrator,minutes_variants=builders(pre,[],1,1,[selected,'M4'],selected))
    archive_scores=[]
    for name,(pred,*_) in archive_projection.items():
        a=score_players(pred,events[0][1],pre,[],hist)
        for subset, part in [('All',a),('Benchmark top 100',a[a['Benchmark Top 100']])]:
            archive_scores.append({'Variant':name,'Subset':subset,**metrics(part)})
    pd.DataFrame(archive_scores).to_csv(output/'gw1_archive_sensitivity.csv',index=False)
    # GW16 snapshot is a frozen input, not a fresh scrape. Save a forecast timestamp
    # only if this new model actually runs before the deadline.
    matches=[]
    for name in ['ffscout','rotowire','nma']:
        try: matches.append(pd.read_csv(inputs/f'{name}.csv'))
        except (FileNotFoundError,pd.errors.EmptyDataError): matches.append(empty)
    market=combine_market_odds(model['Market_Odds'],load_market_overrides(inputs/'market_overrides.csv'))
    projected=project(model,live,hist,team,external,events,fixtures,market,start,4,matches,calibrator,
                      minutes_variants=builders(live,events,start,start+3,[selected,'M4'],selected))
    current=[]
    for name,(pred,*_) in projected.items():
        keep=['GW','Player ID','Player','Team','FPL Pos','Effective Mins','Start Prob','P60','Appearance Prob','xPts Model']
        for c in ('Sub Prob','DNP Prob','Availability Prob'):
            if c in pred: keep.append(c)
        current.append(pred[keep].assign(Variant=name))
    live_forecasts=pd.concat(current,ignore_index=True)
    deadline=next(e['deadline_time'] for e in boot['events'] if e['id']==start)
    now=datetime.now(timezone.utc)
    live_forecasts['Projection Timestamp UTC']=now.isoformat()
    live_forecasts['Deadline UTC']=deadline
    live_forecasts['Pre-deadline forecast']=now<pd.Timestamp(deadline)
    live_forecasts.to_csv(output/'gw16_19_forecasts.csv',index=False)
    manifest={'baseline_merge':'53bffb86a3f9269885a9ac31ea3e4dc6a050aeab','selected':selected,
              'selection_rule':'lowest GW1–10 start Brier, ties by minutes MAE','later_period':'GW11–15 chronological diagnostic, not untouched holdout',
              'm4_status':'GW1 date-labelled archive sensitivity only (committed after deadline); GW16 frozen snapshot not yet scored; source weights uncalibrated',
              'archive_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(archive.glob('*.html'))},
              'forecast_utc':now.isoformat(),'deadline_utc':deadline,'pre_deadline':now<pd.Timestamp(deadline),
              'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))},
              'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(inputs.iterdir()) if p.is_file()},
              'packages':{n:__import__(n).__version__ for n in ['numpy','pandas','scipy','openpyxl']}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(scores[['Period','Variant','Subset','N','Minutes MAE','Start Brier','P60 Brier','xPts MAE','Spearman']].to_string(index=False))
    print('Selected:',selected,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.output)
