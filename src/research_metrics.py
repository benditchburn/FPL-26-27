"""Matched-sample diagnostics with predeclared candidate subset."""
import numpy as np
import pandas as pd


def score_players(pred, actual, prices, past, hist):
    cols=['Player ID','total_points','minutes','starts','expected_goals','expected_assists']
    df=pred.merge(actual[cols],on='Player ID',validate='one_to_one')
    df=df.merge(prices[['Player ID','Current £m','Code']],on='Player ID',validate='one_to_one',suffixes=('','_meta'))
    # Benchmark: historical points per listed GW shrunk by four observations
    # toward preseason historical mean; season observations update without hindsight.
    h=hist.groupby('player_code').total_points.agg(['sum','count'])
    prior=h['sum']/h['count']
    pcode='Code_meta' if 'Code_meta' in df else 'Code'
    base=df[pcode].map(prior).fillna(1.5)
    if past:
        history=pd.concat([e[['Player ID','total_points']] for _,e in past])
        sums=history.groupby('Player ID').total_points.agg(['sum','count'])
        df['Benchmark xPts']=(4*base+df['Player ID'].map(sums['sum']).fillna(0))/(4+df['Player ID'].map(sums['count']).fillna(0))
    else:
        df['Benchmark xPts']=base
    df['Candidate']=df['Effective Mins']>=45
    # A common pre-deadline candidate universe independent of model minutes.
    df['Benchmark Top 100']=False
    df.loc[df.sort_values(['Benchmark xPts','Player ID'],ascending=[False,True]).head(100).index,'Benchmark Top 100']=True
    df['Price Band']=pd.cut(df['Current £m'],[-np.inf,5,7.5,np.inf],labels=['≤5.0','5.1–7.5','>7.5'])
    return df


def metrics(df):
    pred=df['xPts Model']; actual=df['total_points']; err=pred-actual
    bench=df['Benchmark xPts']-actual
    return {'N':len(df),'xPts MAE':err.abs().mean(),'xPts RMSE':np.sqrt((err**2).mean()),'xPts Bias':err.mean(),
            'Spearman':pred.corr(actual,method='spearman'),'Benchmark MAE':bench.abs().mean(),
            'Benchmark RMSE':np.sqrt((bench**2).mean()),'Benchmark Spearman':df['Benchmark xPts'].corr(actual,method='spearman'),'Minutes MAE':(df['Effective Mins']-df.minutes).abs().mean(),
            'Start Brier':((df['Start Prob']-df.starts.gt(0))**2).mean(),
            'P60 Brier':((df.P60-df.minutes.ge(60))**2).mean(),
            'xG Bias':(df.xG-df.expected_goals).mean(),'xA Bias':(df.xA-df.expected_assists).mean(),
            'xG MAE':(df.xG-df.expected_goals).abs().mean(),'xA MAE':(df.xA-df.expected_assists).abs().mean()}


def summarize(df):
    rows=[{'Group':'All',**metrics(df)},{'Group':'Expected minutes ≥45',**metrics(df[df.Candidate])},{'Group':'Benchmark top 100 per GW',**metrics(df[df['Benchmark Top 100']])}]
    for key in ['GW','FPL Pos','Price Band']:
        for name, group in df.groupby(key,observed=True):
            rows.append({'Group':f'{key}: {name}',**metrics(group)})
    return pd.DataFrame(rows)


def score_fixtures(pred, realised):
    df=pred.merge(realised[['GW','Team','Opponent','Goals','Opponent Goals']],on=['GW','Team','Opponent'],validate='one_to_one')
    rate=df['Team xG'].clip(lower=1e-9).to_numpy(); y=df.Goals.to_numpy(float)
    positive=y>0; term=np.zeros_like(y); term[positive]=y[positive]*np.log(y[positive]/rate[positive])
    df['Poisson Deviance']=2*(term-y+rate)
    df['CS Brier']=(df['CS Prob']-df['Opponent Goals'].eq(0))**2
    return df
