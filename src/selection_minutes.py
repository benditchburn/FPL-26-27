"""Chronological selection models; all probabilities are fixture marginals.

Observed histories include nonappearances, not retrospective injury labels.
Availability is applied separately using only target-deadline metadata.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from src.start_probs import _availability_prob
from src.horizon_minutes import LIVE_WEIGHTS

POSITIONS = ('GK', 'DEF', 'MID', 'FWD')
SOURCE_COLS = ('FFScout', 'RotoWire', 'NMA')
VARIANTS = ('M1', 'M2', 'M3', 'M4')


class SelectionHistory:
    """Fixed roster, prior-season observations and strictly earlier events."""
    def __init__(self, players, hist, events, start_gw, preseason_ids=None):
        if [gw for gw, _ in events] != list(range(1, start_gw)):
            raise ValueError('Selection history needs only completed earlier gameweeks')
        self.players = players.reset_index(drop=True)
        self.cutoff = 38 + start_gw
        self.pos = self.players['FPL Pos'].to_numpy()
        codes = self.players.Code
        if codes.duplicated().any():
            raise ValueError('Duplicate player codes')
        self.m = np.full((len(players), self.cutoff-1), np.nan)
        self.s = self.m.copy()
        old = hist[['player_code','GW','minutes','starts']].dropna()
        if not old.GW.between(1,38).all() or old.duplicated(['player_code','GW']).any():
            raise ValueError('Invalid prior-season history')
        for col, arr in [('minutes', self.m), ('starts', self.s)]:
            pivot = old.pivot(index='player_code',columns='GW',values=col)
            arr[:,:38] = pivot.reindex(index=codes,columns=range(1,39)).to_numpy(float)
        # Historic double-gameweeks are capped at one appearance/90 minutes.
        self.m = np.clip(self.m,0,90)
        self.s = np.clip(self.s,0,1)
        known = self.players['Player ID'].isin(preseason_ids if preseason_ids is not None else self.players['Player ID']).to_numpy()
        for gw, event in events:
            e = event.set_index('Player ID').reindex(self.players['Player ID'])
            m = e.minutes.to_numpy(float); s = e.starts.to_numpy(float)
            # Captured historic event payloads can include zero rows for later signings.
            known |= np.nan_to_num(m)>0
            self.m[:,37+gw] = np.where(known, np.clip(m,0,90), np.nan)
            self.s[:,37+gw] = np.where(known, np.clip(s,0,1), np.nan)

    def features(self, cutoff):
        if not 1 <= cutoff <= self.cutoff:
            raise ValueError('Cutoff outside available history')
        m, s = self.m[:,:cutoff-1], self.s[:,:cutoff-1]
        # All statistics, including position priors, use strictly earlier columns.
        valid = np.isfinite(m)&np.isfinite(s)
        s = np.nan_to_num(s); m = np.nan_to_num(m)
        start = valid & (s>0)
        sub = valid & ~start & (m>0)
        nonstart = valid & ~start
        p0 = np.array([.25 if p=='GK' else .4 for p in self.pos])
        for p in POSITIONS:
            mask = self.pos==p
            p0[mask] = (start[mask].sum()+8*p0[mask][0])/(valid[mask].sum()+8) if mask.any() else .4
        def rate(mask, w, prior, k=6):
            return ((mask*w).sum(axis=1)+k*prior)/((valid*w).sum(axis=1)+k)
        w = np.exp2(-np.arange(cutoff-2,-1,-1)/5.)
        long = rate(start, np.ones_like(w), p0)
        recent = rate(start, w, p0)
        short = [rate(start, (np.arange(cutoff-2,-1,-1)<k), p0, 2) for k in (3,5,10)]
        # Conditional moments with conservative positional pseudo-observations.
        def moment(mask, value, prior, k=5):
            return ((mask*value*w).sum(axis=1)+k*prior)/((mask*w).sum(axis=1)+k)
        is_gk = self.pos=='GK'
        ms = moment(start,m,np.where(is_gk,90.,80.))
        pb = moment(nonstart,sub,np.where(is_gk,.025,.30),8)
        mb = moment(sub,m,np.where(is_gk,30.,23.))
        ps60 = moment(start,m>=60,np.where(is_gk,.99,.85),8)
        pb60 = moment(sub,m>=60,np.where(is_gk,.35,.025),8)
        since = np.full(len(self.pos), 15.)
        for age in range(min(15,m.shape[1])):
            hit = valid[:,-age-1] & (m[:,-age-1]>0)
            since[hit & (since==15)] = age
        avg = moment(valid,m,90*p0)
        x = np.column_stack([long,recent,*short,avg/90,ms/90,pb,mb/90,since/15,
                             *[(self.pos==p).astype(float) for p in POSITIONS]])
        return long, recent, x, (ms,pb,mb,ps60,pb60)

    def logistic(self, cutoff):
        _, recent, x, _ = self.features(cutoff)
        # Prior-season labels and current-season labels only through cutoff-1.
        train_x=[]; train_y=[]
        for week in range(9, cutoff):
            _,_,features,_ = self.features(week)
            valid = np.isfinite(self.s[:,week-1]) & np.isfinite(self.m[:,week-1])
            train_x.append(features[valid]); train_y.append(self.s[valid,week-1])
        if not train_x or sum(map(len,train_y))<100:
            return recent
        X=np.vstack(train_x); y=np.concatenate(train_y)
        X=np.column_stack([np.ones(len(X)),X]); target=np.column_stack([np.ones(len(x)),x])
        # Fixed L2 penalty, not fitted to the 2026/27 evaluation scores.
        def loss(beta):
            z=X@beta; penalty=beta.copy(); penalty[0]=0
            return (np.logaddexp(0,z)-y*z).sum()+10*(penalty@penalty), X.T@(expit(z)-y)+20*penalty
        fit=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B')
        if not fit.success:
            raise RuntimeError(f'Selection logistic fit failed: {fit.message}')
        return expit(target@fit.x)


def reconcile(scores, availability, target):
    """Odds shift with explicit feasibility; no invented available players."""
    scores=np.asarray(scores,float); a=np.asarray(availability,float)
    if not np.isfinite(scores).all() or not np.isfinite(a).all() or (a<0).any() or (a>1).any():
        raise ValueError('Invalid selection probabilities')
    if a.sum()<target-1e-9:
        raise ValueError(f'Insufficient availability: {a.sum():.3f} < {target}')
    if abs(a.sum()-target)<1e-9:
        return a.copy()
    z=logit(np.clip(scores,1e-6,1-1e-6))
    alpha=brentq(lambda x:(a*expit(z+x)).sum()-target,-60,60)
    return a*expit(z+alpha)


def horizon(history, consensus, variant, start_gw, max_gw, historical_variant='M2'):
    """Create a compatible minutes horizon; M4 blends valid source evidence."""
    if variant not in VARIANTS or historical_variant not in ('M1','M2','M3'):
        raise ValueError('Unknown model variant')
    if history.cutoff!=38+start_gw:
        raise ValueError('History cutoff must match forecast gameweek')
    long,recent,_,moments=history.features(history.cutoff)
    role=variant if variant!='M4' else historical_variant
    prior={'M1':long,'M2':recent}.get(role)
    if prior is None:
        prior=history.logistic(history.cutoff)
    base=consensus.set_index('Player ID').loc[history.players['Player ID']].reset_index()
    avail=base.apply(_availability_prob,axis=1).to_numpy(float)
    ms,pb,mb,ps60,pb60=moments
    # All covered sources must identify a complete XI in the same club.
    votes=base[list(SOURCE_COLS)].copy()
    for _, ix in base.groupby('Team').groups.items():
        for c in SOURCE_COLS:
            if votes.loc[ix,c].sum()!=11:
                votes.loc[ix,c]=np.nan
    vote=votes.mean(axis=1).to_numpy(float)
    # Fixed illustrative odds multiplier (~9:1 for unanimous vote vs non-vote).
    # Unavailable feeds are zero evidence. No retrospectively optimised weights.
    evidence=np.where(np.isfinite(vote),4.4*(vote-.5),0.) if variant=='M4' else np.zeros(len(base))
    pieces=[]
    for step,gw in enumerate(range(start_gw,max_gw+1),1):
        w=LIVE_WEIGHTS.get(step,.20)
        a=w*avail+(1-w)
        score=expit(logit(np.clip(prior,1e-6,1-1e-6))+w*evidence)
        p=np.zeros(len(base))
        for team,idx in base.groupby('Team').groups.items():
            idx=np.asarray(idx)
            for mask,n in [(base['FPL Pos'].to_numpy()[idx]=='GK',1),(base['FPL Pos'].to_numpy()[idx]!='GK',10)]:
                i=idx[mask]
                try:
                    p[i]=reconcile(score[i],a[i],n)
                except ValueError as exc:
                    raise ValueError(f'{team} GW{gw}: {exc}') from exc
        bench=(a-p)*pb
        g=base.copy()
        g['GW']=gw; g['Horizon Step']=step; g['Live Weight']=w
        g['Availability Prob']=a; g['Historical Start Prob']=prior
        g['Target Conditional Start Prob']=score
        g['Conditional Start Prob']=np.divide(p,a,out=np.zeros_like(p),where=a>0)
        g['Start Prob']=p; g['Sub Prob']=bench; g['DNP Prob']=1-p-bench
        g['Mins If Start']=ms; g['Mins If Sub']=mb
        g['Expected Mins If Not Start']=pb*mb
        g['P(App | Not Start)']=pb; g['P60 If Start']=ps60; g['P60 If Not Start']=pb*pb60
        g['Effective Mins']=p*ms+bench*mb
        g['Model Expected Mins']=g['Effective Mins']
        g['Appearance Prob']=p+bench; g['P60']=p*ps60+bench*pb60
        g['Expected Appearance Pts']=g['Appearance Prob']+g['P60']
        pieces.append(g)
    return pd.concat(pieces,ignore_index=True)
