"""Finite classical-grid sweep with validation selection frozen before canonical test."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from variable import rule, conductivity, forcing_matrix, panels, Reference, relative, metrics, sha, CLOCK

MODES = ('fixed','bank','new')
HORIZON = 1024

def validation_streams(seed, count=32):
    rng=np.random.default_rng(seed)
    c=rng.uniform(-1,1,(count,16)); c/=np.linalg.norm(c,axis=1)[:,None]
    bank=rng.uniform(-.3,.3,(8,2)); unique=rng.uniform(-.3,.3,(count,2))
    return {'fixed':(c,np.tile(bank[0],(count,1))),'bank':(c,bank[np.arange(count)%8]),'new':(c,unique)}

class Numerical:
    def __init__(self,method,n,x):
        self.method,self.n=method,n
        self.q=np.minimum((x*n).astype(int),n-1); self.t=x*n-self.q
        self.h=1/n; z=np.linspace(0,1,n+1); self.z=z
        mid=(z[:-1]+z[1:])/2; offset=self.h/(2*np.sqrt(3))
        if method=='fem':
            self.a=(conductivity(mid-offset)+conductivity(mid+offset))/2
            fm,fp=forcing_matrix(mid-offset),forcing_matrix(mid+offset)
            left=(.5+offset/self.h)*fm+(.5-offset/self.h)*fp
            right=(.5-offset/self.h)*fm+(.5+offset/self.h)*fp
            self.f=(left[1:]+right[:-1])*self.h/2
        else:
            self.a=conductivity(mid); self.f=self.h*forcing_matrix(z[1:-1])
    def factor(self,b):
        t=CLOCK(); a=1+self.a@b
        diag=np.empty((2,len(a)-1)); diag[0]=(a[:-1]+a[1:])/self.h
        diag[1,:-1]=-a[1:-1]/self.h; diag[1,-1]=0
        out=cholesky_banded(diag,lower=True)
        return out,CLOCK()-t
    def predict(self,c,factor,x):
        t=CLOCK(); f=self.f@c
        u=np.pad(cho_solve_banded((factor,True),f),1)
        q,h=self.q,self.t
        out=(1-h)*u[q]+h*u[q+1]
        return out,CLOCK()-t

def measure(solver,c,b,x,w,truth,regime,save_fields=False):
    cache={}; setup=0.0; pred=[]; times=[]; fset=set()
    for i in range(len(c)):
        request_start=CLOCK(); factor_seconds=0.0
        key=tuple(b[i]); factor=cache.get(key)
        if factor is None or regime=='new':
            factor,dt=solver.factor(b[i]); setup+=dt; factor_seconds=dt
            if regime!='new': cache[key]=factor
        u,q=solver.predict(c[i],factor,x); times.append(CLOCK()-request_start-factor_seconds); pred.append(u)
    errors=[relative(pred[i],truth[i],w) for i in range(len(pred))]
    result=dict(errors=errors,median=float(np.median(errors)),mean_query=float(np.mean(times)),
                setup_seconds=setup,query_seconds=times,new_matrices=len(set(map(tuple,b))) if regime!='new' else len(b))

    if save_fields: result["fields"]=np.stack(pred)
    return result

def select(rows,horizon=HORIZON):
    selected={}
    for method in ('fd','fem'):
        for regime in MODES:
            for target in (.01,.05,.1):
                valid=[(r['init_seconds']+r['setup_seconds']*(horizon/r['new_matrices'] if regime=='new' else 1)+horizon*r['mean_query'],n)
                       for (m,g,n),r in rows.items() if m==method and g==regime and r['median']<=target]
                selected[f'{method}/{regime}/{target}']=min(valid)[1] if valid else None
    return dict(horizon=horizon,selected=selected,frozen_before_test=True,
                criterion='cheapest init + validation factor reuse + horizon * mean measured query')

def evaluation(cfg,out):
    x,w=rule(128); ref=Reference(x,64)
    val=validation_streams(cfg['grid_validation_seed'],cfg['grid_validation_count'])
    test=panels(cfg['panel_seed']); rows={}
    vtruth={g:np.stack([ref.solve(c,b) for c,b in zip(*val[g])]) for g in MODES}
    for method in cfg['grid_methods']:
        for n in cfg['grid_candidates']:
            for regime in MODES:
                c,b=val[regime]; t=CLOCK(); solver=Numerical(method,n,x); init=CLOCK()-t
                r=measure(solver,c,b,x,w,vtruth[regime],regime); r['init_seconds']=init
                rows[(method,regime,n)]=r
    selection=select(rows)
    (out/'selection.json').write_text(json.dumps({'selection':selection,
        'validation':{f'{m}/{g}/{n}':{k:v for k,v in r.items() if k!='query_seconds' and k!='errors'}
                      for (m,g,n),r in rows.items()}},indent=2)+'\n')
    return rows,selection,test,ref,x,w

def run_c4(cfg,out):
    rows,selection,test,ref,x,w=evaluation(cfg,out)
    ttruth={g:np.stack([ref.solve(c,b) for c,b in zip(*test[g])]) for g in MODES}
    needed=sorted({(k.split('/')[0],k.split('/')[1],n) for k,n in selection['selected'].items() if n})
    test_rows={}; predictions={}
    for method,regime,n in needed:
        c,b=test[regime]; started=CLOCK(); solver=Numerical(method,n,x); init=CLOCK()-started
        r=measure(solver,c,b,x,w,ttruth[regime],regime,save_fields=True)
        key=f'{method}/{regime}/{n}'; test_rows[key]=dict(metrics=metrics(r['errors']),
            errors=r['errors'],query_seconds=r['query_seconds'],setup_seconds=r['setup_seconds'],init_seconds=init,cold_seconds=init+r['setup_seconds']+sum(r['query_seconds']),grid=n)
        predictions[key]=r['fields']
        np.savez_compressed(out/f'predictions-{method}-{regime}-{n}.npz',prediction=predictions[key])
        test_rows[key]['prediction_sha256']=sha(out/f'predictions-{method}-{regime}-{n}.npz')
    result=dict(validation={f'{m}/{g}/{n}':{k:v for k,v in r.items() if k not in ('errors','query_seconds')}
               for (m,g,n),r in rows.items()},selection=selection,test=test_rows,
               horizon=HORIZON,test_requests=1024,validation_requests=32,
               caveat='finite candidate sweep; validation-selected; not a universal fastest claim')
    (out/'result.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    return result
