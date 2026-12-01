"""Time-limited, single-CPU solution workloads."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import scipy
import torch
from classical import Classical
from design import ROOT, sha, dump
from equations import queries, scores
from networks import Learner

def environment():
    return dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__)

def workload(job, cfg, panel, split, cap=None):
    f,m,n,seed,level = (job[k] for k in ('family','method','n','seed','level'))
    coeffs = np.array(panel[split][:n])
    if len(coeffs)!=n:
        raise ValueError('short panel')
    x,w = queries(f)
    rows, predictions = [], []
    budget = cfg['seconds'][level]
    neural = m not in ('fem','fd')
    # Framework imports are common to all entrants. First optimizer construction is
    # deliberately charged, as are all per-workload model/mesh/solver allocations.
    start = time.monotonic()
    steps = 0
    if m=='deeponet':
        torch.manual_seed(seed)
        model = Learner(f,m)
        train = torch.tensor(panel['train'],dtype=torch.float32)
        steps = model.fit(train,cfg['lr'][m],start+0.94*n*budget,cap or cfg['step_caps'][level])
    elif not neural:
        model = Classical(f,m,cfg['grids'][f][m][level])
    setup = time.monotonic()-start
    for i,c in enumerate(coeffs):
        begin = time.monotonic()
        if begin-start>=n*budget:
            break
        trained = steps
        if neural and m!='deeponet':
            torch.manual_seed(seed+1009*i)
            model = Learner(f,m)
            trained = model.fit(torch.tensor(c[None],dtype=torch.float32),cfg['lr'][m],min(start+n*budget,begin+0.94*budget),cap or cfg['step_caps'][level])
        query_start = time.monotonic()
        pred = model.predict(c,x)
        end = time.monotonic()
        ok = end-start<=n*budget and (not neural or trained>0)
        rows.append(dict(index=i,seconds=end-begin,instance_preparation_seconds=query_start-begin,solve_query_seconds=end-query_start,finish=end-start,steps=trained,status='ok' if ok else ('timeout' if end-start>n*budget else 'no_update')))
        predictions.append(pred)
    elapsed = time.monotonic()-start
    for j in range(len(rows),n):
        rows.append(dict(index=j,status='timeout',seconds=None,finish=None,steps=None))
    arr = np.array(predictions,dtype=float).reshape(-1,len(x))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    for row,pred,c in zip(rows,arr,coeffs):
        if row['status']=='ok':
            row['relative_l2'],row['weak_rms'] = scores(f,x,w,c,pred)
    return dict(rows=rows,setup_seconds=setup,elapsed_seconds=elapsed,peak_process_rss_bytes=peak,completed=sum(r['status']=='ok' for r in rows)),arr

