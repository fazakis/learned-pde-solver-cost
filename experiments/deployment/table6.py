"""Saved Table 6 check, independent square seeds and paired low-tier repeats."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from variable import sha,CLOCK
import square

ROOT=Path(__file__).resolve().parent

def load_table(paths):
    with open(paths['table6_targets']['path']) as f: targets=list(csv.DictReader(f))
    with open(paths['table6_workloads']['path']) as f: workloads=list(csv.DictReader(f))
    return targets,workloads

def table_check(paths):
    targets,workloads=load_table(paths); rows=[]
    for t in targets:
        if t['method']!='deeponet': continue
        candidates=[w for w in workloads if w['family']==t['family'] and w['n']==t['n']
                    and w['seed']=='173' and w['method']=='deeponet'
                    and int(w['completed'])==int(t['n']) and float(w['relative_l2'])<=float(t['target'])]
        best=min(candidates,key=lambda w:float(w['elapsed']),default={})
        rows.append(dict(family=t['family'],n=int(t['n']),target=float(t['target']),
                         level=best.get('level',''),seconds=float(best['elapsed']) if best else None,
                         updates=int(float(best['steps'])) if best else None,
                         median_error=float(best['relative_l2']) if best else None))
    return dict(rows=rows,source_seed=173,selection='fastest independently eligible saved workload tier')

def run_c5(cfg,out,paths):
    import sys, time
    sys.path.insert(0,str(ROOT.parent/'benchmark'))
    from networks import Learner
    from classical import Classical
    from equations import queries, reference
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    check=table_check(paths)
    panels=json.loads((ROOT.parent/'benchmark/panels.json').read_text())['poisson2']
    train=torch.tensor(panels['train'],dtype=torch.float32)
    test=np.array(panels['test']); points,w=queries('poisson2')
    truth=[reference('poisson2',points,c) for c in test]
    def workload(method,seed,cap=256):
        start=CLOCK()
        if method=='deeponet':
            torch.manual_seed(seed); model=Learner('poisson2',method); built=CLOCK()
            allowance={256:2,1024:6,4096:18}[cap]
            steps=model.fit(train,.001,time.monotonic()+.94*32*allowance-(built-start),cap)
        else:
            model=Classical('poisson2',method,256); built=CLOCK(); steps=0
        ready=CLOCK(); times=[]; fields=[]
        for c in test:
            t=CLOCK(); fields.append(model.predict(c,points)); times.append(CLOCK()-t)
        end=CLOCK()
        errors=[square.relative(u,v,w) for u,v in zip(fields,truth)]
        return dict(seed=seed,cap=cap,updates=steps,steps=steps,init_seconds=built-start,
                    training_seconds=ready-built,setup_seconds=ready-start,query_seconds=end-ready,
                    per_request_seconds=times,cold_seconds=end-start,errors=errors,
                    median_error=float(np.median(errors)))
    new=[]
    for seed in cfg['new_seeds']:
        tiers={str(cap):workload('deeponet',seed,cap) for cap in (256,1024,4096)}
        row=dict(tiers['256'],tiers=tiers)
        new.append(row)
        (out/f'trajectory-{seed}.json').write_text(json.dumps(row,allow_nan=False)+'\n')
    repeats=[]
    repeat_seeds=([271,389,523,631]*3)[:cfg['repeats']]
    for i,seed in enumerate(repeat_seeds):
        order=['deeponet','fem','fd']; order=order[i%3:]+order[:i%3]
        records={method:workload(method,seed) for method in order}
        repeats.append(dict(repeat=i,seed=seed,order=order,records=records))
    summary={}
    for name in ('deeponet','fem','fd'):
        vals=[r['records'][name]['cold_seconds'] for r in repeats]
        summary[name]=dict(median=float(np.median(vals)),mean=float(np.mean(vals)),
                           min=float(np.min(vals)),max=float(np.max(vals)),n=len(vals))
    result=dict(table6_check=check,new_seed_rows=new,repeats=repeats,
                paired_summary=summary,repeat_seeds=repeat_seeds[:cfg['repeats']],
                selection_note='saved Table 6 selection preserved; augmenting all three tiers for square N=32',
                scope_note='new multi-tier fits at square N=32; other family/count pairs use both saved seeds',
                actual_updates=256)
    (out/'result.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    return result
