"""Recompute representative published measurements, not merely the stored summaries."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'

def run(folder, study, args):
    out = folder/('-'.join([study,*map(str,args)]))
    command = [sys.executable,str(ROOT/'run.py'),study,*map(str,args),'--out',str(out)]
    print('Running:', ' '.join(map(str,command)),flush=True)
    subprocess.run(command,check=True)
    return json.loads((out/'result.json').read_text())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='new directory for recomputed data')
    options=parser.parse_args()
    folder=options.out
    folder.mkdir(parents=True,exist_ok=False)
    report=[]
    started=time.monotonic()
    def compare(study,expected,actual,*,rtol=1e-8,atol=1e-12):
        ok=math.isclose(expected,actual,rel_tol=rtol,abs_tol=atol)
        report.append(dict(measurement=study,reference=expected,recomputed=actual,passed=ok))
        print(study, expected, actual, 'PASS' if ok else 'DIFF',flush=True)
    with (DATA/'workloads.csv').open() as source:
        recorded=list(csv.DictReader(source))
    with (DATA/'requests.csv').open() as source:
        requests=list(csv.DictReader(source))
    for method in ('fd','fem','deeponet','gpinn','adaptive','pinn'):
        args=['heat',method,'medium',32,173]
        result=run(folder,'benchmark',args)
        keys=('family','method','level','n','seed')
        def matches(row):
            return all(row[k]==str(v) for k,v in zip(keys,args))
        ref=next(r for r in recorded if matches(r))
        ordered=sorted((r for r in requests if matches(r)),key=lambda r:int(r['index']))
        if result['completed']!=32:
            raise ValueError(f'{method}: incomplete workload')
        rows=result['rows']
        compare(method+' median relative error',float(ref['relative_l2']),statistics.median(r['relative_l2'] for r in rows))
        compare(method+' median weak RMS',float(ref['weak_rms']),statistics.median(r['weak_rms'] for r in rows))
        count=sum(math.isclose(float(old[k]),new[k],rel_tol=1e-8,abs_tol=1e-12) for old,new in zip(ordered,rows) for k in ('relative_l2','weak_rms'))
        compare(method+' matched request scores',64,count,atol=0,rtol=0)
        print(f"Timing only: {method}: recorded {ref['elapsed']} s; rerun {result['elapsed_seconds']} s",flush=True)
    for method in ('spectral','feature','modal','deeponet'):
        result=run(folder,'streams',[method])
        reference=json.loads((DATA/'streams'/method/'result.json').read_text())
        for stream,metrics in reference['streams'].items():
            compare(method+' '+stream+' median error',statistics.median(metrics['errors']),statistics.median(result['streams'][stream]['errors']),rtol=2e-8,atol=1e-11)
    result=run(folder,'training',['modal',173])
    ref=json.loads((DATA/'deployment/training-modal-s173.json').read_text())
    for step,splits in ref['snapshots'].items():
        for split,row in splits.items():
            compare(f'modal {step} {split}',row['metrics']['median'],result['snapshots'][step][split]['metrics']['median'],rtol=2e-8,atol=1e-11)
    output=dict(elapsed_seconds=time.monotonic()-started,comparisons=report)
    (folder/'comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    return not all(r['passed'] for r in report)

if __name__=='__main__':
    sys.exit(main())
