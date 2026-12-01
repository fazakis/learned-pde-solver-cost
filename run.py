"""Run one experiment in a fresh, single-CPU process."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiments'
DATA = ROOT / 'data'
PARAMETERS = {
    'benchmark': ('family', 'method', 'level', 'n', 'seed'),
    'streams': ('method',), 'basis': (), 'square': ('method',),
    'training': ('method', 'seed'), 'grids': (), 'repeats': (),
}

def settings(folder):
    return json.loads((folder / 'config.json').read_text())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=PARAMETERS)
    parser.add_argument('parameters', nargs='*')
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    args = parser.parse_args()
    study = args.experiment
    keys = PARAMETERS[study]
    if len(args.parameters) != len(keys):
        parser.error(f"{study} expects: {' '.join(keys)}")
    p = dict(zip(keys, args.parameters))
    for k in ('n', 'seed'):
        if k in p:
            p[k] = int(p[k])
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    family = study if study in ('benchmark','basis','streams') else 'deployment'
    folder = EXP / family
    sys.path.insert(0,str(folder))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    if study in ('benchmark','streams','basis'):
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    if study == 'benchmark':
        import numpy as np
        from adapter import workload
        panels = json.loads((folder/'panels.json').read_text())
        result, prediction = workload(p, settings(folder), panels[p['family']], 'test')
        np.save(out/'predictions.npy', prediction)
        result['parameters'] = p
    elif study == 'streams':
        from experiment import workload
        result = workload(p['method'], out)
    elif study == 'basis':
        import diagnostic
        diagnostic.run(out)
        return
    elif study == 'square':
        import square
        cfg = settings(folder)['square']
        if p['method'] == 'deeponet':
            square.run_operator(out, cfg)
        elif p['method'] in ('fd','fem'):
            square.run_classical(p['method'], out, cfg)
        else:
            parser.error('square method must be deeponet, fd or fem')
        return
    elif study == 'training':
        import variable
        variable.run(p['method'], p['seed'], out)
        return
    elif study == 'grids':
        import grids
        grids.run_c4(settings(folder)['variable'], out)
        return
    else:
        import table6
        paths = {f'table6_{k}': {'path': DATA/f'{k}.csv'} for k in ('targets','workloads')}
        table6.run_c5(settings(folder)['table6'], out, paths)
        return
    (out/'result.json').write_text(json.dumps(result,allow_nan=False)+'\n')

if __name__ == '__main__':
    main()
