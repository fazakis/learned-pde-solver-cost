import hashlib
import json
from itertools import product
from pathlib import Path
import numpy as np
from equations import FAMILIES

ROOT = Path(__file__).resolve().parent
METHODS = ('pinn','gpinn','adaptive','deeponet','fem','fd')
SEEDS = (173,947)
LEVELS = ('low','medium','high')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def write_panels():
    panels = {}
    for fi,family in enumerate(FAMILIES):
        panels[family] = {}
        for si,(split,count) in enumerate((('train',128),('dev',4),('test',32),('qualification',4))):
            rng = np.random.default_rng(np.random.SeedSequence([20261118,311,fi,si]))
            a = rng.uniform(-1,1,(count,4))
            panels[family][split] = (a/np.linalg.norm(a,axis=1)[:,None]).tolist()
    dump(ROOT/'panels.json',panels)

if __name__ == "__main__":
    write_panels()
