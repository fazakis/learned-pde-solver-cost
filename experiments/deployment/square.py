"""Constant-coefficient square: frozen low-tier DeepONet and classical grids."""
import json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy import sparse
from scipy.sparse.linalg import splu
from variable import rule, relative, metrics, sha, CLOCK

ROOT = Path(__file__).resolve().parent
MODES = np.array([[1,1],[1,2],[2,1],[2,2]])
K = np.pi * MODES.sum(axis=1)

def panel(seed, count):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1, 1, (count, 4))
    return a / np.linalg.norm(a, axis=1)[:, None]

def queries():
    z, w = rule(40)
    points = np.stack(np.meshgrid(z, z, indexing='ij'), axis=-1).reshape(-1, 2)
    return points, np.outer(w, w).ravel()

def truth(coefficients, points):
    b = np.sin(np.pi * points[:, None, :] * MODES).prod(axis=2)
    return coefficients @ (b / (np.pi ** 2 * (MODES ** 2).sum(axis=1))).T

def training_panel():
    source = ROOT.parent/'benchmark/panels.json'
    rows = json.loads(source.read_text())['poisson2']['train']
    assert len(rows) == 128
    return torch.tensor(rows, dtype=torch.float32)

def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs,32), nn.Tanh(), nn.Linear(32,32),
                         nn.Tanh(), nn.Linear(32,outputs))

class Learner(nn.Module):
    def __init__(self):
        super().__init__()
        z = np.linspace(.1,.9,6)
        pts = np.stack(np.meshgrid(z,z,indexing='ij'),axis=-1).reshape(-1,2)
        base = np.sin(np.pi * pts[:,None,:] * MODES).prod(axis=2)
        self.register_buffer('modes',torch.tensor(MODES,dtype=torch.float32))
        self.register_buffer('sensors',torch.tensor(base.T.copy(),dtype=torch.float32))
        self.branch = mlp(36,16)
        self.trunk = mlp(2,16)

    def forward(self,x,c):
        value = self.trunk(2*x-1)
        value = (value*self.branch(c @ self.sensors)).sum(dim=1,keepdim=True)
        return x[:,:1]*(1-x[:,:1])*x[:,1:]*(1-x[:,1:])*value

    def residual(self,x,c):
        x = x.detach().requires_grad_()
        def grad(y): return torch.autograd.grad(y,x,torch.ones_like(y),create_graph=True)[0]
        g = grad(self(x,c))
        dxx = grad(g[:,:1])[:,:1] + grad(g[:,1:])[:,1:]
        f = (torch.sin(torch.pi*x[:,None,:]*self.modes).prod(dim=2)*c).sum(dim=1,keepdim=True)
        return x, -dxx-f

    def fit(self, steps, panel):
        opt = torch.optim.Adam(self.parameters(), lr=.001)
        for _ in range(steps):
            points = torch.rand((64,2))
            c = panel[torch.randint(len(panel),(len(points),))]
            _,r = self.residual(points,c)
            loss = r.square().mean()
            opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def predict(self,c,x):
        return self(torch.as_tensor(x,dtype=torch.float32),
                    torch.as_tensor(c[None],dtype=torch.float32)).numpy().ravel().astype(float)

    def state_hash(self):
        import hashlib
        h=hashlib.sha256()
        for name,value in self.state_dict().items():
            h.update(name.encode()); h.update(value.numpy().tobytes())
        return h.hexdigest()

class Classical:
    def __init__(self, method, n):
        start = CLOCK()
        self.method, self.n = method, n
        z=np.linspace(0,1,n+1)
        nodes=np.arange((n+1)**2).reshape(n+1,n+1)
        pts=np.stack(np.meshgrid(z,z,indexing='ij'),axis=-1).reshape(-1,2)
        inside=nodes[1:-1,1:-1].ravel()
        ll,lr,ul,ur=[a.ravel() for a in (nodes[:-1,:-1],nodes[1:,:-1],nodes[:-1,1:],nodes[1:,1:])]
        tri=np.vstack((np.stack((ll,lr,ur),axis=1),np.stack((ur,ul,ll),axis=1)))
        self.pts=pts[inside]; self.inside=inside
        if method=='fem':
            local_k=np.array([[1,-1,0],[-1,2,-1],[0,-1,1]])/2
            local_m=(np.ones((3,3))+np.eye(3))/(24*n*n)
            def assemble(local):
                rows=np.broadcast_to(tri[:,:,None],(len(tri),len(local),len(local)))
                cols=rows.transpose(0,2,1)
                full=sparse.coo_matrix((np.tile(local.ravel(),len(tri)),(rows.ravel(),cols.ravel())),shape=(len(pts),len(pts))).tocsr()
                return full[inside][:,inside].tocsc()
            k,m=assemble(local_k),assemble(local_m)
        else:
            k=sparse.diags([-1.,2.,-1.],[-1,0,1],shape=(n-1,n-1),format='csc')*n*n
            k=sparse.kronsum(k,k,format='csc'); m=sparse.eye(k.shape[0],format='csc')
        self.factor=splu(k.tocsc()); self.mass=m
        self._basis=np.sin(np.pi*self.pts[:,None,:]*MODES).prod(axis=2)
        self.setup=CLOCK()-start
        self.inside_map=nodes[1:-1,1:-1]

    @property
    def basis(self):
        if not hasattr(self,'_basis'):
            self._basis=np.sin(np.pi*self.pts[:,None,:]*MODES).prod(axis=2)
        return self._basis

    def predict(self,c,x):
        t=CLOCK(); f=self.basis@c
        interior=self.factor.solve(self.mass@f)
        if self.method=='fem': u=np.pad(interior.reshape(self.n-1,self.n-1),1)
        else: u=np.pad(interior.reshape(self.n-1,self.n-1),1)
        ij=np.minimum((x*self.n).astype(int),self.n-1)
        a,b=(x*self.n-ij).T; i,j=ij.T
        ll,lr,ul,ur=u[i,j],u[i+1,j],u[i,j+1],u[i+1,j+1]
        if self.method=='fem':
            val=(1-np.maximum(a,b))*ll+np.maximum(a-b,0)*lr+np.maximum(b-a,0)*ul+np.minimum(a,b)*ur
        else:
            val=(1-a)*(1-b)*ll+a*(1-b)*lr+(1-a)*b*ul+a*b*ur
        return val,CLOCK()-t

def run_classical(method,out,cfg):
    points,w=queries(); val=panel(cfg['validation_seed'],cfg['validation_count'])
    test=panel(cfg['test_seed'],cfg['test_count']); truth_test=truth(test,points); truth_val=truth(val,points)
    rows={}; selected={}
    for n in cfg['grid_candidates']:
        solver=Classical(method,n); pred=np.empty((len(val),len(points))); times=[]
        for i in range(len(val)):
            pred[i],dt=solver.predict(val[i],points); times.append(dt)
        errs=[relative(pred[i],truth_val[i],w) for i in range(len(val))]
        rows[n]=dict(grid=n,setup_seconds=solver.setup,query_seconds=times,
                     median=float(np.median(errs)),mean_query=float(np.mean(times)))
    for target in (.01,.05,.1):
        eligible=[(r['setup_seconds']+cfg['test_count']*r['mean_query'],n) for n,r in rows.items() if r['median']<=target]
        selected[str(target)]=min(eligible)[1] if eligible else None
    selection={'method':method,'validation_median':{str(n):rows[n]['median'] for n in rows},
               'selected':selected,'frozen_before_test':True,
               'criterion':'cheapest validation-qualified setup + test_count * mean validation query'}
    (out/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    test_rows={}
    for n in sorted({cfg['fine_grid'],*[v for v in selected.values() if v]}):
        solver=Classical(method,n); pred=np.empty((len(test),len(points))); times=[]
        for i in range(len(test)):
            pred[i],dt=solver.predict(test[i],points); times.append(dt)
        errs=np.array([relative(pred[i],truth_test[i],w) for i in range(len(test))])
        np.savez_compressed(out/f'predictions-grid{n}.npz',prediction=pred)
        test_rows[str(n)]=dict(metrics=metrics(errs),query_seconds=times,errors=errs.tolist(),
                               setup_seconds=solver.setup,prediction_sha256=sha(out/f'predictions-grid{n}.npz'))
    result=dict(method=method,rows=rows,selection=selection,test=test_rows,
                test_count=cfg['test_count'],validation_count=cfg['validation_count'])
    (out/'result.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    return result

def prefix(times,train=0.0):
    c=np.cumsum(times); out=[]
    for n in (1,8,32,128,512,1024):
        if n<=len(times): out.append(dict(n=n,warm_seconds=float(c[n-1]),cold_seconds=float(train+c[n-1])))
    return out

def run_operator(out,cfg,seed=173):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    t=CLOCK(); torch.manual_seed(seed); model=Learner(); init=CLOCK()-t
    train=training_panel(); t=CLOCK(); model.fit(cfg['operator_updates'],train); fit=CLOCK()-t
    weight=out/'weights.pt'; torch.save(model.state_dict(),weight); digest=model.state_hash()
    points,w=queries(); val=panel(cfg['validation_seed'],cfg['validation_count'])
    test=panel(cfg['test_seed'],cfg['test_count']); truth_test=truth(test,points)
    vpred=np.stack([model.predict(c,points) for c in val]); truth_val=truth(val,points)
    verr=[relative(vpred[i],truth_val[i],w) for i in range(len(val))]
    pred=np.empty((len(test),len(points))); times=[]
    for i in range(len(test)):
        t=CLOCK(); pred[i]=model.predict(test[i],points); times.append(CLOCK()-t)
    errs=np.array([relative(pred[i],truth_test[i],w) for i in range(len(test))])
    np.savez_compressed(out/'predictions.npz',prediction=pred)
    result=dict(method='deeponet',seed=seed,tier=cfg['operator_tier'],
                updates=cfg['operator_updates'],init_seconds=init,training_seconds=fit,
                validation_metrics=metrics(verr),metrics=metrics(errs),errors=errs.tolist(),
                query_seconds=times,prefixes=prefix(times,init+fit),weight_sha256=sha(weight),
                state_sha256=digest,prediction_sha256=sha(out/'predictions.npz'))
    result['paired_blocks']=paired_blocks(model,test[:256],points,w,cfg,out)
    (out/'result.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    return result

def paired_blocks(model,test,points,w,cfg,out):
    solvers={'fd':Classical('fd',cfg['fine_grid']),'fem':Classical('fem',cfg['fine_grid'])}
    pos={'fd':0,'fem':1,'deeponet':2}; rows=[]
    for block in range(cfg['paired_blocks']):
        ids=slice(block*cfg['requests_per_block'],(block+1)*cfg['requests_per_block'])
        order=['deeponet','fd','fem']; order=order[(block%3):]+order[:(block%3)]
        times={}; errors={}
        for name in order:
            t=CLOCK()
            if name=='deeponet': pred=np.stack([model.predict(c,points) for c in test[ids]])
            else: pred=np.stack([solvers[name].predict(c,points)[0] for c in test[ids]])
            times[name]=CLOCK()-t
            truth_block=truth(test[ids],points)
            errors[name]=float(np.median([relative(pred[i],truth_block[i],w) for i in range(len(pred))]))
        rows.append(dict(block=block,order=order,times=times,median_errors=errors))
    return rows
