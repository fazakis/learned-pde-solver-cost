"""Bounded, serial, development-only checks; separate from scored workloads."""
from pathlib import Path
import json
import time
from adapter import environment, workload, torch, np
from classical import Classical
from design import ROOT, METHODS, dump
from equations import FAMILIES, queries, scores, reference
from networks import Learner

def reference_operator():
    # Wang et al.'s antiderivative problem: s'(x)=u(x), s(0)=0.
    # Small smooth Gaussian input family; same branch/trunk implementation.
    torch.manual_seed(291)
    z=torch.linspace(0,1,6)
    chol=torch.linalg.cholesky(torch.exp(-((z[:,None]-z)**2)/0.32)+torch.eye(6)*1e-5)
    functions=torch.randn(144,6) @ chol.T
    net=Learner('poisson1','deeponet')
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    def run(x,v):
        return x*(net.branch(v)*net.trunk(2*x-1)).sum(1,keepdim=True)
    for _ in range(600):
        x=torch.rand(64,1,requires_grad=True)
        v=functions[torch.randint(128,(64,))]
        i=(5*x.detach()).long().flatten()
        a=(5*x.detach()).flatten()-i
        k=torch.arange(len(i))
        forcing=(1-a)*v[k,i]+a*v[k,i+1]
        y=run(x,v)
        dy=torch.autograd.grad(y,x,torch.ones_like(y),create_graph=True)[0]
        loss=(dy.flatten()-forcing).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    x=torch.linspace(0,1,101).reshape(-1,1)
    errors=[]
    with torch.no_grad():
        for v in functions[128:]:
            u=np.interp(x.flatten(),z,v)
            truth=np.r_[0,np.cumsum((u[1:]+u[:-1])*.005)]
            y=run(x,v.expand(len(x),-1)).flatten().numpy()
            errors.append(float(np.linalg.norm(y-truth)/np.linalg.norm(truth)))
    assert np.median(errors)<.18
    return dict(example='antiderivative; bounded discretized GRF variant, not published-scale replication',steps=600,held_out=16,median_relative_l2=float(np.median(errors)))

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    panels=json.loads((ROOT/'panels.json').read_text())
    evidence=dict(environment=environment(),reference={},convergence={},tuning=[],pilots=[],operator_reference=reference_operator())
    cfg=dict(environment=environment(),seconds={'low':2,'medium':6,'high':18},lr={m:.001 for m in METHODS[:4]},grids={},step_caps={'low':256,'medium':1024,'high':4096})
    for f in FAMILIES:
        panel=panels[f]
        # Distinct entire draws; exact panels never enter Learner.fit.
        allc=np.concatenate(list(panel.values()))
        assert len(np.unique(allc,axis=0))==len(allc)
        x,w=queries(f);c=np.array(panel['qualification'][0]);u=reference(f,x,c)
        weak=scores(f,x,w,c,u)[1]
        assert weak<1e-10
        perturb=scores(f,x,w,c,u+.05*np.sin(np.pi*x[:,0]))[1]
        assert perturb>1e-4
        evidence['reference'][f]=dict(exact_weak=weak,perturbed_weak=perturb)
        for m in ('fem','fd'):
            errors=[scores(f,x,w,c,Classical(f,m,n).predict(c,x))[0] for n in (8,16,32)]
            assert all(b<.65*a for a,b in zip(errors,errors[1:])),(f,m,errors)
            evidence['convergence'][f+'-'+m]=errors
            if f=='heat':
                terr=[scores(f,x,w,c,Classical(f,m,512,nt).predict(c,x))[0] for nt in (4,8,16)]
                assert all(b<.65*a for a,b in zip(terr,terr[1:])),terr
                evidence['convergence'][f+'-'+m+'-time']=terr
        # Select by dev error from a finite menu; keep the shared time allowances.
        cfg['grids'][f]={}
        mesh_candidates={'poisson1':[64,256,1024,4096],'poisson2':[32,64,128,256],'heat':[64,128,256,512]}
        for m in ('fem','fd'):
            candidates=[]
            for size in mesh_candidates[f]:
                t0=time.monotonic()
                model=Classical(f,m,size)
                setup=time.monotonic()-t0
                durations=[];errors=[]
                for c in np.asarray(panel['dev']):
                    t0=time.monotonic()
                    pred=model.predict(c,x)
                    durations.append(time.monotonic()-t0)
                    errors.append(scores(f,x,w,c,pred)[0])
                candidates.append(dict(n=size,estimated_first_seconds=setup+max(durations),median_error=float(np.median(errors))))
            cfg['grids'][f][m]={l:min((c for c in candidates if c['estimated_first_seconds']<.9*budget),key=lambda c:c['median_error'])['n'] for l,budget in cfg['seconds'].items()}
            evidence['tuning'].append(dict(method=m,family=f,grids=candidates))
    for m in METHODS[:4]:
        candidates={}
        for lr in (.001,.003):
            cfg['lr'][m]=lr
            errors=[]
            for f in FAMILIES:
                job=dict(family=f,method=m,n=2,level='medium',seed=173)
                r,_=workload(job,cfg,panels[f],'dev',cap=32)
                assert r['completed']==2
                errors.extend(row['relative_l2'] for row in r['rows'])
                evidence['tuning'].append(dict(method=m,lr=lr,family=f,errors=[row['relative_l2'] for row in r['rows']],seconds=r['elapsed_seconds']))
            candidates[lr]=np.median(errors)
        cfg['lr'][m]=min(candidates,key=candidates.get)
    for m in METHODS:
        for f in ('poisson2','heat'):
            job=dict(family=f,method=m,n=2,level='high',seed=947)
            r,_=workload(job,cfg,panels[f],'qualification',cap=80)
            assert r['completed']==2
            evidence['pilots'].append(dict(method=m,family=f,seconds=r['elapsed_seconds'],peak_rss_bytes=r['peak_process_rss_bytes'],step_cap=80))
    dump(Path('qualification.json'),evidence)
    dump(Path('config.json'),cfg)

if __name__=='__main__':
    main()
