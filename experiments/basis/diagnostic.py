import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, json, hashlib
from pathlib import Path
import numpy as np
import torch
from fields import rule, panels, Reference, conductivity, derivative, forcing_matrix
from methods import Operator

root=Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def matrices(method,n,b,x):
    if method=='sine':
        z,w=rule(112)
        k=np.pi*np.arange(1,n+1)
        g=k*np.cos(z[:,None]*k)
        A=g.T@((w*(1+conductivity(z)@b))[:,None]*g)
        return np.sin(x[:,None]*k), A, (np.sin(z[:,None]*k).T*w)@forcing_matrix(z)
    rng=np.random.default_rng(433)
    k=(np.pi*rng.uniform(.5,22,72))[:n]
    phase=rng.uniform(-np.pi,np.pi,72)[:n]
    z=np.arange(1,160)[:,None]/160
    s=np.sin(z*k+phase); co=np.cos(z*k+phase); h=z*(1-z)
    d=(1-2*z)*s+h*k*co
    dd=-2*s+2*(1-2*z)*k*co-h*k**2*s
    A=-(1+conductivity(z[:,0])@b)[:,None]*dd-(derivative(z[:,0])@b)[:,None]*d
    t=x[:,None]
    return t*(1-t)*np.sin(t*k+phase),A,forcing_matrix(z[:,0])

def spectrum(a):
    s=np.linalg.svd(a,compute_uv=False)
    return dict(smax=float(s[0]),smin=float(s[-1]),rank=int(sum(s>s[0]*1e-10)))

def run(out):
    folder=root.parents[1]/'data/streams'
    saved={method:dict(np.load(folder/method/'predictions.npz')) for method in ('spectral','feature','deeponet','modal')}
    model=Operator('deeponet')
    model.load_state_dict(torch.load(folder/'deeponet/weights.pt', map_location='cpu', weights_only=True))
    x,w=rule(128); sw=np.sqrt(w)
    xt=torch.tensor(x[:,None],dtype=torch.float32)
    with torch.no_grad(): trunk=((xt*(1-xt))*model.trunk(2*xt-1)).numpy().astype(float)
    ref=Reference(x,128); check=Reference(x,96); rows=[]
    for stream,(cs,bs) in panels().items():
        if stream=='P4':continue
        for i,(c,b) in enumerate(zip(cs[:32],bs[:32])):
            truth=ref.solve(c,b); y=sw*truth; norm=np.linalg.norm(y)
            assert np.linalg.norm(sw*(truth-check.solve(c,b)))/norm < 1e-10
            for method,dims in [('feature',[24,48,72]),('sine',[8,16,48]),('deeponet',[32]),('modal',[32])]:
                for n in dims:
                    info={}
                    if method in ('feature','sine'):
                        basis,A,F=matrices(method,n,b,x)
                        if method=='feature': As=A/np.linalg.norm(A,axis=0)
                        else:
                            diag=np.sqrt(A.diagonal()); As=A/np.outer(diag,diag)
                        info=dict(raw=spectrum(A),scaled=spectrum(As))
                        if (method,n) in [('feature',72),('sine',48)]:
                            pred=saved['spectral' if method=='sine' else method][stream][i]
                        else:
                            coef=np.linalg.pinv(A,rcond=1e-10)@(F@c) if method=='feature' else np.linalg.solve(A,F@c)
                            pred=basis@coef
                    else:
                        basis=trunk if method=='deeponet' else np.sin(np.pi*x[:,None]*np.arange(1,33))/(np.pi*np.arange(1,33))**2
                        pred=saved[method][stream][i]
                    U,s,_=np.linalg.svd(sw[:,None]*basis,full_matrices=False)
                    def projection(tol):
                        Q=U[:,s>s[0]*tol]
                        return Q,Q@(Q.T@y)
                    Q,p=projection(1e-13); Q7,p7=projection(1e-7)
                    v=sw*pred
                    err=lambda a:float(np.linalg.norm(a)/norm)
                    rows.append(dict(stream=stream,i=i,method=method,n=n,rank=len(Q.T),rank7=len(Q7.T),best=err(y-p),best7=err(y-p7),total=err(y-v),gap=err(p-v),outside=err(v-Q@(Q.T@v)),**info))
    out.mkdir(parents=True,exist_ok=True)
    (out/'result.json').write_text(json.dumps(dict(rows=rows),allow_nan=False))
