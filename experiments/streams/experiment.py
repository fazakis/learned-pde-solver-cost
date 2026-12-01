import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,platform,resource,socket,time
from pathlib import Path
import numpy as np
import scipy,torch
from fields import K,STREAMS,N,rule,panels,Reference
from methods import Numerical,Operator
ROOT=Path(__file__).resolve().parent
clock=time.perf_counter
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def state_hash(model):
 h=hashlib.sha256()
 for name,v in model.state_dict().items():h.update(name.encode());h.update(v.detach().numpy().tobytes())
 return h.hexdigest()
def relative(x,y,w):return np.sqrt(((x-y)**2)@w/(y**2@w))
def original(f,c,x,z,w):
 modes=np.array([(1,1),(1,2),(2,1),(2,2)] if f=='poisson2' else [(k,) for k in range(1,5)])
 def basis(s):return np.sin(np.pi*s[:,None,:modes.shape[1]]*modes).prod(2)
 zbase=basis(z);xbase=basis(x);lam=(np.pi**2*(modes**2).sum(1))
 left=(xbase*np.exp(-.05*lam*x[:,1,None]) if f=='heat' else xbase/lam)
 return left,(zbase.T*w)*(2**modes.shape[1]),zbase
def original_panels():
 panel=json.loads((ROOT.parent/'benchmark/panels.json').read_text());z,w=rule(40);zz,ww=rule(32)
 def nodes(x):return np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1).reshape(-1,2)
 for f in ('poisson1','poisson2','heat'):
  yield f,np.array(panel[f]['test']),z[:,None] if f=='poisson1' else nodes(z),ww if f!='poisson2' else np.outer(ww,ww).ravel(),zz[:,None] if f!='poisson2' else nodes(zz),w if f=='poisson1' else np.outer(w,w).ravel()
def workload(method,path):
 x,w=rule(128);streams=panels();r={};pred={};start=clock()
 neural=method in ('modal','deeponet')
 setup=0;fingerprint=None
 if neural:
  t=clock();torch.manual_seed(173);model=Operator(method);model.fit(1024);setup=clock()-t
  fingerprint=state_hash(model);torch.save(model.state_dict(),path/'weights.pt')
 if method=='original':
  for f,cs,q,zw,z,qw in original_panels():
   t=clock();basis,project,fb=original(f,cs,q,z,zw);init=clock()-t
   seq=[];output=[]
   for c in cs:
    t=clock();u=basis@(project@(fb@c));seq.append(clock()-t);output.append(u)
   pred[f]=np.array(output);r[f]=dict(init=init,per=seq,assembly=[0.]*len(seq),new_matrices=0,errors=relative(pred[f],cs@basis.T,qw).tolist())
 else:
  for name,(cs,bs) in streams.items():
   t=clock()
   if neural:tx=torch.tensor(x[:,None],dtype=torch.float32)
   else:solver=Numerical(method,x)
   cache={};init=clock()-t;seq=[];ft=[];output=[];created=0
   for c,b in zip(cs,bs):
    if setup+init+sum(seq)>576:break
    t=clock();a=0.
    if neural:u=model.predict(c,b,tx)
    else:
     key=tuple(b);factor=cache.get(key)
     if factor is None:
      t0=clock();factor=solver.factor(b);a=clock()-t0;created+=1
      if name!='new':cache[key]=factor
     u=solver.predict(c,factor)
    seq.append(clock()-t);ft.append(a);output.append(u)
   pred[name]=np.array(output);ref=Reference(x,64);truth=np.stack([ref.solve(c,b) for c,b in zip(cs[:len(seq)],bs)])
   r[name]=dict(init=init,per=seq,assembly=ft,new_matrices=created,errors=relative(pred[name],truth,w).tolist())
  if neural:assert fingerprint==state_hash(model)
 np.savez_compressed(path/'predictions.npz',**pred)
 return dict(method=method,streams=r,setup=setup,weight_state_sha256=fingerprint,weight_file_sha256=sha(path/'weights.pt') if neural else None,prediction_sha256=sha(path/'predictions.npz'),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,job_wall_s=clock()-start)
