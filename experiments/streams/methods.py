import numpy as np
import torch
from torch import nn
from scipy.linalg import cho_factor,cho_solve,cholesky_banded,cho_solve_banded
from fields import K,rule,conductivity,derivative,forcing_matrix
class Numerical:
 def __init__(self,m,x):
  self.m=m;self.x=x
  if m in ('fd','fem'):
   n=4096;self.h=h=1/n;z=np.linspace(0,1,n+1);self.z=z;self.q=np.minimum((x*n).astype(int),n-1);self.t=x*n-self.q
   mid=(z[:-1]+z[1:])/2;offset=h/(2*np.sqrt(3))
   if m=='fem':
    self.a=(conductivity(mid-offset)+conductivity(mid+offset))/2
    fm,fp=forcing_matrix(mid-offset),forcing_matrix(mid+offset)
    left=(.5+offset/h)*fm+(.5-offset/h)*fp;right=(.5-offset/h)*fm+(.5+offset/h)*fp
    self.f=(left[1:]+right[:-1])*h/2
   else:self.a=conductivity(mid);self.f=h*forcing_matrix(z[1:-1])
  elif m=='spectral':
   z,w=rule(112);k=np.arange(1,49)*np.pi;self.a=conductivity(z);self.G=np.cos(z[:,None]*k)*k
   self.w=w;self.f=(np.sin(z[:,None]*k).T*w)@forcing_matrix(z);self.eval=np.sin(x[:,None]*k)
  else:
   z=np.linspace(0,1,161)[1:-1];self.a=conductivity(z);self.ap=derivative(z);rng=np.random.default_rng(433);freq=rng.uniform(.5,22,72)*np.pi;phase=rng.uniform(-np.pi,np.pi,72)
   def features(x):
    t=x[:,None];u=freq*t+phase;s=np.sin(u);co=np.cos(u);B=t*(1-t)
    return B*s,(1-2*t)*s+B*freq*co,-2*s+2*(1-2*t)*freq*co-B*freq**2*s
   _,self.d1,self.d2=features(z);self.eval=features(x)[0];self.f=forcing_matrix(z)
 def factor(self,b):
  a=1+self.a@b
  if self.m in ('fd','fem'):
   diag=np.empty((2,len(a)-1));diag[0]=(a[:-1]+a[1:])/self.h;diag[1,:-1]=-a[1:-1]/self.h;diag[1,-1]=0
   return cholesky_banded(diag,lower=True)
  if self.m=='spectral':return cho_factor(self.G.T@((self.w*a)[:,None]*self.G))
  return np.linalg.pinv(-a[:,None]*self.d2-(self.ap@b)[:,None]*self.d1,rcond=1e-10)
 def predict(self,c,factor):
  f=self.f@c
  if self.m in ('fd','fem'):
   u=np.pad(cho_solve_banded((factor,True),f),1);return (1-self.t)*u[self.q]+self.t*u[self.q+1]
  coef=cho_solve(factor,f) if self.m=='spectral' else factor@f
  return self.eval@coef
def mlp(n,w,d):return nn.Sequential(nn.Linear(n,w),nn.Tanh(),nn.Linear(w,w),nn.Tanh(),nn.Linear(w,d))
class Operator(nn.Module):
 def __init__(self,m):
  super().__init__();self.m=m
  self.branch=mlp(35,64 if m=='modal' else 32,32)
  if m=='deeponet':self.trunk=mlp(1,32,32)
  self.register_buffer('ks',torch.arange(1,17)*torch.pi);self.register_buffer('kout',torch.arange(1,33)*torch.pi)
  self.register_buffer('sf',torch.tensor(forcing_matrix(np.arange(1,33)/33).T.copy(),dtype=torch.float32));self.register_buffer('sa',torch.tensor(conductivity(np.array([.125,.25,.5])).T.copy(),dtype=torch.float32))
 def coeff(self,c,b):return self.branch(torch.cat((c@self.sf,b@self.sa),dim=1))
 def forward(self,coef,x):
  if self.m=='modal':return ((coef/self.kout.square())*torch.sin(x*self.kout)).sum(dim=1,keepdim=True)
  return x*(1-x)*(coef*self.trunk(2*x-1)).sum(dim=1,keepdim=True)
 def fit(self,steps):
  gen=torch.Generator().manual_seed(31801);c=torch.rand((512,16),generator=gen)*2-1;b=.6*torch.rand((512,2),generator=gen)-.3;c[:128,4:]=0;b[:128]=0;c=c/torch.linalg.vector_norm(c,dim=1,keepdim=True)
  opt=torch.optim.Adam(self.parameters(),lr=.001)
  k=torch.tensor([2.,4.])*torch.pi
  for _ in range(steps):
   ix=torch.randint(512,(96,),generator=gen);ci,bi=c[ix],b[ix];x=torch.rand((96,1),generator=gen).requires_grad_()
   a=1+(bi*torch.cos(x*k)).sum(1,keepdim=True);ap=(-bi*k*torch.sin(x*k)).sum(1,keepdim=True)
   coeff=self.coeff(ci,bi)
   if self.m=='modal':
    d=((coeff/self.kout)*torch.cos(x*self.kout)).sum(1,keepdim=True);dd=(-coeff*torch.sin(x*self.kout)).sum(1,keepdim=True)
   else:
    u=self.forward(coeff,x);d=torch.autograd.grad(u.sum(),x,create_graph=True)[0];dd=torch.autograd.grad(d.sum(),x,create_graph=True)[0]
   f=(ci*torch.sin(x*self.ks)).sum(1,keepdim=True);loss=(-a*dd-ap*d-f).square().mean()
   opt.zero_grad();loss.backward();opt.step()
 @torch.no_grad()
 def predict(self,c,b,x):
  coef=self.coeff(torch.tensor(c[None],dtype=torch.float32),torch.tensor(b[None],dtype=torch.float32));return self.forward(coef,x).flatten().numpy().astype(float)
