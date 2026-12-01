import numpy as np
from numpy.polynomial.legendre import leggauss
N=1024
STREAMS=('P4','fixed','bank','new')
PREFIX=(1,8,32,128,512,N)
K=np.pi*np.arange(1,17)
def rule(n):
 z,w=leggauss(n);return (1+z)/2,w/2
def forcing_matrix(x):return np.sin(np.asarray(x)[...,None]*K)
def conductivity(x):return np.cos(np.asarray(x)[...,None]*np.array([2*np.pi,4*np.pi]))
def derivative(x):
 k=np.array([2*np.pi,4*np.pi]);return -k*np.sin(np.asarray(x)[...,None]*k)
def panels():
 rng=np.random.default_rng(82301);c=rng.uniform(-1,1,(N,16));c/=np.linalg.norm(c,axis=1)[:,None];p=c.copy();p[:,4:]=0;p/=np.linalg.norm(p,axis=1)[:,None]
 bank=rng.uniform(-.3,.3,(8,2));unique=rng.uniform(-.3,.3,(N,2))
 return {name:(p if name=='P4' else c,b) for name,b in zip(STREAMS,[np.zeros((N,2)),np.tile(bank[0],(N,1)),bank[np.arange(N)%8],unique])}
class Reference:
 def __init__(self,x,order):
  nodes,weights=rule(order);ends=np.r_[1.,x];points=ends[:,None]*nodes
  self.weights=ends[:,None]*weights;self.a=conductivity(points);self.F=(1-np.cos(points[...,None]*K))/K
 def solve(self,c,b):
  w=self.weights/(1+self.a@b);g=(self.F@c*w).sum(axis=1);v=w.sum(axis=1)
  return (g[0]/v[0])*v[1:]-g[1:]
