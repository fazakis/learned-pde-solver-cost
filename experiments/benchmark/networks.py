import math
import time
import numpy as np
import torch
from torch import nn
from equations import DIFFUSIVITY, MODES, input_basis

def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,outputs))

class Learner(nn.Module):
    def __init__(self, family, method):
        super().__init__()
        self.family, self.method = family, method
        self.dim = 1 if family=='poisson1' else 2
        self.register_buffer('modes',torch.tensor(MODES[family],dtype=torch.float32))
        self.operator = method=='deeponet'
        if self.operator:
            z = np.linspace(0.1,0.9,6)
            pts = np.stack(np.meshgrid(z,z,indexing='ij'),axis=-1).reshape(-1,2) if family=='poisson2' else z[:,None]
            self.register_buffer('sensors',torch.tensor(input_basis(family,pts).T.copy(),dtype=torch.float32))
            self.branch = mlp(len(pts),16)
        self.trunk = mlp(self.dim,16 if self.operator else 1)

    def given(self,x,c):
        d = self.modes.shape[1]
        return ((x[:,None,:d]*self.modes*math.pi).sin().prod(dim=2)*c).sum(dim=1,keepdim=True)

    def forward(self,x,c):
        value = self.trunk(2*x-1)
        if self.operator:
            value = (value*self.branch(c @ self.sensors)).sum(dim=1,keepdim=True)
        boundary = x[:,:1]*(1-x[:,:1])
        if self.family=='poisson2':
            boundary = boundary*x[:,1:]*(1-x[:,1:])
        if self.family=='heat':
            return (1-x[:,1:])*self.given(x,c)+x[:,1:]*boundary*value
        return boundary*value

    def residual(self,x,c):
        x = x.detach().requires_grad_()
        def grad(y):
            return torch.autograd.grad(y,x,torch.ones_like(y),create_graph=True)[0]
        g = grad(self(x,c))
        dxx = grad(g[:,:1])[:,:1]
        if self.family=='heat':
            r = g[:,1:]-DIFFUSIVITY*dxx
        else:
            if self.family=='poisson2':
                dxx = dxx+grad(g[:,1:])[:,1:]
            r = -dxx-self.given(x,c)
        return x,r

    def fit(self, panel, lr, deadline, step_cap):
        opt = torch.optim.Adam(self.parameters(),lr=lr)
        points = torch.rand((64,self.dim))
        steps = 0
        while steps < step_cap and time.monotonic()<deadline:
            if self.method=='adaptive' and steps % 10 == 0:
                pool = torch.rand(256,self.dim)
                _,r = self.residual(pool,panel[:1])
                weights = r.detach().abs().flatten()
                points = pool[torch.multinomial(1+weights/(weights.mean()+1e-9),64,replacement=False)]
            elif self.method!='adaptive':
                points = torch.rand((64,self.dim))
            c = panel[torch.randint(len(panel),(len(points),))] if self.operator else panel[:1]
            x,r = self.residual(points,c)
            loss = r.square().mean()
            if self.method=='gpinn':
                gr = torch.autograd.grad(r,x,torch.ones_like(r),create_graph=True)[0]
                loss = loss + 0.01*gr.square().sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
        return steps

    @torch.no_grad()
    def predict(self,c,x):
        return self(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(c[None],dtype=torch.float32)).numpy().ravel().astype(float)
