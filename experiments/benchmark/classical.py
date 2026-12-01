"""Structured P1 Galerkin (two right triangles per square) and centered FD."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from equations import DIFFUSIVITY, input_basis

class Classical:
    def __init__(self, family, method, n, nt=None):
        self.family, self.n, self.nt = family, n, nt or n
        z = np.linspace(0,1,n+1)
        if family == 'poisson2':
            pts = np.stack(np.meshgrid(z,z,indexing='ij'),axis=-1).reshape(-1,2)
            nodes = np.arange(len(pts)).reshape(n+1,n+1)
            inside = nodes[1:-1,1:-1].ravel()
            ll,lr,ul,ur = [a.ravel() for a in (nodes[:-1,:-1],nodes[1:,:-1],nodes[:-1,1:],nodes[1:,1:])]
            tri = np.vstack((np.stack((ll,lr,ur),axis=1),np.stack((ur,ul,ll),axis=1)))
            # Both have the right angle at local vertex 1.
            local_k = np.array([[1,-1,0],[-1,2,-1],[0,-1,1]])/2
            local_m = (np.ones((3,3))+np.eye(3))/(24*n*n)
            dim = 2
        else:
            pts = z[:,None]
            inside = np.arange(1,n)
            tri = np.stack((inside-1,inside),axis=1)
            tri = np.vstack((tri,[n-1,n]))
            local_k = np.array([[1,-1],[-1,1]])*n
            local_m = np.array([[2,1],[1,2]])/(6*n)
            dim = 1
        if method == 'fem':
            def assemble(local):
                rows = np.broadcast_to(tri[:,:,None], (len(tri),len(local),len(local)))
                cols = rows.transpose(0,2,1)
                full = sparse.coo_matrix((np.tile(local.ravel(),len(tri)),(rows.ravel(),cols.ravel())),shape=(len(pts),len(pts))).tocsr()
                return full[inside][:,inside].tocsc()
            k,m = assemble(local_k),assemble(local_m)
        else:
            k = sparse.diags([-1.,2.,-1.],[-1,0,1],shape=(n-1,n-1),format='csc')*n*n
            if dim==2:
                k = sparse.kronsum(k,k,format='csc')
            m = sparse.eye(k.shape[0],format='csc')
        self.method, self.pts, self.inside, self.mass = method, pts[inside], inside, m
        if family=='heat':
            half = k * (DIFFUSIVITY/(2*self.nt))
            self.factor = splu((m+half).tocsc())
            self.right = m-half
        else:
            self.factor = splu(k.tocsc())

    def predict(self, c, x):
        n = self.n
        f = input_basis(self.family,self.pts) @ c
        ij = np.minimum((x*n).astype(int), n-1)
        if self.family=='heat':
            t = x[:,1]*self.nt
            it = np.minimum(t.astype(int),self.nt-1)
            u = np.zeros((self.nt+1,n+1))
            u[0,1:-1] = f
            for j in range(self.nt):
                u[j+1,1:-1] = self.factor.solve(self.right @ u[j,1:-1])
            j, a, b = ij[:,0], x[:,0]*n-ij[:,0], t-it
            return (1-b)*((1-a)*u[it,j]+a*u[it,j+1])+b*((1-a)*u[it+1,j]+a*u[it+1,j+1])
        interior = self.factor.solve(self.mass @ f)
        if self.family=='poisson1':
            return np.interp(x[:,0],np.linspace(0,1,n+1),np.pad(interior,(1,1)))
        u = np.pad(interior.reshape(n-1,n-1),1)
        i,j = ij.T
        a,b = (x*n-ij).T
        ll,lr,ul,ur = u[i,j],u[i+1,j],u[i,j+1],u[i+1,j+1]
        if self.method=='fem':
            return (1-np.maximum(a,b))*ll+np.maximum(a-b,0)*lr+np.maximum(b-a,0)*ul+np.minimum(a,b)*ur
        return (1-a)*(1-b)*ll+a*(1-b)*lr+(1-a)*b*ul+a*b*ur
