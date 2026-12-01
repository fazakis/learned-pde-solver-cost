"""Input functions and independent evaluation for the manufactured families."""
import numpy as np
from numpy.polynomial.legendre import leggauss

PI = np.pi
DIFFUSIVITY = 0.05
FAMILIES = ('poisson1', 'poisson2', 'heat')
MODES = {'poisson1': [(1,), (2,), (3,), (4,)],
         'heat': [(1,), (2,), (3,), (4,)],
         'poisson2': [(1,1), (1,2), (2,1), (2,2)]}

def input_basis(family, x):
    k = np.asarray(MODES[family])
    return np.sin(PI*x[:, None, :k.shape[1]]*k).prod(axis=2)

def eigenvalues(family):
    return PI**2 * np.square(MODES[family]).sum(axis=1)

def reference(family, x, coefficients):
    basis = input_basis(family, x)
    if family == 'heat':
        basis *= np.exp(-DIFFUSIVITY*x[:, 1, None]*eigenvalues(family))
    else:
        basis /= eigenvalues(family)
    return basis @ coefficients

def queries(family):
    z, w = leggauss(40)
    z, w = (z+1)/2, w/2
    if family == 'poisson1':
        return z[:, None], w
    return np.array(np.meshgrid(z,z,indexing='ij')).reshape(2,-1).T, np.outer(w,w).ravel()

def scores(family, x, weights, c, pred):
    truth = reference(family, x, c)
    relative_l2 = np.sqrt(weights @ ((truth-pred)**2) / (weights @ truth**2))
    # Transposed weak tests avoid mixed regularity/strong second derivatives.
    if family == 'poisson2':
        modes = [(i,j) for i in range(1,5) for j in range(1,5)]
    else:
        modes = [(i,) for i in range(1,9)]
    coefficients = []
    forcing = input_basis(family,x) @ c
    for mode in modes:
        lam = PI**2 * sum(i*i for i in mode)
        phi = np.sin(PI*x[:,:len(mode)] * mode).prod(axis=1)
        if family == 'heat':
            t = x[:,1]
            for power in (1,2):
                q = (1-t)**power
                integrand = pred*phi*(power*(1-t)**(power-1)+DIFFUSIVITY*lam*q)-forcing*phi
                coefficients.append(weights @ integrand)
        else:
            coefficients.append(weights @ (phi*(lam*pred-forcing)))
    return float(relative_l2), float(np.sqrt(np.mean(np.square(coefficients))))
