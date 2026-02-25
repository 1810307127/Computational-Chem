# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 22:01:11 2026

@author: 18103
"""

import numpy as np
import scipy.sparse as sparse


def build_T_1d(Ngrid, dx, m, hbar):
  # This function builds the 1d kinetic energy operator assuming the
  # strong Dirichlet boundary conditions. By convention, we will
  # assume x_0 = 0 and x_N = L, which are the first points with
  # infinite potential. So, using the boundary conditions, we will
  # return a (Ngrid-2) x (Ngrid-2) matrix.

  T = np.zeros([Ngrid, Ngrid])


  # fill the relevant non-zero entries of T using nested for loops
  prefactor = -hbar**2 / (2* m * (dx**2))
  for i in range(Ngrid):
    for j in range(Ngrid):
      if i == j:
        T[i,j] = prefactor * -2
      elif i == j-1:
        T[i,j] = prefactor
      elif i == j+1:
        T[i,j] = prefactor

  return T

def build_T_3d(Ngrid, dx, m=1.0, hbar=1.0):
    
    T_1d = build_T_1d(Ngrid, dx, m, hbar)
    T_1d_sparse = sparse.csr_matrix(T_1d)
    I = sparse.eye(Ngrid, format="csr")
    
    T_3d_sparse = sparse.kron(T_1d_sparse, sparse.kron(I, I, format="csr"), format="csr") + sparse.kron(I, sparse.kron(T_1d_sparse, I, format="csr"), format="csr") + sparse.kron(I, sparse.kron(I, T_1d_sparse, format="csr"), format="csr")
    return T_3d_sparse

def build_V_hydrogen(Ngrid, xs, ys, zs, v0=100000, e=1.0, epsilon=1/(4*np.pi)):
    
    assert Ngrid == len(xs)
    diag_elems = np.zeros(Ngrid**3)
    
    for xi in range(Ngrid):
      for yj in range(Ngrid):
        for zk in range(Ngrid):
          
          distance = np.sqrt(xs[xi]**2+ys[yj]**2+zs[zk]**2)
          idx = zk + yj*Ngrid + xi * Ngrid**2
          if distance == 0:
              diag_elems[idx] = v0
          else:
              diag_elems[idx] = -e**2/(4*np.pi*epsilon*distance)
    
    V_3d = sparse.diags(diag_elems, format="csr")
    return V_3d

if __name__ == "__main__":
    
    N = [20,26,30,36,40]
    L = 15.0
    
    for n in N:
        x = np.linspace(-L/2, L/2, n)
        y = np.linspace(-L/2, L/2, n)
        z = np.linspace(-L/2, L/2, n)
        
        dx = x[1] - x[0]
        T_3d = build_T_3d(n, dx)
        V_3d = build_V_hydrogen(n, x, y, z)
        H = T_3d + V_3d
        
        evals_Hartree, evecs = sparse.linalg.eigsh(H, k=5, which="SA")
        evals_ev = evals_Hartree*27.2114
        evals_J  = evals_Hartree*4.3597e-18
        print(f"N={n}, evals_Hartree={evals_Hartree}; evals_ev={evals_ev}; evals_J={evals_J}")
    
   