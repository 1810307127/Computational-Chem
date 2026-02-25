#!/usr/bin/env python
# coding: utf-8

# In[5]:


import numpy as np

def build_3d_basis_vecs(N):
  # build vector representation of |x y z> kets
  # assumes N grid points in each dimension
  if N >= 10:
    raise ValueError("N is at least 10. do you really want to build N^3=1000 vectors each of length N^3=1000?")
  basis = {} # an empty dictionary
  check_idx = 0
  for i in range(N):
    for j in range(N):
      for k in range(N):
        idx = k + N*j + N**2 * i
        if idx != check_idx:
          print("indexing scheme is not working as expected!")
        ket = np.zeros(N**3)
        ket[idx] = 1
        basis[(i,j,k)] = ket
        check_idx += 1
  return basis

def build_single_3d_basis_vec(N, i, j, k):
  # build |x_i y_j z_k>, assuming N grid points per dimension
  # and indexing given by k + j*N + i*N**2

  ket= np.zeros(N**3)
  ket[k + j*N + i*N**2] = 1
  return ket

def build_1d_basis_vec(N, i):
  # builds |x_i> ( or, equivalently |y_i> or |z_i>) assuming a 1D system
  # and thus a 1D basis (grid) of size N
  ket = np.zeros(N)
  ket[i] = 1
  return ket

if __name__ == "__main__":
    N = 3
    basis = build_3d_basis_vecs(N)
    print(f"|012> = {basis[(0,1,2)]}")
    #print(f"|001> = {basis[(0,0,1)]}")
    #print(f"|002> = {basis[(0,0,2)]}")
    #print(f"|200> = {build_single_3d_basis_vec(N, 2,0,0)}")
    x0 = build_1d_basis_vec(N, 0)
    y1 = build_1d_basis_vec(N, 1)
    z2 = build_1d_basis_vec(N, 2)
    print(f"kron |200> = {np.kron(x0, np.kron(y1, z2))}")

