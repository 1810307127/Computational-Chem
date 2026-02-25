#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

def build_T_dirichlet(Ngrid, dx, m=1.0, hbar=1.0):
  # This function builds the kinetic energy operator assuming the
  # strong Dirichlet boundary conditions. By convention, we will
  # assume x_0 = 0 and x_N = L, which are the first points with
  # infinite potential. So, using the boundary conditions, we will
  # return a (Ngrid-2) x (Ngrid-2) matrix.

  L = (Ngrid-1) * dx
  T = np.zeros([Ngrid-2, Ngrid-2])


  # fill the relevant non-zero entries of T using nested for loops
  prefactor = -hbar**2 / (2* m * (dx**2))
  for i in range(Ngrid-2):
    for j in range(Ngrid-2):
      if i == j:
        T[i,j] = prefactor * -2
      elif i == j-1:
        T[i,j] = prefactor
      elif i == j+1:
        T[i,j] = prefactor

  return T

def build_V_dirichlet(Ngrid):
  # This function builds the potential energy operator assuming the
  # strong Dirichlet boundary conditions. By convention, we will assume
  # x_0 = 0 and x_N = L, which are the first points with infinite potential.
  # To be consistent with the T matrix definition, we will exclude these
  # two points and return a (Ngrid-2) x (Ngrid-2) matrix of the potential
  # only within the box.

  V = np.zeros([Ngrid-2, Ngrid-2])
  return V

def test_T(xs):
  # This function tests if T is implemented correctly using position basis states

  # construct a few position basis states (which ones?)

  # build T with specific parameters and test (how?)

  return None

def compare_to_analytic(energies, L, hbar=1.0, m=1.0):
  # this fn will compare the supplied energies to
  # analytic values

  n_energies = len(energies)
  for i in range(n_energies):
    analytic = (i+1)**2 * np.pi**2 * hbar**2 / (2 * m * L**2)
    print(f"energy n={i+1}: {analytic}, {energies[i]}")

  return None

def analytic_wfn(xs, L, n):
  # return analytic eigenfn on grid of xs
  wfn = np.sqrt(2/L) * np.sin(n * np.pi * xs / L)
  norm = np.linalg.norm(wfn)
  return wfn / norm




if __name__ == "__main__":
  # set up basic variables
  N = 11
  L = 1.0
  x = np.linspace(0, L, N)
  print(f"x coords: {x}")
  dx = x[1] - x[0]
  print(f"dx = {dx}")

  # build T and V with boundary conditions x_0 = 0, x_N = L
  T = build_T_dirichlet(N, dx, m=1.0, hbar=1.0)
  V = build_V_dirichlet(N)

  # build H and diagonalize
  H = T + V

  # print the energies, compare to exact energies
  energies, wfns = np.linalg.eigh(H)
  compare_to_analytic(energies, L)


  # plot the wavefunctions
  plt.figure()
  x_vec = np.linspace(0+dx, L-dx, N-2)
  print(f"x_vec = {x_vec}")
  plt.plot(x_vec, wfns[:,0], label="n=1 num")
  #plt.scatter(x_vec, wfns[:,0])
  xs_fine = np.linspace(0, L, 101)
  plt.plot(xs_fine, analytic_wfn(xs_fine, L, 1), label="n=1 ex")
  plt.legend(loc="best")

  print(f"prob (numerical) x at 0.5: {wfns[4,0]**2}")
  print(f"prob (exact) x in 0.45 - 0.55: {np.sum(analytic_wfn(xs_fine, L, 1)[44:55]**2)}")


# In[ ]:




