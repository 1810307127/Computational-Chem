#!/usr/bin/env python
# coding: utf-8

# In[12]:


import numpy as np
from scipy.special import genlaguerre, sph_harm, factorial
import matplotlib.pyplot as plt

def build_hydrogen_wavefunction(n, l, m, N, L, a0=1.0):
    # Build the hydrogen wavefunction on an N x N x N grid.
    # n, l, m are the quantum numbers
    # N is the number of points per dimension
    # L physical length of one side of the cube (centered at origin)

    axis = np.linspace(-L/2, L/2, N)
    x, y, z = np.meshgrid(axis, axis, axis, indexing='ij')

    r = np.sqrt(x**2 + y**2 + z**2)
    # theta is the polar angle [0, pi], phi is the azimuthal angle [0, 2pi]
    theta = np.arccos(np.divide(z, r, out=np.zeros_like(r), where=r!=0))
    phi = np.arctan2(y, x)

    rho = (2 * r) / (n * a0)
    norm_R = np.sqrt((2 / (n * a0))**3 * factorial(n - l - 1) / (2 * n * factorial(n + l)))
    laguerre = genlaguerre(n - l - 1, 2 * l + 1)
    R_nl = norm_R * np.exp(-rho / 2) * (rho**l) * laguerre(rho)

    # scipy sph_harm takes (m, l, azimuthal, polar)
    Y_lm = sph_harm(m, l, phi, theta)
    psi = R_nl * Y_lm

    # flatten in 'C' order to get index = z + N*y + N**2 * x
    return psi.flatten()

def get_x_y_components(N, wfn, zs, zval):
    # given a wavefunction with N gridpoints per dimension,
    # build a 2D array xy_wfn[x, y] that contains the amplitudes psi(x, y, zval)
    # zs are the gridpoint values along the z direction and zval is a constant.
    xy_wfn = np.zeros([N,N], dtype=complex)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                if (zs[k] - zval) < 1e-8:
                    xy_wfn[i,j] = wfn[k + j*N + i*N**2]
    return xy_wfn

if __name__ == "__main__":
  N = 40
  L = 15
  # build an analytic wavefunction with the same index ordering scheme
  # as our numerical approach, idx = k + N*j + N**2 * i
  psi = build_hydrogen_wavefunction(n=2, l=1, m=1, N=N, L=L)

  xs = np.linspace(-L/2, L/2, N) # x grid points
  ys = np.linspace(-L/2, L/2, N) # y grid points
  zs = np.linspace(-L/2, L/2, N) # z grid points
  dx = xs[1] - xs[0] # dx = dy = dz since we are using the same N, L for each

  near0 = -L/2 + (N/2)*dx # get a gridpoint close to 0 on even N grids

  xy_wfn = get_x_y_components(N, psi, zs, near0)

  plt.figure()
  # contour plot of real part of wavefunction in x-y plane
  plt.contourf(xs, ys, np.real(xy_wfn))
  plt.colorbar()

  plt.figure()
  # contour plot of imaginary part of wavefunction in x-y plane
  plt.contourf(xs, ys, np.imag(xy_wfn))
  plt.colorbar()

