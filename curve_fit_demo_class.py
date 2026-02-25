#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def observed(x):
  a = np.random.rand()
  b = np.random.rand()
  c =  np.random.rand()
  return a + b * x**c, a, b, c


def fit_func(x, a_trial, b_trial, c_trial):
  return a_trial + b_trial * x**c_trial

def fit_func_bad(x, a_trial, b_trial):
  return a_trial + x**b_trial


if __name__ == "__main__":
  x = np.array([1,2,3,4,5])
  observations, a, b, c = observed(x)
  print(f"x = {x}")
  print(f"y = {observations}")
  print(f"a,b,c = {a, b, c}")

  popt, pcov = curve_fit(fit_func, x, observations, p0=[1,1,1])
  print(f"optimized params = {popt}")

  popt2, pcov = curve_fit(fit_func_bad, x, observations, p0=[1,1])
  print(f"optimized params (bad func) = {popt2}")

  plt.figure()
  plt.scatter(x, observations, label="raw")
  plt.plot(x, popt[0] + popt[1] * x**popt[2], label="good fit func")
  plt.plot(x, popt2[0] + x**popt2[1], label="worse fit func")
  plt.legend(loc="best")

