import numpy as np
from scipy.linalg import eigh
import matplotlib.pyplot as plt

N = 1000
r_max = 20
dr = r_max / N

r = np.linspace(dr, r_max, N)

l = 0

V = -1 / r

diag = np.zeros(N)
offdiag = np.ones(N-1)

diag = 1/dr**2 + l*(l+1)/(2*r**2) + V
offdiag = -1/(2*dr**2) * offdiag

H = np.diag(diag) + np.diag(offdiag,1) + np.diag(offdiag,-1)

E, psi = eigh(H)

print(E[:5])