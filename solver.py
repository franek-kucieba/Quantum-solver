import numpy as np
from scipy.linalg import eigh
import matplotlib.pyplot as plt
from scipy.special import sph_harm_y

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


psi1 = psi[:,0]


plt.plot(r, psi1)
plt.xlabel("r")
plt.ylabel("u(r)")
plt.grid()
plt.show()

theta = np.linspace(0,np.pi,100)
phi = np.linspace(0,2*np.pi,100)

theta, phi = np.meshgrid(theta,phi)
Y = sph_harm_y(0,1,phi,theta)
R = np.abs(Y)
x = R*np.sin(theta)*np.cos(phi)
y = R*np.sin(theta)*np.sin(phi)
z = R*np.cos(theta)
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(x,y,z)
plt.show()
